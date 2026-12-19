---
name: xe-serve-speculative-decoding
description: Unified contributor guide to xe-serve speculative decoding across 1207 MTP, DFlash-2, Glimpse v1, Layer-45 NextN MTP, Depth-3 MoE MTP, DSpark, SoloSpec, SuffixDrafter, #189 EOS clamping, sampled EOS invariants, SpecAdaptiveBackoff, and --tp 2 batched DFlash swarm.
---

# xe-serve speculative decoding

Speculation is strictly a proposal system. Target verification owns every emitted token: greedy speculative decoding must match serial greedy token-for-token (**`ndiff = 0`**), and sampled decoding must use the distribution-preserving rejection paths in `src/sampler.hpp`.

## 1. Unified drafter map

| Mechanism | Files | Family / constraints |
|---|---|---|
| **`1207` / `26B-A4B` MTP** | `src/qwen4_model.*`, `src/gemma4_mtp.*` | Sidecar `--mtp-weights` or `--mtp-model` (`--mtp-k 0..7`). Default winner on `10–16 GB` Arc cards (only `11` MoE slots / `~0.5 GiB` on Qwen4); `Gemma-4 26B-A4B` Assistant MTP (`#110`) shares target KV. |
| **DFlash-2, `C=16` Swarm & `qwen4_tree`** | `src/qwen4_dflash2.*`, `src/qwen3_dflash2.*`, `src/gemma4_dflash.*`, `src/qwen4_swarm_scheduler.hpp`, `kernels/qwen4_tree_kernels.cl` | Parallel block drafting (`block_size 2..16`; Gemma-4 target verifies `<= 8`). `C=16` swarm slices up to `32` rows into exact `<= 16`-row verify passes; optional `qwen4_tree` (`#146`) verifies 1-fork trees below `pos 2051`. |
| **Glimpse v1** | `src/qwen4_dflash2.*`, `src/qwen4_swarm_scheduler.hpp` | W4A16/AR32/causal-open Qwen4 block drafter (`B=16`, `K<=15`, `compact-int8-inplace` head, fused multi-slot propose). |
| **Layer-45 NextN MTP + SoloSpec** | `src/glm5_spec.hpp`, `src/glm5_mtp_seq.hpp` | GLM-5.3-Flash (`--mtp-k 0..4`, `XE_GLM5_SOLOSPEC=auto|1|0`). Keep `--mtp-k 2` and `XE_GLM5_MTP_CONF=0.0` at `T=1.0` on offload. |
| **Depth-3 MoE MTP** | `src/nemochonk_model.*` | Mistral 5 / NemoChonk built-in `--mtp-k 3` (`shortcut_moe` on Nano, dense-latent MoE on Flash) with default-ON small-M grouped verify. |
| **DSpark** | `src/inkling2_dspark.*`, `src/deepseek_v41_model.*` | Inkling-2 (`--dspark 1..7`) and DeepSeek-V4.1 (`--dspark 5` optimal on offload; never `10` on `64 GB` RAM). |
| **Suffix / Echo Lookup** | `src/drafter.hpp` (`SuffixDrafter`) | Zero-VRAM exact n-gram lookup (FNV-1a + exact token compare) using a bounded O(1) open-addressed table (zero per-token heap churn). |
| **Adaptive K & locality** | `src/qwen4_adaptive_k.hpp` | Exact stopping rule (`M=2..16`); opt-in `XE_ADAPTIVE_K_U=1` prices verify rows by device-side 16-byte expert-union popcount (`ρ`). |
| **Agentic Turbo (structured)** | `src/structured_speculative.hpp` | Opt-in `XE_STRUCTURED_SPEC=1` exact forced-run jump-forward (`|A| == 1`, `M <= 8`, exact RNG sync). |
| **Universal clamp & backoff** | `src/spec_adaptive_backoff.hpp`, `src/qwen4_spec_commit.hpp` | Pre-commit `clamp_spec_accepted_tokens()` (`#189`) + history-only `SpecAdaptiveBackoff` (`XE_SPEC_NO_BACKOFF=1`). |

## 2. Five non-negotiable exactness invariants

1. **Greedy `ndiff = 0` parity:** verified on the exact model, quant, KV format, context depth, concurrency, and TP mode claimed. Opt-in `XE_G4DF_BATCH_VERIFY=1` (Gemma-4 dense) sits outside this guarantee.
2. **`M`-invariant verify rows (`kMaxSingleVerifyM = 16`):** row `r` must execute identical arithmetic alone or inside any legal batch. Both single-slot and multi-slot Qwen4 bodies pass `exact_m1` (`q4_verify_exact_m1` / `q4_spec_draft_cap` in `src/qwen4_verify_rows.hpp`). No speculative round exceeds 16 verify rows; plain `17..32` batches slice into `<= 16`. Always test repeated greedy prompt across `C = 2..32` slots vs `C = 1`.
3. **One RNG discipline:** `Sampler::verify_draft_token` consumes one target draw per emitted position (point-mass draft); `verify_draft_token_dist` handles Leviathan/Chen residual sampling. Proposals never leak future info into acceptance or stopping rules.
4. **Pre-commit clamp (`#189`) & sampled EOS-before-`++acc`:**
   - Every verify loop calls `clamp_spec_accepted_tokens()` / `clamp_spec_accepted()` **BEFORE** `commit_verify`, recurrent-state commit, rollback, drafter tap ingestion, or prefix-cache appends so accepted drafts hitting `eos_ids` (when `stop_on_eos`) or `max_tokens` terminate cleanly as `bonus` with `n_commit = 1 + d`.
   - In **sampled** verify loops, check `eos.count(drafts[d])` **before** incrementing `acc` so an accepted EOS is emitted once (never duplicated under `--ignore-eos`).
   - Stop-string/callback halts invalidate live prefix state cleanly.
5. **History-only `SpecAdaptiveBackoff`:** when acceptance collapses, cool `K -> 0` with doubling probe intervals (`4 -> 8 -> 16 -> 32`) using strictly pre-round committed history (`ndiff = 0`), while still feeding target taps on cooled-down steps when the drafter requires continuous tap history (e.g. Inkling-2 DSpark).
6. **Tree-verification physical-KV, sparse-boundary & sidecar-race laws (`qwen4_tree`, `#146`):**
   - **Physical vs logical KV extent:** tree verify passes logical causal depths in `positions` (e.g. `positions[M-1] = pos0 + 2` for a 2-token fork), while KV kernels write physical scratch slots `pos0 .. pos0 + M - 1`. Always size `ensure_slot_kv_capacity`, `max_seq` checks, and `depth_bucket` from physical **`pos0 + M - 1`**, never `positions[M - 1]` (otherwise crossing a `2 MiB` boundary like `pos0 = 2045, M = 8` faults into unmapped VMEM!).
   - **Regime guard (`pos0 + M - 1 < first_sparse_pos = 2051`):** `qwen4_tree` implements dense QSA tree masks only; both scheduler (`use_tree_step`) and engine must gate strictly below `first_sparse_pos` so sparse QSA never falls through and reads spine KV (`positions[m]`) for fork nodes.
   - **Zero concurrent WG races on persistent rings (`idx_raw_k_ring` / `idx_k_pool`):** never index spine and fork rows with colliding `positions[m] & 63` in one launch. Index only spine rows (`M - 2`) during verify, stash fork `iqk` into scratch (`d_tree_fork_iqk_`), and repair `idx_raw_k_ring` + `idx_k_pool` exclusively for accepted fork rows inside `promote_tree_fork()`.

## 3. Drafter geometry, independent replay & `--tp 2`

- **Independent drafter graph replay:** keep `Qwen4DFlash2::use_graph_` decoupled from target `use_graph_replay_` (honoring `--no-graph` / `XE_NO_GRAPH=1` / `XE_DFLASH_NO_GRAPH=1`) so drafter graphs stay recorded under MoE cache, `--pp`, and `XE_ADAPTIVE_K_U=1`.
- **Compact draft head:** never ship a `2 GB` full-vocab BF16 draft head; use `dflash_vocab_map.i32` (`tools/build_dflash_vocab_map.py`, `--dflash-vocab-map auto`) or `compact-int8-inplace` (`xedraft_config` / `dspine_config` fail-closed allowlists).
- **`--tp 2` DFlash-2 / Glimpse (`v0.17.0`):** resident multi-slot batched DFlash-2/Glimpse swarm (`2..16` slots) is enabled by default on `--tp 2` (`XE_NO_TP2_SWARM=1` rollback). `XE_DFLASH_TP=1` optionally shards Q/K/V/gate/up column-parallel and o/down row-parallel (`df_partition_compact_head` + deterministic `df_merge_vocab_topk`; `B=16` fails closed on 8-row AR slots); without it, rank 0 drafts with zero cross-GPU traffic.
- **Know `K`, `M`, and `C`:** `K` = draft tokens, `M` = verify batch rows (`K+1` single-slot), `C` = concurrent slots. Batched verify multiplies rows (`C × (K+1)`); always disclose all three.
- **Draft acceptance is diagnostic only:** never substitute acceptance rate for `ndiff = 0` parity or real-sampling E2E `tok/s`.
- **NemotronH `serve --dflash`:** wired directly into `serve` (`run_nemotron_h_dflash_session`); use only when acceptance `> ~25%`.

## 4. Verification & PR checklist

CPU tests: `test_spec_adaptive_backoff_cpu.cpp`, `test_glm5_spec_cpu.cpp`, `test_dspine_b16_cpu.cpp`, `test_qwen4_swarm_scheduler_cpu.cpp`, `test_xedraft_contract_cpu.cpp`, `test_qwen4_dflash2_tp_cpu.cpp`, `test_dflash_vocab_map_cpu.cpp`, `test_structured_speculative_cpu.cpp`, `test_thinking_budget_cpu.cpp`, `test_wave3_cpu.cpp`.

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir> [--dflash <drafter-dir>] [--tp2]
```

PR evidence: model/quant/KV/drafter/`K`/`M`/`C`/context/sampling tuple, `ndiff = 0` parity command, drafter VRAM overhead, rollback toggle result, structured-output interaction, and privacy-clean diff.
