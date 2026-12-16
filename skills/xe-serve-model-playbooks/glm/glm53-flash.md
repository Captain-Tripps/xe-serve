# Z.AI GLM-5.3-Flash (`Glm5Next`) focused playbook

Scope: `318B` GLM-5.3-Flash / `Glm5Next` bring-up and optimization. This is a focused architecture playbook: if the engine symbols are absent in your checkout, treat the implementation notes as branch targets and verify them before citing shipped support.

## Architecture invariants

- `45` total layers: `34` KDA linear-attention layers plus `11` absorbed-MLA sparse-attention layers. The layer type schedule is architectural; read it from config and fail closed on unknown cadence.
- `hc_mult = 4` Hyper-Connections with Sinkhorn mixing (`20` iterations). Stream order, scaling, and iterative mixing are part of arithmetic.
- KDA state is recurrent state. Speculative proposals must not mutate committed state until acceptance/commit.
- Absorbed MLA sparse attention compresses latent KV/indexer state differently from Qwen QSA and DeepSeek MLA. Do not reuse either layout without a tensor-level mapping.
- MoE routing and expert layout are checkpoint contract. Routing order must remain stable across batch width and offload tier.

## Day-0 bring-up order

1. Parse `Glm5Next` config fail-closed: layer types, KDA/MLA dimensions, expert counts, router scalars, rope settings, vocab/EOS, tool tokens.
2. Build a CPU reference for one KDA layer, one absorbed-MLA layer, one MoE layer, and the Sinkhorn HC mixer.
3. Wire streaming safetensors loading with explicit EXL3/FP8/MXFP4/BF16 tensor contracts.
4. Bring up exact serial decode before speculative drafting or batching.
5. Add prefill only after recurrence rollback and sparse-attention boundary rows are correct.

## Verified `2× B70` bring-up receipts

Real sampling `T = 1.0, P = 0.95`, `GLM-5.3-Flash-EXL3-2.5bpw` (`97 GiB`, `318B`).

### Exclusive 3-tier stack progression

| Configuration | Pure warm serial decode | Notes |
|---|---:|---|
| Naive `384`-slot `alloc/free` | `0.88 tok/s` | Per-layer allocation churn |
| Fixed VRAM slab (inclusive) | `1.20 tok/s` | Host copies duplicate VRAM residents; coverage `~55%` |
| Exclusive VRAM+RAM (`std::vector` + `memcpy`) | `4.45 tok/s` | `h2d_sync = 51.8 s` |
| Full DeepSeek-parity stack (fixed slab + zero-copy pinned host + BCS + `d_demote_stage` + GPU repack + 5-launch batched decode + hit-first wave split) | **`9.09 -> 11.99 tok/s`** | **`13.6×`** over naive; `h2d_sync` `4×` lower at `13.2 s`; `97.1%` resident in `49.05 GiB` VRAM + `37.35 GiB` pinned RAM |

### Pinned host slab cliff (`DEVICE_LOST`)

- **Never pass a single `> 4 GiB` slab to `alloc_imported_host()`:** a single `18.35 GiB` imported-host slab crashes `rt.sync()` with `DEVICE_LOST (0x70000001)` on Battlemage `xe`. Split the pinned host MoE slab into `256`-slot (`<= 2 GiB`) chunks via `rt.alloc_host(..., 4096)` (the `deepseek_v41_model.cpp` pattern), and reserve `alloc_imported_host()` for small (`<= 128 MiB`) raw cold-staging buffers.

### `1M` native context math

`11.97 KiB/tok` total MLA latent + compressed indexer KV across `11` sparse layers -> a full `1M` context fits in **`11.97 GiB` BF16** on `2× B70`.

## Prefill traps verified on `2× B70`

- **Auto-chunk trap (`chunk == 0`):** `std::max(1, std::min(chunk, kMaxPrefill))` silently clamps `chunk = 0` (`auto`) to `step = 1`, running prefill at pure decode speed (`14.8 tok/s`). Always map `chunk <= 0` to `kMaxPrefill` before clamping.
- **Activation scratch `max_exl3_k` overflow (`DEVICE_LOST`):** `max_exl3_k` must include `attention_heads * v_head_dim` (`64 * 256 = 16,384` > `dense_intermediate = 12,288`). The overflow only triggers once `M >= 32` (`M * 16384 > alloc`). Always assert `(size_t)M * l.K <= scratch_elems` fail-closed before launching `exl3_input_had128*`.
- **Zero-D2H double-buffered `2×8` prefill streaming tail:** during prefill (`M >= 32`), stream clean RAM-resident experts through dedicated tail slots in `expert_slab` over BCS; this removes D2H demotions and decode-cache thrashing (`H2D + D2H` becomes H2D-only, overlapped with CCS).
- **Last-row-only `lm_head` + `64`-row tiled `ix_score`:** only the final prefill row needs vocab logits. This shrinks `logits_dev` from `317 MiB` to `9.9 MiB` at `M = 512` and avoids `M - 1` wasted vocab GEMMs.

## Split-KV absorbed-MLA sparse attention

The `11` sparse layers use the same Split-KV pair as DeepSeek (`dsv41_sparse_attn_split` + `_s2`): `4.4–4.7×` faster at `M = 1` (`62.8–87.5 µs -> 14.1–20.0 µs` on `64` heads / `640` indices / `4K–128K` pools, hot and cold key rows), `2.8–3.1×` at `M = 6`, `0 B` spills. `256`-byte block loads helped `1.4×`; explicit key-row prefetch hurt `~10%` at `M = 6/16` and was removed.

## Wide-batch prefill

The high-value prefill lever is **64-row wide-batch XMX execution**:

- keep KDA recurrence chunks register/L2-resident;
- use wide tiles for absorbed MLA projections and sparse attention;
- group MoE tokens by expert without changing route order;
- stage expert weights through the same `VRAM → pinned RAM → O_DIRECT NVMe` tiering rules used by other large MoE engines.

Measured bring-up receipt: the 64-row wide-batch prefill path showed a **`4.9–5.3×`** prefill speedup over the initial narrow path on the GLM branch hardware configuration. Treat this as a branch receipt until the implementation and reproduction command are in the current checkout.

## Three-tier MoE offload

Use the large-MoE ladder deliberately:

1. **VRAM slots** for hot experts and shared dense tensors.
2. **Pinned host RAM** for warm experts; pin and touch pages before first use.
3. **`O_DIRECT` NVMe** for cold experts, with aligned reads and explicit buffered fallback.

Optimization rules:

- batch expert uploads on the copy engine behind events;
- compute route unions on GPU where possible;
- avoid router D2H → CPU planning → H2D in every layer;
- do not evict a pinned source while an upload is queued;
- expose hit-rate and tier counters in logs before tuning policy.

## Native tool calling

GLM tool calling is a protocol contract, not prompt decoration. The bring-up target is full Hugging Face chat-template parity; the branch receipt is **`44/44`** native tool-calling checks matching HF behavior. Preserve exact control tokens, argument ordering, streaming deltas, reasoning separation, and multi-tool behavior. Add offline template/parser tests before any live server test.

## Optimization levers

| Lever | Why it matters | Guardrail |
|---|---|---|
| Fused KDA recurrence + norm chain | Removes launches and hidden-state round trips | FP32 state accumulation order unchanged; speculative rollback intact. |
| 64-row XMX prefill tiles | Fills XMX units and amortizes weight reads | Validate boundary rows and L2 residency. |
| Split-KV absorbed-MLA attention | Keeps long-context occupancy high | Fixed reduction order across depth and batch width. |
| Device-side MoE planner | Avoids per-layer host synchronization | Expert ids/order bit-stable. |
| Graph replay | Removes hundreds of eager launches | Key must include layer-cadence state, dtype, depth, slot, and speculative width. |
| INT8/EXL3 XMX strips | Cuts weight bandwidth | Quality gate per architecture; do not copy Qwen defaults. |

## Silicon-verified war-room receipts (`2× Arc Pro B70`, `60 GiB` RAM, `0` NVMe reads, real sampling `T = 1.0, P = 0.95`)

- **Pure serial decode (`--pp 2`):** **`15.30 tok/s`** (with `XE_GLM5_INCLUSIVE_HOST=auto` selecting exclusive mode on `60 GiB` RAM -> `0` NVMe spills; `XE_GLM5_DECODE_PROMOTE=2`).
- **Layer-45 MTP norm-chain fix (`XE_GLM5_MTP_NORM=3`: `final_norm(hc_mean(x_hc))` + recurrent `shared_head.norm`):** real-checkpoint acceptance jumped **`41.4% -> 56.7%` (`K=3`) / `67.2%` (`K=2`)** with **`ndiff = 0`**; fixed `16×` FP8 grid bug (`l.N * 16u -> l.N`), `b_in_bak` `64×` copy bug, and `mtp_init_experts()` `0x70000003` TTM OOM (skip permanent `6.75 GiB` pinned host copy when `slots == E`, 288/288 VRAM resident).
- **Verified dead ends (do not repeat):**
  - `XE_GLM5_DECODE_PROMOTE=0` (freezing VRAM) dropped hit rate `78.7% -> 54.2%` and crashed decode `13.78 -> 2.83–8.03 tok/s`; always keep `DEC_PROMOTE=2`.
  - Original `local=(16,1,1)` scalar 1-byte `glm5_fp8w128_linear_bf16` ran at `~11 GB/s` (vs `608 GB/s` GDDR6) plus `3×` CPU `619 KiB` logit D2H scans in `mtp_argmax()`, making `K=2` (despite `67.2%` acceptance) run `14.58` vs `15.30 tok/s` serial.

## Implemented & CPU-verified (pending GPU silicon bench)

Do not cite GPU speeds for these until measured on silicon:
- **8-SG coalesced `glm5_fp8w128_linear_bf16`** (`local=128`, shared `x_slm[128]`, 128 B `intel_sub_group_block_read2`, single end-of-K `sub_group_reduce_add`) + **GPU `dsv41_argmax_rows` in `mtp_argmax()`** (4 B D2H vs `619 KiB`) + **`G=32` `dsv41_hc_mix_split_p1/_p2`** for `M <= 16`.
- **32K 1-sweep prefill** (`kMaxPrefill = 32768`, VRAM-hits-first expert ordering, `<= 12 MiB` L2-strip cap) + **chunkwise WY XMX KDA** (`glm5_kda_chunk_prep` + `glm5_kda_chunk_recur`, `XE_GLM5_KDA_CHUNK=0` rollback) + **XMX `hc_mix`** (`XE_GLM5_HC_XMX=0` rollback) + **P2P prefill handoff**.
- **Pure Expert Parallelism (`--ep 2`)** (`144` disjoint routed experts/GPU, 0 NVMe contention, doubling RAM streaming `12.6 -> 25.2 GB/s`).

## Verification ladder

1. CPU config/layout/HC/Sinkhorn tests.
2. CPU tokenizer/chat-template/tool parity fixtures.
3. Synthetic GPU kernel parity for KDA recurrence, absorbed MLA, router, MoE, and norm chains.
4. Serial greedy vs speculative `ndiff = 0` when a drafter exists.
5. Real-sampling long-context and concurrency curves only after correctness, with the exact quantization, card, RAM, and NVMe tier labeled.
