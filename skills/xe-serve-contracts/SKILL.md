---
name: xe-serve-contracts
description: Non-negotiable xe-serve engineering contracts for kernel, runtime, speculative-decoding, privacy, and release changes. Use before writing or reviewing any xe-serve patch, especially OpenCL kernels, quantization loaders, tensor-parallel collectives, command-list replay, or release notes.
---

# xe-serve contracts

`xe-serve` is a native C++20 / Level-Zero inference binary. Python tools exist for conversion and verification, but the serving path has no Python or PyTorch runtime dependency. The design center is **fail closed, measure first, and preserve exact output**.

## Philosophy

1. **Fail closed.** Reject unknown checkpoint formats, unsupported geometry, mismatched tensor counts, missing kernels, unsupported flags, and inconsistent loop depths with explicit errors. Never infer a quantization format from a filename or tensor shape.
2. **Own the ABI.** OpenCL signatures, C++ launch argument counts, kernel-module contents, and kernel-count tuples are one contract. Change them together.
3. **Exactness before speed.** A faster kernel that changes reduction order or one output bit is not a valid speculative-decoding optimization.
4. **Public by default.** Commits and docs carry no private hostnames, local mount paths, LAN addresses, credentials, or tool/agent attribution.
5. **Hardware-mapped `1× → N×` baseline & opt-in CPU-Cold.** Every multi-GPU engine MUST scale `--pp auto` across `1..N` GPUs (`2×`, `4×`, `8×`+) with per-hop P2P + `N`-stage wave-pipelined prefill and wire into `hardware_policy.hpp` / `hardware_doctor.hpp` (`xe-serve doctor --model <dir>`) on Day 0. CPU-Cold / AVX2 offload is strictly opt-in (`--moe-cpu-cold auto|on|off`), never default, with runtime ISA detection and scalar fallback.

## Hard contracts

### 1. Zero-spill kernel gate (build-time + load-time)

Every dispatched OpenCL kernel must compile with **0 bytes of spill on both `bmg_g21` and `bmg_g31`**:

```bash
./kernels/build_all.sh
```

The script builds the 256-GRF module and lean `-D<MOD>_DECODE128_ONLY`-guarded `_decode128` 128-GRF twins in parallel (`ocloc`), then enforces expected kernel counts and `0 B` spills. When adding, renaming, or removing a kernel:

- update the module's expected kernel count in `kernels/build_all.sh`;
- add its prefix to the `_decode128` dispatched-prefix tuple when decode can dispatch it (enforced by static gate `VER-019`) and guard prefill-only kernels out of `_decode128` with `-D<MOD>_DECODE128_ONLY`;
- keep `install.sh` `KERNEL_STEMS` aligned (covered by `tests/test_kernel_manifest.py`);
- prune dead kernels cleanly (always grep both `src/` and `tests/` before removing a kernel so live GPU tests are never broken);
- never hide a spill by removing a kernel from the dispatched filter.

**Load-time Level-Zero spill gate (`v0.14.0`, `src/kernel_spill_gate.hpp`, `src/l0_runtime.*`):** `L0Runtime` inspects `zeKernelGetProperties().spillMemSize` on kernel creation. Required kernels fail closed at creation if `spillMemSize != 0`; optional probed kernels fail closed before first dispatch. This catches a SPIR-V JIT spill on an unseen Xe2 SKU instead of silently running a spilling kernel. `XE_ALLOW_KERNEL_SPILLS=1` (exact string `"1"` only) is a diagnostic override, never a supported serving mode.

### 1b. Strict wire, cache, and drafter config contracts (`v0.14.0`)

Binary caches, wire protocols, and drafter manifests must validate every field fail-closed:

- **`XEP3 v1` Tier-3 NVMe prefix cache (`src/qwen4_nvme_prefix_cache.hpp`):** 4096-aligned files, atomic temp+rename writes, dual Castagnoli CRC32C checksums over header and payload, and strict `kv_layout`, `gdn_state_dtype`, and `model_identity_hash` equality on reload. Reject any mismatch instead of silently reusing.
- **`P4DX v1` disaggregated P/D framing (`src/qwen4_pd_protocol.hpp`):** 32-byte little-endian `PdHeader` (magic `'P4DX'`, version `1`, per-frame CRC32C), exact geometry/KV dtype/epoch checks, and canonical SHA-256 digest over the logical snapshot on `PrefillDone`. Abort import on any mismatch, overlap, or truncation.
- **`xedraft_config` (`src/xedraft_contract.hpp`):** strict key allowlist (`format_version: 1`, `block_size` `2..16`, `injection_rank` `16..512` multiple of 16, `compact_vocab_size > 0`, `hint_max_len` `1..16`, bool `in_place_lm_head`, strictly increasing `target_layer_ids`); unknown, missing, or mistyped keys fail closed. `plan_in_place_head` rejects out-of-range/duplicate IDs and TP shard violations; `validate_gdn_draft_tree` rejects any leaf whose parent disagrees with the live GDN state.
- **`dspine_config` (`src/dspine_b16.hpp`) & Gemma-4 manifest v2 (`src/gemma4_config.hpp`):** reject unknown keys, unsupported transfer types (only `"elementwise_gate"`), or invalid `manifest_schema: 2` / `recipe_id` declarations fail-closed.

### 2. DMA lifetime safety

`L0Runtime::h2d()` can be asynchronous. Never return, free, resize, or overwrite a host vector or staging buffer after `h2d()` until the owning queue has synchronized (`l0_.sync()`, or the explicit copy-queue/event contract used by that path). Static gate 6 catches the common local-vector pattern; it is not a substitute for reasoning about events and deferred command lists.

### 3. Bit-exact differential verification

For kernel changes, prove equality against the exact pre-change kernel or a fixed reference implementation:

- multiple seeds and input distributions;
- NaN, Inf, signed zero, subnormal, and large-magnitude cases when the kernel can observe them;
- aligned and non-aligned edge shapes, tails, odd work-group counts, `M` boundaries, and context-depth boundaries;
- exact output bytes or token IDs, not only loose floating-point tolerances, unless the change is explicitly declared approximate;
- unchanged kernel signature, attributes, subgroup size, and reduction order unless the PR intentionally changes the ABI and updates every caller.

**Declared-lossy formats (ManifoldKV, INT4/INT8 KV, W4).** Bit equality against the old kernel is the wrong gate here: a new kernel can match the old one and both can be wrong, or a correct kernel can differ from an old buggy one. Use two gates instead:

1. **Accuracy of the format:** KL divergence and `rel_l2` against the BF16 path on several prompts, with a budget declared before the run.
2. **Correctness of the kernel for that format:** `ndiff = 0` against a CPU/FP32 reference of the same format (same codebooks, packing and rotation; `tests/test_manifold_kv_cpu.cpp` holds the ManifoldKV reference pieces). Compare the unpacked rows exactly; compare attention output within a tolerance declared in the PR, and keep the reduction order fixed.

0 spills proves neither gate (see `skills/intel-xpu-inference-optimisation/references/kernel-doctor/08-wrong-output.md`, "Mixed-width casts of one pointer").

Do not smuggle fast-math behavior into a correctness-preserving kernel: no new fast-math pragma, relaxed division/sqrt, unsafe reassociation, or precision switch outside an explicitly declared approximate arm. Existing per-module flags in `kernels/build_all.sh` are part of the ABI; changing them is a kernel change.

**Hard discard rule for out-of-distribution activation quantization (e.g. uncalibrated `W4A4`):** Never lower activation precision below the checkpoint's declared QAT/training contract (such as quantizing activations to `INT4` on an `INT4w/INT8a` QAT or `BF16` model) to chase headline prefill TOPS. Any candidate prefill precision change MUST pass multi-domain coding + math + long-context coherence and KL fidelity gates against the exact contract before being kept; if it causes coherence loss, early divergence, or false refusals, **discard the kernel and env flag immediately** rather than leaving a broken opt-in or quoting its speed.

### 4. Speculative greedy parity

Greedy speculative decoding must emit the same token IDs as serial greedy decoding (`ndiff = 0`) for:

- `--mtp-k` / native MTP;
- `--dflash` / DFlash-2, including chained and adaptive-K operation;
- `--dspark`;
- `--suffix-draft` prompt lookup.

The verification batch size must not change a row's arithmetic: no `M`-dependent split-K order, batch-wide activation scale, or precision switch inside the verify range. `XE_G4DF_BATCH_VERIFY=1` for Gemma-4 dense is an explicit opt-in outside this guarantee and must never become the default parity path.

### 5. Static audit gates

Run before every commit:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
./tools/sync_xpu_skill.sh --check
```

`tests/audit_static.py` enforces fifteen static gates (including all eleven core gates below plus runtime/speculative/README/manifest invariants):

1. OpenCL macro self-shadowing after preprocessing;
2. OpenCL kernel ↔ C++ launch ABI argument counts **and** literal `get_kernel`/`try_get_kernel` name existence across `kernels/*.cl` (including `-D` build variants from `kernels/build_all.sh`) and all `src/*.cpp` + `src/*.hpp` call sites (`l0_`/`rt_`/`rt`/`l0`, preventing typos or header-inlined ABI drift);
3. `VER-019` `_decode128` spill-coverage gate across `kernels/build_all.sh` and `src/*.cpp` (every built kernel has spill coverage, and every kernel loaded from a filtered `*_decode128` module must match that module's 128-GRF 0-spill prefix tuple);
4. C++ `-Wall -Wextra -Wuninitialized` syntax/warning cleanliness;
5. `install.sh` Bash syntax;
6. public hygiene/privacy scan (no private paths, LAN IPs, agent attribution, or internal host wording);
7. async `h2d(.data())` host-vector lifetimes (caller-owned snapshot batch uploads must annotate `// h2d-batch-synced` and issue one final `sync()` before returning — never put per-layer `sync()` storms inside restore loops);
8. Docker build context, `LICENSE`/`NOTICE` in runtime image, dynamic kernel-file count, and version/kernel-pack SHA parity;
9. every `tests/test_*.cpp` / `test_*.py` is listed in `tests/cpu_suites.py` (run by CI) or excluded there with a reason;
10. SPDX license header on every tracked source file under `src/`, `kernels/`, `tests/` and `tools/` (`python3 tests/add_spdx_headers.py` adds missing ones);
11. `xe-core v2` header contract (`src/xe_core/*.hpp`: single directory, no `*_model.hpp` includes or engine identifiers, no heavy headers or `std::function` in hot headers, CPU suite compiles `-O0 -Werror` and `nm` proves `xe2::core::IDraftPipeline` is the only vtable, and `XePageTable::prepare_write` releases freshly acquired pages on copy exception).
12. **Runtime & speculative hot-path contracts:** all `zeKernelSetArgumentValue` calls must go through `L0Runtime::launch()` so the universal dirty-arg cache (`KernelDispatchCache`, opt-out `XE_L0_NO_ARG_CACHE=1`) stays coherent, and `L0Runtime::free_device()` / `free_host()` / `free_imported_host()` MUST call `kernel_dispatch_cache_.clear()` so recycled USM pointer addresses never hit stale cached arguments; secondary full-duplex copy queue `BCS1` (`copy_cl2_`, opt-out `XE_L0_SINGLE_BCS=1`) must drain cleanly in `sync_bcs()` and `~L0Runtime()`; never add explicit `barrier()` calls on already-`IN_ORDER` command lists; every speculative verify path must clamp accepted drafts via `clamp_spec_accepted_tokens()` (`src/spec_adaptive_backoff.hpp`) BEFORE committing KV/state/drafter taps (`#189`), wire history-only `SpecAdaptiveBackoff` (`XE_SPEC_NO_BACKOFF=1`), and in sampled speculative verify loops check `eos.count(drafts[d])` **before** incrementing `acc` so an accepted EOS is emitted once (never duplicated under `--ignore-eos`).

### 6. Release hygiene, benchmark rules & cross-release gate

Canonical public standard: **`docs/RELEASE-CONDITIONS.md`**. Every release must satisfy every speed, quality, and disclosure rule there before tagging or publishing numbers:

- Update `CHANGELOG.md` for every user-visible change.
- **Plain decode floor + universal MBU (%) across ALL engines:** Always measure plain single-stream decode (`M=1`, drafter off) alongside per-layer achieved memory bandwidth (`MBU % = achieved_GB_s / card_sustained_BW`, via `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>`) at real context depths so engine speed is never hidden behind drafter variance. Shared MBU, replay, and top-K improvements must land as engine-wide defaults (never per-model one-offs).
- **NO greedy headline speeds (hard rule):** NEVER publish `--greedy` (`temp=0`) `tok/s` as a headline throughput claim in `README.md`, release notes, charts, social cards, or posts. Reserve `--greedy` strictly for `ndiff = 0` bit-exactness parity gates. Every published decode, speculative, or concurrent `tok/s` number MUST use **real model-card sampling** (e.g. `temp=1.0, top_p=0.95, top_k=20, n >= 3` seeds median on Qwen4), separate workload domains (`prose`, `code`, `reasoning`, `tool_calls`), and disclose thinking mode, drafter weights, mean accepted tokens/step, and prompt-lookup state.
- **Full-context scaling required (hard rule):** Always report and plot **both prefill and decode `tok/s` across the whole context window** (`4K -> 16K -> 32K -> 64K -> 128K -> 256K / 512K+`) on unique uncached prompts (`prefix_cache_hits == 0`) with `--max-seq` and `--prefill-chunk` disclosed — never cherry-pick only `0K` or `8K`.
- **Concurrency & tail latency under load:** Report aggregate `tok/s`, per-slot median `tok/s`, TTFT, and `p50`/`p99` TBT (including decode `p99` TBT while a concurrent long prompt prefills). Count tokens from server/tokenizer `usage`, never SSE chunks.
- **Warm prefix cache, retrieval & loop hygiene:** Measure cold Turn 1 vs warm Turn 2 TTFT (`cached_tokens / prompt_tokens`, including `<think>`-stripped turns), run multi-depth long-context retrieval checks (`5%`/`50%`/`95%` up to claimed max context), and verify long generations for silent repetition loops or token-salad drift.
- **Honest hardware provenance (hard rule):** Put hardware, build/SHA, model, quantization/effective `bpw`, KV dtype, context, concurrency, sampling config, thinking state, sample count `n`, and units next to every performance number. NEVER present `--vram-cap` simulations on B70 as native B570/B580/B50/B60 card receipts; always label them explicitly `VRAM-cap sim on B70`.
- **Visual asset & social copy check:** Visually inspect every generated `.png` chart/social card before committing or publishing to catch overlapping text, clipped labels, or unlabelled simulations. Keep social posts (X, Discord, community drops) **plain text with zero Markdown**, human, and light on numbers — let the charts carry the detailed benchmarks (`skills/xe-serve-release-visuals/SKILL.md`).
- Keep benchmark claims tied to a reproducible command or test file.
- For release before/after claims, run `tools/xe_release_bench.py` (`run --profile standard --out before.json` -> upgrade -> `after.json` -> `compare`) using real model-card sampling (`temp=1.0, top_p=0.95, top_k=20, seed=42`), covering serial, MTP, DFlash-2, long-context `k8v4`/BF16 `S_state`, concurrent HTTP serve, 8K prefill `p99 TBT` stall, prefix-cache return TTFT, and VRAM/capacity.
- **Release Channels, Tagging & Promotion Strategy (permanent):**
  - **Stable Milestones (`v0.X.0`, `Latest`):** Major platform capability, new weight format, or kernel-pack ABI hop (aim for every 2–4 weeks, not daily minor bumps). Updates GitHub `Latest` and Docker `:v0.X.0`, `:0.X`, `:latest`.
  - **Rapid Stable Patch Train (`v0.X.1..N`, `Latest`):** Bug fixes, community PRs, speedups, checkpoints, or drafters; reuses `KERNEL_PACK_VERSION="v0.X.0"` whenever no `.cl` files change (zero kernel-pack rebuild).
  - **Pre-Releases (`v0.X.0-rc.1 -> rc.2 -> rc.N` & `v0.X.Y-alpha.N`, GitHub `Pre-release` flag ON):** Use an iterative `-rc.1 -> rc.2 -> rc.N` train to soak major milestones on community native B580/Pro B50/Pro B60/B65 cards, fold in community PRs/fixes (including `.cl` PRs before freezing the stable ABI), and collect native receipts before promoting `v0.X.0` to `Latest` (`main`). Binary-only `-rc.N` bumps may reuse an earlier `-rc.M` (`M <= N`) kernel pack when no `.cl` files change. Use `-alpha.N` for early opt-in drops of experimental subsystems or new sibling projects (e.g., `v0.1.0-alpha.1`). Pre-releases publish ONLY `:v0.X.Y-<pre>` in GHCR and NEVER move `:latest` or `:0.X`.
  - **Community PR merge rule (HARD RULE):** NEVER close an included community PR with `state: closed` (red badge) after cherry-picking its commits. Always either merge via GitHub (`pull_request_merge`) or merge the PR's exact head commit (`refs/pull/<N>/head`) into the release branch before pushing `main`, so GitHub marks every included PR purple `Merged` and credits the author in the Contributors graph.
  - **Consistent GitHub Release Titles:** `xe-serve v0.X.Y — <Short Plain-English Headline>` (append `(Pre-release)` or `(Alpha)` for pre-releases). NEVER rename existing git tags (breaks `install.sh` / GHCR URLs).
- **Mandatory Pre-Release Qualification Protocol (every minor/major release, run on the exact final release binary before tagging):**
  1. **Card-Tier VRAM & Host-RAM Cap Matrix (zero regressions + exact memory comparison):** Run simulated caps on B70 (explicitly labeled `VRAM-cap sim on B70`) for **B580 (`--vram-cap 11.2`)**, **Pro B50 (`--vram-cap 15.0 --moe-host-gb 14`)**, **16 GB RAM host (`--moe-host-gb 4` + `LM4` NVMe spillover)**, and **Pro B60 (`--vram-cap 22.8`)**, plus native **`1×` and `2× B70`**. Confirm **zero regressions** on existing formats vs the prior release, measure exact **VRAM/RAM footprint deltas** for any new format (e.g. EXL3 vs XeBit), and verify serial + speculative (`MTP`/`DFlash`) speeds with real model-card sampling.
  2. **All Supported Model Families Across Full Context & Unchanged Quality:** Sweep **every supported model architecture** (`Qwen4`, `Gemma-4`, `Qwen3.8 Hybrid`, `NemotronH`, `Llama`, `Inkling-2`, etc.) across its full supported context window (`4K -> 32K -> 128K -> 256K / 1M` as applicable) using real model-card sampling, and confirm unchanged **KL / logit / `ndiff = 0` parity** on every engine.
  3. **Full Documentation & Skills Sync Before Tagging:** Update public docs (`README.md`, `CHANGELOG.md`, `AGENTS.md`, `docs/AGENT-UPGRADE-v*.md`, `docs/BENCHMARKS.md`, `docs/QUANTIZATION-TIERS.md`, `docs/HARDWARE-SETUP-GUIDE.md`, `docs/CLI-REFERENCE.md`), all changed repo skills (`skills/xe-serve-*/SKILL.md`), and the vendored upstream skill (`skills/intel-xpu-inference-optimisation/` verified with `./tools/sync_xpu_skill.sh --check`) with every new kernel law, dead end, and measured receipt.
- **Clean README & Release Onboarding Structure (permanent, enforced by `check_readme_hygiene()`):** Keep `README.md` `<= 200` lines with zero `## What's New` / release-delta walls; keep the Cascadia signpost in the top 35 lines, `## Quick Start` (prereqs, `./install.sh --install-bin`, `xe-serve quickstart`, exact card×RAM recipes) in the top 50 lines, community-verified receipts prominently visible, `model-request.yml`, and the optional privacy-sanitized `tools/xe_release_bench.py report` + `native-hardware-benchmark.yml` callout (also included in every `docs/AGENT-UPGRADE-v*.md` and GitHub Release note). Keep `docs/CASCADIA.md` simple and direct (`<= 90` lines) and `.github/ISSUE_TEMPLATE/native-hardware-benchmark.yml` version-agnostic.
- For lossy KV/weight format quality claims, use `--eval-prefill-logits` / `--eval-prefill-split` with `tests/quality_gate_suite.py` (memmap chunked KL, `pos0` exclusion, `kl_p99`, paired block bootstrap, and `--nc2-known-bad` negative-control rejection).
- Read the full diff for private paths, network addresses, credentials, and attribution; the automated scan is only a floor.

### 7. Peak-Silicon Roofline & Independent Pre-Publish Gate (New Model Families)

No new model family may be pushed or announced in "first-pass" bring-up mode. Every rule below is fail-closed and codifies concrete regressions caught in the NemoChonk / Mistral 5 first pass:

1. **No arbitrary dimension guards disabling FP8 dense weights:** Never gate FP8 dense quantization on an ad-hoc size threshold (e.g. `dim >= 4096` left Nano 95B's `32` GDP projections — `1.82 GiB/GPU/tok`, `35%` of decode — in BF16, losing `~2×` bandwidth and `4.3 GiB/GPU` VRAM). Audit per-projection byte traffic via `[TS-MBU]` on Day 0; never leave `> 25%` of decode bytes in BF16 when FP8 `1×32 UE8M0` passes KL/top-1 fidelity gates.
2. **Mandatory Chunkwise XMX DPAS prefill for linear-attention / state-space mixers:** Never ship a token-by-token scalar recurrence (`for (t = 0; t < M)`, `77.8 ms / 1K tok` on GDP `H=3`) on prefill. Every linear-attention / DeltaNet / GDP / Mamba mixer MUST have a chunkwise WY XMX DPAS prefill kernel (`~6–10 ms / 1K tok`) before publishing.
3. **Zero-sync GPU MoE grouping + wide prefill chunks (`step >= 4096`):** Never run `d2h(topk_ids) + rt->sync()` CPU counting-sort per MoE layer (`28` syncs/chunk -> `~95 ms` gaps + TP2 rank skew) or cap resident MoE prefill at `step = 1024` (`~20` tok/expert -> half-empty XMX tiles and `4×` redundant weight reads). Resident MoE prefill MUST use 100% GPU-side zero-sync grouping and `step >= 4096` so each expert amortizes weights over `>= 64` tokens.
4. **Hardware 2D block reads in dense XMX prefill GEMMs:** Never ship scalar `uint4` B-matrix tile loads (`90.9 ms / 1K tok`). All dense prefill GEMMs MUST use Xe2 hardware 2D block reads (`intel_sub_group_2d_block_read_16b_32r16x2c` / `64M×128N`), verified `0 B` spill on both `bmg_g21` and `bmg_g31`.
5. **Default-ON verify grouping & hot decode fusions:** Never leave verified `ndiff = 0` verify-width MoE grouping (e.g. `XE_NC_SMALL_GROUP`) disabled behind an opt-in env var or ship `~100` unfused launches/tok (`moe_reduce + tp2_ar_latent`, `add + tp2_ar`, `wide_write + wide_read`). Verified speedups ship enabled by default.
6. **Day-0 3-tier 1-sweep prefill for `> VRAM` MoE models:** Never cap `> VRAM` MoE prefill at `step = 4096` (forced `8` full `122 GiB` NVMe sweeps on Flash 422B `32K` -> `~200 tok/s`). Every `> VRAM` MoE MUST adopt `glm5_next_engine.cpp`'s **1-sweep strip-layered `16K–32K` prefill + Prefill Slab Loans**, raw-syscall `io_uring` (`128-QD O_DIRECT` + `PRE_COLD`), and `--moe-hot-profile` warm starts (`deepseek_v41_model.cpp`) on Day 0 (`>= 1,000 tok/s` @ `32K`).
7. **Mandatory Silicon Roofline Audit (`[TS-MBU]` for BOTH Decode AND Prefill):**
   - **Decode (`XE_SERVE_TS_PROFILE=1`):** inspect per-kernel `GB/s` and `% MBU`. No major projection `< 80%` MBU; no avoidable BF16 weight traffic; zero per-layer host syncs; recorded/zero-gap command submission.
   - **Prefill (`[TS-PROFILE]` at `M = 1024 / 4096`):** zero CPU syncs on resident MoE; XMX DPAS + hardware 2D block reads on all dense/attention/linear-attention/MoE prefill; 1-sweep strip-layered prefill (`>= 1,000 tok/s` @ `32K`) on `> VRAM` MoE.
8. **Mandatory Independent Adversarial Verification Before Announcing/Pushing:** An independent verifier pass MUST confirm all four checks before publication:
   - **Parity (`ndiff = 0`):** serial vs MTP/speculative greedy, `1`-GPU vs multi-GPU, scalar vs chunkwise XMX prefill, and BF16 vs FP8 KL/top-1 fidelity.
   - **Hardware roofline (`>= 70%` gate):** compare measured `tok/s` against theoretical GDDR6 / XMX / NVMe roofline; **block publication if `< 70%` of achievable roofline**.
   - **Fail-closed media & showcase check:** never disable reasoning mode (`reasoning_effort: "off"`) on complex 3D/shader/coding demos without verifying output quality; every published side-by-side video or screenshot MUST pass automated `errors == 0` (JS/WebGL/console), non-black luminance check, and frame-to-frame motion diff check across **`100%` of quadrants**, plus human-level visual inspection of every frame.
   - **Full repository gates:** `python3 tests/audit_static.py`, `python3 tests/test_kernel_manifest.py`, `python3 tests/cpu_suites.py`, and `0 B` spill on BOTH `bmg_g21` and `bmg_g31`.

## Minimum verification ladder

Use the smallest rung that proves the change, then climb:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/cpu_suites.py --group cpp,py   # all GPU-free suites, or --only NAME
./kernels/build_all.sh    # when kernel source, flags, counts, or dispatch changed
python3 tests/release_smoke_matrix.py --model <model-dir> [--dflash <drafter-dir>] [--tp2]
```

A kernel, command-list, or collective change needs live greedy parity (`ndiff = 0`) on one GPU and, when TP behavior is touched, both direct-P2P and `XE_TP_NO_P2P=1` host-relay modes.
