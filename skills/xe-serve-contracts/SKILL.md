---
name: xe-serve-contracts
description: Non-negotiable xe-serve engineering contracts for kernel, runtime, speculative-decoding, privacy, roofline, and release changes. Use before writing or reviewing any xe-serve patch, especially OpenCL kernels, quantization loaders, multi-GPU collectives, command-list replay, or release notes.
---

# xe-serve contracts

`xe-serve` is a standalone C++20 / Level-Zero inference engine with zero Python or PyTorch runtime dependency. Its design center is **fail closed, measure first, preserve exact output, and stay public-clean**.

## Philosophy

1. **Fail closed.** Reject unknown checkpoint formats, unsupported geometry, mismatched tensor counts, missing kernels, unsupported flags, and bad JSON types with explicit errors. Never infer quantization from filenames or shapes.
2. **Own the ABI.** OpenCL signatures, attributes, C++ launch arg counts, `KERNEL_STEMS`, and kernel counts are one contract; change them together.
3. **Exactness before speed.** Any kernel or fusion that changes reduction order or one output bit is not a valid parity-preserving optimization.
4. **Public by default.** Zero private paths, hostnames, LAN/Tailscale IPs, PCI BDFs, credentials, or tool/agent attribution in commits, code, docs, or skills.
5. **`1× → N×` baseline & opt-in CPU-cold.** Scale `--pp auto` across `1..N` GPUs (`2×`, `4×`, `8×`+) with per-hop P2P + `N`-stage wave-pipelined prefill, wired into `hardware_policy.hpp` / `hardware_doctor.hpp`. Keep CPU-cold / AVX2 offload strictly opt-in (`--moe-cpu-cold auto|on|off`) with runtime ISA detection and scalar fallback.

## Hard contracts

### 1. Zero-spill kernel gate (build-time + load-time)

Every dispatched kernel must compile with **0 B spill on both `bmg_g21` and `bmg_g31`** (`./kernels/build_all.sh`):

- Update expected kernel counts in `kernels/build_all.sh` and guard prefill-only kernels out of `_decode128` twins with `-D<MOD>_DECODE128_ONLY`.
- Add decode-dispatched prefixes to the `_decode128` filter (`VER-019`). Never hide a spill by narrowing a filter.
- Keep `install.sh` `KERNEL_STEMS` / `OPTIONAL_KERNEL_STEMS` aligned with `src/hardware_doctor.hpp` (`tests/test_kernel_manifest.py`).
- Grep both `src/` and `tests/` before pruning dead kernels.
- **Load-time gate (`src/kernel_spill_gate.hpp`):** `L0Runtime` checks `zeKernelGetProperties().spillMemSize == 0` at kernel creation (required) or first dispatch (optional). `XE_ALLOW_KERNEL_SPILLS=1` is diagnostic-only.

### 2. Strict wire, cache, and manifest contracts

- **`XEP3 v1` NVMe prefix cache (`src/qwen4_nvme_prefix_cache.hpp`):** 4096-aligned files, atomic temp+rename, dual CRC32C checksums (SSE4.2 accelerated), strict `kv_layout` / `gdn_state_dtype` / `model_identity_hash` checks.
- **`P4DX v1` P/D framing (`src/qwen4_pd_protocol.hpp`):** 32-byte header, per-frame CRC32C, canonical SHA-256 digest on `PrefillDone`.
- **`xedraft_config` (`src/xedraft_contract.hpp`), `dspine_config` (`src/dspine_b16.hpp`), Gemma-4 manifest v2 (`src/gemma4_config.hpp`):** strict key allowlists; unknown, missing, or mistyped keys fail closed.
- **`NemoChonkConfig` (`src/nemochonk_config.hpp`):** strict `params.json` validation for GDP `H=3`, DSA MQA (`n_kv_heads=1, d=256`), Wide Residual (`R=3`), and Shortcut Latent MoE.

### 3. DMA lifetime, C++ multi-exit dispatch & runtime safety

- `L0Runtime::h2d()` may be async: never free, return, resize, or overwrite host buffers until `l0_.sync()` (batch restores annotate `// h2d-batch-synced` with one final `sync()`).
- Route all `zeKernelSetArgumentValue` calls through `L0Runtime::launch()` so `KernelDispatchCache` (`XE_L0_NO_ARG_CACHE=1`) stays coherent; `free_device()` / `free_host()` / `free_imported_host()` MUST call `kernel_dispatch_cache_.clear()`.
- Drain secondary full-duplex copy engine `BCS1` (`copy_cl2_`, `XE_L0_SINGLE_BCS=1`) in `sync_bcs()` and `~L0Runtime()`.
- Never emit explicit `barrier()` calls between sequential kernels on `IN_ORDER` command lists.
- Never allocate a single `> 4 GiB` `alloc_imported_host()` slab on Battlemage `xe` (`DEVICE_LOST 0x70000001`), and never default VMEM to sub-offset (`offset > 0`) `zeVirtualMemMap` slices on Intel NEO `libze_intel_gpu.so.1` (causes `SIGSEGV` use-after-free on `zeVirtualMemUnmap`; keep 1:1 `offset == 0` physical chunks and call `zeVirtualMemFree` before `zePhysicalMemDestroy`).
- **Multi-exit dispatchers, `noexcept(false)` guards & FFI RAII:**
  - In multi-tier dispatchers (`launch_moe`, `launch_linear`), post-hooks (e.g. `launch_lora_moe_out`, `[TS-MBU]` end) must cover **every** leaf return (EXL3, XeBit3/4, INT8, grouped verify, prefill) while skipping recursive delegators so hooks run **exactly once**.
  - Any RAII scope-exit destructor that dispatches Level-Zero work or can throw (when `std::uncaught_exceptions() == entry`) **MUST** declare `~Guard() noexcept(false)` — C++ destructors default to `noexcept(true)` and otherwise crash the server via `std::terminate()`.
  - Wrap `dlopen`/FFI heap buffers (e.g. `WebPDecodeRGB`) in RAII immediately *before* `std::vector::assign()` so `std::bad_alloc` never leaks.
- **Cross-engine shared enum audit:** adding a value to any shared policy enum (`Exl3PrefillDtype::Int4`, `Q4KvFormat::ManifoldS4d2b`) requires grepping every `switch` and `==` across all 9 engines (`src/*_{model,engine}.cpp`) so scratch buffers + kernels are wired everywhere the value is accepted, or rejected fail-closed.

### 4. Differential exactness & speculative parity

- **Exact kernels:** verify multiple seeds, NaN/Inf/signed-zero/subnormal inputs, aligned/unaligned tails, `M` and depth boundaries, and unchanged signature/subgroup/reduction order. No new fast-math pragmas or relaxed divide/sqrt outside declared approximate arms.
- **Declared-lossy formats (INT4/INT8/ManifoldKV/k8v4):** two gates — (a) KL/`rel_l2` vs BF16 with predeclared budget (`tests/quality_gate_suite.py` + `--nc2-known-bad`), and (b) `ndiff = 0` vs CPU/FP32 reference of the same format.
- **Speculative greedy parity (`ndiff = 0`):** `--mtp-k`, `--dflash`, `--dspark`, `--suffix-draft`, and SoloSpec must match serial greedy token-for-token with `M`-invariant verify arithmetic. Opt-in `XE_G4DF_BATCH_VERIFY=1` and `XE_MOE_CPU_COLD=1|fast` sit outside this guarantee.
- **Universal speculative safety:** clamp accepted spans via `clamp_spec_accepted_tokens()` (`src/spec_adaptive_backoff.hpp`) BEFORE committing KV/state/drafter taps (`#189`); check `eos.count(drafts[d])` **before** `++acc` in sampled verify loops; wire history-only `SpecAdaptiveBackoff` (`XE_SPEC_NO_BACKOFF=1`).

### 5. Static audit & `G1–G8` quality gates

`tests/audit_static.py` enforces **18 static gates** (plus `test_kernel_manifest.py`, `test_kernel_spill_gate.py`, and `sync_xpu_skill.sh --check`):

1. Preprocessed OpenCL macro self-shadowing.
2. **G1** OpenCL ↔ C++ launch ABI arg counts (`>= 90%` verified launches, strict `any()` multi-candidate arity so ternary/array handles never hide a mismatch, dynamic prefix resolution) and literal `get_kernel`/`try_get_kernel` existence across `src/*.{cpp,hpp}`.
3. **G7** Preprocessed OpenCL duplicate `__kernel` symbol collision check across all `kernels/*.cl`.
4. `VER-019` `_decode128` spill-coverage gate across `build_all.sh` and `src/*.cpp`.
5. C++ `-Wall -Wextra -Wuninitialized` warning cleanliness.
6. `install.sh` Bash syntax (and optional-stem `_kernels` exclusion + `.src_sha256` `.gitignore` hygiene).
7. Public hygiene/privacy scan.
8. Async `h2d(.data())` host-vector lifetimes (`// h2d-batch-synced`) across `src/*.{cpp,hpp}`.
9. **G2** Zero unguarded host `sync()` inside recorded decode step bodies (`7/7` engines, with length-preserving C++ comment/string blanking) and `xe-hot-decode` regions.
10. **G6** Header modularity budget (`<= 900` LOC new headers + `qwen4_model.hpp` `.cpp` include containment).
11. Docker build context, `LICENSE`/`NOTICE`, dynamic kernel-file count, and version/pack SHA parity.
12. Every `tests/test_*.{cpp,py}` wired into `tests/cpu_suites.py` (or excluded with reason).
13. SPDX license headers across `src/`, `kernels/`, `tests/`, `tools/`.
14. `xe-core v2` header contract (`IDraftPipeline` sole vtable, no engine includes, `XePageTable` rollback).
15. Documented CLI flags and `XE_*` env vars match `src/` (avoid bare `XE_*` spellings for CMake `-D` options in docs).
16. Release claim, pinned kernel SHA-256 parity across all upgrade/setup guides, and VRAM-cap provenance hygiene.
17. `README.md` structure hygiene (`<= 200` lines, Cascadia signpost `<= 35`, Quick Start `<= 50`, current release links, no changelog walls).
18. IGC `dot_acc_sat` compiler-bug regression check.

**Shipped `v0.17.0` `G1–G8` gate checklist** *(enforced in `tests/audit_static.py`, `kernels/build_all.sh`, `tests/test_engine_parity_matrix.py`, `tests/test_hot_path_zero_alloc_cpu.cpp`, and `tests/test_kernel_spill_gate.py`)*:

| Gate | Requirement |
|---|---|
| **G1** | OpenCL ↔ C++ ABI (`>= 90%` verified launches, strict multi-candidate `0` arity mismatches) + literal lookup + `KERNEL_STEMS` manifest parity (`tests/audit_static.py`, `tests/test_kernel_manifest.py`). |
| **G2** | Zero unguarded host `sync()` inside all `7` recorded decode step bodies (comment/string-blanked) and `xe-hot-decode` regions (`tests/audit_static.py`). |
| **G3** | Zero heap allocations per decode/sampler/grammar/backoff step after warmup (`tests/test_hot_path_zero_alloc_cpu.cpp`). |
| **G4** | Fail-closed `.ze_info` schema-drift + `0 B` spill gate inside `kernels/build_all.sh` `parse_stats()` & `tests/test_kernel_spill_gate.py` (`76/76` `.bin` files) + runtime `zeKernelGetProperties().spillMemSize == 0` (`VER-019`, `src/l0_runtime.cpp`). |
| **G5** | Universal 9-engine × 7-contract feature parity matrix (`tests/test_engine_parity_matrix.py`). |
| **G6** | Header modularity budget (`<= 900` LOC new headers + `qwen4_model.hpp` `.cpp` include containment, `tests/audit_static.py`). |
| **G7** | Preprocessed OpenCL `__kernel` symbol uniqueness & `_decode128` `-D` pruning (`tests/audit_static.py`, `tests/test_kernel_manifest.py`). |
| **G8** | DMA `h2d` lifetime, `ndiff = 0` parity, `[TS-MBU]` roofline, privacy/SPDX hygiene, `cpu_suites.py` + ASan/TSan CI, `sync_xpu_skill.sh --check`, and `README` (`<= 200` lines). |

### 6. Release hygiene, channels & purple-merge PR rule

Canonical benchmark rules live in **`docs/RELEASE-CONDITIONS.md`**:

- **No greedy headline speeds (HARD RULE):** NEVER publish `--greedy` (`temp=0`) `tok/s` as a headline throughput claim. Reserve `--greedy` strictly for `ndiff = 0` parity. Publish real model-card sampling (`n >= 3` median, separated domains, disclosed thinking/drafter/acceptance) via `tools/xe_release_bench.py`.
- **Full-context scaling required:** measure both prefill and decode across the full window (`4K -> 16K -> 32K -> 64K -> 128K -> 256K+`) on unique uncached prompts (`prefix_cache_hits == 0`).
- **Honest hardware provenance:** label `--vram-cap` runs on B70 explicitly as `VRAM-cap sim on B70`; never present them as native B570/B580/B50/B60 receipts. Include exact hardware, SHA, model, `effective_bpw`, KV dtype, context, concurrency, sampling, and `n`.
- **Release channels:** stable milestones `v0.X.0` (`:latest`, `:0.X`, `:v0.X.0`), patch train `v0.X.1..N` (reuses kernel pack when `.cl` unchanged), pre-releases `-rc.N`/`-alpha.N` (`:v0.X.Y-<pre>` only, never move `:latest`). Titles: `xe-serve v0.X.Y — <Headline>`. Never rename tags.
- **Community PR merge rule (HARD RULE):** NEVER close an included community PR with `state: closed` after cherry-picking. Merge via GitHub (`pull_request_merge`) or merge its exact `refs/pull/<N>/head` commit so GitHub marks it purple `Merged` and credits the author.
- **Pre-release matrix:** run B580 (`11.2`), Pro B50 (`15.0`, `host 14`), `16 GB` RAM (`host 4` + `LM4`), Pro B60 (`22.8`) sims plus native `1×`/`2×` B70, sweep all supported families, and sync docs + skills (`./tools/sync_xpu_skill.sh --check`) before tagging. Visually inspect every generated image/video (`skills/xe-serve-release-visuals/SKILL.md`).

### 7. Peak-silicon roofline & independent pre-publish gate (new model families)

Fail-closed rules from the NemoChonk / Mistral 5 post-mortem — no new family ships in "first-pass" mode:

1. **No arbitrary dimension guards disabling FP8 dense weights** (never leave `> 25%` of decode bytes in BF16 when FP8 `1×32 UE8M0` passes KL/top-1 fidelity).
2. **Mandatory chunkwise XMX DPAS prefill** for linear-attention / DeltaNet / GDP / Mamba mixers (no scalar `for (t = 0; t < M)` recurrence).
3. **Zero-sync GPU MoE grouping + wide prefill chunks (`step >= 4096`)** so experts amortize weights over `>= 64` tokens with zero per-layer `d2h + sync`.
4. **Hardware 2D block reads in dense XMX prefill GEMMs** (no scalar `uint4` B-matrix tile loads), `0 B` spill on `bmg_g21` and `bmg_g31`.
5. **Default-ON verify grouping & hot decode fusions** (never hide verified `ndiff = 0` speedups behind off-by-default env flags).
6. **Day-0 3-tier 1-sweep prefill for `> VRAM` MoE** (`16K–32K` strip-layered + Prefill Slab Loans + `io_uring` `128-QD O_DIRECT` + `PRE_COLD` + `--moe-hot-profile`, `>= 1,000 tok/s` @ `32K`).
7. **Mandatory `[TS-MBU]` Decode & `[TS-PROFILE]` Prefill audit:** no major decode projection `< 80%` MBU; zero per-layer host syncs; zero-gap replay submission.
8. **Independent adversarial verifier pass before publishing:** confirm (a) `ndiff = 0` parity (speculative, multi-GPU, chunkwise vs scalar, FP8 KL/top-1), (b) **`>= 70%` achievable roofline** (block publication below `70%`), (c) showcase media `errors == 0` + non-black luminance + motion diff across `100%` of quadrants with reasoning kept ON, and (d) all repo gates (`audit_static.py`, `test_kernel_manifest.py`, `cpu_suites.py`, `0 B` spill).

## Minimum verification ladder

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/cpu_suites.py --group cpp,py
./tools/sync_xpu_skill.sh --check
./kernels/build_all.sh    # when kernel source, flags, counts, or dispatch changed
python3 tests/release_smoke_matrix.py --model <model-dir> [--dflash <drafter-dir>] [--tp2]
```

Kernel, command-list, or collective changes also require live `ndiff = 0` parity on 1 GPU and, for TP paths, both direct P2P and `XE_TP_NO_P2P=1`.
