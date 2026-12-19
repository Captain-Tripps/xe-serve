---
name: xe-serve-kernel-pr
description: Step-by-step recipe for contributing a verified Xe2 OpenCL kernel optimization PR to xe-serve: roofline measurement, Battlemage DPAS & Little's Law occupancy, 0-spill builds, lean _decode128 twins, ONLY_STEMS AB/BA benchmarking, differential correctness, live parity, and static gates.
---

# xe-serve kernel PR recipe

Use this sequence for any OpenCL kernel, launch geometry, command-list replay, or compiler-flag change. Most rejected kernel ideas fail on arithmetic or occupancy before the first edit.

## 1. Measure the real step-time share

1. Capture a production-like baseline with the exact model, quant tier, context depth, concurrency, speculative mode, and **real model-card sampling** (never `--greedy` for speed).
2. Use `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>` (`src/ts_mbu.hpp`) for per-kernel GPU time and `% MBU`, and `XE_SERVE_HOST_PROFILE=1` for host phases. Timestamp profiling disables graph replay, so it explains attribution rather than production wall time. Never use `XE_SERVE_PROFILE=1` as wall time (it inserts forced GPU `sync()` barriers).
3. Compute FLOPs and bytes before editing. For Qwen4:
   ```bash
   python3 skills/xe-serve-kernel-pr/scripts/qwen4_flops_bytes.py <checkpoint>/config.json --mode prefill|decode ...
   ```
   Test: `python3 tests/test_qwen4_flops_bytes.py`. State the expected end-to-end ceiling: `step_ms_without_kernel / step_ms_total`.

## 2. Battlemage Xe2 microarchitecture & occupancy laws

| Law | Numbers & rule |
|---|---|
| **XMX DPAS peaks (B70)** | **`183.5 TFLOPS` BF16** · **`367 TOPS` INT8 / W4A8** (`i8×u8` zero-bias) · **`734 TOPS` `INT4×INT4` `K=64` DPAS** *(roofline law; `M >= 453` break-even where compute beats bandwidth)*. |
| **GRF occupancy (Little's Law)** | **`128-GRF`** (`*_decode128`): **`2,048` resident threads/Xe-core** — use for `M <= 16` decode/verify/attention/MoE latency hiding. **`256-GRF`** (default module): **`1,024` threads/Xe-core** — use for large prefill GEMM/attention tiles. |
| **Decode `ALU1` vs GDDR6 budget** | **Pro B60** (`bmg_g21`, `20 Xe @ 2.40 GHz`, `456 GB/s`) is tightest on dequant ALU: `3.37` pin / `3.92` sustained `ALU1` ops/wt at `2.0 bpw` (vs B70 `4.72`/`5.46`). Use explicit `ushort` (`16×32`) `mul` (never 3-cycle `u32×u32`), 1-cycle `dp4a` (`dot_acc_sat`), and zero SLM LUTs. |
| **INT8 XMX unpack hiding** | On `256-GRF`, `128M × 16N/SG` unpacks half as many weights/lane per 256-clock INT8 DPAS step as `64M × 32N/SG`, doubling `ALU1` budget from `2.00` to `4.00 ops/wt` (`0 B` spill). |
| **IGC `dot_acc_sat` hazard** | Enforced by static gate 15 in `tests/audit_static.py`: avoid non-uniform `uchar4` `dot_acc_sat` patterns that trigger IGC miscompiles. |
| **Shared OpenCL header** | Consolidate shared Xe2 helpers/constants into `kernels/xe2_common.h` (`xe2_f32_to_bf16_rne`, `xe2_fwht128_sg16`, `xe2_dpas_s4_s4_8x8_k64`; hashed by `install.sh` alongside `kernels/*.cl`) instead of duplicating bit-unpack/DPAS macros across `.cl` files. |
| **Exactness & ABI** | Subgroup size, kernel signature, and reduction order are ABI. Never reorder NemotronH `add_rmsnorm_bf16` (flips near-tied MoE routing). Fuse TP INT8 block-128 quant only inside `-cl-fp32-correctly-rounded-divide-sqrt` modules (`qwen4_ops.cl`). Recombine INT8 digit DPAS above `K > 1024` in exact 64-bit `((long)c_hi << 8) + (long)c_lo`. |

## 3. Lean `-D<MOD>_DECODE128_ONLY` twins & dynamic kernel manifest

Do **not** hardcode historical module/file counts inside kernel PR checklists. The single source of truth is **`install.sh` (`KERNEL_STEMS` / `OPTIONAL_KERNEL_STEMS`)**, verified against `src/hardware_doctor.hpp` and `kernels/build_all.sh` by:

```bash
./kernels/build_all.sh
python3 tests/test_kernel_manifest.py
```

At `v0.17.0`+, `KERNEL_STEMS` tracks **`35` required + `3` optional modules** (`105` required / `114` total files across `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`). Rules:

- **Hard `0 B` spill & `.ze_info` schema gate:** every dispatched kernel must compile with `0 B` spill on **both** `bmg_g21` and `bmg_g31` (`kernels/build_all.sh` `parse_stats()` fails closed directly on `per_thread_scratch_size` without `spill_size:` or missing `execution_environment`/`simd_size`), and pass load-time `zeKernelGetProperties().spillMemSize == 0` (`src/kernel_spill_gate.hpp`; `XE_ALLOW_KERNEL_SPILLS=1` is diagnostic-only).
- **Lean twins & optional stems:** guard prefill-only kernels out of `*_decode128` builds with `-D<MOD>_DECODE128_ONLY`. Optional modules (`OPTIONAL_KERNEL_STEMS`, including `*_kernels.cl` stems like `qwen4_tree_kernels.cl` -> `qwen4_tree`) must be excluded from `install.sh` `SRC_SHA`, copied conditionally in `install_prebuilt`/`download_kernels`, and loaded via `try_get_kernel` with safe fallback.
- **PARETO GRF split:** route decode kernels to `*_decode128` (`VER-019`) only after `[TS-PROFILE]` confirms they win over `256-GRF`; keep wide-register XMX/HC/router winners on `256-GRF`.
- **No dead kernels / safe pruning:** grep both `src/` and `tests/` before removing a kernel. Static gate 2 checks every literal `get_kernel`/`try_get_kernel` name exists in `kernels/*.cl`.
- **Indirect pointer-table kernels:** declare `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE` on kernels dereferencing device pointers inside argument buffers (e.g. `k_ptrs`/`v_ptrs`).
- **Keep `tests/cpu_suites.py` wired:** register every new `tests/test_*.{cpp,py}` (or list in `EXCLUDED` with a reason) for static gate 9.

## 4. High-value verified Xe2 patterns to reuse

- **Zero-stall INT8 QSA prefill (`qwen4_qsa_xmx_prefill_v2_i8`):** unconditional `max(..., 0)` loads (INT8 cannot produce NaN/Inf) + `uint2` `va8`/`vb8` + split SLM stores + 4-slot SLM scale ring (`1.37×`, `0 B` spill, `0-ULP`).
- **Hardware 2D block reads:** use value-returning 2D block-read builtins inside the consuming iteration (never private-array forms or scalar `uint4` B-matrix tile loads).
- **Asymmetric `k8v4` XMX prefill (`qwen4_qsa_xmx_prefill_v2_ki8_vmf4`):** fused FWHT-256 unrotation in SLM epilogue (`256 GRF`, `0 B` spill).
- **Single-pass `M = 9..16` INT8 DPAS (`q4df_i8_dpas_m16_*`):** read `W_vnni` once with two vertical 8-row DPAS tiles (`128 GRF`, `0 B` spill).
- **L2-Strip dense EXL3 prefill (`exl3_dense_prefill_l2`):** SKU-capped `2 / 9 / 12 MiB` L2 strips; `--exl3-prefill-dtype auto` selects INT8 on Qwen3.8-27B / Llama-3.1 8B and exact FP16 on Gemma-4 12B (gate any new INT8 default on KL vs FP16).
- **Coalesced QKV/indexer & subgroup scans:** 8-head/WG `qwen4_qkv_gate_norm_rope_store_i8_v2`, intra-SG SLM transpose `qwen4_qsa_indexer_score_xmx_bf16_nb4`, and 256-lane `hf_moe_bucket_scan` (never `Local: (1,1,1)`).
- **SLM-only fences:** use `CLK_LOCAL_MEM_FENCE` (not `CLK_GLOBAL_MEM_FENCE`) when synchronizing purely SLM-local loops.

## 5. Fast `ONLY_STEMS` scratch build & AB/BA workflow

Never overwrite a shared kernel pack while iterating on one `.cl` file. Build only the touched stems in a writable scratch copy:

```bash
cp <official-pack>/* "$SCRATCH"/ && cp kernels/*.cl kernels/build_all.sh "$SCRATCH"/
chmod u+w "$SCRATCH"/*
(cd "$SCRATCH" && ONLY_STEMS=qwen4_kv_manifold,qwen4_kv_manifold_decode128 ./build_all.sh)
xe-serve ... --kernels "$SCRATCH"
```

`ONLY_STEMS` accepts comma-separated stems from `TARGETS` in `kernels/build_all.sh`, rejects unknown names, and still runs the 0-spill and kernel-count gates for the rebuilt stems.

**AB/BA benchmarking rules:**

1. Keep a clean rollback toggle (`XE_NO_<FEATURE>=1`) for nontrivial changes.
2. Run interleaved **AB/BA blocks** in one session (same inputs, clocks, power state, `n >= 3`). Report median and spread, never best block.
3. Include a canary/control when possible; reject sessions with thermal/clock drift.
4. Confirm the win survives **live `xe-serve` end-to-end** with `XE_SERVE_TS_PROFILE` OFF and **real model-card sampling**.
5. Label any `--vram-cap <GiB>` run explicitly as `VRAM-cap sim on B70`, never as native `bmg_g21`.

## 6. Differential correctness & final gates

Test before claiming speed:

- `>= 3` seeds across normal, extreme, NaN/Inf/signed-zero/subnormal, aligned/unaligned tails, `M` boundaries, and depth boundaries (`128`, `2051`, `8K`, `32K`, `64K`).
- Exact bit equality for lossless paths (batch-invariant across legal `M`); for order-only FP32 reductions, measure a noise floor across 5+ prompts first.
- For lossy formats (INT4/INT8/ManifoldKV/`k8v4`): KL/`rel_l2` vs BF16 **plus** `ndiff = 0` vs CPU/FP32 reference of the same format.
- Live `ndiff = 0` greedy parity on 1 GPU (`tests/release_smoke_matrix.py`) and both direct P2P and `XE_TP_NO_P2P=1` when TP is touched.

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
./tools/sync_xpu_skill.sh --check
```

Attach exact commands, hardware/quant/context/sampling tuple, correctness output, AB/BA table, rollback toggle result, and unmeasured cells in the PR description.
