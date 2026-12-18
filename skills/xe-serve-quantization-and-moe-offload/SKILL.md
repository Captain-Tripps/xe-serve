---
name: xe-serve-quantization-and-moe-offload
description: Contributor guide to xe-serve quantization formats and 3-tier MoE offload across all 9 model families: EXL3 (mul1) first, XeBit tiers, FP8 1x32 UE8M0 & Shortcut Latent MXFP4, Hadamard/INT8 contracts, exclusive slabs + io_uring PRE_COLD, cached-MoE route overlap, PLE ladder, and dead ends.
---

# xe-serve quantization and MoE offload

Quantization and expert offload are fail-closed format contracts plus memory schedulers. Never infer format from filename or shape, never let an offload race alter arithmetic, and always separate disk bytes, resident VRAM, KV bytes, pinned host RAM, and NVMe bytes.

Canonical references: `docs/QUANTIZATION-TIERS.md`, `docs/EXL3-CONVERSION-GUIDE.md`, `tools/xe_census.py`, `src/qwen4_i8_tiers.hpp`, `src/hadamard_signs.hpp`, `src/qwen4_moe_tiers.hpp`, `src/qwen4_moe_residency.hpp`, `src/qwen4_ngram.hpp`.

Unified metric everywhere (`tools/xe_census.py`): `effective_bpw = 8 * decoder_weight_bytes / decoder_params` (host/NVMe PLE engrams and MTP/shadow heads reported separately).

## 1. Format matrix across all 9 model families

| Family | Primary / shipped formats | Notes |
|---|---|---|
| **Qwen4** (`35B-A3B`, `qwen4_exp` / `180B`) | **EXL3 (`mul1`)** default (`3.17 / 3.65 / 4.17`) + XeBit (`4.3 / 4.9 / 6.1 / 8.6`) | `4.17` on `24–32 GB` / `2×`; `3.65` quality or `3.17` smallest on `10–16 GB`. `180B` `XeBit3` fits `1× B70` + `64 GB` RAM (`256K` `k8v4`). |
| **Mistral 5 / NemoChonk** (`Nano 95B`, `Flash 422B`) | **Shortcut Latent MXFP4** (`E2M1 + E8M0`, `0.53125 B/param`) + **FP8 `1×32 UE8M0`** dense/attn/indexer | Untied `params.json` contract (`src/nemochonk_config.hpp`); no arbitrary `dim` guards leaving GDP in BF16. |
| **DeepSeek-V4.1-Flash** (`748B 1017`, `763B 1214`) | **EXL3 (`mul1` `2.25–2.9 bpw`)** + native **FP8 / MXFP4** + external FP8 Engram | Always match `1214`↔`1214` and `1017`↔`1017` Engram shards. |
| **GLM-5.3-Flash** (`318B`) | **EXL3 (`mul1` `2.5 bpw`)** + `3.0 bpw` Layer-45 MTP | Exclusive 3-tier slab + Compact Arena; `2× 32 GB` + `>= 64 GB` RAM. |
| **Qwen3.5 / 3.8 Hybrid** (`27B`, dense/hybrid) | **EXL3 (`mul1`)** + XeBit (`XeBit3.6m`, `XeBit4`) | `--exl3-prefill-dtype auto` picks INT8 L2-Strip. |
| **Gemma-4** (`E4B`/`12B`/`26B-A4B`/`31B`) | **EXL3 (`mul1`)** + `XeBit4` (`tools/quantize_gemma4_12b_xebit4.py --gptq`) | `--exl3-prefill-dtype auto` keeps **exact FP16** on `12B` (48L residual + softcap amplifies INT8 noise). |
| **NemotronH** (`30B-A3B`) | **EXL3 (`mul1`)** + `xebit4_mixed` | Keep `add_rmsnorm_bf16` FP32 sum order fixed (near-tied routing). |
| **Llama-3.1 / 3.3** (`8B`+) & dense peers | **EXL3 (`mul1`)** + `XeBit4` | `--exl3-prefill-dtype auto` picks INT8 L2-Strip. |
| **Inkling-2** | **Native NVFP4 / MXFP8** + **EXL3 (`mul1`)** | No offline requantization; `max_m_ = 512` dense EXL3 chunk. |

## 2. EXL3-first contract (`mul1`)

Trellis EXL3 beats scalar formats across the `11.5–25.1 GiB` frontier (`~0.45 bpw` ahead of scalar XeBit on real Qwen4 weights, `1`-cycle `dp4a`, zero SLM LUTs). Four non-negotiable rules:

1. **`mul1` codebook only.** Reject `mcg`/legacy `3inst`, routed bitrates outside `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0`, or mixed `q/k/v` storage naming the offending tensor.
2. **Dense spine `>= 6.0 bpw`.** Unpacks to `int8_had128` at load (`XE_EXL3_DENSE_I8=1` default); `XE_EXL3_DENSE_I8=0` keeps trellis form and makes `--tp 2` token-identical to `1` GPU.
3. **Calibrate Qwen4 with `-cc 4096`.** Short `2K` calibration never exercises sparse QSA (`first_sparse_pos=2051`).
4. **Keep PLE exact.** Lossy count-pruned PLE spiked Code KL `+46.4%`. Skip duplicate `ngram_embedding.safetensors` (`19.37 GiB`) when using external `--ngram-table`.

Additional gates: load-time `spillMemSize == 0`, SKU-capped `exl3_dense_prefill_l2` (`2 / 9 / 12 MiB`), clean auto-disable of embedded non-BF16 vision / EXL3 MTP sidecars unless explicitly requested, and `--tp 2` support across Qwen4 (`qwen4_moe`/`qwen4_exp`), Qwen3.5/3.8 Hybrid, and NemoChonk (fails closed with `--moe-cache-slots`).

## 3. XeBit, W8A16 INT8 & adapter contracts

- **Qwen4 XeBit ladder:** `XeBit4.3` (`16.24 GiB`), `XeBit4.9` (`18.74 GiB`), `XeBit6.1` (`23.66 GiB`), `XeBit8.6` (`32.22 GiB`).
- **W8A16 INT8 (`src/qwen4_i8_tiers.hpp`):** strictly `<module>.i8_weight` + `<module>.i8_scale` (`int8_g128` or FWHT128-rotated `int8_had128`). Deterministic signs from `had_seed * 100003 + K` verified against `sign_sha256_by_k`.
- **Gemma-4 dense GPTQ:** `tools/quantize_gemma4_12b_xebit4.py --gptq --calib-dir` writes `manifest_schema: 2`, validated fail-closed by `gemma4_validate_quant_manifest()`.
- **Adapters (`src/qwen4_loop_adapter.hpp`):** never merge tiny FP32 deltas into INT8/XeBit weights by requantizing; apply at runtime and preserve bit-exact no-adapter behavior.

## 4. 3-tier MoE offload (`VRAM -> pinned RAM -> O_DIRECT / io_uring NVMe`)

- **Exclusive 3-tier slabs (DeepSeek-V4.1, GLM-5.3, NemoChonk Flash):** fixed-stride VRAM slab + pinned host RAM chunks (`<= 2 GiB` via `alloc_host(..., 4096)` — **never** a single `> 4 GiB` `alloc_imported_host()` slab, which triggers `DEVICE_LOST 0x70000001` on `xe`) + `O_DIRECT` / raw-syscall `io_uring` (`128-QD`) NVMe.
- **Prefill & `PRE_COLD` pipeline:** GPU-side EXL3 repack on cold misses, 1-sweep strip-layered `16K–32K` prefill with Prefill Slab Loans (`>= 1,000 tok/s` @ `32K`), `ensure_cold_ring()` called **before** `cold_uring_active()`, `PRE_COLD` arrival-order BCS/repack overlap, `--moe-hot-profile` warm starts, and zero-D2H `2×8` prefill tail streaming.
- **Qwen4 residency planner (`src/qwen4_moe_residency.hpp`):** GPU-free policy planner (`global`, `per-layer`, `rrip`; prefill always per-layer) verified by `tests/test_moe_residency_cpu.cpp`. `MoePreadPool` workers never touch Level Zero. `hardware_doctor.hpp` warns on ZFS `recordsize > 16K` (recommend `4K`).
- **Cached-MoE route overlap (default ON):** overlaps router metadata transfer with compute (`XE_MOE_ROUTE_OVERLAP=0` rollback, `+3.79%` in `11.2 GiB` VRAM-cap sim on B70, `ndiff = 0`).
- **Pinned-host safety & `HostPinBudget` (`src/host_pin_budget.hpp`):** enforce `--moe-host-gb <= min(missing_gb, floor(ram_gb - max(12, ram_gb * 0.22)))` (`<= 4` on `16 GB`, `<= 14–16` on `32 GB`, never `> 44` on `64 GB`), backed by process-wide `HostPinBudget` accounting across `alloc_host()` and `alloc_imported_host()` so combined pinning never trips `RLIMIT_MEMLOCK` or OOM.
- **Cold-expert hardware arms:** Direct Host-USM GPU reads = **dead end** (`-31%`). CPU-cold AVX2/FMA (`--moe-cpu-cold auto|on|off` / `XE_MOE_CPU_COLD`) = **strictly opt-in** (never default, runtime ISA + scalar fallback, outside `ndiff = 0` on approximate arms).

## 5. Exact PLE n-gram ladder (`0` extra VRAM)

| Table | Size | RAM / Residency |
|---|---:|---|
| `ngram_lm4_row128.bin` (`LM4`) | `9.54 GiB` | `16–32 GB` RAM (or `32 GB` + MoE offload) |
| `ngram_int8_row128.bin` | `19.37 GiB` | `32–48 GB` RAM (fast default on `64+ GB`) |
| `ngram_bf16.bin` (lossless) | `38.15 GiB` | `64+ GB` RAM or `--ngram-residency nvme` |

## 6. Key dead ends (do NOT retry)

- Proprietary scalar `XeBit-v2` codec (`0/11` frontier points vs EXL3) · data-free 4-bit spine · 5-bit calibrated spine (`-13.8%` decode / `-24.7%` prefill) · per-expert popularity bits (`0/72` cells pass) · shared low-rank basis across experts (`cos = 0.0`) · lossy pruned PLE (`+46.4%` Code KL) · SLM LUT formats (`QuIP# E8P`/`HYB-256`) · `2K` EXL3 Qwen4 calibration · `EXL3 4.17` with `--moe-host-gb 14` on Pro B50 (use `16`, or `3.65`/`3.17` with `14`).

## 7. Verification

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir>
```

CPU tests: `test_moe_residency_cpu.cpp`, `test_moe_tiers_cpu.cpp`, `test_w3a8_unpack_cpu.cpp`, `test_exl3_dense_prefill_cpu.cpp`, `test_qwen4_ngram_geometry.cpp`, `test_ngram_nvme_cpu.cpp`, `test_xe_census.py`, `test_mxfp4_census.py`, `test_gemma4_gptq_cpu.py`.
