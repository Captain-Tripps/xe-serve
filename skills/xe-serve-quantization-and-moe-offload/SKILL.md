---
name: xe-serve-quantization-and-moe-offload
description: Deep contributor guide to xe-serve quantization formats and MoE offload: native EXL3 (mul1) contract, XeBit tiers, W8A16 INT8 storage, Hadamard rotation/sign validation, declared-format fail-closed loading, W3A8 packing, unified effective-bpw accounting, VRAM/pinned-host/O_DIRECT expert residency, LM4 PLE, cache policies, and CPU/live verification.
---

# xe-serve quantization and MoE offload

Quantization and expert offload are format contracts plus memory schedulers. Never infer a format from a filename or shape, never let an offload race change arithmetic, and never report disk bytes as runtime VRAM. Ground every change in the current tier documentation, tensor names, layouts, and CPU tests.

## Read these first

| Topic | Canonical sources |
|---|---|
| Shipped tier ladder and effective-bpw numbers | `docs/QUANTIZATION-TIERS.md` |
| EXL3 conversion, rules and launch recipes | `docs/EXL3-CONVERSION-GUIDE.md` |
| W8A16 INT8 tensor contract | `src/qwen4_i8_tiers.hpp` |
| Hadamard sign generation / validation | `src/hadamard_signs.hpp` |
| W3A8 packed expert helpers | `src/qwen4_model.hpp` and `src/qwen4_model.cpp` |
| Unified checkpoint census | `tools/xe_census.py` |
| MoE expert tier metadata | `src/qwen4_moe_tiers.hpp` |
| GPU-free cache policy planner | `src/qwen4_moe_residency.hpp` |
| LM4 / PLE model format | `src/qwen4_ngram.hpp` |
| Gemma dense XeBit4 converter | `tools/quantize_gemma4_12b_xebit4.py` |

Historical comments inside source can lag the shipped tier names. `docs/QUANTIZATION-TIERS.md` is authoritative for the current ladder; use old names only to understand legacy conversion code.

## XeBit tier ladder

The shipped `Qwen4-35B-A3B` ladder is:

| Tier | Effective bpw | Runtime weight VRAM | Storage shape |
|---|---:|---:|---|
| XeBit4.3 Compact | 4.293 | 17.5 / 16.24 GiB | W8A16 dense+shared, XeBit3 MoE `gate_up`, XeBit4 MoE `down_proj` |
| XeBit4.9 Standard | 4.906 | 20.0 / 18.74 GiB | W8A16 dense+shared, XeBit4 MoE |
| XeBit6.1 Ultra | 6.113 | 24.9 / 23.66 GiB | W8A16 dense+shared and all 40 MoE `down_proj`, XeBit4 MoE `gate_up` |
| XeBit8.6 Max | 8.555 | 34.9 / 32.22 GiB | all-W8A16 INT8 |

The first VRAM number is the published approximate runtime footprint; the second is the measured value in the tier table. Runtime weight VRAM is smaller than disk shard size because embeddings remain host-resident and the lm head / hyper-connections compress at load. Vision adds about 1.0 GiB; DFlash-2 and loop adapters are optional separate memory.

Use one metric everywhere:

```text
effective_bpw = 8 * decoder_weight_bytes / decoder_params
```

`tools/xe_census.py` computes this for safetensors and GGUF, reports host/NVMe PLE engrams and MTP/shadow heads separately, and avoids counting output embeddings as input embeddings. Do not mix `bpw` with file size, VRAM, or allocated KV bytes. In `v0.14.0`, `tools/xe_census.py` also honors declared `quantization_config.json` over `config.json`, validates Hadamard `sign_sha256_by_k` against tensor dimensions, drops the removed High tier label, and adds `--mxfp4-census` verifying the MXFP4-to-exact-INT8 exponent-span law (`tests/test_xe_census.py`, `tests/test_mxfp4_census.py`).

## W8A16 INT8 storage contract

`src/qwen4_i8_tiers.hpp` defines exactly two tensors per quantized module:

- `<module>.i8_weight`
- `<module>.i8_scale`

Dense layout is `[N, K]`; routed expert layout is `[E, N, K]`. Group format `int8_g128` has scales `[N, K/128]` or `[E, N, K/128]`; row format `int8_had128` has one symmetric scale per row. Constants are `kGroup = 128`, `kHadBlock = 128`, and `kColTile = 16`.

`int8_had128` stores FWHT128-rotated weights. It is valid only when activations are rotated with the same Hadamard basis. `src/hadamard_signs.hpp` derives deterministic ±1 signs from `had_seed * 100003 + K` and validates protected tensors against SHA-256 when a manifest requires it. Do not bypass manifest validation: the point is to catch silent corruption or a mismatched quantization recipe.

The loader must know the intended format before touching bytes. Shape/name inference is intentionally rejected because it creates ambiguous formats and silent fallbacks. `qwen4_model.cpp` enforces routed expert tiers and rejects unsupported combinations such as INT8 routed experts with `--moe-cache-slots` and the shared-expert-fold tier.

## XeBit3/XeBit4/XeBit6 family in practice

XeBit names describe a compression recipe, not a permission to infer layout. When editing a kernel or converter:

1. identify the exact tensor name, rank, group size, rotation, scale dtype, and packing order;
2. compare the packed byte count against the declared shape;
3. validate activation preprocessing (Hadamard or none) before the multiply;
4. compare against a small CPU reference before comparing GPU output;
5. run the OpenCL macro/argument static gate because kernel ABI mismatches are common.

W3A8 means 3-bit weights with 8-bit activations. `src/qwen4_model.hpp` and `src/qwen4_model.cpp` owns packing/unpacking rules; `tests/test_w3a8_unpack_cpu.cpp` is the reference. Do not optimize unpacking by changing the bit order unless the converter, kernel, CPU test, and manifest all change together.

`tools/quantize_gemma4_12b_xebit4.py` is the dense Gemma conversion path. Its validation requirements are intentionally strict; adding a model or variant requires declared tensor inventories rather than best-effort omission. In `v0.14.0`, `--gptq --calib-dir` adds Full-H GPTQ with a Cholesky damping ladder, masked Hessian calibration over post-template tokens, per-module `1.0001` RTN fallback, deterministic `recipe_id`, and `manifest_schema: 2`, validated fail-closed on load by `gemma4_validate_quant_manifest()` in `src/gemma4_config.hpp` (`tests/test_gemma4_gptq_cpu.py`, `tests/test_gemma4_dense_cpu.cpp`). This is a quantizer and manifest contract improvement, not a new measured quality tier claim.

**Fast MoE decode/verify lookup invariant (`v0.14.0`):** `src/qwen4_model.cpp` previously had a `try_get_kernel` typo (`"qwen4_moe_x4_dn_bf16_xmx_grp_routed"` instead of `"qwen4_moe_x4_down_bf16_xmx_grp_routed"`) that silently disabled `moe_dec_fast_` and single-pass `M = 9..16` routed XMX MoE verification on INT8-shared tiers (`XeBit4.9`/`XeBit6.1`). Restoring the lookup improved `C=16` DFlash Swarm `+12.3%`, `C=2` DFlash-K7 `M=16` `+8.6%`, `DFlash-K7` `+2.9%`, and `XeBit4.9` serial `+1.8%` (`ndiff = 0`). Static gate 2 in `tests/audit_static.py` now permanently rejects any literal `get_kernel`/`try_get_kernel` name absent from `kernels/*.cl`.

## Adapters and re-quantization

Tiny FP32 deltas should not be merged into an INT8/XeBit checkpoint by requantizing the base model. Merging changes rounding across many unrelated weights, can invalidate Hadamard rotation assumptions, destroys the one-to-one checkpoint/manifest contract, and makes the adapter impossible to audit or disable. Runtime low-rank application keeps the base checkpoint fixed and the delta explicit.

`src/qwen4_loop_adapter.hpp` currently fail-closes on unsupported adapter geometry and explicitly reports unsupported LoRA tensors. If a PR adds runtime LoRA support, it must define rank/orientation/layout, fail closed on mismatch, and prove bit-exact no-adapter behavior.

## Three-tier MoE residency

Qwen4 routed experts can live in three tiers:

1. resident VRAM slots;
2. pinned host RAM staging;
3. O_DIRECT NVMe through the PLE path.

`src/qwen4_moe_tiers.hpp` decodes per-expert tier flags and formats. `src/qwen4_moe_residency.hpp` is deliberately GPU-free: it plans hits, misses, victims, waves, fences, pins, and copies, while `qwen4_model.cpp` submits the resulting Level-Zero work. That separation makes race behavior CPU-testable in `tests/test_moe_residency_cpu.cpp`; preserve it.

Vocabulary:

- key: `layer * E + expert`;
- slot: one expert-sized VRAM region;
- stamp: `(clock + token_in_call) * L + layer`, so victims compare fairly across layers;
- wave 0: experts already resident for a prefill layer;
- later waves: bounded host/device copies of missing experts in last-token order;
- fence: newest earlier wave whose completion must be awaited before reusing a victim slot.

`--moe-cache-policy` modes are implemented in the planner:

- `global` decode evicts the least-recently-used expert of any layer;
- `per-layer` gives each layer its own quota;
- `rrip` uses RRIP-FP frequency-priority replacement over the global pool;
- prefill is per-layer under all three because a large chunk touches nearly every expert and global LRU would evict the next layer's residents.

CLI validation lives in `src/main.cpp`: Qwen4 global/rrip accepts 5..512 slots and per-layer 64..512; Gemma-4 uses a separate per-layer expert-cache policy. `XE_MOE_CACHE_POLICY` applies only when the CLI flag is absent.

## Fail-closed MoE constraints

`src/qwen4_model.cpp` enforces, among others:

- routed experts are required for the partial cache;
- supported routed tiers are limited to the implemented XeBit3/XeBit4.3/XeBit4.9 forms;
- INT8 routed experts are rejected with `--moe-cache-slots`;
- shared-expert-fold is rejected;
- `top_k` must be in 1..16;
- graph recording is rejected because routing is host-dependent;
- `--moe-cache-slots` supports only `--tp 1` in the current implementation;
- `--loop` is incompatible with a partial MoE cache;
- host-tier sizing checks `MemAvailable`, keeps 4 GiB headroom, accounts for the bounce ring, and fails closed if pinned memory cannot fit.

`MoePreadPool` workers only pread and copy bounce memory; they never touch Level Zero. The caller must keep job arrays alive until `wait()` or drain. O_DIRECT can fall back to buffered reads for EOF/alignment/import failures, but correctness must never depend on page-cache residency.

### Cold-expert execution paths on tight `10–12 GB` VRAM

- **`L2 Design F` Direct Host-USM GPU reads — CLOSED dead end:** letting Xe2 GPU warps read uncached cold MoE experts directly over PCIe Host-USM regressed **`-31%`** vs BCS copy + VRAM because PCIe read latency stalls Xe2 warps. Do not re-attempt direct PCIe expert reads on Battlemage.
- **`L1 / L1-v2` Hybrid CPU-GPU cold MoE (`XE_MOE_CPU_COLD`, opt-in approximate research arm, not shipped in `v0.14.0` serving):** evaluates uncached cold experts on write-back pinned host RAM via AVX2/VNNI K-split instead of evicting warm VRAM experts. Cuts PCIe H2D traffic `46–57%` and wins `-4%` to `-10%` true `ms/step` under tight `10–12 GB` VRAM (`B570`/`B580`) + MTP (`>= 15–20` misses/step), while staying explicitly approximate (outside `ndiff = 0`) and irrelevant on VRAM-resident `24–32 GB` cards.

## Native EXL3 (`mul1`) contract (`v0.15.0`)

`v0.15.0` runs open EXL3 checkpoints with zero conversion on all 6 engines (Qwen4-35B-A3B, Gemma-4 12B, Qwen3.8-27B hybrid, NemotronH 30B-A3B, Llama-3.1 8B, Inkling-2). Loaders and kernels: `src/*_exl3.hpp`, `src/exl3_dense_prefill*.hpp`; user guide: `docs/EXL3-CONVERSION-GUIDE.md`. Upstream `exllamav3` (v1.7.4) is MIT; `QTIP` and `QuIP#` reference repos are GPL-3.0, so never copy code from them.

Four rules a PR must keep:

1. **`mul1` codebook only.** Any other codebook (including turboderp's `Llama-3.1-8B-Instruct-exl3` `4.0bpw` branch), a routed-expert bitrate outside `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0`, or mixed `q/k/v` storage fails closed. Never infer the codebook from a filename or shape.
2. **Spine at `>= 6.0 bpw`.** Dense spine tensors below 6 bpw cost decode speed (5-bit spine: `-13.8%` decode, `-24.7%` prefill at `4K`, `1× B70`, `n=3`). At load the `>= 6 bpw` spine unpacks to INT8 `int8_had128` (`XE_EXL3_DENSE_I8=1`, default); `XE_EXL3_DENSE_I8=0` keeps the trellis form and makes `--tp 2` token-identical to 1 GPU.
3. **Qwen4 calibrates with `-cc 4096`.** The QSA indexer first goes sparse at `first_sparse_pos=2051`; a 2K-token calibration set never exercises that path. `-cc 4096` crosses it.
4. **Keep the PLE table exact.** A lossy count-pruned table cost `+46.4%` Code KL (`0.19152 -> 0.35759`) with identical GPU weights.

Gates and fallbacks:

- Every EXL3 kernel is checked at load with `zeKernelGetProperties().spillMemSize == 0`, on top of the build-time 0-spill gate on `bmg_g21` and `bmg_g31`.
- `--tp 2` is Qwen4-only, and fails closed with `--moe-cache-slots`.
- Embedded non-BF16 `model.visual.*` auto-disables vision with a `[Vision] Auto-disabled ...` notice; a BF16 sidecar passed to `--vision` re-enables images.
- `--exl3-prefill-dtype auto|fp16|int8` (`XE_EXL3_PREFILL_DTYPE`) picks prefill precision. `auto` means INT8 L2-Strip on Qwen3.8 and Llama, exact FP16 on Gemma-4, INT8 experts at `<= 5 bpw` on Qwen4.

### 3-tier MoE cache and Pro B50

The expert cache is VRAM, then pinned RAM, then `O_DIRECT` NVMe (`XEPK v1` pack). EXL3 experts are `1.52 MiB` vs XeBit4.3's `1.38 MiB`, so a full pinned mirror is `15.15 GiB` vs `13.55 GiB`. On a Pro B50 EXL3 needs `--moe-host-gb 16`; at `14` it spills to NVMe (`VRAM-cap sim on B70`, `15.0 GiB`: `43.40` / `51.20` vs `92.97` / `123.49 tok/s`, serial / MTP-K2). XeBit4.3 keeps `--moe-host-gb 14`. Fewer cache slots is why XeBit4.3 stays faster than EXL3 on a `11.2 GiB` B580 (`91.92` vs `80.50`).

### Measured dead ends (do not retry without new evidence)

| Idea | Result | Verdict |
|---|---|---|
| Per-expert bits from routing popularity | `0 / 72` cells pass the `+0.25` bit gate | Closed |
| Data-free 4-bit spine | `+0.0348` prose / `+0.0717` code raw KL | Closed |
| Shared low-rank basis across experts | cosine `0.0000` on `up` / `down` | Closed |
| Lossy pruned PLE tables | `+46.4%` Code KL | PLE stays exact |
| Own trellis codebook | `<= +0.15 dB` at 4 bit | Deferred |
| Spine dither | layer-0 GDN drift `+16%`, `-1.6 dB` | Closed |
| `XE_MOE_CPU_COLD` for EXL3 | `96.6%` hit rate, `70.03-72.15` vs `86.31 tok/s` (`VRAM-cap sim on B70`) | Off; outside `ndiff = 0` |

Hardware notes that still hold: on Xe2 decode, 1-cycle `dp4a` (`dot_acc_sat`) keeps `mul1` decode ALU at `3.63-4.00 ops/wt`, hidden behind GDDR6; prefill dequantizes once into L2 (L2-Strip) and runs one INT8 or FP16 XMX GEMM. For `Qwen3.8-Flash-Next 180B` (`XeBit3`, `46.05 GiB` routed experts), `256K` context runs on `1× B70` + `64 GB` RAM with `--kv-quant k8v4`.

## LM4 / n-gram PLE (3-tier ladder, `0` extra VRAM)

| Table | Size | Needs |
|---|---:|---|
| `ngram_lm4_row128.bin` (`LM4`) | `9.54 GiB` | 16-32 GB RAM |
| `ngram_int8_row128.bin` | `19.37 GiB` | 32-48 GB RAM |
| `ngram_bf16.bin` (lossless) | `38.15 GiB` | 64+ GB RAM pinned, or `--ngram-residency nvme` |

Export the lossless table with `python3 tools/export_qwen4_ngrams.py --bf16-dir <dir> --out-dir <dir> --formats bf16`.

`src/qwen4_ngram.hpp` parses the LM4 v3 row-interleaved format. Bucket 0 is exact back-off with per-order lane sums and parent-order inheritance; nonzero buckets are exact top-n entries with no inheritance. `tok = -1` is a sentinel and must not become a generated token.

The migration rule matters: n-gram predictions affect the *input token path* into PLE. Any behavior change can change generated tokens, so compare full token streams, not only table hits.

## CPU and live verification

Relevant tests:

- `tests/test_moe_residency_cpu.cpp` — cache replacement, waves, fences, global/per-layer/RRIP invariants;
- `tests/test_moe_tiers_cpu.cpp` — tier metadata decoding;
- `tests/test_moe_bucket_cpu.cpp` — expert bucket/layout helpers;
- `tests/test_ple_simd_cpu.cpp` — SIMD/plain parity for the PLE lookup path;
- `tests/test_w3a8_unpack_cpu.cpp` — packed weight bit order;
- `tests/test_qwen4_ngram_geometry.cpp` and `tests/test_ngram_nvme_cpu.cpp` — LM4 layout/NVMe path;
- `tests/test_i8_tiers_and_prefix.cpp` — INT8 tier/Hadamard and prefix interactions;
- `tests/test_vram_reserve_cpu.cpp` — host/device reserve accounting.

Always finish with:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir>
```

## PR evidence checklist

1. Name the exact tier, tensor format, layout, rotation, scale shape, kernel, converter, and test changed.
2. Include `tools/xe_census.py` before/after output for format or packaging changes.
3. Separate disk bytes, resident weight VRAM, KV bytes, host pinned bytes, and NVMe bytes.
4. Prove fail-closed behavior for missing tensors, malformed scales, unsupported tier combinations, and insufficient host memory.
5. For cache/offload changes, report hit rate, eviction behavior, and end-to-end token equality/performance at decode and prefill sizes.
6. For kernel changes, prove zero spills and kernel/C++ argument alignment.
7. Do not use stale tier names from comments as user-facing documentation.
