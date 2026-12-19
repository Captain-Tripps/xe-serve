---
name: xe-serve-kv-and-prefix-cache
description: Contributor guide to xe-serve KV memory and prefix reuse: hardware-MMU unified paged KV, fail-one-request admission, LineagePrefixCache, Tier-2 COW & Tier-3 XEP3 v1 NVMe spillover, QSA dense/sparse boundary, k8v4 1M context, and CPU/live verification.
---

# xe-serve KV and prefix cache

KV work is memory-consistency work. Preserve fixed device pointers, exact hybrid state, failure isolation, and clean DMA/VMEM teardown before optimizing capacity or hit rate.

## 1. Subsystem map

| Component | Primary files | Contract |
|---|---|---|
| Hardware-MMU KV pool | `src/l0_runtime.{hpp,cpp}`, `src/qwen4_model.{hpp,cpp}`, `src/kv_pool_admission.hpp` | Fixed virtual addresses, 1:1 `2 MiB` physical chunks (`4/8 MiB` on low-VMA hosts), chunk-exact rolling admission. |
| VRAM reserve | `src/vram_reserve.hpp` | `--vram-reserve-mb` / `XE_VRAM_RESERVE_MB`, fail-closed `128..16384 MiB`. |
| `LineagePrefixCache` (default ON) | `src/lineage_prefix_cache.hpp`, `src/nemotron_h_prefix_cache.hpp`, `src/main.cpp` | Compact host checkpoints for **DeepSeek-V4.1, GLM-5.3, NemoChonk, and serial `NemotronH`** (`512 MiB` default); VRAM KV stays indexed `0..pos-1`. |
| Qwen4 Tier-2 COW cache | `src/qwen4_prefix_cache.hpp`, `src/host_page_alloc.hpp` | Bit-exact hybrid snapshots (`Q4CowBuf` 1,024-tok blocks in `8 MiB` `Q4PageSlabPool` slabs), dtype-tagged by `gdn_state_dtype`. |
| Qwen4 Tier-3 NVMe (`XEP3 v1`) | `src/qwen4_nvme_prefix_cache.hpp` | Opt-in 4096-aligned `O_DIRECT` + dual SSE4.2 CRC32C (`#178`), atomic temp+rename, strict identity/layout/dtype checks. |
| Gemma-4 Tier-2 COW (`gemma4_t2_v1`) | `src/gemma4_prefix_cache.hpp` | Default ON (no drafter) 1,024-pos COW blocks across sliding rings & shared-KV layouts. |
| Llama/Qwen3 live prefix cache | `src/main.cpp` | Zero-copy live-slot prefix caching ON by default. |
| KV compression & layout | `src/qwen4_kv_layout.hpp`, `src/qwen4_gdn_state.hpp`, `kernels/qwen4_kv_*.cl`, `kernels/xe2_ops.cl` | BF16, INT8, INT4, ManifoldKV 2–5b, asymmetric `k8v4` (`1M` on `1× B70`), BF16 GDN `S_state`, Llama `d128` INT8 KV. |

## 2. Hardware-MMU unified paged KV, admission & teardown

- **Fixed virtual ranges (`L0Runtime::VmemRange`):** `vmem_reserve` keeps pointers stable for recorded graphs; `vmem_ensure_mapped_all` grows all ranges atomically (rolling back on refusal); `vmem_unmap_all` returns physical chunks to the shared free list.
- **Intel NEO VMEM `offset == 0` law & low-VMA chunk widening (`#139`):** NEVER default to sub-offset (`offset > 0`) `zeVirtualMemMap` slices of a multi-chunk `zePhysicalMemCreate` slab — Intel NEO `libze_intel_gpu.so.1` returns `ZE_RESULT_SUCCESS` on map and **`SIGSEGV`s (use-after-free) inside `zeVirtualMemUnmap`**! Keep 1:1 whole-handle (`offset == 0`) physical chunks by default, auto-widening `2 -> 4/8 MiB` when `/proc/sys/vm/max_map_count < 131072` on multi-GiB pools (or via `XE_VMEM_CHUNK_MB`; `XE_VMEM_MULTI_SLICE_SLAB=1` is opt-in only). On driver failure, `Q4KvPoolExhausted` reports the exact Level-Zero op, hex `ze_result_t`, and `vm.max_map_count` guidance.
- **Clean `SIGTERM` teardown (`#140`):** signal handlers share a lock-free stop flag across startup and serving, wake `GpuRequestGate`, drain in-flight BCS/CCS DMA (`L0Runtime::DmaUnwindGuard`), destroy command lists/queues before events/kernels/backing memory, unmap all VMEM ranges and call **`zeVirtualMemFree` before `zePhysicalMemDestroy`**, and release `HostPinBudget` reservations.
- **Chunk-exact & rolling admission + async-upload reservation invariant (`src/kv_pool_admission.hpp`, `#103`, `#180`):** each slot's `~33` ranges round up to whole chunks; never estimate capacity as `pool_bytes / bytes_per_token`. Refuse prompts above `kv_pool_capacity_tokens()` with HTTP 400 before SSE headers (TP capacity = min rank capacity). Rolling `2,048`-token window reservation with per-step decoder parking/restore is ON by default (`XE_KV_ADMIT_STRICT=1` restores strict full-horizon reservation). **Hard invariant:** initial admission, per-step `+2,048` watermark growth, and slot unpark MUST all count **in-flight async worker prefix restores (`kv_active_targets(uploads)`)** alongside active decoders (and defer unpark while `uploads` is non-empty), otherwise active decoders steal chunks promised to an uploading slot!
- Exhaustion fails **only** the requesting slot (never poisons unrelated slots). Exercise changes with fault injection in `tests/test_kv_pool_concurrency_cpu.cpp`, `tests/test_kv_pool_admission_cpu.cpp`, and `tests/stress_kv_pool_prefix.py`.

## 3. Prefix caching across all families (default ON)

- **`LineagePrefixCache` (`src/lineage_prefix_cache.hpp`, `src/nemotron_h_prefix_cache.hpp`):** default ON (`--prefix-cache`, opt-out `--no-prefix-cache`) for DeepSeek-V4.1 (`~5.5 MiB` state), GLM-5.3 (`~85 MiB` state), NemoChonk (compact GDP/DSA/MTP state), and serial `NemotronH` (`~46.8 MiB` SSM state). Captures checkpoints at: (1) **system+tools boundary** (`>= 1024` tok), (2) **pre-`<think>` boundary** (`prompt_len - 1`, turning `<think>`-stripped agent Turn 2+ into `99.9%+` hits), and (3) **turn end** (`0 B` live copy). Restoring drops deeper checkpoints; any aborted forward calls `invalidate_live()` (fail-closed).
- **Zero per-layer restore `sync()` storms:** batch caller-owned `h2d()` snapshot uploads with `// h2d-batch-synced` and issue **one** final `sync()` (`~79 → 1` on GLM-5.3, `~70 → 1` on DeepSeek-V4.1).
- **Qwen4 Tier-1 live slot:** strict prefix + matching MTP/DFlash/image boundaries/`gdn_state_dtype`; relaxed MTP matching activates only above `q4_max_mtp_slots()` (`src/qwen4_live_slot_mtp.hpp`). Preserving tool-call argument order keeps Turn 2 hits intact.
- **Qwen4 Tier-2 COW (`Q4CowBuf` + `Q4PageSlabPool`):** checkpoints at system (`>= 256` tok, 64-row aligned), ladder (`8K` doubling), tail (`>= 64` before end), and natural end boundaries. Never call raw `::mmap()` per block (`vm.max_map_count` exhaustion); sub-allocate from `8 MiB` slabs with `madvise(MADV_DONTNEED)` on free, and stage bulk DMA through the `32 MiB` pinned `h_snap_pinned_` buffer.
- **Qwen4 Tier-3 NVMe (`XEP3 v1`):** opt-in `--prefix-cache-nvme-dir <dir> [--prefix-cache-nvme-gb N]` (default `32`, range `1..4096`). Default OFF (zero disk I/O). Uses `O_DIRECT` (buffered + `POSIX_FADV_DONTNEED` fallback on `tmpfs`), atomic temp+rename, dual CRC32C, LRU quota, and strict `kv_layout` / `gdn_state_dtype` / `model_identity_hash` checks.
- **Gemma-4 Tier-2 COW (`gemma4_t2_v1`):** default ON without drafter (`XE_GEMMA4_PREFIX_CACHE=0` disables; explicit `=1` with drafter fails closed).
- **`gdn_state_dtype` isolation:** opt-in `XE_GDN_SSTATE=bf16` halves Qwen4 GDN state (`60 → 30 MiB/slot`, FP32 accumulators). Every snapshot, live match, COW dedup, Tier-3 file, and graph key carries `gdn_state_dtype`.

## 4. QSA dense/sparse boundary & KV compression formats

- **Qwen4 QSA:** `depth_bucket` splits `<128`, `<2051`, `<8192`, `<32768`, `<65536`, and deeper. Position `2051` is the first sparse row (`q4_qsa_chunk_shape` / power-of-two `q4_qsa_replay_shape`). Include `M`, slot, bucket, flags, QSA shape, `gdn_state_dtype`, and staging bank in every graph key.
- **`Q4KvLayout` (`src/qwen4_kv_layout.hpp`):** symmetric `bf16`, `int8`, `int4`, `Manifold2b..5b`, plus asymmetric **`k8v4`** (`--kv-quant k8v4` / `asym`: INT8 rotated keys + Manifold4b values + 4 BF16 V sinks).
- **`k8v4` `1M` single-card context:** native XMX prefill (`qwen4_qsa_xmx_prefill_v2_ki8_vmf4`, `XE_K8V4_XMX_PREFILL=0` toggle) fits `1,048,576` tokens on one `32 GB` Arc Pro B65/B70. Fail-closed scope: Qwen4 MoE, `--tp 1`, `--pp 1`, `--max-concurrent 1`, `--no-vision`.
- **Other compact KVs:** dense Llama/Qwen `d128` zero-spill `--kv-quant int8` (`XE_LLAMA_KV_INT8=0` forces BF16); NemoChonk native FP8 DSA MQA (`528 B` KV + `132 B` indexer = `5.16–7.73 GiB` for full `1M` context).
- **Lossy-format gates:** KL/`rel_l2` vs BF16 (`--eval-prefill-logits` + `tests/quality_gate_suite.py` + `--nc2-known-bad`) **plus** `ndiff = 0` vs CPU/FP32 reference of the same format. Snapshot/restore always carries data rows, scale rows, and sink rows together.

## 5. Verification & PR checklist

CPU tests: `test_kv_pool_concurrency_cpu.cpp`, `test_kv_pool_admission_cpu.cpp`, `test_kv_int4_cpu.cpp`, `test_manifold_kv_cpu.cpp`, `test_q4_asymmetric_kv_cpu.cpp`, `test_nvme_prefix_cache_cpu.cpp`, `test_gemma4_prefix_cache_cpu.cpp`, `test_gdn_bf16_sstate_cpu.cpp`, `test_llama_kv_i8_cpu.cpp`, `test_prefix_cache_parity.py`, `test_tier2_split_parity.py`, `test_i8_tiers_and_prefix.cpp`.

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir> [--tp2]
```

PR checklist: prove fail-one-slot exhaustion; test 64-row and non-64-row boundaries (plus image/MTP/sink rows); verify graph-key invalidation; keep `/metrics` signals distinct (`hits`, `misses`, `capture_refused`, `kv_pool_exhausted_total`, `kv_pool_admit` waits).
