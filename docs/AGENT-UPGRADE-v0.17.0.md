# Agent Upgrade Guide — `xe-serve v0.17.0`

> **New 0-spill kernel pack required (`xe-serve-kernels-v0.17.0.tar.gz`, SHA-256 `1899bc3ffea9dc492ddca12bc5519047d67044acf5e0fff2e2f03720fe32c045`):** `105` required files (`35` required modules × `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`; `114` files total with optional `qwen3_verify_shared_kv`, `xe2_ops_decode128`, and `qwen4_tree`; `1,021` unique kernels, `0 B` spill across `bmg_g21` & `bmg_g31`).
> Run `./install.sh --install-bin` (or `bash kernels/build_all.sh` locally with `ocloc`) to install the `v0.17.0` kernel pack and rebuild `xe-serve`.

---

## 1. Map Your Hardware & Multi-GPU Topology First

Always run `xe-serve doctor` before picking launch flags — in `v0.17.0` it inspects homogeneous cliques, mixed-VRAM/bandwidth heterogeneous pipelines, PCIe P2P reachability, ReBAR, host RAM, CPU ISA, and NVMe tier, printing both homogeneous `--tp 2` / split-fleet and single-endpoint `--pp auto` strategies:

```bash
xe-serve doctor
xe-serve doctor --model ~/models/Qwen4-35B-A3B-EXL3-4.17bpw
```

---

## 2. What Changed in `v0.17.0`

### 1. Multi-GPU Supremacy (`--devices`, Heterogeneous `--pp auto`, TP2 Swarm & `180B` TP2)
- **Universal `--devices <csv|all|auto>` (`src/device_topology.hpp`, `src/hardware_doctor.hpp`, `src/main.cpp`):** physical Level-Zero ordinal selection with homogeneous matched-SKU clique discovery for `--tp 2` / `--tp 4` (preferring P2P-connected pairs and rejecting `>15%` VRAM mismatch) and explicit split-fleet recipes for mixed rigs (e.g., running `--devices 0,1 --tp 2` on `2× Arc Pro B70` alongside a second `xe-serve` instance on `--devices 2` for an `Arc B580`).
- **VRAM + GDDR6 bandwidth + endpoint-weighted heterogeneous `--pp auto` (`src/qwen4_pp_split.hpp`, `src/deepseek_v41_model.cpp`, `src/glm5_next_engine.cpp`):** balances pipeline stages across unequal cards (such as `2× B70 32GB + 1× B580 12GB` = `76 GB` total VRAM) by usable VRAM capacity, peak memory bandwidth, and stage-0/last-stage embedding + `lm_head` / MTP residency, while switching GLM-5.3 PP decode/verify handoff to direct GPU-Direct P2P (`XE_GLM5_PP_HOST_BOUNCE=1` diagnostic fallback).
- **Default-ON resident `--tp 2` batched DFlash-2 / Glimpse swarm (`#169`, PR `#114`):** `--tp 2 --dflash <dir> --max-concurrent 2..16` now shares drafter weights across per-slot state replicas by default (`XE_NO_TP2_SWARM=1` disables) and removes the unconditional `1 GiB` `--no-vision` prefill reserve charge on `--tp 2`.
- **`Qwen3.8-Flash-Next 180B` (`qwen4_exp`) `--tp 2` (`src/qwen4_mlp_geometry.hpp`, `src/qwen4_model.cpp`):** supports `H=2560, HC=320` and alternating `384/256`-expert layer sharding across 2 GPUs, plus `Qwen3Hybrid` `#159` TP2 MTP `ndiff = 0` prefill all-reduce schedule alignment and `tools/xe_release_bench.py` (`#186`) `--tp` / `--pp` / `--ep` / `--devices` benchmarking.

### 2. `xe-core v3` Runtime, GDDR6 Radix Cache, `DenseBatchScheduler v2`, `ToolLoopGuard` & Disaggregated `P4DX v1`
- **Zero-D2H GPU grammar bitmask, sparse penalties & OpenAI `logit_bias` (`src/gpu_sampler_filter.hpp`, `src/structured_output.{hpp,cpp}`, `kernels/xe2_ops.cl`):** `xe2_logit_sparse_penalties_f32` and `xe2_logit_bitmask_f32` filter device logits in place (`<= 32 KiB` bitmask + `<= 4,096` sparse penalty/bias items, `0 ULP` double-intermediate parity) before `516 B` GPU top-64 readback (`XE_NO_GPU_LOGIT_FILTER=1` fallback), plus validated OpenAI `logit_bias` (`[-100, 100]`, `-100` hard veto) on Completions, Chat, and Responses.
- **Elastic VMEM-backed GDDR6 Tier-1 Radix Cache (`src/qwen4_vram_radix_cache.hpp`):** borrows idle whole (`offset == 0`) VMEM chunks for exact `1,024`-token Qwen4 KV blocks (`D2D` restore, automatic O(1) KV reclamation on slot growth, `XE_NO_VRAM_RADIX_CACHE=1` rollback).
- **`DenseBatchScheduler v2` (`src/dense_batch_scheduler.hpp`):** multi-slot continuous batching for dense `Llama` (`C=2..32`), `Qwen3` (`C=2..32`), and `Inkling-2` (`C=2..16`) HTTP `serve`, adding longest idle-slot live prefix reuse (`Llama`/`Qwen3`), mid-stream client-disconnect slot release, `/metrics` queue wait telemetry, and privacy-safe `--log-requests` (refuses `--prefix-cache-mb > 0`, `--dspark`, `--suffix-draft`, `--tp`, and `--pp` fail-closed).
- **Behavioral `ToolLoopGuard` (`#167`, `src/tool_loop_guard.hpp`, `--tool-loop-guard <0|3..16>`, env `XE_TOOL_LOOP_GUARD`) & Live Disaggregated `P4DX v1` HTTP Bridge (`src/pd_http_bridge.hpp`, `src/qwen4_pd_adapter.hpp`, `--pd-role <none|prefill|decode>`, `--pd-bind`, `--pd-prefill-peer`, `--pd-min-tokens`, `--pd-key-env` / `XE_PD_KEY`):** detects canonical JSON cross-turn / same-turn repeated tool-call loops, and streams CRC32C + SHA-256 verified `P4DX v1` prefill snapshots across dedicated prefill and decode Qwen4 servers.
- **GLM-5.3 certified GPU Top-64 (`0` `G5` waivers) & default-ON `M=1..16` Absorbed-MLA XMX (`#199`), DeepSeek-V4.1 `#174` DSpark `S=1..16` `M`-invariance, Qwen4 cooperative QSA (`qwen4_qsa_sparse_attn_stage1_i8_fast`, `XE_NO_FAST_QSA_I8=1` toggle), Qwen4/180B `--solospec` (`#160`, `src/qwen4_solospec.hpp`), and 180B DFlash geometry validation (`#184`).**
- **Low-VMA physical chunk widening & Intel NEO `zeVirtualMemUnmap` safety (`#139`, `src/l0_runtime.{hpp,cpp}`):** preserves 1:1 whole-handle (`offset == 0`) physical objects by default (avoiding Intel NEO `libze_intel_gpu.so.1` use-after-free `SIGSEGV`s on sub-offset unmap, and ordering `zeVirtualMemFree` before `zePhysicalMemDestroy`), automatically widens `2 -> 4/8 MiB` chunks when `/proc/sys/vm/max_map_count < 131072` on multi-GiB pools (or via `XE_VMEM_CHUNK_MB`; opt-in `XE_VMEM_MULTI_SLICE_SLAB=1`), and reports the exact Level-Zero op and hex `ze_result_t` on failure.
- **Clean `SIGINT`/`SIGTERM` teardown (`#140`), strict FIFO `GpuRequestGate` & `HostPinBudget` (`src/http_worker_pool.hpp`, `src/http_server.cpp`, `src/host_pin_budget.hpp`):** shares a lock-free stop flag across startup and HTTP serving, wakes queued waiters in strict arrival order with zero `200 ms` polling delay, drains in-flight BCS/CCS DMA (`L0Runtime::DmaUnwindGuard`), and exits cleanly with code `0`.
- **Rolling `2,048`-token KV admission & decoder parking (`#103`, `src/kv_pool_admission.hpp`, `src/main.cpp`):** default ON for Qwen4 unified KV (`XE_KV_ADMIT_STRICT=1` restores strict full-horizon reservation), admitting concurrent long-max-token requests in rolling `2,048`-token windows, accounting for in-flight async worker prefix restores (`#180`) across both watermark growth and unpark, and parking/restoring slots safely under contention.
- **`NemotronH` `~46.8 MiB` SSM `LineagePrefixCache` (`src/nemotron_h_prefix_cache.hpp`, default ON in plain serial `serve`, excluded with `--dflash`), `Gemma-4 31B`/`E2B` geometry (`src/gemma4_config.hpp`), bounded O(1) `SuffixDrafter` (`src/drafter.hpp`), and lazy vision VRAM sizing (`src/agent_launcher.hpp`).**

### 3. Xe2 Silicon Levers: `734 TOPS` `INT4×INT4` DPAS, `20,736 -> 27` ViT Collapse & Single-Sync Sampled Replay
- **`kernels/xe2_common.h` & strictly opt-in `734 TOPS` `INT4×INT4` DPAS (`K=64`) primitives (`kernels/exl3_dense_prefill_l2.cl`, `kernels/dflash_xmx.cl`, `src/exl3_dense_prefill*.hpp`):** adds `Exl3DpPath::StripInt4` (`--exl3-prefill-dtype int4` / `XE_EXL3_PREFILL_DTYPE=int4` / `XE_EXL3_DP_INT4=1`, `0.5 B/wt` doubling L2 strip width via a 65,536-state zero-DC-bias OLS `mul1` bridge across `Qwen4`, `Qwen3.5/3.8`, `Gemma-4`, and `Llama`) and zero-repack 128-GRF `q4df_w4a4_dpas_k64`. Keep `auto` (`StripInt8` / exact `FP16`) on sparse MoE models where routed MoE dominates prefill; reserve `int4` for large-`(K,N)` dense projections after KL and wall-time checks.
- **Qwen4 ViT `20,736 -> 27` launches/image collapse + batched load H2D + `BCS1` RAM prefetch (`kernels/qwen4_vision.cl`, `src/qwen4_vision.{hpp,cpp}`):** fused single-launch online-softmax XMX FlashAttention `vis_sdpa_xmx_bf16` (`XE_VISION_LEGACY_ATTN=1` fallback), `333 -> 1` staged load-time H2D `sync()`, and double-buffered `BCS1` block prefetch under `--vision-residency ram` (`XE_VISION_BCS_PREFETCH=0` opt-out).
- **Single-sync in-graph sampled top-K replay (`Llama`, `Gemma-4`, `Inkling-2`):** records `topk_s1/s2` (+ `mass_s1/s2`) and compact `512 B` pinned D2H inside the `M=1` replay graph, cutting sampled host syncs `2 -> 1` and eliminating Inkling-2's `800 KB/tok` full-vocab D2H.
- **32-row multislot `lm_head` (`qwen4_ms_lm_head_row_w8a16`, saving `3/4` weight reads = `930 MiB/step` at `C=32`), 64-WG zero-straggler folded router (`qwen4_router_gemv_topk8_m1`), `DEFINE_ATTN_GQA_BF16` split-bucket alignment (`0` idle WGs), and NemoChonk `1`-sync prefix capture + GPU Top-64 overflow sorting.**

### 4. Expanded Qwen4 LoRA (`#190`/`#160`), Zero-Bloat Runtime WebP (`#188`), 19 Merged PRs & 18 Static Gates
- **Qwen4 LoRA (`src/qwen4_lora.hpp`, `tools/collapse_qwen4_moe_lora.py`):** adds `mlp.moe_out` (applied across all 17 EXL3/XeBit3/XeBit4/INT8/prefill MoE leaf paths) and `linear_attn.in_proj_{a,b}` (`13` modules total), raises max rank to `128`, guarantees bit-exact `--lora-scale 0` (`ndiff = 0`), and provides `tools/collapse_qwen4_moe_lora.py` for collapsing uniform 3D `mlp.experts.down_proj` adapters.
- **Optional runtime WebP (`src/webp_dynload.hpp`, `#188`):** zero-compile-bloat RAII-guarded `dlopen("libwebp.so.7")` support for `RIFF....WEBP` images with clear install guidance when `libwebp` is absent.
- **19 merged community PRs:** `#99` (`ManifoldKV v2` + `--kv-quant manifold_s4d2b`), `#101` (hardware Xe2 BF16 RTNE + conflict-free `U_blk`), `#102` (fused HC `comb_norm_actq8`), `#110` (Gemma-4 `26B-A4B` Assistant MTP + XMX), `#114` (`--tp 2` batched DFlash-2), `#119` (literal `<tool_call>` tags inside JSON strings), `#121` (OpenAI stop-sequence logprob withholding), `#124` (isolated NVMe prefix cache locking & quota), `#126` (Inkling-2 XMX prefill & decode), `#134` (`--response-token-cache-mb`), `#145` (grouped `M=2..8` `XeBit3` XMX verify), `#146` (optional `qwen4_tree` dense-QSA `< 2051` 1-fork DFlash-2 verify with race-free fork indexer repair + PLE `mlock` warning), `#156` (parallel EXL3 compaction + `XE_I8_DEC_M4` / `XE_MOE_ROUTER_M4`), `#168` (`--repetition-guard` + `--max-generation-seconds`), `#176` (`--prefix-cache-system-map`), `#179` & `#180` (async worker Tier-2 prefix capture & BCS restore), `#194` (opt-in HTTP model unload/reload residency), and `#200` (DeepSeek-V4.1 MXFP4 pair unpacking).
- **18 static gates (`G1–G8`), `-Os`/`-O2` PCH + optional CMake LTO, 11-object `.o` test cache, CI ASan/TSan `sanitizers`, and bounded `skills/` overhaul.**

---

## 3. Upgrade Steps (`v0.16.1` -> `v0.17.0`)

```bash
cd xe-serve
git fetch --tags
git checkout v0.17.0
./install.sh --install-bin          # verifies SHA-256 of xe-serve-kernels-v0.17.0.tar.gz & builds xe-serve
xe-serve --version                  # verify 0.17.0
```

Docker:
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.17.0
```
