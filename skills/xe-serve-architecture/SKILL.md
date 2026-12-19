---
name: xe-serve-architecture
description: Architectural map of xe-serve engines, hybrid attention, unified KV/prefix cache, speculative decoding, EXL3/XeBit/FP8/MXFP4 quantization, and measured dead ends. Use when navigating src/, choosing where a feature belongs, or explaining why a subsystem exists.
---

# xe-serve architecture

Routing map for `src/`, `kernels/`, and `docs/`. Open the named source file before editing, and load the focused subsystem skill once you know where a change belongs.

## Runtime shell

- `src/l0_runtime.*` owns Level-Zero device/context/queues, immediate and recorded command lists, universal `KernelDispatchCache` (dirty-arg caching inside `L0Runtime::launch()`, cleared on `free_*()`, opt-out `XE_L0_NO_ARG_CACHE=1`), full-duplex copy engines (`BCS0` + `BCS1` via `copy_cl2_`, opt-out `XE_L0_SINGLE_BCS=1`), AOT module loading, load-time `zeKernelGetProperties().spillMemSize == 0` gating (`src/kernel_spill_gate.hpp`), HW global timestamp profiling (`src/ts_mbu.hpp`), and the 2 MiB hardware-MMU virtual-memory pool (`L0Runtime::VmemRange`).
- `src/xe_core/` holds five engine-agnostic headers (`command_pipeline.hpp`, `draft_pipeline.hpp`, `manifest_v2.hpp`, `step_graph_cache.hpp`, `vmem_pool.hpp`): zero vtables outside `IDraftPipeline`, no `*_model.hpp` includes or engine identifiers, and no heavy standard headers in hot paths.
- `src/hardware_policy.hpp` & `src/hardware_doctor.hpp` power `xe-serve doctor --model <dir>` (GPU × RAM × CPU × NVMe topology, ZFS `recordsize`, kernel-pack stem parity, opt-in CPU-cold eligibility).
- `src/main.cpp` owns CLI dispatch, fail-closed `model_type` detection, topology validation (`--devices`, `--tp`, `--pp`, `--ep`), decoding loops, speculative orchestration, and server launch.
- `src/http_server.*`, `src/http_worker_pool.hpp` (`GpuRequestGate`), `src/anthropic_api.hpp`, `src/responses_api.hpp`, and `src/proto_common.hpp` serve the OpenAI Chat/Completions, Anthropic Messages, and OpenAI Responses APIs plus `/v1/capabilities` (schema `v1`), `/v1/models`, `/tokenize`, `/detokenize`, `/health`, and `/metrics` with zero Python runtime.
- `src/safetensors.*` parses checkpoint metadata and tensors directly using streaming `H2DStream` (`O_DIRECT` + double-buffered aligned banks). Loaders fail closed on declared formats and geometry.

## All 9 engine families

| Engine | Primary files | Architecture & key capabilities |
|---|---|---|
| **Qwen4** (`Qwen4Engine`) | `src/qwen4_model.*`, `src/qwen4_*` | Hybrid `hc_count=4` + 30 GDN + 10 QSA + 256-expert MoE + PLE n-grams + Vision + `--loop`/`--lora` + `1207` MTP / DFlash-2 / Glimpse v1 + `k8v4` `1M` + `--tp 2` / `--pp auto`. Includes `qwen4_exp` (`Qwen3.8-180B`). |
| **Mistral 5 / NemoChonk** (`NemoChonkPipeline`) | `src/nemochonk_model.*`, `src/nemochonk_config.hpp`, `kernels/nemochonk_ops.cl` | `Nano 95B-A7B` & `Flash 422B-A24B`: GDP `H=3` + DSA Sparse MQA (`528 B` FP8 KV, `1M` native) + 3-stream Wide Residual + Shortcut Latent MXFP4 MoE (`512` experts, `top-10`) + FP8 `1×32 UE8M0` + Depth-3 MoE MTP + Tekken v15 + `--tp 2` / N-stage `--pp auto`. |
| **DeepSeek-V4.1-Flash** (`DeepseekV41Pipeline`) | `src/deepseek_v41_model.*`, `src/deepseek_v41_engram.*`, `kernels/deepseek_v41_ops.cl` | `748B 1017` & `763B 1214`: MLA + sparse indexer, mHC×4, CED/YOCO, external FP8 Engram, 3-tier EXL3/FP8/MXFP4 MoE + `io_uring` `PRE_COLD`, DSpark, `--pp auto` / `--ep 2`, `LineagePrefixCache`. |
| **GLM-5.3-Flash** (`Glm5NextPipeline`) | `src/glm5_next_engine.*`, `kernels/glm5_next_ops.cl` | `318B`: KDA linear attention + absorbed MLA sparse attention, Sinkhorn HC, exclusive 3-tier EXL3 MoE slab, Compact Arena, Layer-45 NextN MTP + SoloSpec, `--pp auto` / `--ep 2`, `LineagePrefixCache`. |
| **Qwen3.5 / 3.8 Hybrid** (`Qwen3HybridEngine`) | `src/qwen3_hybrid_model.*`, `src/qwen3_hybrid_layout.hpp` | Hybrid GDN + full-attention XeBit/EXL3 (`27B`, dense & hybrid variants), native MTP/DFlash-2, `--tp 2`. |
| **Gemma-4** (`Gemma4Engine`) | `src/gemma4_model.*`, `src/gemma4_mtp.*`, `src/gemma4_dflash.*` | `E2B`/`E4B`/`12B`/`26B-A4B`/`31B` dense & MoE, sliding/full shared KV (`bf16-shared`/`int8-shared`), `gemma4_t2_v1` COW prefix cache, DFlash + `26B-A4B` Assistant MTP (`#110`), EXL3 FP16 L2-Strip auto, single-sync sampled top-K replay. |
| **NemotronH** (`NemotronHEngine`) | `src/nemotron_h_model.*`, `src/nemotron_h_dflash.*`, `src/nemotron_h_prefix_cache.hpp` | `30B-A3B` hybrid Mamba-2 + MoE, EXL3/`xebit4_mixed`, XMX DFlash (`serve` + CLI), `~46.8 MiB` SSM `LineagePrefixCache` in serial `serve` (excluded with `--dflash`), strict FP32 router reduction order. |
| **Llama / Dense Baseline** (`LlamaDenseEngine`) | `src/llama_model.*`, `src/dense_batch_scheduler.hpp` | Dense Llama-3.1/3.3, Qwen2/3, Nanbeige, Mistral-family XeBit4/EXL3, `d128` INT8 KV, live-slot prefix cache (`C=1`), multi-slot `DenseBatchScheduler` (`Llama serve C=2..32`), single-sync sampled top-K replay. |
| **Inkling-2** (`Inkling2Engine`) | `src/inkling2_model.*`, `src/inkling2_dspark.*`, `src/dense_batch_scheduler.hpp` | Native NVFP4/MXFP8 and EXL3 checkpoints, XMX prefill/decode (`#126`), 3-layer DSpark (`C=1`), multi-slot `DenseBatchScheduler` (`serve C=2..16`), single-sync sampled top-K replay. |

The engines stay separate because persistent state, attention cadence, quantization contracts, speculative rollback, and kernel geometry genuinely differ. Shared primitives (`qwen4_exl3*.cl`, `exl3_dense_prefill_l2.cl`, `xe2_ops.cl` SLM FlashDecoding, `LineagePrefixCache`, `SpecAdaptiveBackoff`, `KernelDispatchCache`) live in shared modules so all families inherit gains automatically.

## Core architectural invariants

- **Kernel pack (`install.sh` `KERNEL_STEMS`):** `35` required + `3` optional modules (`105` required / `114` total files across `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`; verified by `tests/test_kernel_manifest.py`). Every dispatched kernel compiles with `0 B` spill on both `bmg_g21` and `bmg_g31` and passes load-time `spillMemSize == 0`.
- **Hybrid state & boundaries:** Qwen4 GDN keeps FP32 recurrence state (`60 MiB/slot`) or opt-in dtype-tagged `XE_GDN_SSTATE=bf16` (`30 MiB/slot`); QSA runs dense below `pos 2051` and sparse at `>= 2051` (`src/qwen4_step_graph.hpp`). NemoChonk GDP `H=3` uses chunkwise WY XMX prefill and zero-copy 5-slot decode rings. Never split an uncommitted recurrent pass.
- **Layer-sliced prefill:** `--prefill-layer-slice N` (`src/qwen4_layer_slice.hpp`) yields single-GPU Qwen4 prefill between layers to cut concurrent decode `p99 TBT` (`~9×`, exact).
- **Memory ladder:** `VRAM (1:1 offset==0 2 MiB VMEM chunks [4/8 MiB on low-VMA hosts] + exclusive MoE slabs) -> pinned host RAM (<= 2 GiB chunks under HostPinBudget, never > 4 GiB alloc_imported_host) -> O_DIRECT / io_uring NVMe`.
- **Prefix reuse:**
  - Qwen4 Tier-2 `Q4CowBuf` (1,024-tok COW blocks in `Q4PageSlabPool`, async worker capture `#179` & BCS restore `#180`, optional `--prefix-cache-system-map` `#176`) + opt-in Tier-3 `XEP3 v1` NVMe spillover (`src/qwen4_nvme_prefix_cache.hpp`, isolated subdir/quota `#124`).
  - `LineagePrefixCache` (`src/lineage_prefix_cache.hpp`, `src/nemotron_h_prefix_cache.hpp`, default ON) for DeepSeek-V4.1, GLM-5.3, NemoChonk, and plain serial `NemotronH` (`~46.8 MiB` SSM state) — VRAM KV stays indexed `0..pos-1` while compact state snapshots at system, pre-`<think>`, and turn-end boundaries.
  - Gemma-4 `gemma4_t2_v1` COW cache (default ON without drafter) and Llama/Qwen3 live-slot prefix cache (default ON).
- **Speculation:** All drafters (`1207` MTP, DFlash-2, Glimpse v1, Layer-45 NextN MTP, Depth-3 MoE MTP, DSpark, SoloSpec, `SuffixDrafter`) are proposal-only; target verification clamps via `clamp_spec_accepted_tokens` (`#189`) and preserves `ndiff = 0` greedy parity.
- **Quantization:** Native EXL3 (`mul1`) is the default format across supported Arc cards, alongside XeBit tiers (`4.3/4.9/6.1/8.6`), FP8 `1×32 UE8M0`, and Shortcut Latent MXFP4. Loaders never guess format from filename or shape.

## Key dead ends (do not revisit)

- Direct Host-USM GPU reads for cold MoE experts (`-31%` vs BCS copy + VRAM).
- Single `> 4 GiB` `alloc_imported_host()` pinned slab (`DEVICE_LOST 0x70000001` on `xe`).
- SLM LUT ultra-low-bit formats (`QuIP# E8P`, `HYB-256`) on Xe2 (bank conflicts cap bandwidth at `236–441 GB/s`).
- Ozaki digit-split INT8 BF16 emulation (`3–8×` slower), Blelloch GDN scan, cross-layer mega-kernels, and scalar `uint4`/token-by-token prefill loops.
- `XE_SERVE_PROFILE=1` for unperturbed wall time (inserts forced `sync()` barriers; use `XE_SERVE_TS_PROFILE=1` for kernel attribution and TS-off real sampling for wall time).
- 2-stage DRAM-spilling Mamba-2 SSD (`+84 ms` vs register-resident `nh_mamba_ssm_chunk_bf16`).
- Coupling drafter graph replay to target `use_graph_replay_`.
- NemotronH router reduction reordering (`add_rmsnorm_bf16` FP32 sum order flips near-tied MoE routing).

## Where to go next

- Contracts & gates: `skills/xe-serve-contracts/SKILL.md`
- Adding a model: `skills/xe-serve-adding-a-model/SKILL.md`
- Kernels & Xe2 XMX: `skills/xe-serve-kernel-pr/SKILL.md`, `skills/xe-serve-xe2-xmx-playbooks/SKILL.md`
- Multi-GPU & graphs: `skills/xe-serve-multi-gpu-and-graphs/SKILL.md`
- KV & prefix cache: `skills/xe-serve-kv-and-prefix-cache/SKILL.md`
- Quantization & MoE offload: `skills/xe-serve-quantization-and-moe-offload/SKILL.md`
- Speculative decoding: `skills/xe-serve-speculative-decoding/SKILL.md`
- HTTP serving & protocols: `skills/xe-serve-serving-and-protocols/SKILL.md`
- Rig advice & per-model playbooks: `skills/xe-serve-rig-advisor/SKILL.md`, `skills/xe-serve-model-playbooks/SKILL.md`
