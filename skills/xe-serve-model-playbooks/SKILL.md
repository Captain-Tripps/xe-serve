---
name: xe-serve-model-playbooks
description: Routing index for focused per-model xe-serve playbooks. Use when working on one model family so only that architecture's exact playbook is loaded instead of a monolithic model guide.
---

# Per-model focused playbooks

Load **only** the row for the checkpoint/architecture in front of you. Then load the cross-cutting subsystem skill that matches the task: `xe-serve-xe2-xmx-playbooks` for hardware-ceiling optimization, `xe-serve-quantization-and-moe-offload` for formats/residency, `xe-serve-kv-and-prefix-cache` for KV/state, or `xe-serve-multi-gpu-and-graphs` for TP/PP/graphs.

## Routing table

| Model family / variant | Focused playbook | Use when |
|---|---|---|
| **Large MoE Shared Playbook (`100B–1T+`)** | `large-moe-shared.md` | **Read FIRST for any large MoE**: 7 shared Day-0 Xe2 pillars (exclusive 3-tier slab, BCS overlap, GPU EXL3 repack, 5-launch batched slab MoE, grouped prefill, 128-GRF, `--pp auto`) + cross-architecture matrix |
| Qwen4-35B-A3B MoE + GDN/QSA + PLE + Vision | `qwen4/35b-a3b.md` | Qwen4 EXL3/XeBit, MTP/DFlash/Glimpse, 1M context, TP/PP/EP, vision, small-card expert offload |
| Qwen4-27B dense or dense/hybrid variant | `qwen4/27b.md` | Day-0 dense bring-up, XMX L2-strip prefill, per-card KV/VRAM fit |
| DeepSeek-V4.1-Flash `763B 1214` / `748B 1017` | `deepseek/v41-flash.md` | CED/YOCO, shared KV, Engram shards, EXL3 bpw selection, DSpark, `--pp auto`, MoE host/NVMe offload |
| Z.AI GLM-5.3-Flash (`Glm5Next`) | `glm/glm53-flash.md` | KDA linear attention + absorbed MLA sparse attention, Sinkhorn HC, wide prefill, MoE offload |
| Mistral 5 / NemoChonk (`Nano 95B-A7B` & `Flash 422B-A24B`) | `mistral/nemochonk.md` | GDP `H=3` + DSA Sparse MQA (`528 B` FP8 KV), 3-stream Wide Residual, Shortcut Latent MXFP4 MoE, Depth-3 MoE MTP, Tekken v15, `2× B70` `--tp 2` / `--pp auto` roofline |
| Meta Muse Glimmer 1.5 (`30B` Dense `INT4` / `NVFP4` / `BF16`) | `meta/muse-glimmer-15.md` | Dense 30B `INT4` QAT `fractional_q4` (gs=256) / `NVFP4` / `BF16`, 13 global NoPE + 39 SWA-2048 KV math, `DFlash-2` (`--dflash-k 15`), `reasoning_effort` (`low\|medium\|high\|xhigh`), `1×/2×/4×/8×` scaling |
| LiquidAI LFM3 (`1.7B` and larger variants) | `lfm/lfm3.md` | conv/sliding/full attention cadence, sandwich RMSNorm, sigmoid output gates, XMX prefill, compact decode |
| OpenAI GPT-OSS (`20B`/`120B`) | `gpt-oss/gpt-oss.md` | MXFP4, learned attention sinks, YaRN, Harmony tools, XMX/graph optimization |
| Gemma-4 (`E4B`/`12B`/`26B-A4B`/`31B`) | `gemma4/gemma4.md` | dense/sparse Gemma, shared-KV dtype, DFlash/MTP, XMX prefill, Tier-2 COW prefix cache |

## Reading discipline

1. Confirm the exact `config.json` `model_type`, architecture string, layer schedule, and checkpoint quantization before applying a recipe.
2. Treat every speed number in a focused file as scoped to its hardware/model/branch label; never copy it into release documentation as a general receipt.
3. If a named kernel or flag is absent in your checkout, treat it as a bring-up target and verify the current source before relying on it.
4. Keep the index shallow: add a new model as one focused file plus one routing row, not as another monolithic guide.
