---
name: xe-serve-model-playbooks
description: Routing index for focused per-model xe-serve playbooks across all 9 supported model families. Load only the row for the checkpoint/architecture in front of you plus the matching subsystem skill.
---

# Per-model focused playbooks

Load **only** the row for the architecture in front of you, then pair it with the relevant cross-cutting skill: `xe-serve-xe2-xmx-playbooks` (roofline/XMX), `xe-serve-quantization-and-moe-offload` (formats/residency), `xe-serve-kv-and-prefix-cache` (KV/state), `xe-serve-multi-gpu-and-graphs` (TP/PP/EP/graphs), or `xe-serve-rig-advisor` (card × RAM × storage recipes).

## Routing table

| Model family / variant | Focused playbook | Use when |
|---|---|---|
| **Large MoE Shared Playbook (`100B–1T+`)** | `large-moe-shared.md` | **Read FIRST for any large MoE**: 7 shared Day-0 Xe2 pillars (exclusive 3-tier slab, BCS overlap, GPU EXL3 repack, 5-launch batched slab MoE, grouped prefill, 128-GRF, `1× → N×` `--pp auto`) + cross-architecture matrix |
| **Qwen4-35B-A3B** (MoE + GDN/QSA + PLE + Vision) | `qwen4/35b-a3b.md` | EXL3/XeBit, `1207` MTP / DFlash-2 / Glimpse v1, `1M` `k8v4`, `--tp 2` / `--pp auto`, small-card expert offload |
| **Qwen4-27B / Qwen3.8-180B** (`qwen4_exp` dense/hybrid) | `qwen4/27b.md` | Dense bring-up, EXL3 L2-Strip prefill, KV/VRAM fit, `--tp 2` on `180B` |
| **Mistral 5 / NemoChonk** (`Nano 95B` & `Flash 422B` MXFP4) | `mistral/nemochonk.md` | GDP `H=3` + DSA Sparse MQA (`528 B` FP8 KV, `1M`), 3-stream Wide Residual, Shortcut Latent MXFP4, Depth-3 MoE MTP, Tekken v15, `--tp 2` / N-stage `--pp auto` |
| **DeepSeek-V4.1-Flash** (`763B 1214` / `748B 1017`) | `deepseek/v41-flash.md` | CED/YOCO, shared KV, matching Engram shards, EXL3/FP8, DSpark `--dspark 5`, `--pp auto` / `--ep 2`, `io_uring` `PRE_COLD` |
| **Z.AI GLM-5.3-Flash** (`318B` `Glm5Next`) | `glm/glm53-flash.md` | KDA + absorbed MLA sparse attention, Sinkhorn HC, Compact Arena, Layer-45 MTP `--mtp-k 2` + SoloSpec, `--pp auto` / `--ep 2` |
| **Gemma-4** (`E4B` / `12B` / `26B-A4B` / `31B`) | `gemma4/gemma4.md` | Dense/MoE Gemma, shared-KV dtype, FP16 L2-Strip auto, DFlash/MTP, `gemma4_t2_v1` COW prefix cache |
| **LiquidAI LFM3** (`1.7B`+) | `lfm/lfm3.md` | Conv/sliding/full cadence, sandwich RMSNorm, sigmoid gates, XMX prefill |
| **OpenAI GPT-OSS** (`20B` / `120B`) | `gpt-oss/gpt-oss.md` | MXFP4, learned attention sinks, YaRN, Harmony tools |
| **NemotronH `30B-A3B` · Llama-3.1/3.3 · Inkling-2** | `xe-serve-architecture` + `xe-serve-rig-advisor` | Mamba-2 + `serve --dflash` (keep `add_rmsnorm_bf16` order), dense `d128` INT8 KV / EXL3 L2-Strip, NVFP4/MXFP8 + DSpark |

## Reading discipline

1. Confirm `config.json` `model_type` (or `params.json` for NemoChonk), layer schedule, and declared quant before applying any recipe.
2. Treat every speed number inside a focused playbook as scoped to its stated hardware/model/sampling tuple — never generalize it without re-measuring.
3. Verify any named kernel, flag, or env var exists in the current checkout before relying on it (distinguish **Shipped** vs **Roofline law**).
4. Keep this index shallow: add new families as one focused file plus one routing row.
