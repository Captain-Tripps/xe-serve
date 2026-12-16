---
name: xe-serve-quant-finder
description: Find, inspect, verify, and rank Hugging Face EXL3/Xe quantization checkpoints for xe-serve before downloading large model shards. Use when choosing a quant, checking mul1/mcg compatibility, MTP/DSpark/PLE sidecars, DeepSeek Engram requirements, or exact GPU/RAM/disk fit.
---

# xe-serve quant finder

Use this before downloading tens or hundreds of GB. The goal is a fail-closed compatibility answer plus a hardware-fit estimate, not a guess from a repository name.

Fast inspection:

```bash
python3 tools/xe_check_hf_quant.py <hf_repo_or_local_dir>
python3 tools/xe_check_hf_quant.py Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 --vram-gb 32 --gpus 2 --ram-gb 64
python3 tools/xe_check_hf_quant.py Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB --vram-gb 12 --gpus 1 --ram-gb 32 --json
```

The tool reads `config.json`, `quantization_config.json`, safetensors index metadata, and small safetensors headers only. It does **not** download model weight shards.

## Step 1 — compatibility gate

Check in this order:

1. **Model family:** `config.json` `model_type` / architecture must match an engine. Do not assume compatibility from repo text.
2. **EXL3 codebook:** `quantization_config.json` must declare `quant_method: exl3` and `codebook: mul1`. `mcg` and legacy `3inst` are fail-closed in xe-serve.
3. **Tensor markers:** the index should contain matching `.trellis`, `.suh`, `.svh`, and `.mul1` groups. Missing groups are a loader failure, not a conversion opportunity.
4. **Expert bitrates:** routed experts must stay inside the supported kernel set (`2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0` bpw). The repo-average bpw can differ because dense spine, head, vision, and embeddings use different storage.
5. **MTP/DSpark:** for speculative decoding, check both `mtp.*` tensors in `model.safetensors.index.json` and `mtp_bits` in `quantization_config.json`. If `mtp.*` is absent, omit `--dspark` / MTP flags.
6. **PLE/ngram:** Qwen4 all-in-one repos may bundle `ngram_embedding.safetensors`. Read its header: `format=exl3_ngram_trellis`, `codebook=mul1`, expected row width/rows. Otherwise use the external exact PLE table; never substitute a lossy count-pruned table.
7. **DeepSeek Engram:** `1214` and `1017` require matching external FP8 Engram shards `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`. Never mix releases.

## Step 2 — quality vs size Pareto

Rank a checkpoint only after compatibility passes:

1. Prefer measured held-out KL vs BF16 and Top-1 agreement over repo marketing. Compare like-for-like harness, token slice, language/domain, and calibration length.
2. Prefer coherent `4K` calibration for hybrid/sparse models whose attention behavior changes after short windows. A short or incoherent calibration set can look fine on average and fail in real code/agentic use.
3. Avoid `2.0 bpw` outer MoE layers when a `2.5 bpw` checkpoint fits your memory envelope. The quality cost is usually concentrated where router confidence is low.
4. Compare `effective_bpw` and byte categories with `tools/xe_census.py` after download. Repo-average bpw, decoder weight GiB, disk GiB, and runtime VRAM are different metrics.
5. Do not use greedy `temp=0` speed or quality headlines. Use real model-card sampling for performance and exact parity for correctness.

## Step 3 — hardware, RAM, and disk fit

`--vram-gb` is per GPU; `--gpus` multiplies it for a topology estimate. The CLI fit output is an estimate: KV depth, concurrency, vision, drafters, driver reserve, and runtime scratch still add memory.

| Hardware | RAM | Storage | Best first checks |
|---|---:|---:|---|
| B570 `10 GB` | 16–32 GB | NVMe preferred | Qwen4 small EXL3/XeBit rows only; large MoE models are not practical resident targets. |
| B580 `12 GB` | 16–32 GB | NVMe preferred | `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB` (`10.15 GiB` decoder target, 100%-resident design) or EXL3 `3.17/3.65` with host offload. |
| Pro B50 `16 GB` | 32 GB | NVMe preferred | `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB` (`12.03 GiB` decoder target) or EXL3 `3.65/4.17` with correct `--moe-host-gb`. |
| Pro B60 `24 GB` | 32–64 GB | NVMe | Qwen4 EXL3 `4.17` / v3 `24GB` class. DeepSeek only with heavy streaming and careful expectations. |
| Pro B65/B70 `32 GB` | 64–128 GB | NVMe required for DeepSeek | Qwen4 high-quality EXL3; DeepSeek `2.5 bpw` with `--moe-host-gb` and external Engram. |
| `2×` 32 GB | 64–128 GB | `500 GB` NVMe class | DeepSeek `2.5 bpw` sweet spot or `2.9 bpw` quality row; `--pp auto --devices all`. |
| `4×` 32 GB | 128–256 GB | `500+ GB` NVMe | DeepSeek `2.9 bpw` maximum-quality EXL3 or high-residency `2.5 bpw`. |
| 16 GB RAM PC | any supported small card | NVMe | Small Qwen4 + LM4 PLE; do not attempt DeepSeek. |
| SATA SSD only | any | SATA | Prefer smaller quants and resident models; cold expert/Engram misses are several times slower than NVMe. |

### Let the machine pick: `xe-serve doctor`

Before reading the table, run the host through the doctor. It detects GPU count, arch and VRAM, PCIe link, CPU ISA and physical cores, L3, host RAM and cgroup budget, memory bandwidth tier, and the NVMe link generation and fullness of the models drive.

```bash
xe-serve doctor --model <model-dir> --models-dir <models-dir> --json
```

Read `recommendation.command` (copy-paste `xe-serve serve ...`) and `cpu_cold` (`policy`, `reason`, `format_support`, `rejected[]`). Rules the output follows:

1. **`--moe-cpu-cold`:** `auto` keeps PCIe BCS unless the estimated CPU rate is at least `1.25x` the BCS rate (about `15 GB/s` on a Gen5 x16 Pro B70) and the format supports CPU-cold. An 8-core AVX2 host measures about `5 GB/s`, so it stays on PCIe; a many-core host at `20–60 GB/s` turns it on. `on` fails closed for unsupported formats (FP8, MXFP4, dense, EXL3 `bits2` outside the engine set, engines that do not call the module). Never claim CPU-cold when `format_support` is `no`.
2. **NVMe:** Gen3 x4 reads about `2.4 GB/s`, Gen4 x4 about `6.5 GB/s`; with `>100 GiB` of expert offload, or a drive more than `90%` full, the doctor warns. Miss-bound decode is `tok/s <= read_GB_s / cold_GB_per_token`.
3. **Giant MoE:** pick the row from the matrix in `skills/xe-serve-model-playbooks/large-moe-shared.md` section 6 (GPU VRAM x host RAM x CPU ISA x NVMe), then confirm with `tools/xe_check_hf_quant.py`.
4. **Labels:** a command from the doctor is a fit, not a benchmark; cite a receipt only when the matrix row says `measured`.

## High-value public checkpoints

### DeepSeek-V4.1-Flash `1214`

| Repo | Size class | DSpark | Fit guidance |
|---|---:|---|---|
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000` | `2.5 bpw`, `171.4 GiB` model + `189 GiB` Engram = about `365 GiB` disk | **Yes, `3 bpw` `mtp.*`** | Best all-around sweet spot for `1×/2×/4×` 32 GB Arc Pro cards with `64–128 GB` RAM. |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | `2.9 bpw`, `199 GiB` model + Engram = about `390 GiB` disk | Yes | Maximum-quality `1214` EXL3 for `128 GB` RAM or `2×–4×` 32 GB cards. |
| `joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw` | `2.25 bpw`, `150 GiB` model + Engram = about `340 GiB` disk | **No `mtp.*`** | Smallest `1214`; run without `--dspark`. |

DeepSeek host-cache rule: `--moe-host-gb = Total RAM GiB - 24 GiB` (use the more conservative desktop row in `docs/HARDWARE-SETUP-GUIDE.md` when the machine also runs a desktop/apps).

### Qwen4-35B-A3B Mia-AiLab EXL3 v3 all-in-one series

| Repo suffix | Decoder target | Bundled sidecars | Fit guidance |
|---|---:|---|---|
| `...-EXL3-v3-12GB` | `10.15 GiB` | Vision + MTP + `9.84 GiB` `ngram_embedding.safetensors` (`exl3_ngram_trellis`) | 100%-resident design point for B580 `12 GB`. |
| `...-EXL3-v3-16GB` | `12.03 GiB` | same | 100%-resident design point for Pro B50 `16 GB`. |
| `...-EXL3-v3-3.0bpw` | `13.90 GiB` | same | Quality/size middle rung for `16 GB` with offload or `24 GB` resident. |
| `...-EXL3-v3-3.5bpw` | `15.78 GiB` | same | Higher quality for `24 GB` cards or careful `16 GB` offload. |
| `...-EXL3-v3-24GB` | `17.65 GiB` | same | 100%-resident design point for Pro B60/B70-class `24–32 GB` cards. |

These GiB values are decoder-fit targets, not total repo disk size. The bundled PLE table and vision weights add disk bytes. Inspect before download.

## Red flags

- repo name says `EXL3` but no `quantization_config.json`;
- `codebook` is `mcg` or legacy `3inst`;
- no `.mul1` entries in the index;
- `mtp_bits` declared but no `mtp.*` tensors, or vice versa;
- DeepSeek repo does not make its `1214` vs `1017` provenance obvious;
- Qwen4 ngram sidecar lacks `format=exl3_ngram_trellis` or has inconsistent row metadata;
- quality table has no harness, calibration, held-out set, or sampling details;
- disk size is quoted without Engram/PLE sidecars.
