---
name: xe-serve-quant-finder
description: Find, inspect, verify, and rank Hugging Face EXL3/MXFP4/FP8/XeBit checkpoints for xe-serve before downloading shards — covering mul1/mcg checks, Mistral 5 / NemoChonk params.json, MTP/DSpark/PLE sidecars, DeepSeek Engram matching, and GPU/RAM/disk fit.
---

# xe-serve quant finder

Inspect metadata **before** downloading tens or hundreds of GB. The goal is a fail-closed compatibility answer plus an honest hardware-fit estimate.

```bash
python3 tools/xe_check_hf_quant.py <hf_repo_or_local_dir>
python3 tools/xe_check_hf_quant.py Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 --vram-gb 32 --gpus 2 --ram-gb 64
python3 tools/xe_check_hf_quant.py Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB --vram-gb 12 --gpus 1 --ram-gb 32 --json
```

Reads only `config.json`, `quantization_config.json`, safetensors index metadata, and small headers — never model weight shards.

## Step 1 — Compatibility gate

1. **Model family:** `config.json` `model_type` / architecture (or `params.json` for Mistral 5 / NemoChonk) must match one of the 9 engines. Never assume compatibility from a repo title.
2. **EXL3 codebook:** `quantization_config.json` must declare `quant_method: exl3` and **`codebook: mul1`**. `mcg` and legacy `3inst` fail closed.
3. **Tensor markers:** index must contain matching `.trellis`, `.suh`, `.svh`, and `.mul1` groups; routed experts must be in `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0` bpw.
4. **MTP / DSpark:** confirm both `mtp.*` tensors in the index and `mtp_bits` in `quantization_config.json`. If `mtp.*` is absent, omit `--dspark` / `--mtp-k`.
5. **PLE / ngram:** bundled Qwen4 `ngram_embedding.safetensors` must declare `format=exl3_ngram_trellis`, `codebook=mul1`. Otherwise use the external exact PLE table (`LM4` / `INT8` / `BF16`); never use a count-pruned table.
6. **DeepSeek Engram:** `1214` and `1017` require matching external FP8 Engram shards (`model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors`). Never mix releases.

### Mistral 5 / NemoChonk HF inspection rules (`Nano 95B` & `Flash 422B`)

NemoChonk checkpoints use consolidated `params.json` + **Tekken v15** (not HF `config.json` `model_type`):

- **Required `params.json` contract (`src/nemochonk_config.hpp`):** `dim % 128 == 0`, `tied_embeddings: false`, `nope: "nope"`, `ffn_type: "squared_relu"`, `num_residuals: 3`, `wide_embedding: false`, DSA `n_kv_heads: 1, head_dim: 256` (`dsa.head_dim: 128, rope_head_dim: 0, match_nope: true`), GDP `dk: 128, dv: 64, conv: 4, H: 3`, `output_gate: "mamba2"`, `decay.activation: "softplus"`.
- **Quantization:** Shortcut Latent **MXFP4** (`E2M1 + E8M0`, `0.53125 B/param`) routed experts + **FP8 `1×32 UE8M0`** dense/attention/indexer projections (verify `dim` does not leave GDP stuck in BF16).
- **Footprint & context:** `Nano 95B` `~58 GiB` (`44.6 GiB` experts + `1.6 GiB` MTP; 100% resident on `2× B70` `--tp 2`) · `Flash 422B` `~241 GiB` (`200.9 GiB` experts + `5.6 GiB` MTP; `8× B70` resident, `4× B70 + 128 GB` zero-NVMe, or `2× B70 + 64 GB` 3-tier). `1M` native FP8 DSA KV = only `5.16 GiB` (Nano) / `7.73 GiB` (Flash).

## Step 2 — Quality vs size Pareto

1. Prefer held-out KL vs BF16 and Top-1 agreement on the same harness, slice, and calibration length over repo marketing.
2. Prefer coherent **`4K` calibration** (`-cc 4096`) for hybrid/sparse models (Qwen4 QSA turns sparse at `pos 2051`).
3. Avoid `2.0 bpw` outer MoE layers when `2.5 bpw` fits.
4. Measure `effective_bpw` with `tools/xe_census.py` after download — never conflate disk GiB, decoder GiB, and runtime VRAM.
5. Ignore greedy `temp=0` headlines; use real model-card sampling for speed and `--greedy` strictly for `ndiff = 0`.

## Step 3 — Hardware fit & `xe-serve doctor`

Run the host through the doctor first (checks GPUs, VRAM, PCIe link, CPU ISA/cores, RAM/cgroup, ZFS `recordsize`, and NVMe gen):

```bash
xe-serve doctor --model <model-dir> --models-dir <models-dir> --json
```

Read `recommendation.command` and `cpu_cold` (`policy`, `reason`, `format_support`). `--moe-cpu-cold auto` stays on PCIe BCS unless CPU rate beats BCS by `>= 1.25×` and the format supports CPU-cold.

| Hardware | RAM | Storage | Best first checks |
|---|---:|---:|---|
| B570 `10 GB` | `16–32 GB` | NVMe | Gemma-4 `12B` EXL3, Qwen4 `3.17`/`3.65` with offload |
| B580 `12 GB` | `16–32 GB` | NVMe | Qwen4 `EXL3-v3-12GB` or `3.17`/`3.65` (`--moe-host-gb 14` on `32 GB`) |
| Pro B50 `16 GB` | `32 GB` | NVMe | Qwen4 `EXL3-v3-16GB`, `3.65` (`host 14`), or `4.17` (`host 16`) |
| Pro B60 `24 GB` | `32–64 GB` | NVMe | Qwen4 `EXL3 4.17` / `v3-24GB` (100% resident), Qwen3.8 `27B` |
| Pro B65/B70 `32 GB` | `64–128 GB` | NVMe | Qwen4 `4.17`, `Qwen3.8-180B`, DeepSeek `2.5 bpw` + Engram, NemoChonk Nano (`host 40`) |
| `2× 32 GB` | `64–128 GB` | `500 GB` NVMe | NemoChonk Nano `--tp 2`, GLM-5.3 `2.5 bpw`, DeepSeek `2.5`/`2.9 bpw`, `Qwen3.8-180B --tp 2` |
| `2× B70 + 1× B580` (`76 GB`) | `64–128 GB` | NVMe | Unified `--pp auto --devices 0,1,2` **or** split fleet (`--devices 0,1` + `--devices 2`) |
| `4× / 8× 32 GB` | `128–256 GB` | `500+ GB` NVMe | NemoChonk Flash `422B` (`--pp auto`), DeepSeek `2.9 bpw` |
| SATA SSD only | any | SATA | Resident models only; cold NVMe misses are `6–14×` slower |

## High-value public checkpoints

- **DeepSeek-V4.1-Flash `1214`:** `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000` (`2.5 bpw`, `171.4 + 189 GiB` Engram, `3 bpw` DSpark) · `...-EXL3-v3-2.9bpw` (`199 + 189 GiB`, DSpark) · `joaosump/...-EXL3-2.25bpw` (`150 + 189 GiB`, **no `mtp.*`**).
- **Qwen4-35B-A3B EXL3 v3 all-in-one (`Mia-AiLab/...-EXL3-v3-*`):** `12GB` (`10.15 GiB`), `16GB` (`12.03 GiB`), `3.0bpw` (`13.90 GiB`), `3.5bpw` (`15.78 GiB`), `24GB` (`17.65 GiB`) — all bundle vision, MTP, and `9.84 GiB` `exl3_ngram_trellis` sidecars.
- **Mistral 5 / NemoChonk:** `NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL` (`58 GiB`) · `NemoChonk.2026.Flash.422BA24B.MXFP4-MiSTRAL` (`241 GiB`).

## Red flags

- Repo says `EXL3` with no `quantization_config.json`, `codebook: mcg|3inst`, or missing `.mul1` markers.
- `mtp_bits` declared without `mtp.*` tensors (or vice versa).
- Ambiguous DeepSeek `1214` vs `1017` provenance or missing Engram shards.
- NemoChonk repo missing `params.json` or failing `src/nemochonk_config.hpp` fields.
- Disk size quoted without Engram/PLE sidecars, or quality claims with no harness/calibration/sampling details.
