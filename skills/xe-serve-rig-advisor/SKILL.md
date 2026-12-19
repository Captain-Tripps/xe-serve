---
name: xe-serve-rig-advisor
description: Universal hardware-to-model-and-flag advisor for xe-serve on Linux Intel Arc Battlemage GPUs (B570, B580, Pro B50, Pro B60, Pro B65, Pro B65 Super, Pro B70; 1x..8x and heterogeneous mixes like 2x B70 + 1x B580). Use whenever recommending a model, quant, parallelism mode (--tp 2, --pp auto, --ep 2, split fleet), --moe-host-gb, --kv-quant, --max-seq, or speculative flags.
---

# xe-serve Universal Rig Advisor

Follow these four steps in order when recommending a model, quantization tier, parallelism mode, or `xe-serve serve` launch command for any Intel Arc Battlemage machine.

## Step 1 — Collect 4 Hardware Inputs (+ Display Check)

Run `xe-serve doctor --model <dir> --models-dir <models-dir>` (add `--json` for structured output) or gather:

1. **GPU(s) & VRAM:** `10 GB` B570 (`380 GB/s`) · `12 GB` B580 (`456 GB/s`) · `16 GB` Pro B50 (`224 GB/s`, 70W LP) · `24 GB` Pro B60 (`456 GB/s`) · `32 GB` Pro B65 / B65 Super / B70 (`608 GB/s`). Note card count (`1×..8×`), mixed VRAMs, PCIe link width/gen (e.g. PCIe4 `x4`), and root-complex sharing.
2. **Host RAM:** `16 / 32 / 48 / 64 / 96 / 128 / 256+` GB.
3. **CPU Class:** `4–6c` desktop · `8c` (e.g. X3D) · `16–64c` workstation/server (EPYC / Threadripper).
4. **Storage:** SATA SSD (`~0.5 GB/s`) · Gen3 NVMe (`~2.4 GB/s`) · Gen4 NVMe (`~6.5 GB/s`) · Gen5 NVMe (`~12+ GB/s`).
5. **Display attached? (`#29`):** a desktop compositor on the inference Arc GPU can cut decode nearly in half. Always recommend moving monitors to the iGPU.

Before pulling large Hugging Face shards, run:

```bash
python3 tools/xe_check_hf_quant.py <hf_repo> --vram-gb <vram> --gpus <N> --ram-gb <ram> --disk-gb <disk>
```

## Step 2 — Hard Safety Formulas (Never OOM)

```text
moe_host_gb_max = min(model_missing_gb, floor(host_ram_gb - max(12, host_ram_gb * 0.22)))
```

| Host RAM | Hard `--moe-host-gb` Ceiling | Recommended Pairing |
|---|---:|---|
| **16 GB** | **`<= 4`** | `LM4` (`9.54 GiB`) NVMe PLE + `--prefix-cache-mb 1024 --prefix-cache-nvme-dir <dir>` |
| **32 GB** | **`<= 14–16`** | `14` for Qwen4 `EXL3 3.65`/`3.17`/`XeBit4.3`; `16` for `EXL3 4.17` full mirror on Pro B50 |
| **48 GB** | **`<= 32`** | `16` for Qwen4; `28–32` for `Qwen3.8-180B` |
| **64 GB** | **NEVER `> 44`** | **`42`** DeepSeek-V4.1 headless (`36–40` desktop) · **`44`** GLM-5.3 headless (`40` desktop) |
| **96 GB** | **`<= 72`** | `60` GLM-5.3 (100% VRAM+RAM) · `68–72` DeepSeek-V4.1 |
| **128 GB** | **`<= 96`** | `60` GLM-5.3 · `96` DeepSeek-V4.1 / NemoChonk Flash on `4× B70` |
| **256+ GB** | **`<= 112–208`** | Cap at `model_missing_gb`; use `--ulimit memlock=-1:-1` in Docker |

- **Pinned-slab rule:** never let a single `alloc_imported_host()` slab exceed `4 GiB` (`DEVICE_LOST` on `xe`). Keep `RLIMIT_MEMLOCK` unlocked in Docker.
- **Context default:** never lowball `--max-seq` to `128K` when VRAM fits more (up to `1,048,576` on Qwen4/NemoChonk, `131,072` on DeepSeek/GLM, `262,144` on `180B`).
- **CPU-cold rule (ALWAYS opt-in):** `--moe-cpu-cold` / `XE_*_CPU_COLD` is **OFF by default** on every engine. Keep off on `4–8c` dual-channel desktops and VRAM-rich `4×`/`8×` rigs; opt in only on fast AVX2+FMA / many-channel EPYC/Threadripper hosts when 3-tier RAM-bound.
- **Thinking budget:** cap runaway reasoning with `--thinking-token-budget <N>` and `--thinking-budget-message default|<text>|none`.

## Step 3 — Heterogeneous Multi-GPU Topology Picker (e.g. `2× B70 + 1× B580`, `76 GB`)

On mixed-card rigs where one card sits on narrower PCIe (e.g. PCIe4 `x4`), choose between two supported patterns instead of forcing `--tp 3`:

| Pattern | Command Pattern | Why it wins |
|---|---|---|
| **Unified `76 GB` `--pp auto`** | `--pp auto --devices 0,1,2 --max-seq 131072` | `--pp` transfers only **`~8–16 KiB/tok`** across stage boundaries, avoiding PCIe4 `x4` TP collective stalls; VRAM + bandwidth + endpoint-weighted cuts automatically balance the B580 stage while stronger cards anchor endpoints. |
| **Dual-server split fleet** | Server A: `--devices 0,1 --port 8000` (`2× B70`, `64 GB`)<br>Server B: `--devices 2 --port 8001` (`1× B580`, `12 GB`) | Serves a giant model (`NemoChonk Nano 95B --tp 2`, `DeepSeek-V4.1`, `GLM-5.3`, or `Qwen3.8-180B --tp 2`) on `2× B70` alongside a fast resident coding/utility model (`Qwen4-35B-A3B EXL3 3.65` or `Gemma-4 12B`) on the `B580` with zero cross-GPU contention. |

## Step 4 — Model × Rig Decision Matrix (All 9 Families)

### Mistral 5 / NemoChonk (`Nano 95B-A7B` `58 GiB` & `Flash 422B-A24B` `241 GiB` MXFP4)
- **Nano `95B`:** `2× B70` **`--tp 2`** (100% resident, `166–172 tok/s` MTP-K3, `6,700 tok/s` 4K prefill) · `3×–4×` GPUs **`--pp auto --devices all`** · `1× B70` **`--moe-host-gb 40`**.
- **Flash `422B`:** `8× B70` **`--pp auto --devices all`** (`~100%` VRAM) · `4× B70` + `128 GB` RAM **`--pp auto --devices all --moe-host-gb 96`** · `2× B70` + `64 GB` RAM + Gen4/Gen5 NVMe **`--tp 2 --moe-host-gb 42 --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp`**.

```bash
xe-serve serve --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
  --tp 2 --mtp-k 3 --max-seq 262144 --port 8000
xe-serve serve --model ~/models/NemoChonk.2026.Flash.422BA24B.MXFP4-MiSTRAL \
  --pp auto --devices all --moe-host-gb 96 --mtp-k 3 --max-seq 131072 --port 8000
```

### DeepSeek-V4.1-Flash (`748B 1017` / `763B 1214` EXL3 `2.5 bpw` + matching FP8 Engram)
- **Always match `--engram-dir`** (`1214`↔`1214`, `1017`↔`1017`). Keep Engram on NVMe. Use **`--dspark 5`** when `mtp.*` exists (**never `10` on `64 GB` RAM**). Keep `--yoco-prefill-keep auto` and `--prefix-cache` ON.
- **`2× B70` + `64 GB` RAM:** **`--pp auto`** wins decode (`33.06 tok/s` peak warm, `0.58 s` TTFT, `4,930` VRAM slots); **`--ep 2`** splits `192` experts/rank (`15.92 tok/s` @ `40K`). SATA SSDs: use `--dspark 0` on cold prompts or run resident Qwen4.

```bash
xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
  --pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 \
  --yoco-prefill-keep auto --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 \
  --compact-threshold 0.85 --port 8000
```

### GLM-5.3-Flash (`318B` EXL3 `2.5 bpw` + Layer-45 MTP)
- Needs **`2× 32 GB` GPUs** + `>= 64 GB` RAM (`~99 GiB` total). On `64 GB` RAM (`--moe-host-gb 44` headless / `40` desktop): **`--pp auto`** wins decode (`22.50 tok/s` `Code-postL`, `0` repeat NVMe); **`--ep 2`** wins `16K–32K` prefill (`1,230–1,283 tok/s`). On `128+ GB` RAM raise `--moe-host-gb 60`.
- Always use **`--mtp-k 2`** (`+16.3%` over `K=3` on offload) and keep `XE_GLM5_MTP_CONF=0.0` at `T=1.0`.

```bash
xe-serve serve --model ~/models/GLM-5.3-Flash-EXL3-2.5 --pp auto --devices all \
  --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072 --port 8000
```

### Qwen4-35B-A3B (`EXL3 3.17 / 3.65 / 4.17` & XeBit `4.3–8.6`)
- **PLE (`0` extra VRAM):** `ngram_lm4_row128.bin` (`9.54 GiB`) on `16 GB` RAM or `32 GB` RAM + MoE offload; `ngram_int8_row128.bin` (`19.37 GiB`) on resident `32–48 GB` & `64+ GB` RAM; `ngram_bf16.bin` (`38.15 GiB`) lossless optional.
- **Drafter:** `10–16 GB` cards → **`1207` MTP `--mtp-k 2`** (native B580: add `XE_HC_G32=0` for `~5%` faster MTP); `24–32 GB` & `2× TP=2` → **Glimpse v1** / **DFlash-2 `--dflash --dflash-k 7`** (`298.2` `1× B70`, `374.9` Glimpse `2× B70`).
- **`1M` single-card (`1× B65/B70`):** `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1`. High concurrency (`C=16..32`): `XE_GDN_SSTATE=bf16 --max-concurrent 16 --kv-quant int8`.

```bash
# 1x B580 (12 GB) + 32 GB RAM (use --moe-host-gb 4 + max-seq 32768 + NVMe prefix dir on 16 GB RAM)
XE_HC_G32=0 xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --mtp-weights $MTP --mtp-k 2 \
  --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision --port 8000

# 1x Pro B50 (16 GB) + 32 GB RAM (EXL3 4.17 needs --moe-host-gb 16; 3.65/3.17 uses 14)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 16 --mtp-weights $MTP --mtp-k 2 \
  --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision --port 8000

# 1x Pro B60 (24 GB) — 100% resident
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-weights $MTP --mtp-k 3 --prefill-layer-slice 2 \
  --kv-quant int8 --max-seq 131072 --prefix-cache --port 8000

# 1x Pro B65 / B70 (32 GB) — daily driver
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 \
  --prefill-layer-slice 2 --prefix-cache --port 8000

# 2x Pro B50 / B60 / B70 (TP=2, 1M context)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --kv-quant int8 --max-seq 1048576 --prefix-cache --port 8000
```

### Remaining 5 Families

| Family | Best Rig | Copy-Paste Command | Key Notes |
|---|---|---|---|
| **Qwen3.8-Flash-Next `180B`** (`qwen4_exp`) | `2× B70` (`--tp 2` or `--pp auto`) or `1× B70` (`64 GB` RAM) | `xe-serve serve --model <dir> --tp 2 --prefix-cache --max-seq 262144 --no-vision --port 8000` *(or `--pp auto --devices all`; `1× B70`: `--moe-cache-slots auto --moe-host-gb 28`)* | Supports both `--tp 2` (symmetric fast GPUs) and `--pp auto`; `1× B70` `256K` `k8v4`. |
| **Qwen3.8 `27B`** (EXL3 / Hybrid) | `1× B60/B65/B70` | `xe-serve serve --model <dir> --exl3-prefill-dtype auto --kv-quant int8 --prefix-cache --max-seq 131072 --port 8000` | INT8 L2-Strip auto (`2,561` prefill / `28.99` decode at `4K` `1× B70`). |
| **Gemma-4 `E2B/E4B/12B/26B/31B`** | `10–32 GB` (`12B` EXL3 fits `B570`!) | `xe-serve serve --model <dir> --dflash <drafter> --dflash-k 4 --kv-dtype bf16-shared --max-seq 32768 --port 8000` *(or `26B-A4B`: `--mtp-model <assistant> --mtp-k 3`; omit drafter for default Tier-2 COW prefix cache)* | Exact FP16 L2-Strip auto on `12B`; standalone (no drafter) enables Tier-2 COW prefix cache (`--prefix-cache` with drafter fails closed). |
| **NemotronH `30B-A3B`** | `1× B70` (`32 GB`) | `xe-serve serve --model <dir> --port 8000` *(with DFlash: `--dflash <drafter> --dflash-k 7`, no `--prefix-cache`)* | Single GPU, single sequence; plain `serve` enables default-ON `~46.8 MiB` SSM `LineagePrefixCache` (`--prefix-cache` is refused with `--dflash`; use `--dflash` only above `~25%` acceptance). |
| **Llama-3.1/3.3 (`8B`+) & Inkling-2** | `10–32 GB` | `C=1`: `xe-serve serve --model <dir> --exl3-prefill-dtype auto --kv-quant int8 --prefix-cache --max-seq 131072 --port 8000` *(Inkling-2 `C=1`: `--dspark 5 --max-seq 32768`)* · Multi-slot: `xe-serve serve --model <dir> --max-concurrent 4 --port 8000` | Multi-slot `--max-concurrent 2..32` (`Llama`) / `2..16` (`Inkling-2`) runs `DenseBatchScheduler` in `serve` mode (**omit** `--prefix-cache`, `--dspark`, `--suffix-draft`, and `--log-requests`, which fail closed with dense batching). |

## Step 5 — Verify Before Recommending

1. **Real model-card sampling only** (never `--greedy` `tok/s` as a headline speed).
2. **Honest provenance:** label `--vram-cap` runs explicitly `VRAM-cap sim on B70`.
3. **Display warning (`#29`)** for desktop users.
4. **Zero fabricated flags/env vars:** verify against `docs/CLI-REFERENCE.md` and `src/` (`--tp > 1` excludes `--pp > 1`, `--ep 2`, `--moe-cache-slots`; `--dflash` excludes `--mtp-k > 0`).
5. **Respect safety caps:** `--moe-host-gb` formula, SATA SSD caveat, `ndiff = 0` parity, and `--prefix-cache` always ON.
