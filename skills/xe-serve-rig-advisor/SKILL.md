---
name: xe-serve-rig-advisor
description: Universal hardware-to-model-and-flag advisor for xe-serve on Linux Intel Arc Battlemage GPUs (B570, B580, Pro B50, Pro B60, Pro B65, Pro B65 Super, Pro B70; 1x, 2x, 4x, 8x). Use whenever a user or AI agent asks which model, quant, parallelism mode (--tp 2, --pp auto, --ep 2), --moe-host-gb, --kv-quant, --max-seq, speculative flags, or CPU/NVMe settings to run on a specific GPU x RAM x CPU x storage rig.
---

# xe-serve Universal Rig Advisor

Follow these four steps in order whenever recommending a model, quantization, parallelism mode, or `xe-serve serve` launch command for any Intel Arc Battlemage machine.

## Step 1 — Collect 4 Hardware Inputs (+ Display Check)

Ask for (or detect via `xe-serve doctor --model <dir> --json`) these four inputs before picking a recipe:

1. **GPU(s) & VRAM:**
   - `10 GB` Arc B570 (`380 GB/s`) · `12 GB` Arc B580 (`456 GB/s`) · `16 GB` Arc Pro B50 (`224 GB/s`, 70W LP) · `24 GB` Arc Pro B60 (`456 GB/s`) · `32 GB` Arc Pro B65 / B65 Super / B70 (`608 GB/s`)
   - Topology: `1×`, `2×`, `4×`, or `8×` cards (note whether cards share a PCIe root complex or sit on separate sockets).
2. **Host RAM:** `16` / `32` / `48` / `64` / `96` / `128` / `256+` GB.
3. **CPU Class:** `4–6 core` desktop · `8-core` (e.g. X3D) · `16–64-core` workstation/server (EPYC / Threadripper).
4. **Storage:** `SATA SSD` (`~0.5 GB/s`) · `Gen3 NVMe` (`~2.4 GB/s`) · `Gen4 NVMe` (`~6.5 GB/s`) · `Gen5 NVMe` (`~12+ GB/s`).
5. **Display attached? (Issue `#29`):** If a desktop compositor runs on the inference Arc GPU, decode throughput can drop nearly in half (`107.8 → 75.5 tok/s` on `1× B70`, `v0.7.1`). Always recommend moving monitors to the iGPU when possible.

**First-step verification command (always suggest this on a new rig):**
```bash
xe-serve doctor --model <model-dir> --models-dir <models-dir>
```
`xe-serve doctor` audits DRM binding, `/dev/dri/renderD*` permissions, connected displays, PCIe link speed/width, Resizable BAR, `RLIMIT_MEMLOCK`, `vm.max_map_count`, host RAM/bandwidth, CPU ISA/cores, NVMe link generation, `O_DIRECT`, and the kernel pack, and outputs a ready-to-run `recommendation.command` (add `--json` for structured output). Before downloading large HF checkpoints, also verify compatibility with:
```bash
python3 tools/xe_check_hf_quant.py <hf_repo> --vram-gb <vram> --gpus <N> --ram-gb <ram> --disk-gb <disk>
```

---

## Step 2 — Hard Safety Formulas (NEVER OOM!)

### 1. `--moe-host-gb` Formula
Never guess `--moe-host-gb`. Compute the hard ceiling from host RAM:

```text
moe_host_gb_max = min(model_missing_gb, floor(host_ram_gb - max(12, host_ram_gb * 0.22)))
```

| Host RAM | Usable OS RAM | Hard `--moe-host-gb` Ceiling | Recommended Settings |
|---|---:|---:|---|
| **16 GB** | `~15 GiB` | **`<= 4`** | `--moe-host-gb 4` + `LM4` (`9.54 GiB`) NVMe PLE + `--prefix-cache-mb 1024 --prefix-cache-nvme-dir <nvme_dir>` |
| **32 GB** | `~30 GiB` | **`<= 14–16`** | `14` for Qwen4 `EXL3 3.65`/`3.17`/`XeBit4.3`; `16` for Qwen4 `EXL3 4.17` full mirror on Pro B50 |
| **48 GB** | `~45 GiB` | **`<= 32`** | `16` for Qwen4 (full mirror); `28–32` for `180B` Flash-Next |
| **64 GB** | `~60.7 GiB` | **NEVER `> 44`** | **`42`** for DeepSeek-V4.1-Flash headless (`36–40` desktop) · **`44`** for GLM-5.3-Flash headless (`40` desktop) |
| **96 GB** | `~92 GiB` | **`<= 72`** | `60` for GLM-5.3-Flash (100% VRAM+RAM fit) · `68–72` for DeepSeek-V4.1-Flash |
| **128 GB** | `~124 GiB` | **`<= 96`** | `60` for GLM-5.3-Flash (100% fit) · `96` for DeepSeek-V4.1-Flash |
| **256+ GB** | `~250 GiB` | **`<= 112–208`** | Cap at `model_missing_gb` (`96–112` covers DeepSeek `2.5 bpw` on `2× B70`; `208` for `4× B70` / `2.9 bpw`) |

### 2. Level-Zero `alloc_imported_host` Cliff (`> 4 GiB`)
Level-Zero pins host-tier pages via `zexDriverImportExternalPointer` (`L0Runtime::alloc_imported_host`) for zero-copy GPU DMA. Over-allocating `--moe-host-gb` or hitting restrictive `RLIMIT_MEMLOCK` limits causes `alloc_imported_host` failures, silent fallback, or Linux OOM kills (especially across multi-GiB pinned slabs when `> 4 GiB` single-region limits or OS reserve pressure apply). Always run `xe-serve doctor --model <dir>` first, keep `--ulimit memlock=-1:-1` in Docker, and obey the `--moe-host-gb` table above.

### 3. Context Window Default Rule
**Never lowball `--max-seq` to `128K` when GPU VRAM fits more.** Default to the largest practical context window up to `max_position_embeddings` (`1,048,576` on Qwen4 and Muse Glimmer 1.5, `131,072` on DeepSeek-V4.1-Flash / GLM-5.3-Flash, `262,144` on Qwen3.8-Flash-Next `180B`).

### 4. `--moe-cpu-cold` / `XE_*_CPU_COLD` Rule (ALWAYS Opt-In — Never Default!)
- **Always map hardware first (`xe-serve doctor --model <dir>`):** Never enable CPU-cold / AVX2 offload by default. Keep GPU+BCS default (`0`) on `4×`/`8×` VRAM-rich rigs and non-AVX2/low-bandwidth CPUs.
- **Muse Glimmer 1.5 (`30B` Dense):** Dense checkpoint (`~14.1 GiB` INT4 / `~16 GiB` NVFP4 / `~56 GiB` BF16) with **no MoE offload** — CPU-cold stays **OFF**.
- **DeepSeek-V4.1 / GLM-5.3:** Keep off (`0`) on `4–8 core` dual-channel desktop CPUs (`~37 GB/s` DDR4 shared with NVMe); probe `XE_DSV41_CPU_COLD=2` / `XE_GLM5_CPU_COLD=2` or `--moe-cpu-cold auto` on `16–64 core` 4–8 channel EPYC/Threadripper hosts (`80–300+ GB/s`).
- **Mistral 5 / NemoChonk (`Flash 422B` / `1×`-GPU `Nano 95B`):** `XE_MOE_CPU_COLD` is **OFF by default**. On `2× B70` + `64 GB` RAM with a fast AVX2+FMA desktop/workstation CPU when 3-tier RAM-bound, users may opt in via `XE_MOE_CPU_COLD=1` (defaults to physical cores / `tp_size`, override with `XE_MOE_CPU_THREADS=N`; auto-detects AVX2+FMA at runtime with scalar fallback).

### 5. Thinking-Budget & Reasoning Control (All Reasoning Families)
- Cap runaway reasoning with `--thinking-token-budget <N>` (e.g. `2048` or `4096`) and customize the injected wrap-up cue via `--thinking-budget-message <text|default|none>` (or per-request JSON `thinking_token_budget` / `thinking_budget_message`). Works across Qwen4, DeepSeek-V4.1, GLM-5.3, Gemma-4, Mistral 5 / NemoChonk (`[THINK]`/`[/THINK]`), and Muse Glimmer 1.5 (`reasoning_effort`: `low|medium|high|xhigh`).

---

## Step 3 — Complete Model × Rig Decision Matrix (All 10 Families)

### 0a. Meta Muse Glimmer 1.5 (`30B` Dense `INT4` QAT `W4A8` + Native 50L Vision / `EXL3 mul1` / `NVFP4` / `BF16` + `DFlash-2`)
- **Run `xe-serve doctor --model <dir>` first.** Muse Glimmer 1.5 is a **dense model** (no MoE offload — CPU-cold stays **OFF**).
- **Checkpoints & footprints:** `Muse-Glimmer-1.5-30B-INT4` (`13.38 GiB` LLM + `1.57 GiB` 50L Vision; optional `DFlash-2` assistant `1.44 GiB` — **recommended default**), `SharkQuant/Muse-Glimmer-1.5-30B-EXL3-5.0bpw` (`20.89 GiB` LLM + `1.88 GiB` EXL3 assistant; `*.trellis` vision auto-disables cleanly), `Muse-Glimmer-1.5-30B-NVFP4` (`~16 GiB`), `Muse-Glimmer-1.5-30B` BF16 (`~56 GiB` LLM).
- **Compact KV math (`1M` single-card capable):** Only **13 global NoPE layers** (`2` KV heads × `128` head_dim; `39` SWA-2048 layers = fixed `~40 MiB`). Global KV = **`~13.0 GiB` BF16 / `~4.3 GiB` Q4 (`--kv-quant int4`) at `1M`** (`19.15 GiB` total w/ `DFlash-2` on `1× B70`, `11 GiB` free!), and **`~0.53 GiB` Q4 at `64K` / `~1.29 GiB` Q4 at `256K`**.
- **Verified live (`1×` & `2× Arc Pro B70`, `T=1.0, P=0.95, K=64` real sampling, exact `W4A8`, 50L Vision ON, `ndiff = 0`):**
  - **`1× Pro B70` (`--kv-quant int4 --dflash-k 11`):** prefill **`2,810.8`** (`4K`) → **`2,502.4`** (`16K`) → **`2,193.9`** (`32K`) → **`1,760.8`** (`64K`) → **`1,202.2`** (`128K`) → **`724.9 tok/s`** (`256K`); serial **`35.58`** short (`33.92 → 24.21` across `4K–128K`, **`91.2–94.2%` MBU**); `DFlash-2 K=11` **`58.5–137.5 tok/s`** (`114.31` @ `32K`, `94.83` @ `64K`, `59.60` @ `128K`, `36.25` @ `256K`).
  - **`2× Pro B70 --tp 2` (`--kv-quant int4 --dflash-k 15`):** prefill **`3,771.6`** (`4K`) → **`3,501.1`** (`16K`) → **`3,223.6`** (`32K`) → **`2,769.1`** (`64K`) → **`2,122.3`** (`128K`) → **`1,381.8 tok/s`** (`256K`); serial **`58.43`** short (`55.16 → 35.27`); `DFlash-2 K=15` **`108.84`** (`4K`) · **`186.53`** (`32K`) · **`112.81`** (`128K`) · **`77.54 tok/s`** (`256K`); `--pp 2` prefill **`3,834.2 tok/s`** (`16K`) / **`2,922.8 tok/s`** (`64K`).

```bash
# 1x Arc Pro B50 (16 GB) — 100% VRAM resident INT4 LLM (no vision, no DFlash-2)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --kv-quant int4 --max-seq 65536 --no-vision --prefix-cache --port 8000

# 1x Arc Pro B60 (24 GB) — 100% resident + DFlash-2 K=15
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --kv-quant int4 --max-seq 262144 --prefix-cache --port 8000

# 1x Arc Pro B65 / B65 Super / B70 (32 GB) — 100% resident + DFlash-2 K=15 (raise --max-seq 1048576 for 1M single-card)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --kv-quant int4 --max-seq 262144 --prefix-cache --port 8000

# 2x Arc B580 (24 GB) / 2x Pro B50 (32 GB) / 2x Pro B60 (48 GB) / 2x Pro B70 (64 GB) — TP=2 + DFlash-2 + 1M ctx
# (On 2x B580 / 2x Pro B50, add --kv-quant int4 so 1M KV stays ~3.9 GiB)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --tp 2 --dflash ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --max-seq 1048576 --prefix-cache --port 8000

# 4x / 8x GPUs — multi-GPU PP + 1M ctx (also fits ~56 GiB BF16 on 2x B70 / 4x+ GPUs)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --pp auto --devices all --max-seq 1048576 --prefix-cache --port 8000
```

---

### 0b. Mistral 5 / NemoChonk (`Nano 95B-A7B` & `Flash 422B-A24B` MXFP4)
- **Always map hardware first (`xe-serve doctor --model <dir>`):** Never enable `XE_MOE_CPU_COLD=1` by default — keep GPU+BCS default on `4×`/`8×` VRAM-rich rigs and non-AVX2/low-bandwidth CPUs, and opt in only when 3-tier RAM-bound on a fast AVX2+FMA desktop/workstation CPU.
- **Parallelism scaling (`1×` → `8×+` GPUs):**
  - **Nano `95B-A7B` (`58 GiB`):** `2× B70` uses **`--tp 2`** (100% VRAM resident, `1,216 GB/s`, **`6,700 tok/s`** 4K prefill, **`166–172 tok/s`** real-sampling Depth-3 MTP decode, `ndiff = 0`). `3×`/`4×` GPUs (e.g. `4× B60` `96 GB`) use **`--pp auto --devices all`** (100% VRAM resident with N-stage wave-pipelined prefill + GPU-Direct P2P chain). `1× B70` uses 3-tier VRAM + RAM (`--moe-host-gb 40`).
  - **Flash `422B-A24B` (`241 GiB`):**
    - **`8× B70` (`256 GB` VRAM):** `--pp auto --devices all --mtp-k 3 --max-seq 262144` (~100% VRAM resident, 8-stage wave-pipelined prefill + GPU-Direct P2P chain, zero NVMe).
    - **`4× B70` (`128 GB` VRAM + `128+ GB` RAM):** `--pp auto --devices all --moe-host-gb 96 --mtp-k 3 --max-seq 131072` (4-stage wave-pipelined PP + P2P chain, 100% VRAM+RAM fit).
    - **`2× B70` (`64 GB` VRAM + `64 GB` RAM + Gen4/Gen5 NVMe):** `--tp 2 --moe-host-gb 42 --mtp-k 3 --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp --max-seq 65536` (1-sweep Wide Prefill + warm `.nchp` + adaptive Depth-3 MTP; opt-in `XE_MOE_CPU_COLD=1` on fast AVX2+FMA CPUs).

```bash
# Nano 95B on 2x Arc Pro B70 (100% VRAM resident, TP=2, built-in Depth-3 MTP)
xe-serve serve --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
  --tp 2 --mtp-k 3 --max-seq 262144 --port 8000

# Nano 95B on 4x Arc Pro B60 / B70 (100% VRAM resident, N-stage wave PP + P2P)
xe-serve serve --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
  --pp auto --devices all --mtp-k 3 --max-seq 262144 --port 8000

# Flash 422B on 8x Arc Pro B70 (256 GB VRAM, N-stage wave PP + P2P chain)
xe-serve serve --model ~/models/NemoChonk.2026.Flash.422BA24B.MXFP4-MiSTRAL \
  --pp auto --devices all --mtp-k 3 --max-seq 262144 --port 8000

# Flash 422B on 4x Arc Pro B70 + 128 GB RAM (4-stage wave PP + P2P, 0 NVMe)
xe-serve serve --model ~/models/NemoChonk.2026.Flash.422BA24B.MXFP4-MiSTRAL \
  --pp auto --devices all --moe-host-gb 96 --mtp-k 3 \
  --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp --max-seq 131072 --port 8000

# Flash 422B on 2x Arc Pro B70 + 64 GB RAM + Gen4/Gen5 NVMe (prepend XE_MOE_CPU_COLD=1 to opt in on AVX2+FMA CPUs)
xe-serve serve --model ~/models/NemoChonk.2026.Flash.422BA24B.MXFP4-MiSTRAL \
  --tp 2 --moe-host-gb 42 --mtp-k 3 \
  --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp --max-seq 65536 --port 8000
```

---

### 1. DeepSeek-V4.1-Flash (`748B` `1017` & `763B` `1214` EXL3 `2.5 bpw` + External FP8 Engram)
- **Parallelism rule (`--pp auto` vs `--ep 2`):**
  - **`--pp auto --devices all`** (default for `2×`–`4×` 32 GB GPUs): splits layers across GPUs with an automatic 54/46 Stage-0/Stage-1 entropy-aware host RAM split (`XE_DSV41_HOST_S0_SHARE`, default `0.54`) plus mmap host-gather embeddings (`XE_EMBED_HOST=1` default, `+118` Stage-0 VRAM expert slots). Best default for `64 GB` RAM decode.
  - **`--ep 2 --devices all`** (exact 2-GPU Expert Parallelism): splits `384` routed experts `192`/rank (`e % 2 == rank`) with replicated dense/attention/shared/Engram and 50/50 host split; excludes `--pp > 1`.
- **Mandatory rules:**
  - Always pass matching `--engram-dir <engram_dir>` (`1214` with `1214`, `1017` with `1017` — never mix). Keep Engram on NVMe.
  - **`--dspark 5`** is the optimal speculative depth when the checkpoint bundles `mtp.*` (omit `--dspark` if `mtp.*` is absent). Although `--dspark 0..15` supports chained multi-block drafting on 100%-resident / `128–256 GB` RAM rigs, **NEVER use `--dspark 10` on `64 GB` RAM offload** — rejected drafts pull extra cold experts over NVMe and hurt throughput.
  - **`--yoco-prefill-keep auto`** enables exact bounded decoder SWA replay (`128` tail) for long prompts.
  - **Defaults already ON (100% bit-exact `ndiff = 0`):** `XE_DSV41_COLD_URING=1` (raw `io_uring` cold NVMe reads with automatic `pread` fallback), `XE_DSV41_PRE_COLD=1` (3-way `VRAM -> RAM -> Cold NVMe` split with non-blocking `io_uring` pre-submit + arrival-order per-expert BCS/repack pipelining), `XE_DSV41_PREFILL_STREAM=1` (zero-Belady prefill cold tail-streaming), and `XE_DSPARK_CONF=0.15` on offload.
  - **Opt-in CPU offload:** `XE_DSV41_CPU_COLD=1..8` (portable self-tuning AVX2 CPU-in-RAM offload; default `0` = off on 4–8 core dual-channel CPUs; start with `2` or `--moe-cpu-cold auto` on `>= 16`-core 4–8 channel EPYC/Threadripper hosts).
- **Verified `2× Arc Pro B70` (`64 GB` RAM, `T=1.0, P=0.95` real sampling, 100% bit-exact `ndiff = 0`):** **`33.06 tok/s`** peak decode (`27.8–33.06` sustained warm PP2, `84.4 ms/step`, `0.58 s` warm TTFT, `4,930` VRAM expert slots, `93.0%` VRAM / `99.22%` VRAM+RAM) · **`24.81–24.98 tok/s`** EP2 warm decode / **`15.92 tok/s`** EP2 at `40K` · **`1,183–1,271 tok/s`** `40K` PP2 prefill.

```bash
# 2x Arc Pro B70 (64 GB VRAM) + 64 GB RAM (headless; use --moe-host-gb 36 on desktop) + Gen4/Gen5 NVMe
xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
  --pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 \
  --yoco-prefill-keep auto --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 \
  --compact-threshold 0.85 --port 8000

# 2x Arc Pro B70 (64 GB VRAM) + 128 GB RAM (near-full VRAM+RAM residency)
xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
  --pp auto --devices all --moe-host-gb 96 --max-seq 131072 --dspark 5 \
  --yoco-prefill-keep auto --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 \
  --compact-threshold 0.85 --port 8000

# 2x Arc Pro B70 (64 GB VRAM) + 256 GB RAM (16-64c EPYC/Threadripper; pass --ulimit memlock=-1:-1 in Docker)
# Optional probe on 4-8 channel CPUs: prepend XE_DSV41_CPU_COLD=2 or pass --moe-cpu-cold auto
xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
  --pp auto --devices all --moe-host-gb 112 --max-seq 131072 --dspark 5 \
  --yoco-prefill-keep auto --prefix-cache --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 \
  --compact-threshold 0.85 --port 8000

# 1x Arc Pro B65 / B70 (32 GB VRAM) + 64 GB RAM (use --moe-host-gb 96 on 128 GB RAM)
xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
  --moe-host-gb 36 --max-seq 65536 --dspark 5 --yoco-prefill-keep auto --prefix-cache \
  --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85 --port 8000
```

*(SATA SSD note: on SATA SSDs, cold NVMe misses are `6–14×` slower; use `--dspark 0` on short cold prompts or run Qwen4-35B-A3B 100% resident in VRAM instead.)*

---

### 2. GLM-5.3-Flash (`318B` EXL3 `2.5 bpw` + EXL3 `3.0 bpw` Layer-45 MTP)
- **Hardware minimum:** Designed for **`2× 32 GB` GPUs (`2× Pro B65/B70`)** + `>= 64 GB` RAM (`~99 GiB` total weights). Single-GPU `1× B60` (`24 GB`) + `64 GB` RAM gives at most `~68 GiB` combined VRAM+RAM (below the `~99 GiB` footprint, forcing heavy NVMe streaming with no verified single-card recipe); recommend `Qwen4-35B-A3B` EXL3 `4.17` (`100%` resident) or `Qwen3.8-27B` on `1× B60` instead.
- **PP2 (`--pp auto`) vs EP2 (`--ep 2`) decision rule:**
  - **On `64 GB` RAM (`--moe-host-gb 44` headless / `40` desktop):**
    - **PP2 (`--pp auto --devices all`) wins decode:** **`22.50 tok/s`** `Code-postL` / **`17.90 tok/s`** `32K` / **`16.99 tok/s`** `16K` (real sampling, 100% VRAM+RAM fit, Compact Arena `-1.7 GiB` + `XE_EMBED_HOST=1` `+159` Stage-0 VRAM slots, `0` repeat NVMe reads).
    - **EP2 (`--ep 2 --devices all`) wins `16K–32K` prefill:** **`1,230–1,283 tok/s`** prefill and **`20.27 tok/s`** `Code-postL` decode (`144` routed experts/rank of `288`, 50/50 host split).
  - **On `128+ GB` RAM (`--moe-host-gb 60`):** **both PP2 and EP2 fit 100% in VRAM+RAM** (`0` repeat NVMe reads).
- **Speculative decoding rule:**
  - Use **`--mtp-k 2`** (layer-45 NextN block): **`--mtp-k 2` beats `--mtp-k 3` by `+16.3%`** under real sampling on PCIe offload (and stacks with default `XE_GLM5_SOLOSPEC=auto`).
  - **NEVER set `XE_GLM5_MTP_CONF=0.35` at `T=1.0`** — keep the default `0.0`!

```bash
# 2x Arc Pro B70 (64 GB VRAM) + 64 GB RAM — Decode Winner (PP2, 100% VRAM+RAM fit, 0 repeat NVMe)
xe-serve serve --model ~/models/GLM-5.3-Flash-EXL3-2.5 --pp auto --devices all \
  --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072 --port 8000

# 2x Arc Pro B70 (64 GB VRAM) + 64 GB RAM — 16K-32K Prefill Winner (EP2; on 128+ GB RAM raise --moe-host-gb 60)
xe-serve serve --model ~/models/GLM-5.3-Flash-EXL3-2.5 --ep 2 --devices all \
  --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072 --port 8000
```
*(If your repack stripped layer 45, extract the sidecar with `python3 tools/extract_glm5_mtp_sidecar.py --repo zai-org/GLM-5.3-Flash --out ~/models/glm5-mtp` and add `--mtp-weights ~/models/glm5-mtp`.)*

---

### 3. Qwen4-35B-A3B (`EXL3 3.17 / 3.65 / 4.17` & XeBit `4.3 / 4.9 / 6.1 / 8.6`)
- **PLE table (`0` extra VRAM):**
  - `16 GB` RAM, or `32 GB` RAM **when offloading MoE** (`10–16 GB` cards with `--moe-host-gb 14–16`): `ngram_lm4_row128.bin` (`9.54 GiB`) — keeps RAM under `~25 GiB` so zero NVMe expert reads occur.
  - `32 GB` RAM **when 100% resident** (`24–32 GB` cards, `--moe-host-gb 0`) or `48 GB` RAM: `ngram_int8_row128.bin` (`19.37 GiB`).
  - `64+ GB` RAM: `ngram_int8_row128.bin` (`19.37 GiB`) is the fast shipped default; `ngram_bf16.bin` (`38.15 GiB`, lossless, or `--ngram-residency nvme`) is optional when maximum PLE fidelity is desired.
- **Speculative drafter picker:**
  - `10–16 GB` cards (`B570`/`B580`/`Pro B50`): **`1207` MTP** (`--mtp-weights .../qwen4_mtp_1207_xebit4.safetensors --mtp-k 2`, only `11` cache slots / `~0.5 GiB`). On native **B580**, set **`XE_HC_G32=0`** to recover `~5%` MTP-K2 decode (`#148`, `#151`).
  - `24–32 GB` cards (`Pro B60`/`B65`/`B70`) & `2× TP=2`: **Glimpse v1** or **DFlash-2** (`--dflash --dflash-k 7`, `298.2 tok/s` on `1× B70`, `374.9 tok/s` Glimpse v1 on `2× B70`) or `1207` MTP `--mtp-k 3`.
- **Single-card `1M` context (`1× B65/B70`):** `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1`.
- **High concurrency (`C=16..32` on `1× B70`):** `XE_GDN_SSTATE=bf16` + `--max-concurrent 16 --kv-quant int8` (keep `XE_GDN_SSTATE=fp32` default on B580).

```bash
PLE=~/models/Qwen4-35B-A3B-PLE; MTP=$PLE/qwen4_mtp_1207_xebit4.safetensors

# 1x B570 / B580 (10-12 GB) + 16 GB RAM (3-tier NVMe spillover + Tier-3 prefix cache)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 4 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 32768 --no-vision \
  --prefix-cache-mb 1024 --prefix-cache-nvme-dir ~/.cache/xe-serve/prefix-nvme --port 8000

# 1x B580 (12 GB) + 32 GB RAM (add XE_HC_G32=0 for ~5% faster native B580 MTP; use exl3-3.17 for smallest)
XE_HC_G32=0 xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision --port 8000

# 1x Pro B50 (16 GB) + 16 GB RAM (3-tier NVMe spillover + LM4 PLE + Tier-3 NVMe prefix cache)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 4 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 32768 --no-vision \
  --prefix-cache --prefix-cache-mb 1024 --prefix-cache-nvme-dir ~/.cache/xe-serve/prefix-nvme --port 8000

# 1x Pro B50 (16 GB) + 32 GB RAM (LM4 PLE keeps host mirror + PLE <= 26 GiB; use ngram_int8 on 48+ GB RAM)
# EXL3 4.17 needs --moe-host-gb 16; exl3-3.65 / 3.17 uses --moe-host-gb 14
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 16 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --prefix-cache --no-vision --port 8000

# 1x Pro B60 (24 GB) + 32+ GB RAM (100% resident; or --dflash --dflash-k 7 --max-concurrent 2)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-weights $MTP --mtp-k 3 --prefill-layer-slice 2 \
  --kv-quant int8 --max-seq 131072 --prefix-cache --port 8000

# 1x Pro B65 / B65 Super / B70 (32 GB) — daily coding driver (or k8v4 + 1048576 for 1M single-card)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 \
  --prefill-layer-slice 2 --prefix-cache --port 8000

# 2x Pro B50 / B60 / B70 (TP=2; supports full 1M context)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --kv-quant int8 --max-seq 1048576 --prefix-cache --port 8000
```

---

### 4. All Other Supported Model Families

| Model Family | Best Rig | Exact Copy-Paste Command | Notes & Verified Real-Sampling Receipts |
|---|---|---|---|
| **Qwen3.8-Flash-Next `180B`** | `1× B70` (`64+ GB` RAM) or `2× B70` (`64+ GB` RAM) | `xe-serve serve --model <dir> --pp auto --devices all --prefix-cache --max-seq 262144 --no-vision --port 8000` *(on `1× B70`: replace `--pp auto --devices all` with `--moe-cache-slots auto --moe-host-gb 28`, which covers its `~28 GiB` missing experts without hitting the 64 GB ceiling)* | `2× B70`: `70.89` (`0K`) → `44.00` (`256K`) (`v0.7.0`); `1× B70`: `30.15 tok/s` at `2K`. |
| **Qwen3.8 `27B`** (EXL3 / Hybrid) | `1× B60` / `B65` / `B70` (`24–32 GB`) | `xe-serve serve --model <dir> --exl3-prefill-dtype auto --kv-quant int8 --prefix-cache --max-seq 131072 --port 8000` | `1× B70` (`v0.15.0`): `2,561` prefill / `28.99` decode at `4K` (INT8 L2-Strip auto). |
| **Gemma-4 `E4B` / `12B` / `26B-A4B` / `31B`** | `10–32 GB` (`12B` EXL3 `6.95 GiB` fits `1× B570`!) | `xe-serve serve --model <dir> --dflash <drafter> --dflash-k 4 --kv-dtype bf16-shared --prefix-cache --max-seq 32768 --port 8000` *(for `26B-A4B` on 10–12 GB: add `--moe-cache-slots auto`)* | `1× B70` (`v0.15.0`): `12B` EXL3 `56.82` decode / `2,423` prefill / `88.53` DFlash-4; `1× B580` (`#49`): `40.8 → 73.2` DFlash-4. Standalone enables Tier-2 COW prefix cache. |
| **NemotronH `30B-A3B`** | `1× B70` (`32 GB`, single-GPU CLI) | `xe-serve --model <dir> --chat "..." --dflash <drafter> --dflash-k 7` | Single GPU, single sequence. `1× B70` (`v0.15.0` EXL3): `7,972` prefill / `119.83` decode; `xebit4_mixed`: `117.0 → 183.0` DFlash-7. **Use `--dflash` only when acceptance `> 25%`.** |
| **Llama-3.1 / 3.3 (`8B`+)** | `10–32 GB` (`8B` fits any card) | `xe-serve serve --model <dir> --exl3-prefill-dtype auto --kv-quant int8 --prefix-cache --max-seq 131072 --port 8000` | `1× B70` (`v0.15.0`): `8B` EXL3 `4,734` prefill / `94.66` decode at `4K` (INT8 L2-Strip auto). |
| **Inkling-2** | `10–32 GB` | `xe-serve serve --model <dir> --dspark 5 --max-seq 32768 --port 8000` | Supports `--dspark 1..7` and `--suffix-draft` (`<= 13`); EXL3 verified on synthetic checkpoint. |

---

## Step 4 — "Verify Before Recommending" Guardrails

Before giving a recommendation to the user, verify every item below:

1. **Real model-card sampling ONLY:** NEVER quote `--greedy` (`temp=0`) `tok/s` as a headline speed. Use `--greedy` strictly for `ndiff = 0` correctness parity.
2. **Honest hardware provenance:** NEVER present a `--vram-cap` simulation on a B70 as a native B570, B580, Pro B50, or Pro B60 receipt. Always label simulated figures explicitly as `VRAM-cap sim on B70`.
3. **Display warning (`Issue #29`):** Always mention moving desktop displays off the inference Arc GPU when advising desktop users.
4. **Zero fabricated flags or env vars:** Every `--flag` and `XE_*` variable you output MUST exist in `docs/CLI-REFERENCE.md` (verified against `src/`). Do not invent flags or combine mutually exclusive modes (`--tp > 1` excludes `--pp > 1`, `--ep 2`, and `--moe-cache-slots`; `--ep 2` excludes `--pp > 1` and `--pp-split`; `--dflash` excludes `--mtp-k > 0`).
5. **Respect safety caps:** Double-check `--moe-host-gb` against the Step 2 formula (`<= 4` on 16 GB RAM, `<= 14–16` on 32 GB RAM, NEVER `> 44` on 64 GB RAM) and warn about SATA SSD penalties on giant MoE models.
6. **100% Bit-Exact Always (`ndiff = 0`) & Prefix Cache Always ON:** Every recommended mode and flag in `xe-serve` must preserve exact model weights and speculative parity (`ndiff = 0`), and keep `--prefix-cache` ON (default across DeepSeek-V4.1, GLM-5.3, Qwen4, Qwen3.5/3.8, Gemma-4, and Llama/Qwen3 — never pass `--no-prefix-cache` in user recipes).
