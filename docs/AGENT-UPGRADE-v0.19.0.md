# Agent Upgrade Guide — `xe-serve v0.19.0` (Preparation)

> **New 0-spill kernel pack required for `v0.19.0`:** builds new dual-SKU (`bmg_g21` + `bmg_g31`) `0 B`-spill modules and zero-FP64 `.spv` binaries across NemotronH batched Mamba-2, Qwen4 zero-copy paged KV & `C-RHT-2b` QSA, Muse Glimmer 1.5 paired EXL3 & L2 draft head, Pixtral XMX Vision + MXFP4 SWAR, Gemma-4 `D=512` split-K SLM attention, DeepSeek-V4.1 32-WG radix top-K, and GLM-5.3 VNNI MLA.
> Run `xe-serve update` (or `git pull --ff-only && ./install.sh --install-bin`, or `bash kernels/build_all.sh` locally with `ocloc`) once `v0.19.0` is tagged.

---

## What This Means for Your Hardware

Start with the built-in detector — it reads your single or multi-GPU Arc lineup (`B570 / B580 / Pro B50 / Pro B60 / Pro B65 / Pro B70`) plus host RAM and prints ready-to-run flags:

```bash
xe-serve doctor && xe-serve quickstart
```

| Your Rig | What you will actually see in `v0.19.0` |
|---|---|
| **`1× B570 / B580` (`10–12 GB`)** *(and `16 GB` RAM PCs)* | **`XEH1` warm profile** (`+86.9%` decode / `2.19×` prefill, `-83.8%` NVMe prefill reads on `11.2 GiB` `VRAM-cap sim on B70`; native B580 receipts welcome), **Gemma-4 `12B` `+13.4%` at `32K`**, universal `10/10` repetition & timeout guards, clean `SIGINT`/`SIGTERM` shutdown (`#266`), and zero `JsonGrammar` whitespace loops (`#297`). |
| **`2× B580` (`24 GB`)** | Every single-card fix above plus **`--tp 2` EXL3 `3.65`**, **Muse Glimmer 1.5 `30B` INT4 (`--no-vision`)**, and the NemotronH / Gemma-4 engine upgrades. |
| **`1× Pro B50` (`16 GB`)** | **`XEH1` warm profile** for `EXL3 4.17` (`--moe-host-gb 16`), **Gemma-4 `32K` `+13.4%`**, and **Muse Glimmer 1.5 `30B` INT4 (`64K` resident)** with automatic paired EXL3 verify (`+31.4%` on `1× B70` native). |
| **`1× & 2× Pro B60` (`24 / 48 GB`)** | `100%` resident Qwen4 + **`XE_KV_ZEROCOPY_PREFIX=1`** (`-3.10 GiB` KV VRAM for `C=2..8` swarms), **Muse Glimmer 1.5** paired verify (`+31.4%`) + XMX attention (`#256`) + `C=32` batching (`#260`/`#261`), and **NemoChonk `--tp 2`** `-0.6 GiB/GPU` (`#255`) + shared steps (`#247`). |
| **`1× Pro B65 / B70` (`32 GB`)** | **NemotronH `C=8`** `2.97×` tok/s (`365.5 tok/s`, `35.9×` TTFT) + DFlash SSM prefix cache (`10–16.4×` turn TTFT), **Qwen4 `C=8`** Zero-Copy KV (`-3.10 GiB`) + **`C-RHT-2b` `4M` index** (`7.53×` smaller), **Muse Glimmer 1.5** `161 tok/s` (`+31.4%` `K=11` / `+18.7%` stacked), **NemoChonk Vision** `1.93×`, **Gemma-4 `32K`** `+13.4%`, **DeepSeek-V4.1** `+9.7%` @ `49K`, plus Intel compute-runtime `26.44` (`+0.95 GiB` usable VRAM). |
| **`2× Pro B70` (`64 GB`)** | Everything above plus **`TP=2` fused EXL3 shared expert (`#314`)**, **NemoChonk `95B` `--tp 2`** (`#247`/`#255`) + Pixtral XMX Vision (`1.93×`), **DeepSeek-V4.1 & GLM-5.3 `PP2`/`EP2`** upgrades, and **`Qwen3.8-Flash-Next 180B`** (`--tp 2` / `--pp auto`) improvements. |

---

## 1. Real End-to-End Highlights (`1× Arc Pro B70`, Real Model-Card Sampling)

Every figure below uses **real model-card sampling** (`T=1.0, P=0.95`), `n=3` alternating AB/BA medians, and bit-exact greedy parity (`ndiff = 0`) — never greedy `temp=0` speed headlines or internal microbenchmark-only numbers.

| Model / Workload | Before (`v0.18.0`) | After (`v0.19.0`) | User-Facing Impact |
|---|---:|---:|---|
| **NemotronH / Cascade-3 `30B-A3B`** (`C=8`, `256` tok each) | `123.3 tok/s` · `7.31 s` TTFT | **`365.5 tok/s`** · **`0.20 s` TTFT** | **`2.97×` throughput · `35.9×` faster TTFT** (`0.00%` `C=1` regression, `0/4,096` diff) |
| **NemotronH / Cascade-3 `30B-A3B`** (`--dflash` `K=7`, `8K` multi-turn) | `1.45–1.52 s` TTFT / turn | **`0.09–0.15 s` TTFT / turn** | **`10.0×–16.4×` faster follow-ups** (`0/3,005` diff, identical acceptance) |
| **Qwen4-35B EXL3 `4.17`** (`11.2 GiB` B580 sim, `XEH1` + `PQ-TSR`) | `25.4 tok/s` dec · `16.1` prefill | **`47.5 tok/s`** dec · **`35.2`** prefill | **`+86.9%` decode (`1.87×`) · `2.19×` prefill** (`+0.00 GiB` VRAM, `-83.8%` NVMe prefill reads) |
| **Qwen4-35B EXL3 `4.17`** (`C=8` @ `43.2K` shared repo) | `3.62 GiB` KV · `0.39 s` wait | **`0.53 GiB` KV** · **`0.09 s` wait** | **`-3.10 GiB` VRAM (`6.88×` smaller KV) · `4.2×` faster start** (`279 → 301 tok/s`, `16/16` `ndiff=0`) |
| **Qwen4-35B EXL3 `4.17`** (`XeDraft-v2` `17 MiB` L2 head vs compact) | `99.6` prose · `99.0` code | **`161.6`** prose · **`142.6`** code | **`+62.2%` prose · `+44.0%` code** (`17 MiB` fits in `24 MiB` L2, `ndiff=0`) |
| **Muse Glimmer 1.5 `30B` EXL3** (Paired verify + corpus L2 map) | `68.9` (`K=11`) · `142.3` (`K=15`) | **`90.6`** (`K=11`) · **`161.1`** (`K=15`) | **`+31.4%` (`K=11`) · `+13.2%` (`K=15`)** (`+18.7%` stacked with corpus map, `97.5%` L2 hit) |
| **NemoChonk Nano `95B` MXFP4** (Pixtral XMX Vision + SWAR) | `0.95 s/img` · `2,696 tok/s` (`16K`) | **`0.49 s/img`** · **`2,928 tok/s`** | **`1.93×` faster Vision (VRAM) · `+8.6%` `16K` prefill** (`1.64×` Vision in RAM, `ndiff=0`) |
| **Gemma-4 `12B` XeBit4** (`32K` `bf16-shared` + `DFlash K=4`) | `56.21 tok/s` | **`63.76 tok/s`** | **`+13.43%` at `32K`** (`+0.00 GiB` VRAM, `ndiff=0`) |
| **DeepSeek-V4.1 `748B` EXL3** (`49.2K` prompt, `DSpark K=5`) | `7.82 tok/s` · `85.2 s` wait | **`8.58 tok/s`** · **`78.4 s` wait** | **`+9.7%` decode · `-6.8 s` prompt wait** (`+0.00 GiB` VRAM, `ndiff=0`) |
| **Qwen4-35B EXL3** (`C-RHT-2b` QSA `4M` context index) | `2.50 GiB` @ `4M` (`160 MiB` @ `256K`) | **`340 MiB`** @ `4M` (`21 MiB` @ `256K`) | **`7.53×` smaller context index** (`20/20` NIAH @ `131K`, `117.5 → 118.2 tok/s`) |
| **All 10 model families** (`xe_core` Phase 1 guards) | `1 / 10` families guarded | **`10 / 10` families guarded** | Zero-alloc `--repetition-guard` & `--max-generation-seconds` everywhere |

---

## 2. New Flags — Exactly When to Use Them (and When NOT To)

| Flag / Tool | Default | Turn ON when... | Keep OFF when... | Safe Rollback |
|---|---|---|---|---|
| **`--max-concurrent 2..8`** *(NemotronH / Cascade-3)* | `1` | Serving 2–8 concurrent users or agents (`2.97×` throughput, `35.9×` lower TTFT, `+1.84 GiB` VRAM for 8 slots). | Single-user local chat (keeps `18.26 GiB` footprint). | `--max-concurrent 1` |
| **NemotronH `--dflash` + SSM prefix cache** | **ON** | Multi-turn chats or shared system prompts with `--dflash` (`10×–16.4×` faster turn TTFT, `ndiff = 0`). | Never needed to disable unless debugging cold prefill. | `--no-prefix-cache` |
| **`XE_KV_ZEROCOPY_PREFIX=1`** *(Qwen4)* | `0` (opt-in) | Running **multi-agent swarms (`C=2..8`) sharing a long repo/system prompt** (`-3.10 GiB` KV VRAM at `43K`, `4.2×` faster start). | Single-user (`C=1`) sessions (no shared prefix to deduplicate). | `XE_KV_ZEROCOPY_PREFIX=0` |
| **`tools/xe_moe_profile_xeh1.py` + `--moe-hot-profile`** *(10–16 GB cards)* | Opt-in | Running `Qwen4-35B EXL3` on **`10–16 GB` cards (`B570`/`B580`/`Pro B50`)** or NVMe-offloaded MoEs (`+86.9%` decode, `2.19×` prefill, `-83.8%` NVMe reads). | 100%-resident 24–32 GB single-GPU runs (zero misses already). | Omit `--moe-hot-profile` |
| **`XE_QSA_INDEX=crht2b`** *(Qwen4)* | `bf16` (opt-in) | Pushing **`256K–4M` ultra-long context** on a single 32 GB card (`7.53×` smaller QSA index: `2.50 GiB → 340 MiB` at `4M`, `20/20` NIAH @ `131K`). | Short contexts (`<= 64K`) where the BF16 index is already `< 40 MiB`. | `XE_QSA_INDEX=bf16` |
| **`XE_DFLASH_L2_HEAD=1`** *(Qwen4)* / **`XE_MUSE_DFLASH_L2_HEAD=1`** *(Muse)* | `0` (opt-in) | Pairing with a **corpus-frequency vocabulary map** (`>= 92%` shortlist hit): `+44–62%` vs compact default on Qwen4, `+14–19%` stacked on Muse. | Without a corpus vocab map on cold prose (shortlist OOV drops acceptance). | `=0` |
| **`XE_GDN_SSTATE=bf16`** *(Qwen4 & Qwen3 hybrid)* | `fp32` | Serving high concurrency (`C=8..32`) on `24–32 GB` cards (halves GDN state memory `2×`, `0-ULP` fused core on Qwen3). | Native `B580` `15K–66K` single-stream (`#151` measured `~18%` slower there). | `XE_GDN_SSTATE=fp32` |
| **`--dump-eats64` / `tools/train_*_eats64.py`** | Off | Collecting quantized teacher traces to fine-tune your own speculative drafter on Intel Arc XPU. | Normal inference serving. | Omit flag |

---

## 3. Exact Recommended Flags Per Model (`v0.19.0`)

| Model | Recommended Launch Flags | Key `v0.19.0` Rule |
|---|---|---|
| **Qwen4-35B-A3B** (`10–16 GB` B570/B580/B50) | `[XE_HC_G32=0] --moe-cache-slots auto --moe-host-gb 4\|14\|16 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --mtp-weights <mtp> --mtp-k 2 --kv-quant int8 --no-vision` | Always use `--moe-hot-profile` (`+86.9%` decode on `11.2 GiB` sim); cap `--moe-host-gb 4` on `16 GB` RAM (`14` on `32 GB`, `16` for `4.17` on B50). |
| **Qwen4-35B-A3B** (`24–32 GB` B60/B65/B70) | `--dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2` | Add `XE_KV_ZEROCOPY_PREFIX=1` for `C=2..8` shared-repo agents (`-3.10 GiB` KV); add `XE_QSA_INDEX=crht2b` + `--kv-quant k8v4 --max-seq 1048576` for `1M–4M`. |
| **NemotronH / Cascade-3 `30B-A3B`** | Multi-user: `--max-concurrent 8` · Fast single-user: `--dflash <drafter> --dflash-k 7` | `--max-concurrent 8` unlocks `2.97×` tok/s & `35.9×` TTFT (`+1.84 GiB`); `--dflash` keeps SSM prefix cache ON automatically (`10–16.4×` turn TTFT). |
| **Muse Glimmer 1.5 `30B`** | `--dflash <drafter> --dflash-k 15 --kv-quant int4 --max-seq 262144` | Paired EXL3 verify (`+31.4%` `K=11` / `+13.2%` `K=15`) is automatic; enable `XE_MUSE_DFLASH_L2_HEAD=1` only when paired with a corpus vocab map. |
| **Gemma-4 `12B`** | `--dflash <drafter> --dflash-k 4 --kv-dtype bf16-shared --max-seq 32768` | `4×` split-K `D=512` SLM (`+13.4%` at `32K`) is automatic; omit `--dflash` for default Tier-2 COW prefix cache. |
| **NemoChonk `95B` / `422B`** | `95B` (`2× B70`): `--tp 2 --mtp-k 3 --max-seq 262144` · `422B` (`2× B70 + 64 GB`): `--tp 2 --moe-host-gb 42 --mtp-k 3 --moe-hot-profile <file>` | Pixtral XMX Vision (`1.93×` VRAM / `1.64×` RAM) and MXFP4 SWAR (`+8.6%` `16K` prefill) are automatic. |
| **DeepSeek-V4.1 `748B/763B`** | `--pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 --yoco-prefill-keep auto --moe-hot-profile <file>` | 32-WG radix top-K (`+9.7%` decode, `-6.8 s` prompt wait at `49K`) is automatic; never exceed `--moe-host-gb 42` on `64 GB` RAM. |
| **GLM-5.3 `318B`** | `--pp auto --devices all --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072` | `--pp auto` wins decode (`22.5 tok/s`); `--ep 2` wins `16K–32K` prefill (`1,283 tok/s`); always use `--mtp-k 2`. |

Full copy-paste recipes by GPU × RAM: [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md#0-quick-copy-paste-i-have-x-gpu--y-ram--run-this).

---

## 4. Hardware Scope & Honesty Notes
- All `1× B70` figures above were measured on native `1× Intel Arc Pro B70` (`32 GB`, `608 GB/s`) under real model-card sampling.
- The `11.2 GiB` B580 `XEH1` warm-profile figure (`25.39 → 47.45 tok/s`) is a **`VRAM-cap sim on B70`**; native `B580` receipts are welcome via `xe-serve bench`.
- `Qwen3` `XE_GDN_SSTATE=bf16` is verified at GPU kernel level (`0-ULP`, `1.63×` vs FP32 state) on `1× B70`; end-to-end `Qwen3.8-27B` live decode will be added when a checkpoint is staged.
- `GLM-5.3` `XE_GLM5_MLA_VNNI=1` gives `1.59–1.80×` cold-HBM kernel speedup at `M=12..16` (`ndiff = 0`), while `1× B70` NVMe-offload E2E stays NVMe-bound (`0.84–2.03 tok/s`).
