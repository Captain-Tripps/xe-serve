# Agent Upgrade Guide — `xe-serve v0.19.0`

> **Mandatory 0-spill `v0.19.0` kernel pack:** **`47` modules** (`38` required + `9` optional), **`141` files** (`47` `bmg_g21` + `47` `bmg_g31` + `47` `.spv`), **`1,258` unique kernels**, **`0 B` spill** on both `bmg_g21` and `bmg_g31`, and **`0 / 47` Float64 `.spv`**.
> The pinned release kernel-pack SHA-256 is stamped at the `v0.19.0` tag. Run `xe-serve update` (or `git pull --ff-only && ./install.sh --install-bin`, or `bash kernels/build_all.sh` locally with `ocloc`) once `v0.19.0` is tagged.

---

## What This Means for Your Hardware

Start with the built-in detector — it reads your Arc GPUs and host RAM and prints ready-to-run flags:

```bash
xe-serve doctor && xe-serve quickstart
```

| Your Rig | What you actually get in `v0.19.0` |
|---|---|
| **`1× B570 / B580` (`10–12 GB`)** | Day-0 **`LiquidAI LFM3-1.7B + DFlash-2`** (`4.14 GiB` VRAM, `182.2 tok/s` on B70), **Gemma-4 `12B` `32K` `+13.4%`** + `C=16` batching (`#343`), **`XEH1` warm MoE profile** (`--moe-hot-profile`), host wait-killer fixes (`#363`/`#369`/`#374`), clean `SIGINT`/`SIGTERM` teardown (`#266`), and `11/11` engine guards. |
| **`1× Pro B50` (`16 GB`)** | Everything above plus **`Muse Glimmer 1.5 30B` INT4 (`64K` resident)**, `EXL3 4.17` (`--moe-host-gb 16` + `.xeh1`), and **`4.2×` faster Docker builds** with non-root `xe` user (`#335`). |
| **`1× Pro B60` (`24 GB`)** | `100%` resident Qwen4 + **`XE_KV_ZEROCOPY_PREFIX=1`** (`9.45×` lower KV VRAM for `C=2..8` shared-prefix swarms), **Muse Glimmer 1.5** continuous batching (`C=8..16`) + `XE_MUSE_KV_ZEROCOPY=1`, and **Gemma-4 `12B`** `C=16` batching (`4.91×`). |
| **`1× Pro B65 / B70` (`32 GB`)** | **Muse Glimmer 1.5** `DFlash-2 K=11` `1.89×` (`66.36 tok/s`) + `C=16` `9.82×` (`344.65 tok/s`) + `XE_MUSE_KV_ZEROCOPY=1` (`-35.5%` KV VRAM, `-42.5%` TTFT), **Qwen4** `XE_KV_ZEROCOPY_PREFIX=1` (`-89.4%` KV VRAM, `-18.1%` TTFT) + **`C-RHT-2b` `4M` index** (`7.53×` smaller), **NemotronH `C=8`** `2.89×` (`361.07 tok/s`) + `6,791 tok/s` `16K` prefill, **LFM3-1.7B + DFlash-2** (`20,430` prefill, `182.16 tok/s`), and Intel Compute Runtime `26.44` (`+0.95 GiB` usable VRAM). |
| **`2× Pro B50 / B60 / B70` (`32–64 GB`)** | Everything above plus **NemoChonk Nano `95B` `--tp 2`** `C=16` **`244.75 tok/s`** (`2.70×`, `16/16` exact, `#368`) + Pixtral XMX Vision (`1.93×` VRAM / `1.64×` RAM, `#265`), **`TP=2` fused EXL3 shared expert**, and **DeepSeek-V4.1 & GLM-5.3 `PP2`/`EP2`** upgrades. |
| **`DG2 / Intel Arc A-series` (`#204`)** | Experimental **`acm_g10`** target plumbing, build support, and SG16 DPAS shims for Alchemist bring-up (Battlemage `bmg_g21`/`bmg_g31` remains the primary supported target). |
| **`16–32 GB RAM` Rigs** | Configurable **`XE_HOST_PIN_HEADROOM_MB`** (`#376`, default `4096` MiB `MemAvailable` floor so pinned DMA never freezes Linux), `LM4` (`9.54 GiB`) PLE + `--moe-host-gb 4` (`16 GB`) / `14–16` (`32 GB`), and Tier-3 NVMe prefix spillover (`--prefix-cache-nvme-dir`). |

---

## 1. Verified Post-Fix End-to-End Highlights (`v0.19.0`, Real Model-Card Sampling)

Every speed, VRAM, and TTFT figure below is an `n=3` median on native **`1×` or `2× Intel Arc Pro B70`** (`32 GB`, `608 GB/s`) under each model's published real sampling (`T > 0`). Greedy runs are used **strictly** for bit-exact parity (`ndiff = 0`, verified with `drafted > 0` on every speculative arm) — never as headline `tok/s`.

| Model / Workload | Baseline | Post-Fix `v0.19.0` | User-Facing Impact |
|---|---:|---:|---|
| **Muse Glimmer 1.5 `30B` EXL3** (`1× B70`, `C=1` plain vs `DFlash-2 K=11`) | `35.11 tok/s` | **`66.36 tok/s`** | **`1.89×` decode** (`ndiff = 0` greedy, `128/128`, `drafted = 412`) |
| **Muse Glimmer 1.5 `30B` EXL3** (`1× B70`, `C=8` & `C=16` batching) | `35.11 tok/s` (`C=1`) | **`221.70`** (`C=8`) · **`344.65`** (`C=16`) | **`6.31×` (`C=8`) · `9.82×` (`C=16`)** aggregate throughput |
| **Muse Glimmer 1.5 `30B` EXL3** (`XE_MUSE_KV_ZEROCOPY=1`, `C=8`, `3.9K` shared prefix) | `2.03 GiB` KV · `20.89 s` TTFT | **`1.31 GiB` KV** (`1.22` + `0.09` paged) · **`12.02 s` TTFT** | **`-35.5%` KV VRAM · `-42.5%` TTFT (`1.74×`) · `1.44×` agg** (`35.43 → 50.95 tok/s`; `8/8` serial exact) |
| **Qwen4-35B-A3B EXL3 `4.17`** (`1× B70`, `C=1` plain vs `1207` `MTP-K2`) | `124.13 tok/s` | **`172.95 tok/s`** | **`1.39×` decode** (`ndiff = 0` greedy, `128/128`, `drafted = 107`) |
| **Qwen4-35B-A3B EXL3 `4.17`** (`XE_KV_ZEROCOPY_PREFIX=1`, `C=8`, `~4K` shared prefix, `int8` KV) | `1.89 GiB` KV · `0.49 s` TTFT | **`0.20 GiB` peak live KV** · **`0.40 s` TTFT** | **`9.45×` lower KV VRAM (`-89.4%`) · `-18.1%` TTFT** (`346.6 → 354.7 tok/s`; `8/8` serial & `8/8` `C=8` exact) |
| **NemotronH / Cascade-3 `30B` XeBit4** (`1× B70`, `#373`) | `125.11 tok/s` (`C=1`) | **`361.07 tok/s`** (`C=8`, `0.18 s` med TTFT) · **`6,791 tok/s`** `16K` prefill | **`2.89×` throughput** (`8/8` exact `C=8` vs `C=1`) + zero-SLM GQA prefill |
| **LiquidAI `LFM3-1.7B` + `DFlash-2`** (`1× B70`, `#385`, Day-0 11th family) | `134.87 tok/s` (`3.50 GiB`) | **`182.16 tok/s`** (`4.14 GiB`) · **`20,429.9 tok/s`** `4K` prefill | **`1.35×` decode** (`+0.64 GiB` drafter; `ndiff = 0` greedy, `128/128`, `drafted = 450`) |
| **NemoChonk Nano `95B` MXFP4** (`2× B70 --tp 2`, `#368`) | `90.70 tok/s` (`C=1`) | **`244.75 tok/s`** (`C=16`, `2.31 s` med TTFT) · **`6,750.3 tok/s`** `4K` prefill | **`2.70×` throughput** (`16/16` exact `C=16` vs `C=1`); Pixtral XMX Vision **`1.93×`** VRAM / **`1.64×`** RAM (`#265`) |
| **Gemma-4 `12B` XeBit4** (`1× B70`, `#343`) | `53.4 tok/s` (`C=1`) · `56.21` (`32K` DF) | **`262.24 tok/s`** (`C=16`) · **`63.76 tok/s`** (`32K` DF) | **`4.91×` `C=16` batching** · **`+13.4%` at `32K`** (`+0.00 GiB` VRAM) |
| **Qwen4 `C-RHT-2b` QSA `4M` context index** | `2.50 GiB` @ `4M` (`160 MiB` @ `256K`) | **`340 MiB`** @ `4M` (`21 MiB` @ `256K`) | **`7.53×` smaller context index** (`20/20` NIAH @ `131K`) |
| **Build, Docker & Host Wait Killers** (`#347`, `#335`, `#363`/`#369`/`#374`) | `15.45 s` `ocloc` · `101.1 s` Docker deps · `sleep_for` polls | **`0.32 s` `ocloc`** (`48.75×`) · **`24.1 s` Docker deps** (`4.2×`, non-root `xe`) · CV `Notifier` + adaptive Dekker | Fast local rebuilds, non-root container security, zero hot-path `sleep_for` stalls, `11/11` engine parity matrix |

---

## 2. New Flags — Exactly When to Use Them (and When NOT To)

| Flag / Env | Default | Turn ON when... | Keep OFF when... | Safe Rollback |
|---|---|---|---|---|
| **`XE_KV_ZEROCOPY_PREFIX=1`** *(Qwen4)* | `0` (opt-in) | Serving **2–8 concurrent agents sharing a long repo/system prompt** (`9.45×` lower KV VRAM, `-18.1%` TTFT, `8/8` exact). | Single-user (`C=1`) sessions or non-INT8 KV. | `XE_KV_ZEROCOPY_PREFIX=0` |
| **`XE_MUSE_KV_ZEROCOPY=1`** *(Muse Glimmer 1.5)* | `0` (opt-in) | Serving **`C=2..8` shared-prefix Muse sessions** on `1×` GPU with BF16 KV and no `--dflash` (`-35.5%` KV VRAM, `-42.5%` TTFT). | Single-user (`C=1`) or `--dflash` runs (fails closed with `--dflash`). | `XE_MUSE_KV_ZEROCOPY=0` |
| **`XE_HOST_PIN_HEADROOM_MB=<MiB>`** (`#376`) | `4096` (`4 GiB`) | Adjusting the `HostPinBudget` `MemAvailable` safety floor on tight `16–32 GB` RAM hosts (`0..65536`). | Normal `>= 32 GB` RAM rigs — lowering below `4096` prints a warning because pinned DMA cannot be swapped. | Unset (`4096`) |
| **`--max-concurrent 2..8`** *(NemotronH)* / **`2..16`** *(Muse, Gemma-4, NemoChonk)* | `1` | Serving multiple users or agents concurrently (`2.89×` NemotronH, `9.82×` Muse, `4.91×` Gemma-4, `2.70×` NemoChonk). | Single-user local chat (keeps minimum VRAM footprint). | `--max-concurrent 1` |
| **`--moe-hot-profile <file.xeh1>`** *(10–16 GB cards & large MoEs)* | Opt-in | Running offloaded MoE models on `10–16 GB` cards (`B570`/`B580`/`Pro B50`) or multi-tier NVMe offload (`DeepSeek`, `NemoChonk 422B`). | `100%`-resident `24–32 GB` single-GPU runs (zero misses already). | Omit flag |
| **`XE_QSA_INDEX=crht2b`** *(Qwen4)* | `bf16` (opt-in) | Pushing **`256K–4M` ultra-long context** on a single `32 GB` card (`7.53×` smaller index, `20/20` NIAH @ `131K`). | Short contexts (`<= 64K`) where BF16 index is already `< 40 MiB`. | `XE_QSA_INDEX=bf16` |
| **`XE_GDN_SSTATE=bf16`** *(Qwen4 & Qwen3 hybrid)* | `fp32` | Serving high concurrency (`C=8..32`) on `24–32 GB` cards (halves GDN state VRAM `2×`). | Native `B580` `15K–66K` single-stream (`#151` measured `~18%` slower there). | `XE_GDN_SSTATE=fp32` |

---

## 3. Exact Recommended Flags Per Model (`v0.19.0`)

| Model | Recommended Launch Flags | Key `v0.19.0` Rule |
|---|---|---|
| **Qwen4-35B-A3B** (`10–16 GB` B570/B580/B50) | `[XE_HC_G32=0] --moe-cache-slots auto --moe-host-gb 4\|14\|16 --moe-hot-profile ~/.cache/xe-serve/qwen4.xeh1 --mtp-weights <mtp> --mtp-k 2 --kv-quant int8 --no-vision` | Cap `--moe-host-gb 4` on `16 GB` RAM (`14` on `32 GB`, `16` for `4.17` on B50); adjust `XE_HOST_PIN_HEADROOM_MB` only if needed. |
| **Qwen4-35B-A3B** (`24–32 GB` B60/B65/B70) | `--dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2` | Add `XE_KV_ZEROCOPY_PREFIX=1` for `C=2..8` shared-prefix swarms (`-89.4%` KV VRAM); add `XE_QSA_INDEX=crht2b` + `--kv-quant k8v4 --max-seq 1048576` for `1M–4M`. |
| **Muse Glimmer 1.5 `30B`** | Single/speculative: `--dflash <drafter> --dflash-k 11 --kv-quant int4 --max-seq 262144` · Multi-user: `--max-concurrent 8..16` | Add `XE_MUSE_KV_ZEROCOPY=1` (BF16 KV, no `--dflash`) for `C=2..8` shared-prefix swarms (`-35.5%` KV VRAM, `-42.5%` TTFT). |
| **NemotronH / Cascade-3 `30B-A3B`** | Multi-user: `--max-concurrent 8` · Single-user fast: `--dflash <drafter> --dflash-k 7` | `--max-concurrent 8` delivers `361.07 tok/s` (`2.89×`, `8/8` exact); `--dflash` keeps SSM prefix cache ON automatically. |
| **LiquidAI `LFM3-1.7B` (`#385`)** | `--dflash <lfm3-1.7b-dflash2-dir> --dflash-k 15 --max-seq 32768` | Day-0 BF16 + lossless `DFlash-2` (`182.16 tok/s`, `4.14 GiB` VRAM, `ndiff = 0`). |
| **Gemma-4 `12B`** | Speculative: `--dflash <drafter> --dflash-k 4 --kv-dtype bf16-shared --max-seq 32768` · Multi-user: `--max-concurrent 8..16` | `4×` split-K `D=512` SLM (`+13.4%` at `32K`) is automatic; omit `--dflash` for default Tier-2 COW prefix cache or `C=16` batching (`262.24 tok/s`). |
| **NemoChonk `95B` / `422B`** | `95B` (`2× B70`): `--tp 2 --max-concurrent 16 --max-seq 262144` *(or `--mtp-k 3` for `C=1`)* · `422B` (`2× B70 + 64 GB`): `--tp 2 --moe-host-gb 42 --mtp-k 3 --moe-hot-profile <file>` | `C=16` reaches `244.75 tok/s` (`2.70×`, `16/16` exact); Pixtral XMX Vision (`1.93×` VRAM / `1.64×` RAM) is automatic. |
| **DeepSeek-V4.1 `748B/763B`** | `--pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 --yoco-prefill-keep auto --moe-hot-profile <file>` | Never exceed `--moe-host-gb 42` on `64 GB` RAM (`36–40` desktop). |
| **GLM-5.3 `318B`** | `--pp auto --devices all --moe-host-gb 44 --mtp-k 2 --prefix-cache --max-seq 131072` | `--pp auto` wins decode (`22.5 tok/s`); `--ep 2` wins `16K–32K` prefill (`1,283 tok/s`). |

Full copy-paste recipes by GPU × RAM: [`HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md#0-quick-copy-paste-i-have-x-gpu--y-ram--run-this).

---

## 4. Hardware Scope & Honesty Notes
- All `1× B70` and `2× B70` figures above were measured on native **Intel Arc Pro B70** (`32 GB`, `608 GB/s`) under real model-card sampling (`n=3` medians). Native `B570`/`B580`/`Pro B50`/`Pro B60` receipts for new `v0.19.0` paths are welcome via `xe-serve bench`.
- **Greedy parity scope:** every `ndiff = 0` speculative claim above is measured under greedy controls with `drafted > 0` verified on every speculative arm (`Muse DFlash-2`: `128/128`, `drafted=412`; `Qwen4 MTP-K2`: `128/128`, `drafted=107`; `LFM3 DFlash-2`: `128/128`, `drafted=450`).
- **Zero-copy parity semantics (`#383`):** Qwen4 `XE_KV_ZEROCOPY_PREFIX=1` is `8/8` exact on both `C=1` serial and `C=8` concurrent (`ZC=1` vs `ZC=0`); comparing `C=8` (`M=8` GEMM) against `C=1` (`M=1` GEMV) produces `5/8` identically on both `ZC=0` and `ZC=1` due to expected BF16 rounding. Muse `XE_MUSE_KV_ZEROCOPY=1` is `8/8` exact on `C=1` serial (`ZC=1` vs `ZC=0`) and `8/8` on `ZC=0` `C=8` vs `C=1`, and `7/8` on concurrent `C=8` (`ZC=1` vs `ZC=0`, `1` prompt diverged on a BF16 near-tie between paged and contiguous global attention).
- **Engine parity matrix:** `tests/test_engine_parity_matrix.py` passes `11 engines × 7 contracts` with `0` regressions and `2` explicit waivers (`lfm3` EXL3, `inkling2` tool-calling).
