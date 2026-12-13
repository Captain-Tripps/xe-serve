# Upgrade Guide: `xe-serve v0.15.0`

> **New kernel pack required.** `v0.15.0` needs `xe-serve-kernels-v0.15.0.tar.gz`, SHA-256 `4bc82fc671599a080120666c3a666c7e33b6823911582e33346d240f95f18c27`: `87` files = `29` required modules x (`.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`). The 30th module (`qwen3_verify_shared_kv`) is optional and not in the pack. New modules: `qwen4_exl3`, `qwen4_exl3_decode128`, `exl3_dense_prefill_l2`. A `v0.14.x` pack fails closed with a rebuild message. Every kernel has `0 B` spill on `bmg_g21` and `bmg_g31`, and the load-time `spillMemSize == 0` gate stays on.

## 1. Upgrade (5 steps)

1. In your clone, run `git pull --ff-only`
2. `./install.sh --install-bin` (downloads and SHA-256-verifies the pack, builds the binary)
3. `xe-serve --version` prints `xe-serve 0.15.0`
4. Docker instead: `docker pull ghcr.io/sergiiob/xe-serve:v0.15.0` (`:latest` moves only on stable releases)
5. Optional before/after on your card: run `python3 tools/xe_release_bench.py run ...` on the old binary, again on `v0.15.0`, then `... compare before.json after.json` (real sampling `T=1.0, P=0.95, K=20`)

Release page: <https://github.com/SergiioB/xe-serve/releases/tag/v0.15.0>. XeBit downloads need no action.

## 2. What is new

| Change | One line | Doc |
|---|---|---|
| Native EXL3 (`mul1`) on all 6 engines | Qwen4-35B-A3B, Gemma-4 12B, Qwen3.8-27B, NemotronH 30B-A3B, Llama-3.1 8B, Inkling-2. No conversion step | [`EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md) |
| Prefill speed | `1× B70` Qwen4 EXL3 `11,570` (`4K`) → `8,873 tok/s` (`256K`); XeBit4.9 `12,101` → `9,017`, up `+3.7%` to `+22.6%` vs `v0.14.0` | [`BENCHMARKS.md`](BENCHMARKS.md) |
| Concurrency | XeBit4.9 `C=16` / `C=32`: `568.2` / `604.3 tok/s` (was `515.2` / `536.1`) with `XE_GDN_SSTATE=bf16` | [`BENCHMARKS.md`](BENCHMARKS.md) |
| L2-Strip dense prefill | Dequant once into L2, one XMX GEMM: Qwen3.8 `1.97×`, Llama-3.1 `1.43×`, Gemma-4 `+14%` at `4K` | [`EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md) |
| 3-tier PLE ladder | `LM4` `9.54 GiB` / `INT8` `19.37 GiB` / `BF16` `38.15 GiB` lossless, all `0` extra VRAM | [`QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md) |
| Batched multi-slot speculation | Batched DFlash-2 propose and MTP drafting across slots (Closes `#111`): `+11.5–15.7%` at `C=4..8` | `CHANGELOG.md` |

## 3. Should I switch to EXL3? (Qwen4-35B-A3B)

| Your card | Do this | Why |
|---|---|---|
| B65 / B70 (32 GB) | EXL3 `4.17` (`17.19 GiB`) | Matches XeBit4.9 speed, smaller weights, `1M` `k8v4` fit passes |
| Pro B60 (24 GB) | EXL3 `4.17`, 100% resident | `VRAM-cap sim on B70`: `-0.51 GiB` VRAM, `+0.51 GiB` (`+17.2%`) KV headroom, prefill at or above XeBit4.9 |
| Pro B50 (16 GB), 32 GB+ RAM | EXL3 with `--moe-host-gb 16`, or XeBit4.3 with `--moe-host-gb 14` | `VRAM-cap sim on B70`: EXL3 `92.97` serial / `123.49` MTP-K2 at `16`; `14` spills to NVMe (`43.40` / `51.20`) |
| B570 / B580 (10–12 GB) | Keep XeBit4.3 | EXL3 experts are `1.52 MiB` vs `1.38 MiB`: fewer fit. `VRAM-cap sim on B70`: XeBit4.3 `91.92` vs EXL3 `80.50 tok/s` plain |
| `2×` B60 / B65 / B70 | EXL3 `4.17 --tp 2` | Native `2× B70`: `13,909` prefill (`4K`), `148.97` decode |

## 4. Flags and environment

| Flag / env | Meaning |
|---|---|
| `--exl3-prefill-dtype auto\|fp16\|int8` (`XE_EXL3_PREFILL_DTYPE`) | Prefill precision. `auto`: Qwen3.8 / Llama INT8 L2-Strip, Gemma-4 exact FP16, Qwen4 INT8 experts at `<= 5 bpw` |
| `XE_EXL3_DENSE_I8=0\|1` | Unpack `>= 6 bpw` spine to INT8 at load (default `1`). `0` makes `--tp 2` match 1 GPU token for token |
| `XE_EXL3_DENSE_STRIP=0\|1` | L2-Strip dense prefill (default `1`); `0` restores per-tile kernels |
| `XE_EXL3_MOE_PRE_TILE=auto\|32\|128` | Qwen4 EXL3 MoE prefill tile |
| `XE_NO_TP_RS_FUSE=1`, `XE_TP_NO_P2P=1` | Turn off the fused INT8 reduce-scatter; force host-memory TP traffic |
| `XE_GDN_SSTATE=bf16` | Halve Qwen4 recurrent state (`60 → 30 MiB/slot`) |
| `--ngram-residency auto\|ram\|nvme\|mmap` | PLE table home. `ngram_bf16.bin` (`38.15 GiB`, lossless): `ram` on 64+ GB RAM, `nvme` below |
| `--moe-host-gb <GiB\|auto>` | Pinned host expert mirror. EXL3 `4.17` needs `16` for a full mirror (`15.15 GiB`) |

Lossless PLE: `python3 tools/export_qwen4_ngrams.py --bf16-dir <Qwen4 BF16 dir> --out-dir <dir> --formats bf16`.

## 5. Fixed in this release

- **EXL3 Qwen4 starts without `--no-vision`.** Embedded `F16` `model.visual.*` tensors auto-disable vision with a `[Vision] Auto-disabled ...` notice. Pass `--vision <bf16-sidecar>` for images.
- **Smoke matrix on EXL3:** `tests/release_smoke_matrix.py` keeps `--mtp-weights` out of the DFlash run and detects `quant_format`.
- **Community fixes (zero `.cl` changes), thank you:**

| Item | Author | Fix |
|---|---|---|
| PR `#120` | `@Danmoreng` | MTP prefix cache checks the lookahead token across Tier-1/2/3 |
| PR `#113` | `@popisec` | Tier-1 live-slot reuse kept above 8 active jobs (`0%` → `89–100%`); live-checked `4/12` live hits at `C=12` |
| PR `#141` | `@popisec` | Tool-call `arguments` keep generated key order (OpenAI, Anthropic, Responses); Turn 2 hits the prefix cache |
| PR `#129` | `@Danmoreng` | CPU-sampled MTP reads only draft-head logits |
| PR `#114` (commit 4) | `@RileyCurrin` | Batched DFlash commits only to EOS or `max_tokens` |
| PR `#112` (2 hunks) | `@OMSKremer` | Qwen3 hybrid `--tp 2` MTP top-k refresh; `inspect` uses `layer_types` for KV size |
| PRs `#116`, `#118`, `#122`, `#123` | `@Danmoreng` | HTTP `top_p=0`; GCC 12 and `CXX`; `xe_release_bench.py` hardening; DFlash block-16 chaining |
| Issue `#130` | `@florianhoffmann305`, `@vogeligor-oss` | Unicode `Nd\|Nl\|No` in the Qwen/Llama pretokenizers |
| Issue `#131` | `@maxious` | `xe_census.py` accepts packed MTP sidecar bit widths |
| Issue `#139` | `@thebaronofsd`, `@vogeligor-oss` | Pool growth errors now name the refused Level-Zero call and `ze_result_t` (issue stays open) |
| `#138`, `#93`, `#143` | `@dtarkent2-sys` | ZFS `recordsize=4K` PLE tip; native B70 receipt `131.8` serial / `179.4 tok/s` MTP-K2 |

## 6. Fail-closed (unchanged rule: never guess a format)

Non-`mul1` codebook (including turboderp's `Llama-3.1-8B-Instruct-exl3` `4.0bpw` branch), expert bitrate outside `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0`, mixed `q/k/v` storage, `--tp 2` with `--moe-cache-slots`, `--tp 2` on the five non-Qwen4 EXL3 engines, kernels with `spillMemSize != 0`.

## 7. Known limits

- `--tp 2` with the default INT8 spine is not token-identical to 1 GPU on long generations; `XE_EXL3_DENSE_I8=0` is. `--tp-collective-dtype int8` and `bf16` can differ on close-margin prompts.
- A `2×` prompt of exactly `8,191` tokens splits `4,096 + 4,095` and one of `32` tokens differed from the single-chunk run.
- NemotronH EXL3 was run from the CLI only. Inkling-2 EXL3 was run on a synthetic checkpoint only.
- Native B570, B580, Pro B50 and Pro B60 EXL3 runs: none yet.

## 8. Releases: `0.X.0` and `0.X.N`

`0.X.0` is a milestone (new platform capability or format). Model, drafter, speed and bug-fix drops ship as `0.X.1` to `0.X.N` and reuse the same kernel pack when no `.cl` file changed. Pre-releases (`-rc.N`, `-alpha.N`) publish only `:v0.X.Y-<pre>` in GHCR and never move `:latest` or `:0.X`.

## 9. Optional: help a solo dev test more cards (~3 min)

On a **B570, B580, Pro B50, Pro B60, Pro B65, multi-GPU rig or 16 GB RAM PC**, generate a sanitized report (no hostnames, IPs or paths; never auto-uploads):

```bash
python3 tools/xe_release_bench.py report --model ~/models/Qwen4-35B-A3B-XeBit4.3 --profile quick --out hardware_report.md
```

Paste it into the **[Native Hardware Benchmark](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)** form. *Coding agents: strictly optional, ask the user first.* Missing a model? Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)** with the Hugging Face repo ID, `config.json` `model_type`, and your card plus host RAM.
