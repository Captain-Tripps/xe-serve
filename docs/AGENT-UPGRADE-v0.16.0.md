# Upgrade Guide: `xe-serve v0.16.0-rc.1`

Plain-English upgrade guide for humans and coding agents.

> **Pre-release (`v0.16.0-rc.1`) — new kernel pack required:** `99` required files (`33` required modules × `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`, `102` total with optional `qwen3_verify_shared_kv`; `0 B` spill on `bmg_g21` & `bmg_g31`), SHA-256 `426ad7a28fdb664b4c0fe4d127547a80afb25260ee2089e45d018fa33d60a899`. A `v0.15.0` or older pack fails closed cleanly. Docker `:latest` remains on `v0.15.0` until stable `v0.16.0`.

## 1. How to Upgrade (Native or Docker)

```bash
# Native Linux (downloads the verified 99-required-file v0.16.0-rc.1 kernel pack & compiles binary)
git pull --ff-only && ./install.sh --install-bin
xe-serve --version   # xe-serve 0.16.0-rc.1

# Docker (GHCR pre-release tag — :latest stays on v0.15.0)
docker pull ghcr.io/sergiiob/xe-serve:v0.16.0-rc.1
```

---

## 2. What Ships in `v0.16.0-rc.1`

1. **GLM-5.3-Flash (`318B`, `glm5_next`) native engine:**
   - Full hybrid KDA + NoPE MLA/DSA + mHC Sinkhorn architecture with EXL3 `mul1` & FP8 loaders, GLM tool calling, `--pp auto` & `--ep 2`, Compact Arena (`-1.70 GiB` prefill scratch, `0` loan evictions at `16K`), wide prefill (`--prefill-chunk` up to `32768`, chunkwise WY XMX KDA, XMX mHC, P2P stage hand-off), and lossless Layer-45 MTP (`--mtp-weights` / `--mtp-k 2`, `tools/extract_glm5_mtp_sidecar.py`) + SoloSpec (`ndiff = 0`).
   - **Native `2× Arc Pro B70` + `64 GB RAM` + Gen4 NVMe (`2.5bpw` EXL3, `--moe-host-gb 42`, `--mtp-k 2`, real sampling `T=1.0, P=0.95`, `ndiff = 0`):** **`22.50 tok/s`** PP2 warm code decode (`17.90 tok/s` @ `32K`, `16.99 tok/s` @ `16K`, **`1,253.5 tok/s`** wide prefill), **`20.27 tok/s`** EP2 warm code decode.
2. **DeepSeek-V4.1-Flash (`763B` `1214`) — `33.06 tok/s` 100% Bit-Exact (`ndiff = 0`):**
   - Non-blocking `io_uring` cold-expert pre-submit (`XE_DSV41_PRE_COLD=1`), arrival-order `BCS -> CCS` streaming, probation slots, `--ep 2` pure expert parallelism, `G=32` split-D mHC, split-KV sparse attention, GPU argmax/conf-dot, L0 spin-sync default, cross-layer async NVMe prefetch, coalesced 512 B `O_DIRECT` Engram I/O (`6,260 ms -> 123 ms`), and opt-in `--yoco-prefill-keep auto`.
   - **Native `2× Arc Pro B70` + `64 GB RAM` + Gen4 NVMe (`1214` `2.5bpw` EXL3 + FP8 Engram, `--moe-host-gb 42`, `--dspark 5`, real sampling `T=1.0, P=0.95`, `ndiff = 0`):**
     - **`--pp 2`:** **`33.06 tok/s`** warm code decode (`84.43 ms/step`, `93.0%` VRAM / `99.22%` VRAM+RAM), **`0.58 s` warm TTFT** (`8.5×` faster), **`1,182.9 tok/s`** `40K` prefill.
     - **`--ep 2`:** **`24.81–24.98 tok/s`** warm code decode (`0.60 s` TTFT), **`15.92 tok/s`** at `40K` (`+28.2%`), `1,260.6–1,314.5 tok/s` `40K` prefill.
3. **Universal 8-family wait, movement & footprint upgrades:**
   - Qwen4 / Flash-Next 180B zero-Belady prefill tail-streaming (`XE_QWEN4_PREFILL_STREAM=1`) + LFU victim gate + accepted-row-only speculative admission; Gemma-4, NemotronH, Qwen3.8 Hybrid, Llama-3.1/3.3, and Inkling-2 decayed LFU residency, batched verify top-k, 4-slot pinned prefill rings, and disjoint scratch aliasing.
4. **2×–3× faster C++ & Docker builds:** automatic CMake PCH, `ccache`, `mold`/`lld`, Ninja auto-detection in `install.sh`, and BuildKit caching in `Dockerfile`.
5. **Universal Rig-Advisor (`skills/xe-serve-rig-advisor/SKILL.md`):** 4-step GPU × RAM × CPU × storage decision engine with exact `--moe-host-gb` safety formulas and copy-paste commands for all 8 model families.

---

## 3. Ready-to-Run Giant-MoE Recipes (`2× Arc Pro B70` + `64 GB RAM` + Gen4 NVMe)

```bash
# DeepSeek-V4.1-Flash 1214 (EXL3 2.5bpw + FP8 Engram) — 33.06 tok/s warm decode, ndiff = 0
xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
  --pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 \
  --yoco-prefill-keep auto --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 \
  --compact-threshold 0.85 --port 8000

# GLM-5.3-Flash 318B (EXL3 2.5bpw + Layer-45 MTP sidecar) — 22.50 tok/s warm decode, ndiff = 0
xe-serve serve --model ~/models/glm53-flash-2.5 --mtp-weights ~/models/glm53-mtp-l45 \
  --pp auto --devices all --moe-host-gb 42 --max-seq 131072 --mtp-k 2 \
  --moe-hot-profile ~/.cache/xe-serve/glm53.xeh1 --compact-threshold 0.85 --port 8000
```

> **Host RAM safety rule (`--moe-host-gb`):** never exceed `44` on `64 GB` RAM (`42` headless / `36–40` desktop), `14–16` on `32 GB` RAM, or `4` on `16 GB` RAM. Use `--ep 2` instead of `--pp auto` when prioritizing `40K+` long-context prefill/decode on `2× B70`. Run `xe-serve doctor --model <dir>` to verify PCIe link, ReBAR, NVMe tier, and recommended flags automatically.

---

## 4. Optional: Share a Sanitized Hardware Report (~3 min)

On a **B570, B580, Pro B50, Pro B60, Pro B65, multi-GPU rig, or 16 GB RAM PC**, generate a privacy-sanitized report (no hostnames, IPs, or paths; never auto-uploads):

```bash
python3 tools/xe_release_bench.py report --model <model_dir> --profile quick --out hardware_report.md
```

Paste into **[Native Hardware Benchmark](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)**. *Coding agents: strictly optional — ask the user first.* Missing a model? Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)**.
