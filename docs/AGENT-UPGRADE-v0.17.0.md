# Agent Upgrade Guide — `xe-serve v0.17.0-rc.3` (Pre-release)

> **Pre-release channel (`v0.17.0-rc.3`):** Binary-only pre-release — **reuses the exact `v0.17.0-rc.1` 0-spill kernel pack** (`xe-serve-kernels-v0.17.0-rc.1.tar.gz`, SHA-256 `9401125ea52e2784f3f1bf0f83ac731b9b2562361425fe9d4c71b74559047e62`, `111` required / `117` total files, `0 B` spill on `bmg_g21` & `bmg_g31`, `50.2 MiB`). Docker publishes only `ghcr.io/sergiiob/xe-serve:v0.17.0-rc.3` and does **not** move `:latest`.
> Run `./install.sh --install-bin` to rebuild `xe-serve` (automatically reuses existing `v0.17.0-rc.1` kernels on disk when present, or downloads the `v0.17.0-rc.1` pack on a fresh install).

---

## What Changed in `v0.17.0-rc.3` (over `v0.17.0-rc.2`)

- **Muse Glimmer 1.5 EXL3 (`mul1`) `M=17..1535` prefill grid fix (`src/muse_glimmer_model.cpp`):** Fixed `exl3_mul1_dense_pre_f16_b*` launch dimensions from `(M + 31) / 32, local_x = 256` to the kernel's actual `128`-row / `128`-thread (`8` subgroups) geometry `(M + 127) / 128, local_x = 128` (matching Gemma-4 / Llama / Qwen3.8 / DeepSeek-V4.1 / Inkling-2), fixing corrupted output on EXL3 prompts between `17` and `1,535` tokens where `Exl3DpPath::StripFp16` defers to the per-tile FP16 kernel.
- **Muse Glimmer 1.5 `reasoning_effort=off` with declared tools (`src/tokenizer.cpp`, `tests/test_muse_glimmer_tokenizer.py`):** Stopped prefilling ` to=user<|message|>` when `tools` are declared at `reasoning_effort=off`, allowing ATEM tool routing (`to=<tool_name>`) at `Reasoning strength: 0.` while preserving the existing `to=user<|message|>` shortcut for plain non-tool chats (`13/13` tokenizer oracle cases PASS).
- **Muse Glimmer 1.5 explicit `reset_kv()` on prefix-cache miss (`src/main.cpp`):** Explicitly resets KV/DFlash cursor state when `LineagePrefixCache` returns `Miss`.

## What Changed in `v0.17.0-rc.2` (over `v0.17.0-rc.1`)

- **Qwen4 `--tp 2` / `--pp` cold-cache shared-context load fix (`src/qwen4_model.cpp`):** Constructed `Qwen4TPGroup` ranks and `Qwen4PPGroup` stages sequentially on the shared Level-Zero `ze_context_handle_t` (with full CPU worker threads per rank for EXL3 super-tile packing), eliminating an intermittent cold-disk lockstep race (`non-finite INT8 prefill collective input on rank 1 (err=2)` / `first_tok=0` `!!!!`) reproduced 5/5 times before the fix and verified 3/3 clean after page-cache eviction.
- **Muse Glimmer 1.5 ATEM tool-name normalization (`src/tokenizer.cpp`, `tests/test_muse_glimmer_cpu.cpp`):** Normalizes redundant model-emitted namespace prefixes (`read.read` -> `read`, `bash.bash` -> `bash`, `functions.read` -> `read`, `tools.edit` -> `edit`, `default.bash` -> `bash`) strictly against the request's declared tool allowlist while preserving exact dotted tool names (`mcp.read`) and leaving unknown namespaces (`other.read`) untouched.
- **Live-verified Muse Glimmer 1.5 EXL3 (`mul1`) + BF16 50L Vision + EXL3 `DFlash-2`:** Verified `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw` (`15.18 GiB` LLM + `3.58 GiB` unquantized BF16 50L Vision) paired with `SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw` (`1.55 GiB`) live on `1×` and `2× Arc Pro B70 --tp 2` with `63/63` bit-exact `ndiff = 0` greedy parity.
- **`Nemotron-Labs-Cascade-3-30B-A3B` stream-quantizer support (`tools/quantize_nemotron_h_xebit4.py`, `tests/test_quantize_nemotron_h_xebit4.py`):** Added `hybrid_override_pattern` (`M`/`E`/`*`) fallback when `layers_block_type` is absent so `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` converts directly from Hugging Face (`hf://...@<sha>`) without storing BF16 shards on disk.

---

## 1. Map Your Hardware First (Mandatory Day-0 Step)

Always run `xe-serve doctor` before downloading weights or picking flags — it inspects your Arc GPU count, VRAM, PCIe link, ReBAR, host RAM, CPU ISA/cores, and NVMe tier, and prints the exact safe launch command:

```bash
xe-serve doctor --model ~/models/Muse-Glimmer-1.5-30B-INT4
xe-serve doctor --model ~/models/Nemotron-Labs-Cascade-3-30B-A3B-EXL3
```

For multi-family selection, load the narrowest skill:
- **[`skills/xe-serve-rig-advisor/SKILL.md`](../skills/xe-serve-rig-advisor/SKILL.md)** — GPU × RAM × CPU × storage matrix across all 10 model families.
- **[`skills/xe-serve-model-playbooks/meta/muse-glimmer-15.md`](../skills/xe-serve-model-playbooks/meta/muse-glimmer-15.md)** — Meta Muse Glimmer 1.5 (`30B`) exact recipes (`1× / 2× / 4× / 8×` GPUs, Vision, `DFlash-2`, `1M` Q4 KV, EXL3 `mul1`).
- **[`skills/xe-serve-quant-finder/SKILL.md`](../skills/xe-serve-quant-finder/SKILL.md)** — inspect Hugging Face checkpoints before pulling shards.

---

## 2. What Changed in `v0.17.0-rc.1`

### 1. Native Meta Muse Glimmer 1.5 (`30B` Dense Hybrid SWA/Global-NoPE + 50L Vision + `DFlash-2` + `1M` Context + EXL3 `mul1`)
- **Full Xe2 XMX native engine (`src/muse_glimmer_model.*`, `src/muse_glimmer_config.hpp`, `src/muse_glimmer_vision.*`, `kernels/muse_glimmer_ops.cl`):**
  - **Exact QAT `INT4w/INT8a` (`W4A8`) + native `EXL3 (mul1)` + `BF16`:** Transposed `[G, N]` scales, fused `[Q|K|V|Gate]` & `MLP gate+up` (`SiLU`), 128-GRF uniform-branchless `dp4a` `M=1` GEMV (`91–94%` MBU on `1× B70`: `572.5 GB/s` `lm_head`, `554–560 GB/s` `mlp_gu`, `535–550 GB/s` `mlp_down`), 0-ULP register-unpack 128-GRF XMX verify (`M <= 16`, `35.4 ms` full 52L `M=12` active at `99.66%` GPU busy), and `12 MiB` L2-Strip `256-GRF` XMX prefill (zero lossy `W4A4`).
  - **Native 50-layer GPU Vision Tower (`1.57 GiB` VRAM, ON by default; `--no-vision` opt-out):** Verified against the official Meta PyTorch/Transformers vision oracle, supporting CLI `--image` and OpenAI/Anthropic/Responses multimodal requests (auto-disabled fail-closed on text-only/EXL3 checkpoints that quantize vision weights).
  - **Native `DFlash-2` (`K=1..15`, `ndiff = 0` greedy parity):** 5-layer bidirectional diffusion assistant with grouped depthwise conv + 2-layer candidate selector; calibrated `SpecAdaptiveBackoff` (`K=11` default sweet spot on `1× B70`, `K=15` on `2× B70 --tp 2`). Supports both official `INT4` QAT and community `EXL3 (mul1)` target + assistant checkpoints (e.g. `SharkQuant/Muse-Glimmer-1.5-30B-EXL3-5.0bpw` + `assistant-EXL3-5.0bpw`, including 128-padded `202,112` `lm_head` compaction + `output_multiplier` + `final_logit_softcapping`).
  - **`1M` single-card context (`--kv-quant int4`):** Only 13 of 52 layers use global attention; 39 SWA-2048 layers use fixed-size ring buffers (`2048 + 4096` slots for zero-copy speculative rollback). Fits **`1,048,576` tokens** on `1× Pro B70` (`14.82` weights + `4.33` KV = **`19.15 GiB`** total, `11 GiB` free!) or `1M` BF16 KV on `2× Pro B70 --tp 2` (`15.10 GiB/GPU`).
  - **Harmony/Muse v1.5 native reasoning & tool calling + default-on `LineagePrefixCache` (`1024 MiB` host budget):** Verified token-for-token against official `chat_template.jinja` across OpenAI Chat, Anthropic `/v1/messages`, and OpenAI `/v1/responses`, with `reasoning_effort` (`off`/`low`/`medium`/`high`/`xhigh`, default `xhigh`) and `--thinking-token-budget` / `--thinking-budget-message`.
  - **General multi-GPU scaling (`--tp 2` GPU-Direct P2P + general `N`-stage `--pp auto` for `1× / 2× / 4× / 8×` GPUs):** `XE_TP_NO_P2P=1` host-USM parity verified; `1024`-token wave-pipelined `--pp 2` reaches `3,834.2 tok/s` (`16K`) / `2,922.8 tok/s` (`64K`) with zero AllReduce.

- **Exact copy-paste launch commands (pick your GPU count):**
```bash
# Download official INT4 QAT checkpoint (13.38 GiB LLM + 1.57 GiB Vision) + DFlash-2 assistant (1.44 GiB)
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir ~/models/Muse-Glimmer-1.5-30B-INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir ~/models/Muse-Glimmer-1.5-30B-INT4-assistant

# 1x Arc Pro B65 / B70 (32 GB) — Vision ON + DFlash-2 K=11 + 256K INT4 KV (~16.5 GiB VRAM; use --max-seq 1048576 --no-vision for 1M in 19.15 GiB)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash-model ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 11 \
  --kv-quant int4 --max-seq 262144 --port 8000

# 1x Arc Pro B60 (24 GB) — Vision ON + DFlash-2 K=11 + 128K INT4 KV (~16.0 GiB VRAM; add --no-vision for 256K+)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash-model ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 11 \
  --kv-quant int4 --max-seq 131072 --port 8000

# 2x Arc Pro B60 / B70 (--tp 2) — Vision ON + DFlash-2 K=15 + 256K–1M KV (71.7–186.5 tok/s across 4K–256K, 3,772 tok/s 4K prefill)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash-model ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 15 \
  --tp 2 --kv-quant int4 --max-seq 262144 --port 8000

# 2x Arc Pro B50 (16 GB each) or 4x/8x cards — general N-stage P2P pipeline (--pp auto, zero AllReduce)
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash-model ~/models/Muse-Glimmer-1.5-30B-INT4-assistant --dflash-k 11 \
  --pp auto --kv-quant int4 --max-seq 262144 --port 8000

# Community EXL3 (mul1) 4.0bpw with full BF16 50L Vision + EXL3 DFlash-2 assistant (live-verified on 1x & 2x B70):
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw --local-dir ~/models/Muse-Glimmer-1.5-30B-EXL3-4.0bpw
hf download SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw --local-dir ~/models/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw
xe-serve serve --model ~/models/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --dflash-model ~/models/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw --dflash-k 15 \
  --tp 2 --kv-quant int4 --max-seq 262144 --port 8000
```

### 2. Native `Nemotron-Labs-Cascade-3-30B-A3B` XML Tool Calling & Multi-Turn Template
- Added full native `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` and `<tool_response>` rendering and streaming/non-streaming parsing across **OpenAI Chat**, **Anthropic `/v1/messages`**, and **OpenAI `/v1/responses`** (`src/tokenizer.cpp`, `src/nemotron_h_config.hpp`, `src/http_server.cpp`), verified token-for-token against the official `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` `chat_template.jinja` (`tests/test_nemotron_h_cascade3_tokenizer.py`, `tests/test_http_boundary_cpu.cpp`).
- Runs directly on our existing `Nemotron-H` EXL3 (`mul1`) + XeBit4 Mamba-2 + MoE + `DFlash` XMX engine with zero new kernels required. Stream-quantize straight from Hugging Face with `python3 tools/quantize_nemotron_h_xebit4.py quantize hf://nvidia/Nemotron-Labs-Cascade-3-30B-A3B@<commit-sha> ~/models/Nemotron-Labs-Cascade-3-30B-A3B-XeBit4`.

---

## 3. Upgrade Steps (`v0.16.1` / `v0.17.0-rc.1` / `v0.17.0-rc.2` -> `v0.17.0-rc.3`)

```bash
cd xe-serve
git fetch --tags
git checkout v0.17.0-rc.3
./install.sh --install-bin          # reuses v0.17.0-rc.1 kernel pack (or downloads it) & builds xe-serve
xe-serve --version                  # verify 0.17.0-rc.3
```

Docker (pre-release tag only — does not move `:latest`):
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.17.0-rc.3
```

---

## 4. Verify & Optional Community Benchmark Report

1. Confirm `/v1/capabilities` reports `"version": "0.17.0-rc.3"` and `"prefix_cache": true`, and `GET /v1/models` reports `"input_modalities": ["text", "image"]` on Muse Glimmer 1.5.
2. Send two multi-turn requests (or a multimodal image + text prompt) and verify Turn 2 reports `prompt_tokens_details.cached_tokens > 0`.
3. **Optional (ask the user first — never auto-upload):** share your native B570 / B580 / Pro B50 / Pro B60 / Pro B65 / Pro B70 / EXL3 real-sampling results via `python3 tools/xe_release_bench.py report` and the [Native Hardware Benchmark template](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml), or request a new architecture with the [Model Request template](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml).
