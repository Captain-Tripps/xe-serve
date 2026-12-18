# Agent Upgrade Guide — `xe-serve v0.16.1`

> **New kernel pack required (`nemochonk_ops` + `nemochonk_ops_decode128`, `0 B` spill on `bmg_g21` & `bmg_g31`).**
> Run `./install.sh --install-bin` (or `bash kernels/build_all.sh` locally with `ocloc`) to install the updated `v0.16.1` kernel pack alongside the new Mistral 5 / NemoChonk engine.

---

## 1. Map Your Hardware First (Mandatory Day-0 Step)

Always run `xe-serve doctor` before downloading weights or picking flags — it inspects your Arc GPU count, VRAM, PCIe link, ReBAR, host RAM, CPU ISA/cores, and NVMe tier, and prints the exact safe launch command (with CPU-Cold **OFF by default**):

```bash
xe-serve doctor --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL
xe-serve doctor --model ~/models/NemoChonk.2026.Flash.422BA24B.MXFP4-MiSTRAL
```

For multi-family selection, load the narrowest skill:
- **[`skills/xe-serve-rig-advisor/SKILL.md`](../skills/xe-serve-rig-advisor/SKILL.md)** — GPU × RAM × CPU × storage matrix across all 9 model families.
- **[`skills/xe-serve-model-playbooks/mistral/nemochonk.md`](../skills/xe-serve-model-playbooks/mistral/nemochonk.md)** — Mistral 5 / NemoChonk Nano 95B & Flash 422B recipes (`1× / 2× / 4× / 8×` GPUs).
- **[`skills/xe-serve-quant-finder/SKILL.md`](../skills/xe-serve-quant-finder/SKILL.md)** — inspect Hugging Face checkpoints before pulling shards.

---

## 2. What Changed in `v0.16.1`

### 0. Native Mistral 5 / NemoChonk Engine (`Nano 95B-A7B MXFP4` & `Flash 422B-A24B MXFP4`)
- **Full Xe2 XMX native engine:** Gated DeltaProduct (`H=3`, chunkwise WY XMX prefill + zero-copy 5-slot decode ring), Wide Residual (`R=3`), Shortcut Latent MXFP4 MoE (`512` experts, `top-10`), FP8 `1x32 ue8m0` dense/attention/indexer, DSA sparse MQA (`1` KV head = `~1.3 GiB` KV @ `256K`), Depth-3 MoE MTP (`--mtp-k 3`, `ndiff = 0`), Tekken v15 chat/tool-calling across OpenAI/Anthropic/Responses APIs, `--thinking-token-budget`, and bit-exact lineage prefix caching.
- **Exact copy-paste launch commands (pick your GPU count):**
```bash
# Nano 95B — 2x Arc Pro B70 (64 GiB VRAM, 100% resident: 6,791 tok/s 4K prefill, 163–172 tok/s MTP-K3)
xe-serve serve --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
  --tp 2 --mtp-k 3 --max-seq 262144 --port 8000

# Nano 95B — 1x Arc Pro B70 (32 GiB VRAM + 48–64 GiB RAM, 3-tier: 2,823 tok/s 64K prefill, 50–66 tok/s decode)
xe-serve serve --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
  --device 0 --moe-host-gb 42 --mtp-k 3 --moe-hot-profile ~/.cache/xe-serve/nano95b.nchp --max-seq 65536 --port 8000

# Flash 422B — 2x Arc Pro B70 (64 GiB VRAM + 64 GiB RAM + Gen4 NVMe: 1,010.5 tok/s 64K prefill, 7.6 tok/s GPU / 11.3 tok/s opt-in CPU-Cold)
xe-serve serve --model ~/models/NemoChonk.2026.Flash.422BA24B.MXFP4-MiSTRAL \
  --tp 2 --moe-host-gb 42 --mtp-k 3 --moe-hot-profile ~/.cache/xe-serve/flash422b.nchp --max-seq 65536 --port 8000

# Flash 422B — 4x or 8x Arc Pro B70 (general N-stage P2P pipeline; 8x holds all 241 GiB 100% VRAM resident!)
xe-serve serve --model ~/models/NemoChonk.2026.Flash.422BA24B.MXFP4-MiSTRAL \
  --pp auto --mtp-k 3 --max-seq 262144 --port 8000

# Optional thinking budget & opt-in CPU-Cold (NEVER default; only for 3-tier RAM-bound fast AVX2+FMA CPUs):
#   add: --thinking-token-budget 2048 --thinking-budget-message default
#   add: --moe-cpu-cold on   (or env XE_MOE_CPU_COLD=1)
```

### 1. Bit-Exact (`ndiff = 0`) Prefix Caching ON BY DEFAULT Everywhere
- **DeepSeek-V4.1-Flash (`748B`/`763B`, `--pp 1/2` & `--ep 2`)** and **GLM-5.3-Flash (`318B`, `--pp 1/2` & `--ep 2`)** now enable **lineage live-slot + checkpoint prefix caching by default** (`--prefix-cache`, `0` extra VRAM, `512 MiB` default host checkpoint budget via `--prefix-cache-mb`, opt-out `--no-prefix-cache`).
  - Large compressed KV / sparse MLA KV tables stay resident in VRAM indexed by `0..pos-1`, while compact sliding-window / KDA / compressor / DSpark / MTP ring states (`~5.5 MiB` on DeepSeek-V4.1, `~85 MiB` on GLM-5.3) are checkpointed in host RAM at:
    - **System + tools boundary** (`system_prefix_tokens >= 1024`) for cross-session prompt sharing.
    - **Pre-`<think>` boundary (`prompt_len - 1`)** whenever a prompt ends in `<think>`, so agent harnesses and chat clients that strip `<think>...</think>` from assistant history hit **99.99% cached tokens** on Turn 2+ instead of re-prefilling `30K–40K` tokens.
    - **Live turn-end** (`0 B` copy) for direct continuations.
  - Fails closed automatically if `--yoco-prefill-mode compact` is set or if any prefill aborts mid-flight.
  - **Verified live on `2× Arc Pro B70` (`64 GB` RAM, real model-card sampling `T=1.0, P=0.95`, `ndiff = 0` greedy parity vs `--no-prefix-cache`):**
    - **DeepSeek-V4.1-Flash (`763B` `1214` EXL3 `2.5bpw` + `--dspark 5` + `--yoco-prefill-keep auto`):** `34,266`-token streaming Turn 1 (`25.36 s` TTFT, `1,351.6 tok/s`, SSE keep-alive received) → Turn 2 (`<think>` stripped): **`34,265 / 34,289` cached (`99.93%`)**, **`1.65 s` TTFT (`15.4×` faster)**.
    - **GLM-5.3-Flash (`318B` EXL3 `2.5bpw` + Layer-45 MTP `K=2`):** `18,957`-token streaming Turn 1 (`16.48 s` TTFT, `1,150.4 tok/s`, SSE keep-alive received) → Turn 2 (`<think>` stripped): **`18,956 / 18,980` cached (`99.87%`)**, **`0.94 s` TTFT (`17.5×` faster)**.
- **Llama-3.1 / 3.3 & Qwen3 dense** now enable zero-copy live-slot prefix caching (`--prefix-cache`) by default, bringing default-on prefix caching across Qwen4, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.5/3.8, Gemma-4, and Llama/Qwen3 dense.

### 2. HTTP Streaming, Anti-`408` & Mid-Prefill Cancellation Hardening
- **Eliminates spurious `408 Request Timeout` on large agent prompts over WiFi / busy LANs:** raised default `--header-timeout` (`15s -> 60s`), `--keep-alive-timeout` (`15s -> 60s`), socket `SO_RCVTIMEO`/`SO_SNDTIMEO` (`30s -> 60s`), and HTTP read buffer (`4 KiB -> 64 KiB`), and enabled Linux TCP `SO_KEEPALIVE` (`TCP_KEEPIDLE=30`, `TCP_KEEPINTVL=10`, `TCP_KEEPCNT=3`).
- **Faster & safer SSE keep-alive heartbeats:** lowered default `--sse-keep-alive-interval` (`30s -> 15s`) so proxies and SDKs stay alive during long `30K–128K` prefills, and hardened partial non-blocking heartbeat writes so momentary WiFi backpressure drains cleanly instead of shutting down the stream.
- **Per-layer mid-prefill abort checks** on DeepSeek-V4.1-Flash and GLM-5.3-Flash (`--pp 1/2`): if a client disconnects or retries mid-prefill, the GPU stops at the next layer boundary instead of grinding through the full prompt.

---

## 3. Upgrade Steps (`v0.16.0` -> `v0.16.1`)

```bash
cd xe-serve
git fetch --tags
git checkout v0.16.1
./install.sh --install-bin          # installs the updated v0.16.1 kernel pack (incl. nemochonk_ops) & builds xe-serve
xe-serve --version                  # verify 0.16.1
```

Docker:
```bash
docker pull ghcr.io/sergiiob/xe-serve:v0.16.1
```

---

## 4. Verify & Optional Community Benchmark Report

1. Confirm `/v1/capabilities` reports `"version": "0.16.1"` and `"prefix_cache": true`.
2. Send two multi-turn chat requests to your running server and verify Turn 2 reports `prompt_tokens_details.cached_tokens > 0` and `"X-Xe-Cache-Status": "live"` or `"snapshot"`.
3. **Optional (ask the user first — never auto-upload):** share your real-sampling hardware results via `python3 tools/xe_release_bench.py report` and the [Native Hardware Benchmark template](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml), or request a new architecture with the [Model Request template](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml).
