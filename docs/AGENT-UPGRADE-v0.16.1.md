# Agent Upgrade Guide — `xe-serve v0.16.1`

> **Binary-only patch release — ZERO kernel-pack rebuild or re-download required if you are already on `v0.16.0`!**
> `v0.16.1` reuses the exact `v0.16.0` kernel pack (`xe-serve-kernels-v0.16.0.tar.gz`, SHA-256 `426ad7a28fdb664b4c0fe4d127547a80afb25260ee2089e45d018fa33d60a899`, `99` required files across `33` required modules, `0 B` spill on `bmg_g21` & `bmg_g31`).

---

## 1. Pick Your Exact Setup First (Contributor Skills)

Ask your agent to load the narrowest skill before pulling weights or choosing launch flags:
- **[`skills/xe-serve-rig-advisor/SKILL.md`](../skills/xe-serve-rig-advisor/SKILL.md)** — 4-step GPU × RAM × CPU × storage decision engine across all 8 model families with safe `--moe-host-gb` caps and exact copy-paste recipes (all with `--prefix-cache` ON).
- **[`skills/xe-serve-quant-finder/SKILL.md`](../skills/xe-serve-quant-finder/SKILL.md)** — inspect public Hugging Face EXL3 / XeBit / FP8 checkpoints before downloading (`tools/xe_check_hf_quant.py`).
- **[`skills/xe-serve-model-playbooks/SKILL.md`](../skills/xe-serve-model-playbooks/SKILL.md)** — model-specific setup playbooks (DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen4, Gemma-4, Qwen3.8, NemotronH, Llama-3.1/3.3, Inkling-2).

---

## 2. What Changed in `v0.16.1`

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
./install.sh --install-bin          # reuses your existing v0.16.0 kernel pack; fast incremental rebuild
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
