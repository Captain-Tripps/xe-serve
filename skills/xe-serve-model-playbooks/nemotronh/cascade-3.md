# NemotronH / Cascade-3 (`30B-A3B`) focused playbook

> **Jump:** §1 Architecture & sampling contract · §2 Multi-user batching (`C=1..8`) & DFlash SSM cache (`v0.19.0`) · §3 Recipes & verified B70 receipts

## 1. Architecture & sampling contract (`src/nemotron_h_model.*`, `src/nemotron_h_dflash.*`, `src/nemotron_h_prefix_cache.hpp`)

- **52-layer hybrid Mamba-2 / GQA / MoE:** `23` Mamba-2 SSM layers + `6` GQA attention layers (`head_dim = 128`) + `23` MoE layers (`128E top-6`, `H = 2688`), supporting `xebit4_mixed` and native EXL3 (`mul1`).
- **Model-card real sampling:** **`T=1.0, top_p=0.95, top_k=0`** (nucleus sampling without `top_k`). `DenseBatchScheduler` uses opt-in GPU top-64 + softmax-mass readback (`has_top64_`) so `top_k = 0` avoids per-step full `131,072`-logit D2H readback during batched serving.
- **Native XML tool calling (Cascade-3):** full streaming and non-streaming support across OpenAI Chat, Anthropic Messages, and OpenAI Responses.

## 2. Multi-user batching (`C=1..8`) & DFlash SSM prefix cache (`v0.19.0`)

- **Continuous batching (`--max-concurrent 1..8`):** per-slot conv/SSM/KV arrays and 4 `0 B`-spill slot-indexed kernels (`nh_mamba_conv_silu_step_slots_bf16`, `nh_mamba_ssm_step_slots_bf16`, `nh_qkv_rope_store_slots_bf16`, `attn_gqa_bf16_d128_slots`). `8` slots add `+1.84 GiB` total VRAM (`+1.50 GiB` KV, `+0.37 GiB` Mamba state at `max_seq=33,000`) with **`0.00%` `C=1` regression**.
- **DFlash + `LineagePrefixCache` together (default ON):** `drafter_ctx_pos` + `rewind_to(pos)` + `restore_for_dflash(...)` allow `--dflash` to reuse the `~46.8 MiB` SSM prefix cache across multi-turn conversations and shared system prompts (`--no-prefix-cache` rolls back cleanly).
- **Exactness (`ndiff = 0`):** verified bit-exact over HTTP across `C=8` simultaneous (`0 / 4,096` diff), `C=8` staggered (`0 / 4,096` diff), and 3-turn `--dflash` + prefix cache (`0 / 3,005` diff).

## 3. Recipes & verified `1× Arc Pro B70` receipts (`T=1.0, top_p=0.95, top_k=0`)

```bash
# Multi-user serving (up to 8 concurrent users / agents — 2.97x throughput, 35.9x faster TTFT)
xe-serve serve --model ~/models/Nemotron-Labs-Cascade-3-30B-A3B-XeBit4 --max-concurrent 8 --port 8000

# Single-user low-latency with DFlash K=7 + default-ON SSM prefix cache (10-16.4x faster multi-turn TTFT)
xe-serve serve --model ~/models/Nemotron-Labs-Cascade-3-30B-A3B-XeBit4 \
  --dflash ~/models/nemotron-h-dflash --dflash-k 7 --port 8000
```

| Scenario (`1× B70`, `n=3` alternating rounds) | Before | After (`v0.19.0`) | Delta |
|---|---:|---:|---:|
| **8 users at once (`256` tok each, aggregate)** | `123.27 tok/s` (`16.61 s` wall) | **`365.53 tok/s`** (`5.60 s` wall) | **`2.97×`** |
| **8 users TTFT (median / max)** | `7.31 s` / `14.57 s` | **`0.20 s`** / **`0.39 s`** | **`35.9×` faster** |
| **1 user serial decode (`512` tok)** | `124.96 tok/s` | **`124.96 tok/s`** | **`0.00%` regression** |
| **DFlash `K=7` `8K` multi-turn TTFT (Turn 1 / 2 / 3)** | `1.45 s` / `1.52 s` / `1.52 s` | **`0.09 s`** / **`0.15 s`** / **`0.15 s`** | **`16.4×` / `10.0×` / `10.1×`** |

*Hardware scope: `1× Arc Pro B70` (`32 GB`). Native `B580`/`B50`/`B60` receipts not yet measured.*
