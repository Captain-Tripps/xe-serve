---
name: xe-serve-adding-a-model
description: Use when adding a new model architecture, checkpoint variant, or sidecar to xe-serve — covering fail-closed detection, Day-0 Xe2 defaults, 8 banned anti-patterns, 1x->Nx multi-GPU, whole tool-calling, and the >=70% roofline gate.
---

# xe-serve adding a model

> **Jump:** §1 Day-0 Xe2 defaults · §2 8 banned anti-patterns · §3 EXL3 & multi-GPU · §4 8-step wiring checklist · §5 Pre-publish gate

Classify the work first and keep categories separate: **(1)** new architecture, **(2)** dimension/cadence variant, **(3)** quant packaging, **(4)** tokenizer/chat-template variant, or **(5)** drafter/MTP/loop/vision sidecar.

## 1. Day-0 universal Xe2 defaults (mandatory)

1. **Reuse shared primitives:** `kernels/xe2_common.h`, `qwen4_exl3*.cl` (`mul1` decode/verify/paired Split-K/MoE slab), `exl3_dense_prefill_l2.cl` (`2/9/12 MiB` SKU-capped L2-Strip), `attn_gqa_slm_{bf16,i8}_d{128,256,512}` (`xe2_ops_decode128`), and multi-row XMX DPAS FP8/INT8/BF16 kernels. Upgrade shared primitives rather than forking per-model copies.
2. **Dual-GRF Pareto split:** dispatch `M <= 16` kernels from `-D<MOD>_DECODE128_ONLY` `*_decode128` twins (`0 B` spill on `bmg_g21` & `bmg_g31`, `VER-019`); keep wide-register XMX/HC/router winners on `256-GRF` via `[TS-PROFILE]`.
3. **`[TS-MBU]` floor:** wire `src/ts_mbu.hpp` (`XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>`), targeting **`>= 85–90%` MBU** on dense/MoE/HC/`lm_head` (`>= 75%` routers).
4. **Zero-host-overhead runtime:** recorded command-list replay ON by default (with **single-sync in-graph sampled top-K + mass + `512 B` pinned D2H** so sampled `M=1` uses `1` sync/tok), `L0Runtime::launch()` (`KernelDispatchCache`), GPU top-64 + `min_p`, `clamp_spec_accepted_tokens()` + `SpecAdaptiveBackoff`, and default-ON bit-exact prefix caching (`LineagePrefixCache` or Tier-2 COW, `// h2d-batch-synced` restore).
5. **`1× → N×` multi-GPU & opt-in CPU-cold:** scale `--pp auto` across `1..N` GPUs (adjacent-hop P2P + pinned-host fallback + `2*(S-1)` wave-pipelined prefill); wire `hardware_policy.hpp`, `hardware_doctor.hpp`, `launcher_catalog.hpp`, and `xe-serve-rig-advisor`. Keep `--moe-cpu-cold auto|on|off` strictly opt-in (runtime CPUID + scalar fallback).

## 2. Eight banned first-pass anti-patterns

1. Arbitrary `dim` guards leaving `> 25%` of decode bytes in BF16 when FP8 `1×32 UE8M0` passes KL/top-1.
2. Scalar `for (t = 0; t < M)` linear-attention prefill — ship **chunkwise WY XMX DPAS** (`~6–10 ms/1K` vs `77.8 ms/1K`).
3. Host-synced CPU MoE grouping or `step < 4096` on resident MoE — require 100% GPU zero-sync grouping (`>= 64` tok/expert).
4. Scalar `uint4` B-matrix loads in dense XMX GEMMs — use Xe2 hardware 2D block reads (`0 B` spill).
5. Leaving verified `ndiff = 0` verify grouping or hot decode fusions behind off-by-default env flags.
6. Multi-sweep NVMe prefill on `> VRAM` MoE — use **1-sweep strip-layered `16K–32K` prefill + Prefill Slab Loans + `io_uring` `128-QD` `PRE_COLD` + `--moe-hot-profile`** (`>= 1,000 tok/s` @ `32K`).
7. Disabling reasoning on complex demos or skipping automated `errors == 0` / luminance / motion quadrant checks.
8. Hardcoding a 2-GPU cap or defaulting AVX2 CPU-cold ON.

## 3. EXL3-first, dense vs sparse MoE & multi-GPU rules

- **EXL3 (`mul1` only):** routed bitrates in `2.0/2.5/3.0/3.5/4.0/5.0/6.0`, matched `q/k/v` storage, `spillMemSize == 0`, clean auto-disable of incompatible sidecars. Register `--exl3-prefill-dtype auto|fp16|int8|int4` per engine (`int8` on Qwen3.8/Llama, exact `fp16` on Gemma-4 12B, `int4` strictly opt-in) and allocate all scratch (`d_exl3_sx_`/`d_exl3_xhat_`) + kernels in every engine accepting the policy.
- **Dense vs Sparse MoE:** measure `V(M)/V(1)` at `M = 1,4,8,16` (and `XE_LOG_UNIQUE_EXPERTS=1` for MoE). Dense uses `long acc64` digit-DPAS (`K > 1024`), KV ladder (`bf16 -> int8 -> k8v4`), compact `32K` INT8 drafter head (never `2 GB` BF16), Tier-2 COW cache, and `DenseBatchScheduler`. Sparse MoE uses 1:1 VMEM paged KV (or FP8 DSA KV), 3-tier `VRAM -> <= 2 GiB pinned RAM (HostPinBudget) -> io_uring NVMe`, and VRAM-tiered drafters (`MTP` on `10–16 GB`, `DFlash-2`/`Glimpse`/`DSpark` on `24–32 GB+`).
- **Topology:** `--tp 2` ships on Qwen4 (`qwen4_moe`/`qwen4_exp`), Qwen3.5/3.8 Hybrid, and NemoChonk; reject unsupported `--tp`/`--pp`/`--ep`/batching flags fail-closed at CLI validation.

## 4. Eight-step wiring sequence

1. **Detection (`src/main.cpp`, `src/checkpoint_inspect.*`):** fail closed on GGUF, malformed `config.json`/`params.json`, or unknown `model_type`; wire `xe-serve inspect --json --verify-sha256`.
2. **Census (`tools/xe_census.py`):** inventory tie-embeddings, layer cadence, norms, RoPE/NoPE, residual streams, sidecars, and per-tensor quant/scales.
3. **Streaming load (`src/safetensors.hpp`):** `SafetensorsStore::H2DStream` (`O_DIRECT` + `POSIX_FADV_DONTNEED`); reject missing/mistyped/overflowing tensors by exact name.
4. **Engine (`src/*_model.*`):** validate config, dynamic scratch bounds (`(size_t)M * K <= scratch_elems`, `chunk <= 0 -> kMaxPrefill`), KV/state rollback, persistent workers (`ensure_cold_ring()` before `cold_uring_active()`), NVMe-gated PP micro-chunking, zero per-token heap allocs (`G3`), and parity matrix compliance (`G5`, `tests/test_engine_parity_matrix.py`).
5. **Kernels (`kernels/build_all.sh`, `install.sh`):** register new stems in `KERNEL_STEMS` / `src/hardware_doctor.hpp`.
6. **Tokenizer, reasoning & whole tool calling (`src/tokenizer.*`, `src/eos_ids.hpp`):** never reuse Qwen `<think>` for distinct tags. Prove token-for-token `chat_template.jinja` parity + streaming/non-streaming parse across **OpenAI Chat, Anthropic Messages, and OpenAI Responses** before `supports_tool_calling()` returns `true`.
7. **HTTP (`src/http_server.cpp`):** route through `prepare_openai_request` → `run_generation`; return HTTP 400 before SSE headers on unsupported knobs.
8. **CPU tests (`tests/cpu_suites.py`):** add config, quant, KV/state, tokenizer/reasoning, tool-calling (`test_tool_calling.py`), and fail-closed tests; register every file in `cpu_suites.py`.

## 5. Pre-publish gate

Run the canonical ladder in **`xe-serve-contracts §8`**, verify `[TS-MBU] >= 80%` + `[TS-PROFILE]` zero-sync prefill, pass an independent adversarial check (**`ndiff = 0`** + **`>= 70%` achievable roofline**), and update `README.md` (`<= 200` lines), `AGENTS.md`, `CHANGELOG.md`, and `skills/xe-serve-model-playbooks/` with zero privacy leaks.
