---
name: xe-serve-adding-a-model
description: Step-by-step contributor playbook for adding a model architecture or checkpoint variant to xe-serve: fail-closed model_type detection, Day-0 universal Xe2 defaults, EXL3-first loading, 1x->Nx multi-GPU baseline, tokenizer/tools/reasoning, tests, roofline audit, and independent pre-publish gate.
---

# xe-serve adding a model

Adding a model is a compatibility and roofline contract, not a shape-guessing exercise. Classify the change first: (1) new architecture, (2) dimension/cadence variant of an existing family, (3) new quantization packaging, (4) tokenizer/chat-template variant, or (5) drafter/MTP/loop/vision sidecar. Keep categories separate.

## 1. Day-0 universal engine defaults (mandatory for every family)

Every new engine inherits these shared defaults on Day 0 — never reinvent slow per-model paths:

1. **Shared high-MBU kernel primitives:** reuse `qwen4_exl3*.cl` (`mul1` decode/verify/paired Split-K/MoE slab), `exl3_dense_prefill_l2.cl` (SKU-capped `2/9/12 MiB` L2-Strip dense prefill), `attn_gqa_slm_{bf16,i8}_d{128,256,512}` (`xe2_ops_decode128`), and multi-row XMX DPAS FP8/INT8/BF16 kernels. Upgrade the **shared** primitive when missing a capability.
2. **Lean `128-GRF` decode / `256-GRF` prefill split:** dispatch `M <= 16` kernels from `-D<MOD>_DECODE128_ONLY`-guarded `*_decode128` modules (`0 B` spill on `bmg_g21` & `bmg_g31`, `VER-019`). Use `[TS-PROFILE]` Pareto filtering so wide-register XMX/HC/router winners stay on `256-GRF`.
3. **MBU floor & `[TS-MBU]` instrumentation:** wire `src/ts_mbu.hpp` (`XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>`) into decode projections. Target **`>= 85–90%` MBU** on dense, MoE, HC/mixer, and `lm_head` linears (`>= 75%` on narrow routers).
4. **Zero-host-overhead runtime & speculation:** recorded command-list replay ON by default (including **single-sync in-graph sampled top-K + mass + compact `512 B` pinned D2H** so sampled `M=1` runs `1` sync/tok with zero full-vocab D2H), all launches via `L0Runtime::launch()` (`KernelDispatchCache`), GPU top-64 sampling (with `min_p`), `clamp_spec_accepted_tokens()` (`#189`) + `SpecAdaptiveBackoff` (`src/spec_adaptive_backoff.hpp`), and default-ON bit-exact prefix caching (`LineagePrefixCache` or Tier-2 COW, `// h2d-batch-synced` restore).
5. **`1× → N×` multi-GPU baseline & opt-in CPU-cold:** scale `--pp auto` across `1..N` GPUs (`2×`, `4×`, `8×`+) with per-hop GPU-Direct P2P (automatic pinned-host fallback across root complexes) and `N`-stage wave-pipelined chunk prefill (`2*(S-1)` double-buffered handoff buffers). Wire into `src/hardware_policy.hpp`, `src/hardware_doctor.hpp`, `src/launcher_catalog.hpp`, and `skills/xe-serve-rig-advisor/SKILL.md`. Keep CPU-cold / AVX2 offload strictly opt-in (`--moe-cpu-cold auto|on|off`), with runtime CPUID + scalar fallback.

## 2. Eight banned first-pass anti-patterns (NemoChonk post-mortem)

No model ships until all eight are eliminated:

1. **Arbitrary dimension guards disabling FP8 dense weights** (e.g. `dim >= 4096` left `35%` of Nano 95B decode bytes in BF16). Audit bytes via `[TS-MBU]`; never leave `> 25%` of decode bytes in BF16 when FP8 `1×32 UE8M0` passes KL/top-1.
2. **Scalar `for (t = 0; t < M)` linear-attention prefill** (`77.8 ms / 1K`). Ship **chunkwise WY XMX DPAS** (`~6–10 ms / 1K`) for every DeltaNet/GDN/GDP/Mamba mixer.
3. **Host-synced CPU counting-sort MoE grouping or undersized prefill chunks (`step < 4096`).** Resident MoE prefill requires 100% GPU-side zero-sync grouping and `step >= 4096` (`>= 64` tok/expert).
4. **Scalar `uint4` B-matrix loads in dense XMX GEMMs** (`90.9 ms / 1K`). Use Xe2 hardware 2D block reads (`0 B` spill on `bmg_g21` & `bmg_g31`).
5. **Verified `ndiff = 0` speedups left behind opt-in env vars + `~100` unfused launches/tok.** Enable verify-width MoE grouping and hot decode fusions by default.
6. **Multi-sweep NVMe prefill on `> VRAM` MoE** (`step = 4096` forced `8×` `122 GiB` sweeps). Adopt `glm5_next_engine.cpp`'s **1-sweep strip-layered `16K–32K` prefill + Prefill Slab Loans**, raw `io_uring` (`128-QD O_DIRECT` + `PRE_COLD`), and `--moe-hot-profile` warm starts (`>= 1,000 tok/s` @ `32K`).
7. **Unverified showcase media / disabled reasoning on complex demos.** Keep reasoning enabled on shader/coding demos and gate media on automated `errors == 0`, non-black luminance, and frame-diff motion across `100%` of quadrants.
8. **Hardcoding a 2-GPU cap or defaulting AVX2 CPU-cold ON.** Always scale `--pp auto` `1× → N×` and keep CPU-cold strictly opt-in.

## 3. EXL3-first format & multi-GPU rules

Target native **EXL3 (`mul1`)** first for new checkpoints (`src/*_exl3.hpp`, `docs/EXL3-CONVERSION-GUIDE.md`):

- **Fail-closed checks:** `mul1` codebook only; expert bitrates in `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0`; matching `q/k/v` storage; load-time `spillMemSize == 0`; auto-disable incompatible embedded non-BF16 vision / EXL3 MTP sidecars cleanly.
- **L2-Strip dense prefill & shared enum wiring:** register `--exl3-prefill-dtype auto|fp16|int8|int4` per engine (INT8 on Qwen3.8-27B & Llama-3.1 8B; exact FP16 on Gemma-4 12B where 48L residual + softcap amplifies INT8 noise; `int4` strictly opt-in). Whenever adding or accepting an enum value (`Exl3PrefillDtype::Int4`, KV formats), allocate all required activation scratch (`d_exl3_sx_`/`d_exl3_xhat_`) and kernel handles in **every** engine that accepts the policy, or fail closed at load time. Gate any INT8 default on `3 × 2048` KL vs FP16 (`<= 2.0e-3`).
- **Kernel manifest:** add any new `.cl` module to `kernels/build_all.sh` and `install.sh` `KERNEL_STEMS` (`35` required + `3` optional modules = `105` required / `114` total files in `v0.17.0`+; never hardcode stale `29`/`87` counts).
- **`--tp 2` support:** currently wired for **Qwen4 (`qwen4_moe`, `qwen4_exp` / `Qwen3.8-180B`)**, **Qwen3.5/3.8 Hybrid**, and **Mistral 5 / NemoChonk**. Other engines reject unsupported `--tp` / `--pp` / `--ep` combinations cleanly at CLI validation (`src/main.cpp`).

## 4. Dense vs Sparse MoE / Hybrid bring-up checklist

Measure `V(M)/V(1)` at `M = 1, 4, 8, 16` first (plus `XE_LOG_UNIQUE_EXPERTS=1` for MoE union `U(M)`):

- **Dense model:** XeBit4/EXL3 (`long acc64` digit recombination for `K > 1024`), `decode128` twin + XMX attention, KV ladder (`bf16 -> int8 -> k8v4`), compact `32K` INT8 block drafter (`DSpine B=16` / `XeDraft 5L`, never a `2 GB` BF16 draft head), Tier-2 COW prefix cache, `--prefill-layer-slice N`.
- **Sparse MoE / Hybrid:** unified 2 MiB paged KV (or compact FP8 DSA KV), `BF16` recurrent state option (`XE_GDN_SSTATE=bf16` pattern), 3-tier MoE (`VRAM -> <= 2 GiB pinned RAM slabs -> O_DIRECT/io_uring NVMe`), drafter tiered by VRAM (`MTP K=2..3` + `SuffixDrafter` on `10–16 GB`; `DFlash-2` / `Glimpse v1` / `DSpark` on `24–32 GB` & `2×`).

## 5. Step-by-step wiring contract

1. **Detection & inspect (`src/main.cpp`, `src/checkpoint_inspect.*`):** reject GGUF, malformed/missing `config.json` (or `params.json` for NemoChonk), and unsupported `model_type` fail-closed. Add `--json` / `--verify-sha256` support in `xe-serve inspect`.
2. **Inventory (`tools/xe_census.py`):** record embeddings/head sharing, dense/MoE/recurrent geometry, norms, RoPE/MRoPE/NoPE, residual streams, vision, auxiliary heads, and per-tensor quant/scale layouts.
3. **Streaming load (`src/safetensors.hpp`):** use `SafetensorsStore::H2DStream` (two aligned 16 MiB banks, `O_DIRECT` + fallback, `POSIX_FADV_DONTNEED`). Reject missing tensors, wrong dtypes, malformed scales, and byte-range overflow naming the exact tensor.
4. **Engine invariants (`src/*_model.*`):** follow the closest existing engine without copying wholesale. Document and test config validation, scratch sizing, KV/state layout, batch/depth shapes, sampling, slot reset, and explicit rejection of unsupported TP/PP/EP/spec/vision/batching flags.
5. **Performance & hygiene guardrails:** zero scalar XVE matmuls or 1-SG attention; zero per-layer `sync()` storms or redundant `IN_ORDER` barriers; `max_m_ >= 512` (map `chunk <= 0` to `kMaxPrefill`); persistent worker pools (no per-chunk `std::async`); `ensure_cold_ring()` before `cold_uring_active()`; gate PP2 micro-chunking on `nvme_expert_offloading()`; zero per-token heap churn (reuse `JsonGrammar` DFA/mask caches); wire `decode_slots`/drafters into `serve` or fail closed.
6. **Tokenizer, reasoning, tools & EOS (`src/tokenizer.*`, `src/eos_ids.hpp`):** wire `canonical_model_family`, `encode_chat`, `supports_tool_calling()`, `chat_tool_choice_prefill`, `reasoning_block`, and `ReasoningSplitter` (never reuse Qwen `<think>` for repeated/different control tags). **Native tool calling ships whole:** render (token-for-token vs official `chat_template.jinja`) + streaming/non-streaming parse across OpenAI Chat, Anthropic Messages, and OpenAI Responses before setting `supports_tool_calling() == true`.
7. **HTTP pipeline (`src/http_server.cpp`):** route through shared `prepare_openai_request` / `run_generation`. Validate unsupported knobs as HTTP 400 before SSE headers.
8. **CPU-first tests (`tests/cpu_suites.py`):** add config, layout, quant/packing, KV/state, tokenizer/template/reasoning, tool-calling (`tests/test_tool_calling.py`), and fail-closed regression tests. Register every test in `tests/cpu_suites.py` (CI-wiring gate 9).

## 6. Verification, roofline & pre-publish gate

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/cpu_suites.py --group cpp,py
./tools/sync_xpu_skill.sh --check
./kernels/build_all.sh                                   # 0 B spill on bmg_g21 & bmg_g31
python3 tests/release_smoke_matrix.py --model <dir>      # live ndiff = 0 smoke
```

Before pushing or announcing a new model family:

1. **Roofline audit (`XE_SERVE_TS_PROFILE=1`):** `[TS-MBU]` decode (`>= 80%` major projections, `<= 25%` avoidable BF16 bytes, zero host syncs) + `[TS-PROFILE]` prefill (`M = 1024 / 4096`: zero CPU syncs, XMX + 2D block reads, `>= 1,000 tok/s` @ `32K` on `> VRAM` MoE).
2. **Independent adversarial verifier pass:** `ndiff = 0` parity (spec, multi-GPU, chunkwise vs scalar, FP8 KL/top-1), **`>= 70%` achievable roofline**, media `errors == 0` / luminance / motion check if publishing visuals, and full repo gates green.
3. **Docs & privacy:** update `README.md` (keep `<= 200` lines), `AGENTS.md` picker (measured figures only), `CHANGELOG.md`, focused playbook in `skills/xe-serve-model-playbooks/`, and verify zero private paths/IPs/hostnames/attribution.

## PR checklist

- [ ] Explicit `model_type` detection & fail-closed `xe-serve inspect`.
- [ ] Streaming bounded load, DMA-safe `h2d`, zero filename/shape quant guessing.
- [ ] Day-0 universal defaults + zero NemoChonk anti-patterns + `1× → N×` `--pp auto` + opt-in CPU-cold.
- [ ] Complete tokenizer/reasoning/tools (Chat + Messages + Responses) + fail-closed EOS.
- [ ] CPU tests in `cpu_suites.py`, static/manifest/0-spill gates green, `[TS-MBU]` + independent verifier sign-off.
- [ ] Docs, focused model playbook, `CHANGELOG.md` updated and privacy-clean.
