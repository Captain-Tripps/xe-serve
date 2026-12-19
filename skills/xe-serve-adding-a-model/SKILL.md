---
name: xe-serve-adding-a-model
description: Step-by-step contributor playbook for adding a model architecture or checkpoint variant to xe-serve: fail-closed model_type detection, inspect support, streaming safetensors loading, engine wiring, tokenizer/chat-template/reasoning integration, tests, audits, release smoke, documentation, and changelog.
---

# xe-serve adding a model

Adding a model is a compatibility contract, not a shape-guessing exercise. A mergeable PR makes the checkpoint self-describing, fails closed on every unsupported field, keeps host memory bounded during load, wires tokenizer/protocol behavior deliberately, and proves correctness with CPU tests before GPU smoke.

Use this skill together with the architecture/contracts skills. Load the quantization, KV, speculative, or protocol skill for the specific subsystem the model touches.

## 0. Classify the work before writing code

Decide which of these you are adding:

1. a genuinely new architecture;
2. a variant of an existing family with different dimensions or layer types;
3. a new quantization/checkpoint packaging of an existing architecture;
4. a tokenizer/chat-template-only variant;
5. a drafter, MTP head, loop adapter, or vision tower attached to an existing target.

Do not blur these categories. A quantization variant normally belongs in the loader/quant path; a new recurrence or attention shape belongs in an engine; a chat-format-only difference may not need a new engine at all.

### Day-0 Universal Engine Defaults (Mandatory for EVERY Model — Never One-Offs)

Every model family in `xe-serve` must ship with these engine-wide defaults on Day 0 instead of patching them in later per model:

1. **Shared high-MBU kernel primitives first:** Reuse the shared `qwen4_exl3*.cl` (`mul1` decode/verify/paired Split-K/MoE slab), `exl3_dense_prefill_l2.cl` (SKU-capped `2/9/12 MiB` L2-Strip dense prefill), `attn_gqa_slm_{bf16,i8}_d{128,256,512}` (128-GRF cooperative SLM FlashDecoding in `xe2_ops.cl`), and multi-row XMX DPAS FP8/INT8/BF16 primitives instead of writing bespoke 1-row/WG or scalar per-model linears or attention. If a shared primitive is missing a capability or underperforming, upgrade the **shared** primitive so all engines benefit automatically.
2. **Lean 128-GRF decode / 256-GRF prefill split:** Dispatch `M <= 16` decode/verify/MoE/attention kernels from `*_decode128` (`0 B` spill on `bmg_g21` & `bmg_g31`, covered by `VER-019`) using `-D<MOD>_DECODE128_ONLY` preprocessor guards so `_decode128` twins stay lean (no duplicate dead prefill kernels). Use per-kernel `[TS-PROFILE]` Pareto filtering when splitting `128-GRF` vs `256-GRF` so wide-register XMX/HC/router winners stay in `256-GRF`.
3. **Per-layer MBU floor & `[TS-MBU]` instrumentation:** Wire `src/ts_mbu.hpp` (`XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>`) into every new engine's decode projections and audit `[TS-MBU]` before release. Target **`>= 85–90%` MBU** on dense, routed MoE, HC/mixer, and `lm_head` projections and **`>= 75%` MBU** on narrow routers; treat any `< 85%` linear as a bring-up defect.
4. **Zero-host-overhead runtime & speculative defaults:** Enable recorded Level-Zero command-list replay for stable decode/verify shapes, route all launches through `L0Runtime::launch()` (universal `KernelDispatchCache`), use certified GPU top-64 sampling (including `min_p`), wire `clamp_spec_accepted_tokens` + history-only `SpecAdaptiveBackoff` (`src/spec_adaptive_backoff.hpp`) on every speculative path, keep lineage prefix caching ON by default (`ndiff = 0`, single-sync `// h2d-batch-synced` restore), and pass `docs/RELEASE-CONDITIONS.md` before declaring speeds.

### Day-0 Xe2 Bring-Up Checklist: Dense vs Sparse MoE / Hybrid (`v0.14.0`, `docs/DRAFTING-ARCHITECTURE.md`)

Apply these silicon-proven priorities on Day 0 instead of rediscovering them:

- **Measure `V(M)` and `U(M)` first:** before choosing `K`, drafter depth, or block size, measure verify scaling `V(M)/V(1)` at `M = 1, 4, 8, 16` — and for MoE run `XE_LOG_UNIQUE_EXPERTS=1` to measure real expert union `U(M)` (e.g. Qwen4 live B70 `U(8) = 28–35`, `ρ ≈ 0.54`, `V(8)/V(1) ≈ 1.60x`).
- **New Dense model (e.g. `Muse Glimmer 1.5 30B`, `Qwen4-27B Dense`, `Gemma-4`, `Llama`):**
  1. **Format priority:** support native `EXL3 (mul1)` (`qwen4_exl3_decode128` + `exl3_dense_prefill_l2`) AND any official QAT checkpoint (`fractional_q4` `INT4w/INT8a`, `NVFP4`, `BF16`, `XeBit4`) fail-closed; **NEVER** lower activation precision below the checkpoint's QAT contract (discard uncalibrated `W4A4`).
  2. **Three-regime 0-ULP linear stack (`128-GRF` decode/verify + `256-GRF` L2-Strip prefill):**
     - Transpose linear group scales `Wsc/Woff` to `[G, N]` at load time (keep `embed_tokens` untransposed `[V, G]`), fuse `[Q|K|V|Gate]` at load time (`0 B` extra VRAM), and fuse `M=1` `MLP gate+up` (`SiLU`).
     - `M = 1`: 2-row/SG `128-GRF` uniform-branchless `dp4a` GEMV (`>= 85–97%` MBU).
     - `M = 2..16`: single-launch direct register-unpack `128-GRF` XMX (`0 B` SLM, `0` barriers, `0-ULP ndiff = 0` with `M = 1`, flat `V(16)/V(1)`).
     - `M > 16`: `16 MiB` L2-Strip Dequant-Once + `256-GRF` hardware-2D-block-read XMX (`prefill_chunk_cap = 4096` on `>= 20 GiB` GPUs / `2048` on `16 GiB` cards).
  3. **Attention & KV ladder:** ship grouped-by-`hkv` cooperative `128-GRF` SLM Split-KV FlashDecoding with **fixed `n_splits` per layer type** (`0-ULP M`-invariant `ndiff = 0`, `16×` KV reuse) + hybrid SWA ring margin `sliding_window + prefill_chunk_cap` (zero-copy `O(1)` speculative rollback) + compact KV (`bf16` -> `int8` / `int4` / `k8v4`) targeting `1M` single-card context whenever the architecture supports it.
  4. **Multi-GPU & speculative drafting:** wire zero-host-sync GPU P2P BF16 AllReduce (`M <= 16`) + `INT8` BCS P2P (`M > 16`) + `XE_TP_NO_P2P=1` parity, balanced `1024`-tok wave-pipelined `--pp auto` (`1..N` GPUs), 2-stage parallel GPU top-64 (`~22 µs`), `DFlash-2` (`K = 1..15`, calibrating `SpecAdaptiveBackoff` for `dflash_k >= 4` and sweeping optimal `K` per GPU count, e.g. `K=11` on `1× B70`, `K=15` on `2× B70`), `LineagePrefixCache` (default ON), and **native Day-0 GPU vision** whenever the checkpoint includes a vision tower (reusing `mg_bf16_gemm_xmx_bf16` over a tiny dequant scratch so weights stay compact in VRAM).
- **New Sparse MoE or Hybrid GDN/Mamba model (e.g. `Qwen4-Next`, `Qwen3.8`, `Nemotron-H`):**
  1. Wire unified 2 MiB paged KV + `k8v4` (if full-attn `D=256`) + **`BF16` recurrent state** (`XE_GDN_SSTATE=bf16` pattern: `2x` less state VRAM with FP32 accumulators and dtype-tagged snapshots/graph keys) + 3-tier MoE cache (`VRAM -> pinned RAM -> O_DIRECT NVMe`) for `10–16 GB` cards.
  2. Tier drafting by card VRAM: **MTP (`K=2..3`) + Suffix** on `10–16 GB` cards (zero extra drafter VRAM, maximizing MoE cache slots); **DFlash-2 / XeDraft (`5L` W8A16, independent drafter graph replay, engine-as-teacher)** + `C=16` Swarm on `24–32 GB` & `2× TP=2`. Skip GDN tree drafting (adaptive chains beat 16-row GDN trees by `12–37%`).
  3. Qualify with `--eval-prefill-logits` full-vocab KL + `--nc2-known-bad` (`tests/quality_gate_suite.py`) and cross-release real-sampling benchmarks (`tools/xe_release_bench.py`).

### First-Pass Anti-Patterns (NemoChonk / Mistral 5 Post-Mortem — NEVER Repeat)

A new model family is **not** ready to publish when it merely produces tokens; it must hit peak Xe2 silicon on Day 0. Every failure below happened in the NemoChonk first pass and is permanently banned:

1. **Arbitrary dimension guards disabling FP8 dense weights:** Gating `fp8_large_dense` on `dim >= 4096` left Nano 95B's `32` GDP projections (`1.82 GiB/GPU/tok`) in BF16 (`4.12 ms`, `35%` of decode), throwing away `~2×` decode bandwidth and `4.3 GiB/GPU` VRAM. *Rule: Audit every dense projection's byte traffic via `[TS-MBU]` on Day 0; never leave `> 25%` of decode bytes in BF16 when FP8 `1×32 UE8M0` passes KL/top-1 fidelity gates.*
2. **Scalar serial recurrence for linear-attention prefill:** Running a token-by-token `for (t = 0; t < M)` scalar recurrence during prefill (`77.8 ms / 1K tok` on GDP `H=3`) instead of **Chunkwise WY XMX DPAS** (`~6–10 ms / 1K tok`, `8–10×` faster). *Rule: Every linear-attention / DeltaNet / GDP / Mamba mixer MUST ship a chunkwise XMX DPAS prefill kernel before publishing.*
3. **Host-synced CPU counting-sort MoE grouping + undersized prefill chunk:** Doing `d2h(topk_ids) + rt->sync()` on every MoE layer (`28` syncs/chunk -> `~95 ms` gaps + TP2 rank skew) and capping `step = 1024` (only `~20` tok/expert -> half-empty XMX tiles and `4×` redundant expert weight reads). *Rule: Resident MoE prefill MUST use 100% GPU-side zero-sync grouping + wide `step >= 4096` chunks so each expert amortizes weights over `>= 64` tokens.*
4. **Scalar `uint4` weight loads in XMX GEMM:** Loading B-matrix tiles with scalar `uint4` reads (`90.9 ms / 1K tok`) instead of Xe2 hardware 2D block reads (`intel_sub_group_2d_block_read_16b_32r16x2c` / `64M×128N`). *Rule: All dense prefill GEMMs MUST use hardware 2D block reads verified `0 B` spill on both `bmg_g21` and `bmg_g31`.*
5. **Shipping MTP verify optimizations disabled behind opt-in env vars + leaving ~100 unfused launches/tok:** Leaving `XE_NC_SMALL_GROUP` off by default wasted `2×` MoE weight reads during MTP-K3 verify, and unfused `moe_reduce + tp2_ar_latent`, `add + tp2_ar`, and `wide_write + wide_read` burned `~1 ms/tok` in launch + DRAM round-trips. *Rule: Enable verified `ndiff = 0` verify-width grouping and hot decode fusions by default — never ship core speedups behind off-by-default env flags.*
6. **Multi-sweep NVMe prefill & missing 3-tier playbooks on `> VRAM` MoE (Flash 422B):** Capping `step = 4096` forced `8` full `122 GiB` NVMe sweeps on a `32K` prompt (`~200 tok/s`) instead of reusing `glm5_next_engine.cpp`'s **1-sweep strip-layered `16K–32K` prefill + Prefill Slab Loans**, raw-syscall `io_uring` (`128-QD O_DIRECT` + `PRE_COLD`), and `--moe-hot-profile` warm starts from `deepseek_v41_model.cpp`. *Rule: Any `> VRAM` MoE model MUST adopt 1-sweep strip-layered prefill, slab loans, `io_uring` `O_DIRECT`, and hot-profile preloading on Day 0.*
7. **Unverified showcase videos & crippled reasoning mode:** Generating 3D showcase videos with `reasoning_effort: "off"` caused GLSL syntax/black-screen failures in `3` of `4` quadrants, yet videos went out without an automated fail-closed check confirming every quadrant had `0` JS/WebGL errors, non-black frames, and measurable motion. *Rule: Never disable reasoning on complex shader/coding demos without verifying quality, and gate every published showcase clip/screenshot on automated error, luminance, and frame-diff motion checks across `100%` of quadrants.*
8. **Hardcoding a 2-GPU cap or enabling AVX2 CPU-cold by default (PERMANENT ALL-ENGINE BASELINE):** Capping `--pp auto` / P2P links / wave-pipelined prefill at `2` GPUs strands `4×` / `8×` multi-GPU workstations, and defaulting AVX2 CPU-cold hurts VRAM-rich rigs and non-AVX2/low-bandwidth CPUs. *Rule (Day-0 baseline for EVERY engine):*
   - **Scale `--pp auto` cleanly from `1×` to `N×` GPUs (`2×`, `4×`, `8×`+)** with per-hop GPU-Direct P2P chains (automatic pinned-host fallback across PCIe root complexes) and `N`-stage wave-pipelined chunk prefill (`2*(S-1)` double-buffered handoff slots).
   - **Map user hardware first on Day 0:** wire the engine into `src/hardware_policy.hpp`, `src/hardware_doctor.hpp` (`xe-serve doctor --model <dir>`), `src/launcher_catalog.hpp`, and `skills/xe-serve-rig-advisor/SKILL.md`.
   - **Keep CPU-Cold / AVX2 offload strictly OPT-IN (`--moe-cpu-cold auto|on|off` / `XE_*_CPU_COLD`), NEVER default:** require runtime CPUID + scalar fallback, and only enable it when explicitly requested or when the hardware policy confirms CPU exceeds PCIe BCS by `>= 1.25×` on a 3-tier RAM-bound workload.
9. **Out-of-distribution activation quantization (`W4A4` on `W4A8`/BF16 QAT models — ALWAYS DISCARD):** Quantizing activations down to `INT4` (`g=256`) on `Muse-Glimmer-1.5-30B-INT4` (trained with `INT4w/INT8a` QAT) gained `~33%` prefill speed but corrupted prompt comprehension and triggered a false refusal on a benign C++20 coding prompt. *Rule: Never quantize activations below a checkpoint's declared QAT/training contract to chase peak TOPS; gate every prefill precision path on multi-domain coding/math/long-context coherence and KL fidelity, and **discard** any lossy path completely (kernel + flag + claims) if quality degrades.*
10. **Shipping a multimodal checkpoint text-only:** Whenever a newly added model family ships a native vision tower in its official checkpoint (e.g. `vision_config` / `model.vision_tower.*` on Muse Glimmer 1.5), **wire and verify native GPU vision on Day 0** (image probe, preprocessing, GPU ViT + projector verified against the official PyTorch/Transformers oracle, `--no-vision` opt-out, CLI `--image`, and OpenAI/Anthropic/Responses image inputs) before releasing. Only disable vision fail-closed when a specific quantized checkpoint omits or alters the vision weights or `--no-vision` is requested.
11. **Reusing a single chunk-sized pinned host input buffer across un-synced prefill chunks (multi-chunk DMA overwrite race):** When `prefill_from()` pipelines chunks `0..N-2` asynchronously (`do_skip=true`, zero per-chunk `rt->sync()`), `memcpy`ing Chunk `c+1`'s token IDs into the same chunk-sized pinned `h_tok_ids` buffer clobbers Chunk `c`'s in-flight `rt->h2d(d_tok_ids, h_tok_ids, ...)` DMA and silently drops middle prompt spans (`8K`/`64K`/`256K` Needle-in-a-Haystack failure). *Rule: Size pinned `h_tok_ids` to `std::max(opt.max_seq_len, cap)` and index by `h_tok_ids + start_pos` (disjoint slices per chunk, zero extra syncs), and ALWAYS gate every new engine on `8K` + `64K` + `256K` Needle-in-a-Haystack exact recall across both BF16 and quantized KV before release.*

### EXL3 (`mul1`) checkpoints (`v0.15.0`)

A model that ships as an open EXL3 checkpoint needs no converter: wire the loader (`src/*_exl3.hpp`) and keep these gates.

- **`mul1` only.** Reject any other codebook, an expert bitrate outside `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0`, and mixed `q/k/v` storage with a message that names the tensor. Never read the format from a filename or shape.
- **Load-time spill gate.** Every new EXL3 kernel passes the build-time 0-spill check on `bmg_g21` and `bmg_g31`, plus `zeKernelGetProperties().spillMemSize == 0` when the module loads. Add the module to the required list in the kernel manifest (`29` required modules, `87` files in `v0.15.0`).
- **L2-Strip dense prefill.** Dense prefill goes through `exl3_dense_prefill_l2` (dequantize once into L2, one XMX GEMM). Pick the dtype per engine and register it in `--exl3-prefill-dtype auto`: INT8 on Qwen3.8-27B and Llama-3.1 8B, exact FP16 on Gemma-4 12B (its `48`-layer residual + softcap amplifies INT8 noise). Gate any new engine on a KL check against the FP16 path before choosing INT8.
- **Vision.** Embedded non-BF16 `model.visual.*` tensors auto-disable vision (`[Vision] Auto-disabled ...`); a BF16 sidecar re-enables it.
- **`--tp 2`** stays Qwen4-only; other engines reject it at CLI validation.
- Add the family to `docs/EXL3-CONVERSION-GUIDE.md` (ready checkpoint, launch recipe, prefill dtype row).

## 1. Fail-closed `config.json` / `model_type` detection

`src/main.cpp` owns CLI model detection. Current behavior:

- GGUF files are rejected explicitly; xe-serve expects a HuggingFace-style checkpoint directory with `config.json`;
- missing or malformed `config.json` fails closed;
- missing or non-string `model_type` fails closed;
- unsupported `model_type` fails closed with the DNR-014 message instead of falling back to a near-match;
- feature flags are validated against the detected type before engine construction.

Follow that pattern. If the model has text and multimodal `model_type` aliases, normalize them in one place and use explicit booleans for family capabilities. Do not scatter string comparisons through runtime code.

Add or update `xe-serve inspect` support in `src/checkpoint_inspect.cpp` / `src/checkpoint_inspect.hpp`. The inspector reads config and safetensors metadata without constructing an engine. It should report the declared model type, tensor inventory/format implications, and manifest/hash support where available. `--verify-sha256` and `--json` must remain machine-usable.

## 2. Inventory the checkpoint before touching the engine

Use `python3 tools/xe_census.py <model-dir>` to inventory tensors and effective bpw. Then inspect actual tensor names and dtypes. Write down:

- embedding / lm-head sharing or separation;
- dense attention and MLP projections;
- MoE gate/shared/routed expert layout;
- recurrent/state-space/convolution state;
- normalization and epsilon values;
- rope / partial-rope / MRoPE parameters;
- hyper-connection or residual width multipliers;
- vision tower interface dimensions;
- MTP/DFlash/auxiliary head tensors;
- per-tensor quantization format and scale layout.

Do not infer quantization from filenames, tensor shapes, byte counts, or a few sample tensors. The checkpoint must declare it through the existing manifest/config/tensor naming contract, or the loader must reject it.

## 3. Streaming safetensors loading

`src/safetensors.hpp` is the loading boundary. `SafetensorsStore` opens/maps checkpoint shards and exposes `TensorView` records containing dtype, shape, shard index, and byte offset.

Large resident tensors should use `SafetensorsStore::H2DStream`:

- two aligned 16 MiB host banks alternate pread and H2D copy;
- `O_DIRECT` is used when accepted, with buffered fallback;
- `POSIX_FADV_DONTNEED` limits page-cache pollution;
- the stream returns only after the tensor's final DMA completes;
- one stream should be reused across large tensors.

Do not add unbounded whole-shard host copies. Do not return/free a host staging vector while an async H2D copy may still read it. `tests/audit_static.py` specifically checks unsafe `h2d(.data())` host-vector lifetime patterns.

Loader validation must cover missing tensors, duplicate/inconsistent shapes, unsupported dtype, malformed scale shapes, byte-range overflow, and unsupported quantization combinations. Error messages should name the tensor and expected contract.

## 4. Engine wiring

Existing engines are the pattern examples:

- `src/qwen4_model.hpp` / `src/qwen4_model.cpp` — hybrid MoE, hardware-MMU KV, MTP/DFlash, TP/PP, graph replay;
- `src/qwen3_hybrid_model.hpp` / `src/qwen3_hybrid_model.cpp` — hybrid recurrent architecture with separate geometry;
- `src/gemma4_model.hpp` / `src/gemma4_model.cpp` — dense Gemma-family engine;
- `src/inkling2_model.hpp` / `src/inkling2_model.cpp` — Inkling architecture;
- `src/llama_model.hpp` / `src/llama_model.cpp` — dense baseline.

Do not copy Qwen4 wholesale. Extract only what is truly shared; geometry, scratch sizing, recurrence state, KV layout, and graph keys must be model-correct.

When wiring an engine, document and test:

1. config parsing and fail-closed validation;
2. exact tensor inventory;
3. device allocation sizes and lifetimes;
4. scratch reuse rules;
5. KV/state layout per token/layer/slot;
6. batch-width and position-dependent shapes;
7. sampling output contract;
8. reset/select-slot semantics;
9. support or explicit rejection of TP, PP, prefix cache, MTP, DFlash, structured output, vision, and multi-slot batching.

Unsupported combinations must fail at CLI/config validation time where possible. “Silently ignored” is not acceptable.

## 4b. Quantization format priority: EXL3-first (`v0.15.0+`)

**Every new model family added to `xe-serve` should target native `EXL3 (mul1)` first** (not a bespoke scalar converter):
- Reuse `qwen4_exl3` / `qwen4_exl3_decode128` (`0 B` spill) for decode and `src/exl3_dense_prefill.hpp` (`exl3_dense_prefill_l2`) for L2-Strip dense prefill (`auto` INT8 strips for `<= 5 bpw` when `3 × 2048` KL vs exact FP16 is `<= 2.0e-3`; keep exact FP16 on `auto` if deep BF16 residual + logit softcap amplifies INT8 noise, as on Gemma-4 12B).
- Enforce fail-closed checks: `mul1` codebook only, supported bitrates (`2.0/2.5/3.0/3.5/4.0/5.0/6.0`), matched `q/k/v` storage, load-time `spillMemSize == 0`, and clean auto-disable of incompatible embedded vision/MTP sidecars when not explicitly requested.
- See `skills/xe-serve-quantization-and-moe-offload/SKILL.md` for the full EXL3-first rationale (27-checkpoint Pareto across 6 formats) and measured dead ends to avoid.

## 4c. Mandatory Engine Performance & Hygiene Guardrails (Zero Regression Policy)

Every new or updated engine MUST obey these eight universal rules:
1. **Zero scalar XVE matmul or 1-SG attention fallbacks:** Never ship scalar byte/nibble FP8/MXFP4/BF16 linear/MoE kernels (`0` DPAS) or 1-SG scalar GQA decode loops; reuse shared XMX DPAS macro-tiled primitives (gating multi-row FP8 XMX at `M >= 17` to preserve verify `M`-invariance), `src/exl3_dense_prefill.hpp` (SKU-capped L2-Strip), and `attn_gqa_slm_*` (`xe2_ops_decode128`).
2. **Zero per-layer `sync()` storms & zero redundant `IN_ORDER` barriers:** Batch caller-owned `h2d()` snapshot uploads with `// h2d-batch-synced` + one final `sync()`, use `CLK_LOCAL_MEM_FENCE` (not `CLK_GLOBAL_MEM_FENCE`) for SLM-only kernel barriers, and never emit explicit `rt.barrier()` calls between sequential kernels on an `IN_ORDER` command list.
3. **Lean `128-GRF` decode/verify dispatch & coherent `KernelDispatchCache`:** Route `M <= 16` decode/verify kernels through `-D<MOD>_DECODE128_ONLY`-guarded `*_decode128` modules (verified by `[TS-PROFILE]` Pareto check), keep `L0Runtime::launch()` as the sole argument-binding path, and never bypass `L0Runtime::free_*()` (which clears `KernelDispatchCache` on USM pointer reuse).
4. **Never starve prefill chunking:** Keep `max_m_ >= 512` (or dynamic), map `chunk <= 0` to `kMaxPrefill` before clamping, and set default EXL3 dense chunks `>= kExl3DpMinRowsFp16` (e.g. `1536`) so L2-Strip and grouped MoE XMX tiles fire cleanly instead of sweeping weights 64× per 4K prompt.
5. **NVMe-aware multi-GPU & persistent workers:** Replace per-chunk `std::async` spawns with persistent worker pools, gate PP2 prefill micro-chunking on `nvme_expert_offloading()` (so NVMe-offloaded MoEs never multiply cold NVMe passes), and initialize `io_uring` rings (`ensure_cold_ring()`) before checking `cold_uring_active()`.
6. **Speculative safety built in:** Clamp accepted draft spans with `clamp_spec_accepted_tokens()` BEFORE committing KV/state/drafter taps (`#189`), check EOS before `++acc` in sampled verify loops, and wire history-only `SpecAdaptiveBackoff` (`src/spec_adaptive_backoff.hpp`).
7. **No dead `serve` features & no dead kernels:** If the engine implements `decode_slots` or `--dflash` / `--mtp-k`, wire it cleanly into `serve` (or fail closed with an explicit architectural reason). Never leave unreferenced kernels in `kernels/*.cl`.
8. **Zero per-token heap churn:** Pre-allocate scratch `std::string` / `std::vector` / flat tables outside the decode loop; reuse shared `JsonGrammar` DFA/mask caches across requests (`src/structured_output.cpp`); never allocate `std::unordered_map` or full-document strings per token.

## 5. Kernels and static gates

If the model needs new OpenCL kernels:

- add sources under `kernels/` and wire them into the existing build/AOT system;
- use fixed argument order shared by C++ launch sites;
- keep the zero-spill requirement on both Battlemage targets;
- avoid device-dependent assumptions hidden in host constants;
- build reference CPU math before optimizing.

`tests/audit_static.py` checks preprocessed OpenCL macro self-shadowing, kernel/C++ launch argument-count mismatches, warnings, install script syntax, hygiene, unsafe async H2D lifetimes, and release/Docker parity. `tests/test_kernel_manifest.py` validates the release kernel manifest. Run both before asking for review.

## 6. Tokenizer, chat template, and reasoning integration

`src/tokenizer.hpp` / `src/tokenizer.cpp` own tokenizer loading and chat rendering. Wire the model family explicitly into:

- `Tokenizer::load` behavior for tokenizer files;
- `encode_chat` span construction/rendering;
- system/developer role handling;
- generation prompt behavior;
- tool capability through `supports_tool_calling`;
- tool-choice prefill through `chat_tool_choice_prefill`;
- image message ordering if multimodal;
- `Tokenizer::reasoning_block` (the tags `Tokenizer::prompt_reasoning` reads from the prompt ids) and `Tokenizer::ReasoningSplitter`;
- a new `model_type` spelling of an existing family goes in `canonical_model_family`, never in per-site string checks.

Reasoning tags are structural protocol. Do not reuse Qwen `<think>` semantics for a family whose control tokens repeat or nest differently. Gemma-4 repeated thought channels, Inkling content tags, and Qwen/DeepSeek literal tags intentionally behave differently.

EOS loading is fail-closed through `src/eos_ids.hpp`: generation config first, then config/tokenizer config as implemented. A model without a discoverable EOS contract must not silently generate forever.

## 7. Protocol and server integration

A new family should pass through the same `prepare_openai_request` / `run_generation` pipeline in `src/http_server.cpp`. Add family-specific behavior only where protocol semantics genuinely differ.

Check:

- OpenAI chat/completions rendering;
- Anthropic adapter behavior if tools/system blocks are supported;
- Responses API input conversion;
- reasoning split SSE fields;
- tool-call streaming;
- structured-output compatibility or explicit rejection;
- stop strings and EOS behavior;
- tokenize/detokenize endpoints;
- capabilities endpoint advertisement.

If the model cannot support a feature, the server should reject it clearly before generation.

## 8. CPU-first tests are mandatory

Add tests closest to the logic changed. At minimum, a new model/variant normally needs:

1. config validation tests for missing/wrong fields;
2. tensor layout/shape reference tests;
3. tokenizer/chat-template/reasoning tests;
4. quantization or packing reference tests when applicable;
5. KV/state layout tests when applicable;
6. protocol tests when tool or reasoning behavior differs;
7. regression tests for every fail-closed branch added.

Useful patterns already in the tree include:

- `tests/test_reasoning_splitter_cpu.cpp` for reasoning-state edge cases;
- `tests/test_tool_calling.py` for protocol-visible tool behavior;
- `tests/test_inspect_and_templates.cpp` for checkpoint-inspect and chat-template coverage;
- model-specific CPU tests such as `tests/test_gemma4_dense_cpu.cpp` or `tests/test_qwen3_hybrid_layout_cpu.cpp`;
- `tests/audit_static.py` for cross-repository static checks.

Do not make a GPU required to catch layout or validation mistakes.

## 9. Live verification ladder & mandatory pre-publish gate

After CPU tests pass, run the static, manifest, CPU, and `0 B` spill gates:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/cpu_suites.py --group cpp,py
./kernels/build_all.sh    # confirms 0 B spill on BOTH bmg_g21 and bmg_g31
```

Then run the smallest live smoke:

```bash
python3 tests/release_smoke_matrix.py --model <model-dir>
```

Add flags only as supported and relevant, such as a drafter directory or `--tp2`. For a model claiming speculative decoding, compare serial greedy and speculative token streams (`ndiff = 0`). For quantized formats, compare reference outputs and report `tools/xe_census.py` effective-bpw accounting.

### 9b. Mandatory Silicon Roofline Audit (`[TS-MBU]` — Decode AND Prefill)

Before pushing or announcing any new model family, profile BOTH decode and prefill on target Battlemage silicon (`XE_SERVE_TS_PROFILE=1`):

- **Decode (`[TS-MBU]`):** inspect per-kernel `GB/s` and `% MBU`. No major projection may sit `< 80%` MBU; no avoidable BF16 weight traffic (`> 25%` of decode bytes when FP8 `1×32 UE8M0` passes KL/top-1 fidelity); zero per-layer host syncs; recorded/zero-gap command submission; verify-width grouping and hot decode fusions ON by default.
- **Prefill (`[TS-PROFILE]` at `M = 1024 / 4096`):** zero CPU syncs on resident MoE; XMX DPAS + hardware 2D block reads on all dense/attention/linear-attention/MoE prefill (including chunkwise WY XMX DPAS for linear-attention/DeltaNet/GDP/Mamba mixers); wide `step >= 4096` chunks (`>= 64` tok/expert) on resident MoE; and **1-sweep strip-layered prefill (`>= 1,000 tok/s` @ `32K`)** + Prefill Slab Loans + `io_uring` `O_DIRECT` + `--moe-hot-profile` on `> VRAM` MoE models.

### 9c. Mandatory Independent Adversarial Verification Gate BEFORE Publishing

Run an **independent verifier pass** (fresh reviewer or independent checklist pass — not the same loop that wrote the bring-up code) and fail closed on any miss:

1. **Parity (`ndiff = 0`):** greedy serial vs MTP/speculative, `1`-GPU vs multi-GPU (`--tp`/`--pp`/`--ep`), scalar reference vs chunkwise XMX prefill, and BF16 vs FP8 KL/top-1 fidelity gates.
2. **Hardware roofline check:** compare measured `tok/s` against theoretical GDDR6 / XMX / NVMe roofline. **Flag and block publication if `< 70%` of achievable roofline** — never ship a first-pass engine early.
3. **Media & showcase check:** every side-by-side video or screenshot must pass automated `errors == 0` (JS/WebGL/console), non-black luminance check, and frame-to-frame diff animation check across **`100%` of quadrants**, plus human-level visual inspection of every frame.
4. **Full repo gates:** `python3 tests/audit_static.py`, `python3 tests/test_kernel_manifest.py`, `python3 tests/cpu_suites.py`, and `0 B` spill on **both** `bmg_g21` and `bmg_g31`.

## 10. Documentation, picker, and changelog

A model is not contributor-complete until users and agents can discover its contract:

- update `README.md` / model support documentation when support is user-visible;
- update the `AGENTS.md` quick-card picker only with measured or clearly qualified expectations;
- update `CHANGELOG.md` on every user-visible change;
- document unsupported combinations explicitly;
- keep public hygiene: no private paths, LAN addresses, hostnames, credentials, or tool/agent attribution.

If the model needs a conversion tool, document the exact input checkpoint, output tensor contract, validation command, and failure modes.

## PR review checklist

1. `model_type` detection is explicit and unsupported types fail closed.
2. `xe-serve inspect` understands the checkpoint or rejects it cleanly.
3. No filename/shape quant guessing exists anywhere in the loader.
4. Large tensor loading is streaming/bounded and DMA lifetimes are safe.
5. Engine scratch/KV/state layout is documented by tests.
6. Tokenizer, chat template, reasoning, tools, and EOS are wired deliberately.
7. Unsupported TP/PP/speculative/prefix-cache/multimodal combinations fail closed.
8. CPU tests cover layout, config validation, reference math, and protocol behavior.
9. Static gates, kernel manifest, `cpu_suites.py`, `0 B` spill (`bmg_g21` + `bmg_g31`), and release smoke pass.
10. `[TS-MBU]` decode + `[TS-PROFILE]` prefill roofline audit passes (`>= 70%` achievable roofline, zero first-pass anti-patterns) and independent adversarial verification (including 100%-quadrant showcase checks, if publishing media) signs off.
11. Docs, model playbook, quick-card guidance, and changelog are accurate and privacy-clean.
