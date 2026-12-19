---
name: xe-serve-xe2-xmx-playbooks
description: Hardware-ceiling optimization playbook for Intel Arc Battlemage Xe2 and XMX DPAS in xe-serve: 0-spill GRF sizing, prefill tiling, decode launch-overhead elimination, sparse/long-context attention, multi-GPU collectives, tiered memory, and measured dead ends. Use when optimizing any xe-serve engine or kernel for bmg_g21/bmg_g31.
---

# Xe2/XMX max-performance playbook

This is the cross-engine performance playbook for Intel Arc Battlemage (`bmg_g21` and `bmg_g31`). Use it with `xe-serve-kernel-pr` for the PR sequence, `xe-serve-multi-gpu-and-graphs` for TP/PP/graph invariants, and the per-model playbook for the exact architecture you are touching.

Status labels matter:

- **Shipped** means the pattern or receipt is present in this checkout.
- **Target** means an engineering lever to implement or verify on a bring-up branch; do not cite it as shipped.
- **Dead end** means measured slower or incorrect on Xe2; do not repeat it without new silicon evidence.

## 0. Non-negotiable order

1. **Correctness first:** greedy serial vs speculative/batched verify must be `ndiff = 0` before speed work means anything.
2. **0 spill always:** every dispatched kernel must report `spillMemSize == 0` on both Battlemage targets.
3. **Count bytes & audit per-layer MBU first:** decode is usually DRAM/L2-bound; prefill is XMX/DRAM roofline-bound. Profile with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>` (`src/ts_mbu.hpp`) and treat any decode dense/MoE/HC/head linear below **`85%` MBU** (or narrow router below **`75%` MBU**) as a priority target.
4. **Fix shared primitives so ALL models win by default:** never apply a decode MBU, replay, top-K readback, or prefill tiling fix to one model in isolation when it belongs in a shared kernel or runtime primitive used across all engines.
5. **Remove host work from the step:** one recorded submit beats hundreds of eager launches; keep replay and GPU top-K ON by default across every engine.
6. **Prove on silicon:** same-binary A/B, multiple seeds, fixed real model-card sampling (`docs/RELEASE-CONDITIONS.md`), hardware and context depth next to every number.

## 1. Hard 0-spill rule and GRF sizing

A GRF is the per-thread register file. Xe2 offers two useful operating points:

| Kernel class | GRF mode | Why |
|---|---:|---|
| Decode, verify, small-`M`, attention, MoE decode | **128 GRF** (`*_decode128`) | More resident threads per Xe-core; latency hiding and occupancy win. |
| Large prefill GEMM / attention tiles | **256 GRF** (`ocloc` default module) | Bigger register tiles and fewer memory round trips win. |

One byte of spill is not a small regression: the compiler inserts memory traffic in the hottest loop, destroys the bandwidth roofline, and can erase the benefit of an otherwise correct kernel. There is no acceptable "small spill" in a dispatched kernel.

Verification commands:

```bash
./kernels/build_all.sh
python3 tests/test_kernel_manifest.py
python3 tests/audit_static.py
```

What the gates check:

- `kernels/build_all.sh` builds 256-GRF modules and `_decode128` 128-GRF twins, then enforces the expected kernel counts and zero-spill table.
- Static gate `VER-019` verifies that every decode-dispatched kernel loaded from a filtered `_decode128` module is covered by that module's prefix tuple.
- The runtime spill gate inspects `zeKernelGetProperties().spillMemSize` when modules load. This catches a SPIR-V JIT spill on an unseen Xe2 SKU even when the AOT pack was clean.
- `XE_ALLOW_KERNEL_SPILLS=1` is diagnostic-only, never a serving mode.

Kernel design rules:

1. Prefer value-returning Intel 2D block-read builtins over private-array forms that copy through staging registers.
2. Load the tile in the iteration that consumes it; a tile carried into DPAS can be copied by the compiler.
3. Double-buffer deliberately instead of relying on the compiler to prove reuse.
4. Keep reduction order fixed across `M`, slot count, depth bucket, TP mode, and graph replay.
5. If a kernel spills, shrink the live tile, split the loop, move a cold value to memory, or change the launch shape. Never hide the spill by widening a filter.

## 2. XMX DPAS prefill tiling

Prefill should be a small number of wide, coherent XMX passes, not many narrow GEMV-like passes.

| Lever | Use | Correctness guard |
|---|---|---|
| BF16 XMX prefill | Exact default for deep residual/softcap-sensitive dense models | Compare against the FP32/BF16 reference at chunk boundaries. |
| INT8 XMX prefill | Large dense strips when KL vs exact FP16 stays inside the declared gate | Measure quality per engine; do not copy a dtype default across architectures. |
| EXL3 L2-Strip | Dequantize once into L2, then one XMX GEMM (`exl3_dense_prefill_l2`) with SKU-aware L2 byte caps (`2 / 9 / 12 MiB` via Level-Zero cache discovery / PCI fallback) and `b10` FP16 strip support | Keep `--exl3-prefill-dtype auto` engine-specific (`Gemma-4 12B` stays FP16, `kExl3DenseDefaultChunk = 1536`; `Inkling-2` `max_m_ = 512`). |
| Multi-row Native FP8 XMX | `glm5_fp8w128_xmx_bf16` (`20.90 TFLOP/s`, `8.0–28.5×` vs scalar) and `dsv41_fp8_xmx_gemm` (`18.55 TFLOP/s`, `3.9–12.5×` vs scalar) with `128-GRF` double-buffered padded SLM & L2 swizzle | Gate at `M >= 17` (`> kMaxVerify`) by default to guarantee `M`-invariant `ndiff = 0` speculative parity (`tests/test_fp8_xmx_gpu.cpp`). |
| SLM-only KDA/prefill barriers | Replace `CLK_GLOBAL_MEM_FENCE` with `CLK_LOCAL_MEM_FENCE` on purely SLM-synchronized prefill loops | Cuts GLM-5.3 `16K` `--pp 2` prefill by `-459 ms` (`+3.45%`) with zero precision change. |
| Sliding-window XMX attention | Keep window tiles resident and reuse K/V across query rows | Validate exact boundary rows at window edges. |
| Wide-batch prefill | Sweep `--prefill-chunk` over powers of two in the legal range (`64..2048` dense/EXL3; larger where the engine supports it) | Pick the roofline winner; bigger is not automatically faster once L2 or scratch spills. |

**Measured receipt (LFM3 bring-up):** on a LiquidAI LFM3-1.7B XMX sliding-window prefill implementation measured on `1× Arc Pro B70`, `4K` prefill reached `22,758 tok/s` and `20K` prefill `15,585 tok/s`, a `2.67–3.46×` speedup over the pre-XMX path with exact parity. Treat this as an LFM3 branch receipt until the implementation and reproduction commands are present in the checkout you are using.

Practical tiling loop:

1. Compute the bytes moved by the candidate tile and compare with measured achieved GB/s.
2. Sweep chunk and subchunk shapes; record waves per Xe-core, SLM bytes, and L2 reuse.
3. Check the boundary rows (`M=1`, `M=chunk-1`, exact window boundaries, sparse/dense transition) before accepting speed.
4. If a larger tile is slower, inspect L2 residency and scratch duplication before increasing register pressure.

### 2.1 Large-MoE prefill traps (verified live on 2× B70)

- **Auto-chunk trap (`chunk == 0`):** `std::max(1, std::min(chunk, kMaxPrefill))` silently clamps `chunk = 0` (`auto`) to `step = 1`, running prefill at pure decode speed (`14.8 tok/s` on a `318B` MoE). Always map `chunk <= 0` to `kMaxPrefill` before clamping.
- **Activation scratch `max_exl3_k` overflow (`DEVICE_LOST`):** `max_exl3_k` must include `attention_heads * v_head_dim` (`64 * 256 = 16,384`), not only `dense_intermediate` (`12,288`). The overflow only trips once `M >= 32` (`M * 16384 > alloc`). Always assert `(size_t)M * l.K <= scratch_elems` fail-closed before launching `exl3_input_had128*`.
- **Zero-D2H double-buffered `2×8` prefill streaming tail:** for `M >= 32`, stream clean RAM-resident experts through dedicated tail slots in `expert_slab` over BCS so prefill needs no D2H demotion and does not thrash the decode expert cache (`H2D + D2H` becomes H2D-only, overlapped with CCS).
- **Last-row-only `lm_head` + `64`-row tiled `ix_score`:** only the final row needs vocab logits. Shrinking `logits_dev` to one row and tiling the indexer score buffer in `64`-row blocks cut `logits_dev` from `317 MiB` to `9.9 MiB` at `M = 512` and avoids `M - 1` wasted vocab GEMMs.

### 2.2 Dense QAT `W4A8` + Hybrid SWA/Global Silicon Playbook (Muse Glimmer 1.5 `30B`)

Dense `30B` models activate `~25.3B` weights/tok (`~50.7 GFLOPs/tok`, `~8.4×` a `3B`-active MoE), so every single lever matters for both `1×` and `2×` GPUs:

1. **Unified 0-ULP `int32` group-dot arithmetic across `M = 1`, `M = 2..16`, and `M > 16`:**
   - **Why:** Matching exact Meta QAT `INT4w/INT8a` (`gs=256`) integer dot products across all three regimes guarantees **`0-ULP` `ndiff = 0`** between serial `M=1` and `DFlash-2 K=15` (`M=16`) verify while unlocking `2×`-TOPS `INT8×INT8` XMX on prefill.
   - **Three-regime split:**
     - `M = 1`: `128-GRF` 2 rows/SG `dp4a` GEMV (`mg_q4_gemv_2r_i8_*`, `mg_q4_mlp_gu_i8_bf16`) -> **`96.82%` MBU (`588.65 GB/s`)** on `lm_head`, **`86.36%` MBU (`525 GB/s`)** on `mlp_down`, only **`0.132 ms`** total launch gaps across 735 launches (`29.72 / 29.85 ms`).
     - `M = 2..16` (verify): **single-launch** `128-GRF` direct register-unpack XMX (`mg_q4_xmx_m16_i8_*`, `Local=64`, `0 B` SLM, `0` barriers) — reads weights **once** instead of 4× (`m0 += 4`), cutting `M=16` verify by **`~4×`** with **0-ULP `ndiff = 0`** vs `M=1`.
     - `M > 16` (prefill): **`16 MiB` L2-Strip Dequant-Once** (`mg_q4_strip_dequant_i8` -> `mg_dp_gemm_i8`, `256-GRF`, `0` SLM, `0` barriers, hardware 2D block reads). Auto-size `prefill_chunk_cap = 4096` on GPUs with `>= 20 GiB` VRAM (`2048` on `16 GiB` cards like Pro B50) so each dequantized strip stays inside B70's `24 MiB` L2 cache (`2,716 tok/s` `1× B70`, `3,362 tok/s` `2× B70 --tp 2` / `--pp 2` @ 4K exact `W4A8`).
2. **Transposed `[G, N]` & `[G, M]` group-scale layout (linear weights ONLY; keep `embed_tokens` `[V, G]`):**
   - **Why:** During `M=1` GEMV and `M>16` XMX, adjacent lanes process consecutive output columns `n0..n0+15` inside the same `K`-group `g`. Transposing `Wsc/Woff` to `[G, N]` at load time turns strided per-row gathers into **100% coalesced 32 B subgroup loads**. Conversely, `embed_tokens` does random row lookups per token ID — keep `transpose_q4_scales = false` (`[V, G]`) for `embed_tokens` or random lookups will read corrupted scales!
3. **Load-time `[Q | K | V | Gate]` weight concat + `M=1` fused `MLP gate+up` (`SiLU`):**
   - **Why:** Unfused `q/k/v/gate_proj` starved `N` occupancy (`12.5%` MBU) and burned `4×` launches (`+156` launches/tok). Concatenating `[Q|K|V|Gate]` at load time costs `0 B` extra VRAM, collapses `4 -> 1` launch, and lifts `qkvg_proj` to `74%+` MBU.
4. **Grouped-by-`hkv` Cooperative SLM Split-KV FlashDecoding (`128-GRF`, `8 KiB` SLM, `16×` KV reuse, fixed `n_splits`):**
   - **Why:** Sharing one KV head across all `GQA = 16` query heads inside an `8 KiB` SLM tile cuts KV GDDR6 traffic by **`16×`**, and using a **fixed** `n_splits` per layer type (`16` SWA / `32` Global) keeps reduction order `0-ULP M`-invariant (`ndiff = 0`) across `M=1..16` — cutting `4K` attention from `8.85 ms -> 1.62 ms` (`5.5×`)!
5. **Zero-host-sync GPU P2P BF16 AllReduce (`M <= 16`) + `INT8` BCS P2P (`M > 16`) + balanced `1024`-tok wave `--pp N`:**
   - **Why:** Eliminates `104` host barriers/step on `--tp 2` decode/verify and halves PCIe prefill traffic, while keeping `XE_TP_NO_P2P=1` host-relay bit-exact (`ndiff = 0`).
6. **2-stage parallel GPU Top-64 (`mg_top64_s1/s2`) + `uint4` vectorized prologs:**
   - **Why:** Single-WG argmax over `200K+` vocab burns `691 µs/tok`; two-stage parallel reduction cuts it to `~22 µs` with only `512 B` pinned D2H.
7. **On-the-fly `int4_affine`/`int8_sym (gs=32)` dequant into a tiny `27 MiB` BF16 scratch for native ViT (`muse_glimmer_vision`):**
   - **Why:** Keeps all 50 ViT layers packed in only `1.54 GiB` VRAM while feeding our existing `0 B`-spill 256-GRF `mg_bf16_gemm_xmx_bf16` at full XMX speed (`~43 µs` dequant per layer).

## 3. Decode bandwidth and launch-overhead elimination

Single-token decode is dominated by weight/KV bytes and host launch overhead. Optimize both sides.

### 3.1 Shipped xe-serve patterns

- **Command-list graph replay:** record decode/verify/commit when all device pointers and shape keys are stable. Scalar per-step values must live in device buffers or carefully lifetime-managed staging; they are frozen if passed as scalar kernel arguments.
- **GPU top-64 sampling + compact D2H (including `min_p`):** keep the large vocabulary distribution on the GPU and copy only the compact candidate block needed by sampling/verify (`min_p` enabled directly in the certified top-64 fast path, `27,648` draws `ndiff = 0`, RNG-preserving fallback; 4-wide SSE2 CPU fallback `7.50×`). The full vocabulary must not make a per-token host round trip.
- **Universal `128-GRF` cooperative SLM FlashDecoding (`attn_gqa_slm_{bf16,i8}_d{128,256,512}` in `xe2_ops_decode128`, rollback `XE_NO_SLM_ATTN=1`):** replaces 1-SG scalar GQA decode across Llama, Qwen3.8 Hybrid, and Gemma-4 (`0 B` spill, `0` ULP). Cold-L2 B70 microbench: Llama-8B BF16 `2.02×` (`491.9 GB/s`), Qwen3.8 BF16 `128K` `1.97–2.58×` (`501.8–511.6 GB/s`), Qwen3.8 INT8 `3.43×`, Gemma-4 `D=512` `2.67–2.88×`; live Gemma-4 12B `32K` decode **`+17.12%`** (`41.35→48.43`, DFlash-K4 `55.09→64.02`, `ndiff = 0`).
- **Paired Split-K EXL3 & fused GDN `M=1` launch collapse:** pair consecutive same-input EXL3 projections (equal or unequal widths, e.g. `qkvz`) and fuse GDN `M=1` decode cores (`qwen3_gdn_decode_core_m1`, `XE_NO_GDN_FUSED_M1=1`; Qwen4 EXL3 unblocked GDN M1 `120 → 30` launches). Removed `150` launches/token on Qwen4 (`1,179 → 1,029`, `+4.51%` serial decode `117.08→122.36 tok/s`, `ndiff = 0`).
- **8-SG-active `M <= 8` MLA XMX (`glm5_mla_{qback,vproj}_xmx`):** eliminates 50% idle subgroups at `M <= 8` (`3.56×` `qback`, `5.26×` `vproj`; `1.73×`/`2.40×` at `M=3` MTP-K2).
- **Cached-MoE route overlap (default ON, `XE_MOE_ROUTE_OVERLAP=0`):** overlaps router metadata transfer with compute (`102.93→106.83 tok/s`, `+3.79%` on `11.2 GiB` VRAM-cap sim on B70, `31/31` greedy `ndiff = 0`).
- **`128-GRF` `[TS-PROFILE]` Pareto filtering & lean `-D<MOD>_DECODE128_ONLY` twins:** route decode/verify helpers to `*_decode128` while keeping wide-register 256-GRF winners (e.g. `dsv41_bf16_linear_xmx`, `dsv41_hc_pre`, `dsv41_router_mt_topk`) on 256-GRF, and guard `_decode128` twins with `-D<MOD>_DECODE128_ONLY` so AOT packs stay lean (`-35.4 MiB`, `-15.8%`).
- **Fused normalization/residual chains:** fuse repeated RMSNorm + residual + RMSNorm sandwiches when reduction order and dtype are preserved. On hybrid recurrent architectures this removes both launches and memory round trips.
- **Runtime W8A16 head:** `--int8-lm-head` / `XE_INT8_LMH` compresses the large head where the engine supports it. `--bf16-lmh` remains the exact override.
- **Fast small-`M` GEMV kernels:** `qwen4_bf16_gemv_s8_m1..m8` use one work-group per row-family and avoid the generic GEMM path for decode/verify widths.
- **Independent drafter replay:** keep drafter graph replay independent of target replay when the drafter does not consume host-dependent router output.

### 3.2 Bring-up discipline

Unshipped decode or graph-replay ideas belong in isolated branches and must clear the full proof packet in §7 (roofline bytes, same-binary A/B, `ndiff = 0`, `0 B` spill on both Battlemage targets) before being documented as supported patterns.

## 4. Long-context and sparse attention

| Pattern | Where used | Performance rule |
|---|---|---|
| Split-KV occupancy | `dsv41_sparse_attn`, QSA sparse attention | Split long KV enough to fill Xe-cores, but keep the reduction tree fixed and cross-`M` invariant. |
| XMX sparse/indexer scoring | `qwen4_qsa_indexer_score_xmx_small` and DeepSeek indexer kernels | Use XMX for candidate scoring; do not let index selection become a scalar bottleneck. |
| INT8 XMX decode attention | `qwen4_attn_gqa_i8_xmx_d256` where INT8 KV is enabled | Quantization is a storage contract; validate scales, sinks and exact reference behavior. |
| YOCO prefill truncation | DeepSeek-V4.1-Flash encoder/decoder architecture | Encoder layers can drop state outside the decoder-relevant window after shared KV extraction. `KEEP_TOKENS=140` is the verified target constant for the architecture-specific truncation experiment; validate against the checkpoint schema before enabling. |
| Compressed KV (`int8`, `int4`, `k8v4`) | Qwen4, dense Llama/Qwen | Capacity is only useful if attention remains bandwidth-efficient and parity/quality gates pass. |

Long-context optimization is an occupancy and cache problem, not merely a bigger-context allocation problem. Split KV across enough work-groups, keep indexer candidate selection on GPU, and make sure depth-dependent shapes are represented in graph keys.

**Split-KV sparse attention receipt (`dsv41_sparse_attn_split` + `_s2`, 2× B70):** microbench with `64` heads, `640` indices, `4K–128K` pools: **`4.4–4.7×` faster at `M = 1`** (`62.8–87.5 µs -> 14.1–20.0 µs`, both hot and cold key rows), **`2.8–3.1×` at `M = 6`**, `0 B` spills. Two control results matter: `256`-byte block loads helped `1.4×`, while explicit key-row prefetch **hurt `~10%` at `M = 6/16`** and was removed. End-to-end on `DeepSeek-V4.1-Flash 1214 2.5bpw` (`172 GiB` + `190 GiB` Engram + `3 bpw` DSpark `--dspark 5`, cold sweep without `--moe-hot-profile`, real sampling `T = 1.0, P = 0.95`): `Warm-Dec-128` `8.30 -> 9.25 tok/s` (`+11.4%`), `23.7K` decode `11.56 -> 14.12 tok/s` (`+22.1%`), `47.3K` decode `14.18 -> 15.85 tok/s` (`+11.8%`).

## 5. Multi-GPU and tiered memory

### Multi-GPU

- `--tp 2` uses exact BF16 for decode/verify and may use opt-in INT8 prefill collectives for `M > 32` (`--tp-collective-dtype int8`). The dtype split is deliberate: prefill bandwidth drops without changing decode arithmetic.
- `--pp auto` / `--pp 2` split contiguous layer ranges by capacity. Pipeline microbatching overlaps prefill waves but must preserve hyper-connection/state hand-offs exactly.
- `--ep 2..4` expert parallelism must preserve expert pairing and exact BF16 exchange. A pair-preserving exchange is required because expert output arithmetic is part of the model contract.
- Record all ranks before submitting any rank; otherwise one rank spins at its first collective while another is still recording.
- Host-USM relay is a supported non-P2P path, not a debug fallback. Prove both P2P and `XE_TP_NO_P2P=1` when touching collectives.

### Elastic VRAM and tiered memory

The memory ladder is `VRAM → pinned host RAM → O_DIRECT NVMe`:

1. Keep the hottest experts/KV in VRAM.
2. Pin host slots that can be DMAed without page faults or teardown races.
3. Use `O_DIRECT` for cold expert/NVMe reads where alignment allows; buffered fallback must be explicit in logs.
4. Treat Elastic KV↔MoE VRAM pool lending as a budgeted transaction: prefill may borrow memory only when decode scratch invariants remain intact.
5. PLE/Engram residency is a quality contract as well as a memory tier. Use exact tables (`LM4`, `exl3_ngram_trellis`, `INT8`, `BF16`, or NVMe residency); never substitute a lossy count-pruned table.

### 5.1 Large-MoE offload rules verified on Xe2

- **Never import a single pinned slab `> 4 GiB` via `alloc_imported_host()`:** a single `18.35 GiB` imported-host slab crashes `rt.sync()` with `DEVICE_LOST (0x70000001)` on Battlemage `xe`. Split the pinned host MoE slab into `256`-slot (`<= 2 GiB`) chunks via `rt.alloc_host(..., 4096)` (the `deepseek_v41_model.cpp` pattern), and reserve `alloc_imported_host()` for small (`<= 128 MiB`) raw cold-staging buffers.
- **Exclusive 3-tier slab, not an inclusive cache:** fixed-stride VRAM slab + zero-copy pinned host tier + `O_DIRECT` NVMe, with BCS victim demotion through a small VRAM `d_demote_stage`, GPU-side EXL3 repack on cold misses, a `5`-launch batched slab-indexed EXL3 MoE decode, and hit-first Wave 0 / miss-second Wave 1 split. On `2× Arc Pro B70` (`GLM-5.3-Flash-EXL3-2.5bpw` `97 GiB`, `318B`, real sampling `T = 1.0, P = 0.95`): naive `384`-slot `alloc/free` `0.88 tok/s` -> fixed VRAM slab `1.20` -> exclusive VRAM+RAM `4.45` (`h2d_sync = 51.8 s`) -> full DeepSeek-parity stack **`9.09 -> 11.99 tok/s`** (`13.6×`, `h2d_sync = 13.2 s`, `97.1%` resident in `49.05 GiB` VRAM + `37.35 GiB` pinned RAM).
- See `skills/xe-serve-model-playbooks/large-moe-shared.md` for the shipped large-MoE memory and offload contracts.

## 6. Measured dead ends — do not repeat

These were measured on Xe2/B70-class hardware and are preserved so future work does not rediscover them:

| Dead end | Measured result | Rule |
|---|---|---|
| Replace SLM tree reductions with subgroup exact-order reductions | `qwen4_loop` regressed `11.9 → 66.5 µs`; `qwen4_multislot` regressed `66.3 → 93.3 µs` on B70 | Keep the proven SLM tree shape unless a new implementation is measured on the same kernel. |
| Pinned-staging full-copy async prefix restore when copy cost exceeds overlap | `5.7 → 7.9 ms` on B70 | Overlap only the part that hides latency; do not copy the whole snapshot speculatively. |
| Verify-only BF16 DPAS WY GDN | `max_abs = 0.00195` drift vs FP32 state | Keep opt-in `XE_GDN_VERIFY_WY=0` behavior until a verified `ndiff = 0` implementation exists. |
| `XE_L0_SPIN_SYNC=1` when already bandwidth-bound | Noise-level effect on LFM3 measurements | Spin only when launch/sync latency is the proven bottleneck; it cannot create memory bandwidth. |
| Direct Host-USM PCIe reads for cold MoE experts | `-31%` vs BCS copy + VRAM | PCIe latency stalls Xe2 warps; stage through copy engines and VRAM. |
| Larger prefill tiles that spill L2 or duplicate scratch | Examples in the EXL3/INT8 prefill dead-end list | Roofline arithmetic beats intuition; measure L2 residency. |
| Explicit key-row prefetch in Split-KV sparse attention | `~-10%` at `M = 6/16` (`256`-byte block loads helped `1.4×`) | Let the split-KV load path stream key rows; do not prefetch them explicitly. |
| Single `> 4 GiB` `alloc_imported_host()` pinned slab | `DEVICE_LOST (0x70000001)` on `xe` (`18.35 GiB` slab) | Split into `<= 2 GiB` `alloc_host(..., 4096)` chunks; keep imported host for small staging only. |
| Clamping `chunk == 0` (`auto`) with `std::max(1, std::min(chunk, kMaxPrefill))` | `step = 1`, prefill ran at decode speed (`14.8 tok/s`) | Map `chunk <= 0` to `kMaxPrefill` before clamping. |
| Replacing subgroup-uniform `if (ch == 0)` with branchless `select()` (`EXL3 b5` decode) | `+18%` slowdown on B70 silicon (fully recovered on revert) | Keep `if (ch == 0)` for subgroup-uniform half-SG branches (`ch = lane >> 3`); `select()` doubles shift/OR ALU. |
| Splitting overlapped `m8` reads into `m8+m4+m8` + `+8/+16` prefetches in `EXL3_DENSE_DEC_BODY` | `+11–12%` slowdown on `shared`/`qp`/`wo` on B70 silicon | Keep overlapped `m8` reads (they hit L1 cheaply); extra prefetches flood the Xe2 LSC queue. |
| Carrying any extra live register across `EXL3_I8_STEP_K64` | `~2.2–2.8 KiB` register spill on `bmg_g21` | Keep zero live registers carried across `EXL3_I8_STEP_K64`. |
| Short GPU P2P spin timeout (`2097152u`, ~5 ms) under asymmetric `--ep 2` offload | Silent token divergence at token 9 when peer stalled on cold NVMe read | Widen spin cap (`0x3FFFFFFFu`) AND run a host barrier across ranks immediately before P2P AllReduce (`ndiff = 0`). |
| Single-subgroup (`local=16`) scalar 1-byte FP8 linear kernel | `~11 GB/s` on `608 GB/s` GDDR6 (~55× underutilized; 30–50 ms/draft round) | Use 8-SG WG (`local=128`), shared `x_slm[128]`, 128 B `intel_sub_group_block_read2`, single end-of-K `sub_group_reduce_add`. |
| Permanent pinned host RAM copy when MTP experts fit 100% in VRAM (`slots == E`) | Level-Zero TTM `0x70000003` OOM (`6.75 GiB` wasted pinned RAM) | Skip permanent host copy (`host_n = 0`) when `slots == E` and preload directly into VRAM. |
| Blocking all prefill D2H demotions while host RAM tier is still empty | Left `48 GiB` host RAM unused (`l2 = 0`) after first prefill | Populate genuinely free host slots once (`take_free_unpinned()`), with 0 evictions and 0 D2H once full (`+50%` post-40K decode). |
| Blindly forcing all kernels into `128-GRF` without per-kernel `[TS-PROFILE]` check | Wide-register XMX/HC/router kernels (`dsv41_bf16_linear_xmx`, `dsv41_hc_pre`, `dsv41_router_mt_topk`, Qwen4 blanket GRF reroute) regressed or added noise | Apply `[TS-PROFILE]` Pareto filtering per kernel; keep wide-register winners on `256-GRF`. |
| Qwen4 INT8 row-decode prefetch (`i8_row_decode_pf`), HC loop peeling, argmax removal, or 33 KiB MoE SLM reduction | Measured zero or negative end-to-end gain on B70 silicon (Wave 4A) | Reject any micro-optimization that does not clear multi-seed end-to-end TS-off A/B. |
| Unconditional PP2 prefill micro-chunking (`C = 4..8`) on NVMe-offloaded MoEs | Multiplies `~9.45 s` `70 GiB` cold NVMe sweeps across chunks | Branch on `nvme_expert_offloading()`: use `C = 4/8` only when VRAM+RAM-resident, and `C = 1/2` when streaming from NVMe. |
| Uncalibrated `W4A4` (`INT4` activations, `g=256`) on `W4A8`/BF16 QAT models | On `Muse-Glimmer-1.5-30B-INT4` (`INT4w/INT8a` QAT), `W4A4` prefill hit `277.6 TOPS` (`+33%` speed) but activation-quant noise broke a benign C++20 LRU cache prompt into a false refusal (`"I can't provide information or guidance on that.<|eot|>"`) and diverged at token 11 on math | **ALWAYS DISCARD.** Never lower activation precision below a checkpoint's QAT/training contract (no uncalibrated `W4A4` on `W4A8`/BF16 models). Keep exact QAT `W4A8` / `FP16` / `BF16` prefill and delete failed lossy kernels instead of shipping them as opt-in footguns. |
| `if (lane == 0)` scale loads inside `M=1` GEMV `g` loop (`mg_q4_gemv_2r_i8_*`) | SIMD divergence dropped `1× B70` serial decode `33.4 -> 26.4 tok/s` (`-21%`) | Keep `Wsc_T/Woff_T` loads uniform/branchless across the subgroup and hoist them before `sub_group_reduce_add`. |
| Conditional software-pipelined `nwq0/nwq1` prefetch inside `128-GRF` `M <= 16` XMX (`mg_q4_xmx_m16_i8_*`) | IGC miscompile / GPU hang (`Level Zero error 0x70000001` in `sync`) | Avoid conditional `if (s < 3)` software-pipelined prefetch inside `#pragma unroll 1` at `128-GRF`; keep `Local=64` + hoisted `sa0/sa1` (`ndiff = 0`, `0 B` spill). |
| Calling L2-strip dequant+GEMM (`mg_dp_gemm_i8_m16`) for `M <= 16` verify | `3,608` tiny launches/step (`238 ms` verify wall) | Use single-launch direct register-unpack `128-GRF` XMX (`mg_q4_xmx_m16_i8_*`, `0` SLM, `0` barriers) for `M = 2..16`; reserve L2-Strip strictly for `M > 16`. |
| Transposing `embed_tokens` group scales to `[G, V]` | Corrupted random token-row embeddings (`"toary single producer..."` loop) | Transpose `Wsc/Woff` to `[G, N]` ONLY for linear weights; always pass `transpose_q4_scales = false` (`[V, G]`) for `embed_tokens`. |
| Enabling target logit scale/softcap (`XE_MG_DF_TARGET_LOGIT_TRANSFORM=1`) on Muse `DFlash-2` | Collapsed acceptance `4.97 -> 1.54 tok/step` (`151.6 -> 51.1 tok/s`) | Match the drafter's training contract (`umult = 1.0, ucap = 0.0` raw logits on Muse Glimmer `DFlash-2`). |
| SLM-transposing 16-row Q4 weights inside `128-GRF` `M<=16` XMX (`mg_q4_xmx_m16_i8_*`) | Regressed `M=12` verify `29.6 -> 46.6 ms` (`+57%`) on B70 due to `8.5 KiB` SLM residency loss + subgroup barriers inside the `g` loop | Keep `mg_q4_xmx_m16_i8_*` `0 B` SLM, `0` barriers direct register-unpack (`29.6 ms`, `0-ULP ndiff = 0`). |

### 6.1 Silicon-verified war-room wins (`2× Arc Pro B70`, Gen3 NVMe, real sampling `T = 1.0, P = 0.95`)

- **Coalesced `io_uring` 128-QD + 512 B `O_DIRECT` Engram I/O:** `39,524`-token Engram fetch **`6,260 ms -> 123 ms` (`50.8×` faster)**; cold prefill D2H **`4,620 ms (62.8 GiB) -> 0.00 ms`**.
- **G=32 Split-D mHC (`dsv41_hc_mix_split_p1/_p2`, bit-exact `ndiff = 0`):** **`10.64 -> 5.09 ms` (`2.09×` faster)** at `S = 6`.
- **Bounded L0 spin-sync + cached `(lx, ly, lz)` + GPU `dsv41_argmax_rows`/`dsv41_conf_dot_rows` + XMX `M >= 1`:** warm DSpark draft **`20–30 ms -> 5.76 ms`**; DSpark `draft kv` after 40K prefill **`358.33 ms -> 0.00 ms`**.
- **Pure Expert Parallelism (`--ep 2`, `e % 2 == rank`, P2P FP32 AllReduce + host barrier):** bit-exact greedy parity vs `--pp 2` (`ndiff = 0`, 0 spills `57/57` & `56/57`); `40K` DeepSeek prefill cold **`768 -> 1,260.61 tok/s` (`+64.1%`)**, warm **`1,314.54 tok/s`** (`30.07 s` on Gen3 NVMe), short prefill `+36–50%`. Decode tradeoff: on slow Gen3 NVMe + `48 GiB` RAM, replicating the 40L spine costs `-643` VRAM slots (`+291` NVMe misses vs `--pp 2`), while on fast Gen4/Gen5 NVMe or 0-NVMe RAM-resident MoEs (`GLM-5.3`), `--ep 2` eliminates the 50% PP bubble and doubles RAM streaming (`12.6 -> 25.2 GB/s`).

## 7. Minimum proof packet for an optimization PR

1. Byte/FLOP roofline estimate and measured achieved bandwidth or TOPS.
2. Same-binary A/B command and rollback switch where practical.
3. `ndiff = 0` greedy parity for every affected speculative path.
4. Full kernel-pack zero-spill proof on `bmg_g21` and `bmg_g31` plus load-time `spillMemSize == 0`.
5. Hardware, quantization, context depth, concurrency, sampling settings, sample count, and units next to every speed number.
6. Static audit and kernel manifest receipts.
