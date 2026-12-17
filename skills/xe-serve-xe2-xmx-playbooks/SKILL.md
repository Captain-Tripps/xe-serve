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
3. **Count bytes before editing:** decode is usually DRAM/L2-bound; prefill is XMX/DRAM roofline-bound. A kernel cannot beat its byte floor.
4. **Remove host work from the step:** one recorded submit beats hundreds of eager launches.
5. **Prove on silicon:** same-binary A/B, multiple seeds, fixed sampling configuration, hardware and context depth next to every number.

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
| EXL3 L2-Strip | Dequantize once into L2, then one XMX GEMM (`exl3_dense_prefill_l2`) | Keep `--exl3-prefill-dtype auto` engine-specific. Gemma-4 12B stays FP16 because its residual/softcap amplifies INT8 noise. |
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

## 3. Decode bandwidth and launch-overhead elimination

Single-token decode is dominated by weight/KV bytes and host launch overhead. Optimize both sides.

### 3.1 Shipped xe-serve patterns

- **Command-list graph replay:** record decode/verify/commit when all device pointers and shape keys are stable. Scalar per-step values must live in device buffers or carefully lifetime-managed staging; they are frozen if passed as scalar kernel arguments.
- **GPU top-64 sampling + compact D2H:** keep the large vocabulary distribution on the GPU and copy only the compact candidate block needed by sampling/verify. The full vocabulary must not make a per-token host round trip.
- **Fused normalization/residual chains:** fuse repeated RMSNorm + residual + RMSNorm sandwiches when reduction order and dtype are preserved. On hybrid recurrent architectures this removes both launches and memory round trips.
- **Runtime W8A16 head:** `--int8-lm-head` / `XE_INT8_LMH` compresses the large head where the engine supports it. `--bf16-lmh` remains the exact override.
- **Fast small-`M` GEMV kernels:** `qwen4_bf16_gemv_s8_m1..m8` use one work-group per row-family and avoid the generic GEMM path for decode/verify widths.
- **Independent drafter replay:** keep drafter graph replay independent of target replay when the drafter does not consume host-dependent router output.

### 3.2 Target levers for bring-up branches

These are valid directions, but a symbol or implementation may not exist in every checkout. Treat them as targets until the code and receipt are present:

- **Graph-resident Leviathan verify:** keep candidate probabilities and acceptance state device-resident; target compact per-slot traffic (about `16 B/slot` for the accept decision path) instead of vocab-width D2H.
- **Device-side MoE route planner:** compute top-k expert ids, union masks, and slot assignments on GPU. Avoid router D2H → CPU planner → H2D per layer; the PCIe and synchronization cost can exceed the expert arithmetic on small batches.
- **HCLazy Hyper-Connections:** shift or fuse HC mixing so the wide hidden streams are read once per logical pass. Validate stream order and scaling exactly; HC is architecture, not a residual convenience.
- **Sandwich RMSNorm fusion across recurrence boundaries:** profitable only when the recurrence state update remains uncommitted until speculative acceptance and the FP32 accumulation order is unchanged.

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
- See `skills/xe-serve-model-playbooks/large-moe-shared.md` for the full pillar list, receipts, and the next-step architectural checklist (diagonal wavefront PP prefill, grouped INT8 DPAS + L2-Strip MoE prefill at `M >= 32`, zero-copy ping-pong HC buffer swap instead of per-layer `rt.d2d` (`90` copies/tok), and no per-layer `unordered_map`/`vector` heap churn).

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
