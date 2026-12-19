---
name: xe-serve-xe2-xmx-playbooks
description: Systematic Xe2/XMX roofline optimization playbook for Intel Arc Battlemage (bmg_g21/bmg_g31): four roofline regimes, [TS-MBU] and [TS-PROFILE] laws, EXL3 mul1 bandwidth-bound math, Cooperative SLM FlashDecoding, FP8/INT4 XMX break-evens, KernelDispatchCache, BCS1 DMA, and verified dead ends.
---

# Xe2/XMX max-performance playbook

Cross-engine performance guide for Intel Arc Battlemage (`bmg_g21`: B570/B580/B50/B60; `bmg_g31`: Pro B65/B70). Pair with `xe-serve-kernel-pr` for PR workflow and `xe-serve-multi-gpu-and-graphs` for TP/PP/graph invariants.

Status labels: **Shipped** = present in this checkout · **Roofline law** = hardware physics bound on `bmg_g21`/`bmg_g31` · **Dead end** = measured slower or wrong on Xe2; do not repeat without new silicon evidence.

## 0. Four roofline regimes (diagnose BEFORE editing)

Every step falls into one regime — optimize the active ceiling, never a secondary one:

| Regime | Typical workload | Primary ceiling (B70 / B60) | First lever |
|---|---|---|---|
| **1. DRAM-bound decode** | `M = 1..16` dense/MoE/KV decode | `608 GB/s` (B70/B65) · `456 GB/s` (B60/B580) · `380 GB/s` (B570) · `224 GB/s` (B50) | Fewer weight/KV bytes (EXL3/FP8/`k8v4`), `128-GRF` occupancy, fused launches, `[TS-MBU] >= 85–90%` |
| **2. XMX compute-bound prefill** | `M >= 64` dense, attention, linear-attn, resident MoE | `183.5 TFLOPS` BF16 · `367 TOPS` INT8/W4A8 · `734 TOPS` `INT4×INT4` `K=64` *(law)* | Wide `256-GRF` DPAS tiles, 2D block reads, L2-Strip, zero-sync grouped MoE (`step >= 4096`), chunkwise WY XMX |
| **3. PCIe / NVMe offload-bound** | `> VRAM` giant MoE (`180B`, `318B`, `422B`, `748B/763B`) | PCIe BCS (`~15 GB/s` Gen5 x16) · NVMe (`~2.4 / 6.5 / 12+ GB/s` Gen3/4/5) | Exclusive 3-tier slab, 1-sweep strip-layered prefill, `io_uring` `128-QD O_DIRECT` + `PRE_COLD`, `--moe-hot-profile` |
| **4. Host / launch-bound** | Small models, unrecorded loops, `d2h + sync` storms | `~3–10 µs`/launch + sync latency | Recorded command-list replay, `KernelDispatchCache`, `BCS1` overlap, GPU top-64 sampling |

**Non-negotiable order:** (1) `ndiff = 0` parity first → (2) `0 B` spill on `bmg_g21` & `bmg_g31` → (3) `[TS-MBU]` decode + `[TS-PROFILE]` prefill roofline audit → (4) fix shared primitives so **all** engines win → (5) remove host/sync overhead → (6) same-binary AB/BA real-sampling verification.

## 1. `[TS-MBU]` & `[TS-PROFILE]` roofline targets

Profile with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>` (`src/ts_mbu.hpp`). Measure wall time separately with TS profiling OFF.

- **Decode MBU floor (Shipped target):** **`>= 85–90%` MBU** on dense, routed MoE, HC/mixer, and `lm_head` linears; **`>= 75%` MBU** on narrow routers. Any major linear `< 80%` MBU or `> 25%` avoidable BF16 decode bytes (when FP8 `1×32 UE8M0` passes KL/top-1) blocks publication (`xe-serve-contracts` §7).
- **EXL3 `mul1` bandwidth-bound proof:** lookup-free shift-register `mul1` executes via 1-cycle `dp4a` (`dot_acc_sat`) at `3.63–4.00 ops/wt` with zero SLM LUT traffic, moving **`4.96%` fewer weight bytes** than W4A16-g64 at `4 bpw` (`K=2048, N=512`: `529,408` vs `557,056 B`; break-even `BW_EXL3 / BW_W4 > 0.9504`). *Target ceiling:* **`95.6%` MBU** bandwidth-bound decode on tuned dense/MoE EXL3 kernels (`bmg_g31` GDDR6).
- **Prefill `[TS-PROFILE]` (`M = 1024 / 4096`):** zero CPU `d2h + sync` on resident MoE; hardware 2D block reads on all dense/MoE/attention XMX GEMMs; chunkwise WY XMX DPAS on every linear-attention/GDP/GDN/Mamba mixer; 1-sweep strip-layered prefill (`>= 1,000 tok/s` @ `32K`) on `> VRAM` MoE.
- **`INT4×INT4` `K=64` `734 TOPS` DPAS (`kernels/xe2_common.h`, `exl3_dense_prefill_l2.cl`, `dflash_xmx.cl`):** shipped as **strictly opt-in** via `xe2_dpas_s4_s4_8x8_k64`, `Exl3DpPath::StripInt4` (`--exl3-prefill-dtype int4` / `XE_EXL3_PREFILL_DTYPE=int4` / `XE_EXL3_DP_INT4=1`, `0.5 B/wt` 2× L2 strip width), and `q4df_w4a4_dpas_k64`. At `734 TOPS` (`2×` INT8 XMX), `INT4×INT4` becomes compute-bound vs GDDR6 (`608 GB/s`) above **$M \gtrsim 453$** on **large-`(K,N)` dense models** (or `W4A4` drafters verified losslessly by target `ndiff = 0`); on sparse MoE models (`Qwen4-35B-A3B` at `4K`, `8,520.7 tok/s` measured on `1× B70`) where routed MoE dominates prefill and two-stage `BF16 -> Had128 -> INT8 -> group-64 INT4` activation quant adds launch/precision overhead, keep `auto` (`StripInt8` / exact `FP16`) unless AB/BA wall time and KL both pass.

## 2. Shipped cross-engine Xe2/XMX primitives

| Primitive | Status | Why it wins & parity guard |
|---|---|---|
| **Cooperative SLM FlashDecoding** (`attn_gqa_slm_{bf16,i8}_d{128,256,512}`, `xe2_ops_decode128`) | Shipped | `128-GRF`, `0 B` spill, `0-ULP` across Llama, Qwen3.8, Gemma-4 (`2.02–3.43×` cold-L2; Gemma-4 12B `32K` `+17.12%`). Rollback: `XE_NO_SLM_ATTN=1`. |
| **Native FP8/MXFP4 XMX GEMM** (`glm5_fp8w128_xmx_bf16`, `dsv41_fp8_xmx_gemm`) | Shipped | `18.55–20.90 TFLOP/s` (`3.9–28.5×` vs scalar), `128-GRF` double-buffered SLM + L2 swizzle. **Gated at `M >= 17`** (`> kMaxVerify`) to guarantee `M`-invariant `ndiff = 0` parity. |
| **EXL3 L2-Strip dense prefill** (`exl3_dense_prefill_l2`) | Shipped | SKU-capped `2 / 9 / 12 MiB` L2 strips, dequant once → one XMX GEMM (`b10` FP16 wired on Qwen4). `--exl3-prefill-dtype auto` stays engine-specific (`Gemma-4 12B` = exact FP16). |
| **Paired Split-K EXL3 + fused GDN `M=1`** (`qwen3_gdn_decode_core_m1`) | Shipped | Removes `150` launches/tok on Qwen4 EXL3 (`+4.51%` serial, `ndiff = 0`). Rollback: `XE_NO_GDN_FUSED_M1=1`. |
| **Universal `KernelDispatchCache`** (`L0Runtime::launch()`, opt-out `XE_L0_NO_ARG_CACHE=1`) | Shipped | Caches group size and dirty kernel args (`-75%` `zeKernelSetArgumentValue`). Must clear on `free_device()` / `free_host()` / `free_imported_host()`. |
| **Full-duplex `BCS1` copy engine** (`copy_cl2_`, opt-out `XE_L0_SINGLE_BCS=1`) | Shipped | Enables `h2d_bcs2()` / `d2h_bcs2()` when `>= 2` copy queues exist; drains in `sync_bcs()` and `~L0Runtime()`. |
| **GPU top-64 sampling + `min_p`** | Shipped | Eliminates per-token full-vocab D2H; `27,648` draws `ndiff = 0` with RNG-preserving fallback. |
| **8-SG MLA XMX (`M <= 8`)** (`glm5_mla_{qback,vproj}_xmx`) | Shipped | Removes 50% idle subgroups (`3.56×` `qback`, `5.26×` `vproj`). |
| **Split-KV sparse attention** (`dsv41_sparse_attn_split` + `_s2`) | Shipped | `4.4–4.7×` at `M=1` (`2.8–3.1×` at `M=6`), `0 B` spill, fixed reduction order. |
| **Exclusive 3-tier MoE slab + `io_uring` `PRE_COLD`** | Shipped | `<= 2 GiB` pinned host chunks (`alloc_host(..., 4096)`), BCS victim demotion, zero-D2H `2×8` prefill tail, `128-QD O_DIRECT` Engram/cold reads (`50.8×` on Engram fetch). |
| **Cached-MoE route overlap** (`XE_MOE_ROUTE_OVERLAP=0` rollback) | Shipped | Default ON; overlaps router metadata transfer with compute (`+3.79%` in `11.2 GiB` VRAM-cap sim on B70, `ndiff = 0`). |
| **SLM-only fences (`CLK_LOCAL_MEM_FENCE`)** | Shipped | Avoids global fence overhead in SLM-local prefill loops (`+3.45%` GLM-5.3 `16K` PP2). |

**Large-MoE prefill traps (never regress):** map `chunk <= 0` (`auto`) to `kMaxPrefill` before clamping (clamping to `1` runs prefill at decode speed); include `attention_heads * v_head_dim` in `max_exl3_k` scratch (assert `(size_t)M * l.K <= scratch_elems`); keep `logits_dev` last-row-only and tile indexer scores (`64`-row blocks).

## 3. Consolidated verified dead ends (do NOT retry)

| Dead end | Measured result | Rule |
|---|---|---|
| Direct Host-USM GPU reads for cold MoE | `-31%` vs BCS copy + VRAM | Stage cold experts over BCS into VRAM slabs. |
| Single `> 4 GiB` `alloc_imported_host()` slab | `DEVICE_LOST (0x70000001)` on `xe` | Split into `<= 2 GiB` `alloc_host(..., 4096)` chunks. |
| SLM LUT ultra-low-bit (`QuIP# E8P`, `HYB-256`) | `236–441 GB/s` cap (SLM bank conflicts) | Use lookup-free `mul1` `dp4a`. |
| SLM tree → subgroup exact-order reductions | `qwen4_loop` `11.9 → 66.5 µs`; `multislot` `66.3 → 93.3 µs` | Keep proven SLM tree shape. |
| Blindly forcing all kernels into `128-GRF` | Regressed wide-register XMX/HC/router kernels | Pareto-filter per kernel via `[TS-PROFILE]`. |
| Explicit key-row prefetch in Split-KV sparse attn | `~-10%` at `M = 6/16` (`256 B` block loads won `1.4×`) | Stream key rows without explicit prefetch. |
| Branchless `select()` replacing uniform `if (ch == 0)` | `+18%` slowdown (`EXL3 b5` decode) | Keep subgroup-uniform branch. |
| Extra `+8/+16` prefetches in `EXL3_DENSE_DEC_BODY` | `+11–12%` slowdown (floods LSC queue) | Keep overlapped `m8` reads. |
| Extra live register across `EXL3_I8_STEP_K64` | `~2.2–2.8 KiB` spill on `bmg_g21` | Carry zero live registers across `K64`. |
| `WY_SUB=512` on `1×` (`Hv=32`) | `+3.15 ms` L2 spill at `8K` | `256` for `Hv >= 32`, `1024` for TP=2 `Hv <= 16`. |
| BF16 VNNI HC weights / `hc_m_sub=512` on TP=2 | `+3..+10 ms` (2× weight traffic) | Keep INT8 HC and L2-sized tile. |
| Tile-order MoE input Hadamard (`gu_tile_i8`) | `+9..+12 ms` (8× scattered BF16 reads) | Keep token-order `tok_i8`. |
| N-strip-mined MoE `down_proj + reduce` (`256`-col) | Net `+2.5..+4.9 ms` slower (lost L2 reuse) | Keep fused tile without narrow N-strips. |
| 2-stage DRAM-spilling Mamba-2 SSD | `+84 ms` vs register-resident chunk | Keep `nh_mamba_ssm_chunk_bf16`. |
| Verify-only BF16 DPAS WY GDN | `max_abs = 0.00195` drift vs FP32 state | Keep `XE_GDN_VERIFY_WY=0`. |
| Single-SG (`local=16`) scalar 1-byte FP8 linear | `~11 GB/s` (`~55×` underutilized) | Use 8-SG WG + `x_slm` + `block_read2`. |
| Short GPU P2P spin timeout (`~5 ms`) under `--ep 2` | Silent divergence on cold peer stall | Widen cap (`0x3FFFFFFFu`) + pre-AR host barrier. |
| Unconditional PP2 micro-chunking on NVMe MoE | Multiplies cold `70 GiB` NVMe sweeps | Gate `C=4/8` on `!nvme_expert_offloading()`. |
| Blocking prefill D2H while host RAM tier is empty | Left host tier `l2 = 0` unused | Populate free slots once (`take_free_unpinned()`). |
| Permanent pinned host copy when `slots == E` | TTM `0x70000003` OOM | Set `host_n = 0` and preload directly to VRAM. |
| Ozaki INT8 BF16 emulation / Blelloch GDN scan | `3–8×` slower / `3×` work + non-exact | Use native BF16/INT8 DPAS and WY blocks. |

## 4. Minimum proof packet

1. Regime classification + byte/FLOP roofline estimate and achieved `% MBU` / TOPS.
2. Same-binary interleaved `AB/BA` real-sampling command + rollback toggle.
3. `ndiff = 0` greedy parity on every affected speculative/TP/PP path.
4. `0 B` spill on both `bmg_g21` and `bmg_g31` + load-time `spillMemSize == 0`.
5. Full disclosure tuple (hardware, quant, context, concurrency, sampling, `n`, units).
6. `audit_static.py`, `test_kernel_manifest.py`, and `sync_xpu_skill.sh --check` green.
