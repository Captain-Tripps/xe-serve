---
name: xe-serve-xe2-xmx-playbooks
description: Use when diagnosing slow prefill/decode or choosing Xe2/XMX optimizations in xe-serve — covering 4 roofline regimes, [TS-MBU]/[TS-PROFILE] laws, EXL3 mul1 math, SLM FlashDecoding, FP8/INT4 DPAS break-evens, and verified dead ends.
---

# Xe2/XMX max-performance playbook

> **Jump:** §1 Four roofline regimes · §2 `[TS-MBU]` & DPAS break-even laws · §3 Shipped Xe2 primitives · §4 Verified dead ends

Applies to all Intel Arc Battlemage SKUs (`bmg_g21`: B570/B580/B50/B60; `bmg_g31`: Pro B65/B70). Pair with `xe-serve-kernel-pr` (build/AB-BA workflow) and `xe-serve-multi-gpu-and-graphs` (TP/PP/replay).

## 1. Four roofline regimes (classify BEFORE editing)

| Regime | Workload | Ceiling (`B70 / B60 / B580 / B570 / B50`) | Primary lever |
|---|---|---|---|
| **1. DRAM-bound decode** | `M = 1..16` dense/MoE/KV | `608 / 456 / 456 / 380 / 224 GB/s` GDDR6 | Fewer weight/KV bytes (EXL3/FP8/`k8v4`), `128-GRF` occupancy, launch fusion, `[TS-MBU] >= 85–90%` |
| **2. XMX compute prefill** | `M >= 64` dense/attn/resident MoE | `183.5 TF` BF16 · `367 TOPS` INT8/W4A8 · `734 TOPS` INT4 (`K=64`) | `256-GRF` DPAS + 2D block reads, L2-Strip, zero-sync grouped MoE (`step >= 4096`), chunkwise WY XMX |
| **3. Offload-bound MoE** | `> VRAM` (`180B`, `318B`, `422B`, `763B`) | PCIe BCS `~15 GB/s` · NVMe `~2.4 / 6.5 / 12+ GB/s` | Exclusive 3-tier slab, 1-sweep strip-layered prefill, `io_uring` `128-QD` `PRE_COLD`, `--moe-hot-profile` |
| **4. Host / launch-bound** | Small models, eager loops, `d2h+sync` | `~1.93 µs`/in-order boundary + host sync latency | Recorded graph replay (with in-graph top-K), `KernelDispatchCache`, `BCS1` overlap, GPU top-64 |

Execution order: `ndiff = 0` parity → `0 B` spill (`bmg_g21`+`bmg_g31`) → `[TS-MBU]`/`[TS-PROFILE]` attribution → upgrade **shared** primitive → remove host syncs → interleaved AB/BA real-sampling proof.

## 2. `[TS-MBU]` & DPAS break-even laws

Profile attribution with `XE_SERVE_TS_PROFILE=1 XE_SERVE_TS_MBU_GBPS=<bw>` (`src/ts_mbu.hpp`); time E2E with TS OFF.
- **Decode MBU floor:** **`>= 85–90%` MBU** on dense/MoE/HC/`lm_head` (`>= 75%` routers). Any major linear `< 80%` MBU or `> 25%` avoidable BF16 decode bytes blocks publication (`xe-serve-contracts §7`).
- **EXL3 `mul1` is bandwidth-bound (`95.6%` MBU), never ALU-bound:** lookup-free shift-register `mul1` + `dp4a` runs in `3.63–4.00 ops/wt` (`0 B` SLM LUT), moving `4.96%` fewer bytes than W4A16-g64 at `4 bpw` (`564 GB/s` achieved vs `590 GB/s` L0 read roof on `1× B70`).
- **Opt-in `734 TOPS` `INT4×INT4` (`K=64`) break-even (`xe2_common.h`, `Exl3DpPath::StripInt4`, `q4df_w4a4_dpas_k64`):** `INT8×INT4` runs at `K=32` (`367 TOPS`); `734 TOPS` requires 4-bit activations (`s4×s4`, `K=64`). Keep `--exl3-prefill-dtype int4` / `XE_EXL3_DP_INT4=1` **strictly opt-in**: it wins on large-`(K,N)` dense models above $M \gtrsim 453$ GDDR6 ($M \gtrsim 64$ L2 strip) or `W4A4` drafters verified by target `ndiff = 0`, whereas on sparse MoE (`Qwen4-35B-A3B` `4K`: `8,520.7` vs `~9,617 tok/s` `StripInt8`) routed MoE dominates prefill and two-stage `BF16 -> Had128 -> INT8 -> INT4` quant adds overhead.
- **Large-MoE prefill invariants:** map `chunk <= 0` (`auto`) to `kMaxPrefill` before clamping; size `max_exl3_k` to include `attention_heads * v_head_dim` (`(size_t)M * l.K <= scratch_elems` fail-closed); compute `lm_head` on the last row only and tile indexer scores in `64`-row blocks.

## 3. Shipped cross-engine primitives

| Primitive | Key win & parity / rollback contract |
|---|---|
| **Cooperative SLM FlashDecoding** (`attn_gqa_slm_{bf16,i8}_d{128,256,512}`) | `128-GRF`, `0-ULP` across Llama/Qwen3.8/Gemma-4 (`2.02–3.43×` cold-L2; `+17.1%` Gemma-4 `32K`; `XE_NO_SLM_ATTN=1`). |
| **Fused ViT XMX FlashAttention + `BCS1` prefetch** (`vis_sdpa_xmx_bf16`) | `20,736 → 27` launches/image, `333 → 1` load H2D `sync()`, `BCS1` RAM block prefetch (`XE_VISION_LEGACY_ATTN=1`). |
| **Multi-row FP8/MXFP4 XMX GEMM** (`glm5_fp8w128_xmx_bf16`, `dsv41_fp8_xmx_gemm`) | `18.55–20.90 TF` (`3.9–28.5×` vs scalar); **gated at `M >= 17`** (`> kMaxVerify`) for `M`-invariant `ndiff = 0`. |
| **EXL3 L2-Strip prefill + paired Split-K + fused GDN `M=1`** | `2/9/12 MiB` SKU strips (`auto` = INT8 Qwen3.8/Llama, FP16 Gemma-4 12B); `-150` launches/tok on Qwen4 (`+4.51%`). |
| **Single-sync in-graph top-K replay + `KernelDispatchCache` + `BCS1`** | `2 → 1` sampled syncs/tok (`512 B` D2H on Qwen4/Llama/Gemma-4/Inkling-2); `-75%` `zeKernelSetArgumentValue`; full-duplex DMA. |
| **32-row multislot `lm_head`, 64-WG router, 8-SG MLA XMX & Split-KV sparse attn** | `-930 MiB/step` `lm_head` reads at `C=32`; `0` router stragglers; `3.56–5.26×` GLM MLA; `4.4–4.7×` Split-KV sparse attn. |
| **Exclusive 3-tier slab + `io_uring` `PRE_COLD` + cached-MoE route overlap** | `<= 2 GiB` pinned chunks, `50.8×` Engram I/O, `+3.79%` route overlap (`XE_MOE_ROUTE_OVERLAP=0`). |

## 4. Verified dead ends (do NOT retry)

- **Memory / driver:** direct Host-USM GPU cold-MoE reads (`-31%` vs BCS+VRAM); single `> 4 GiB` `alloc_imported_host()` (`DEVICE_LOST`); sub-offset (`offset > 0`) `zeVirtualMemMap` VMEM slab slicing on Intel NEO (`SIGSEGV` in `zeVirtualMemUnmap`); permanent pinned host copy when `slots == E` (`0x70000003` OOM); blocking prefill host population when `l2 == 0`.
- **Kernels / GRF:** SLM LUT low-bit (`QuIP#`/`HYB-256`, `236–441 GB/s` bank-conflict cap); SLM tree → subgroup exact reductions (`11.9 → 66.5 µs`); blanket `128-GRF` without `[TS-PROFILE]` Pareto check; explicit key-row prefetch in Split-KV (`-10%`); branchless `select()` replacing uniform `if (ch == 0)` (`+18%` slower); extra `+8/+16` LSC prefetches (`+11–12%` slower) or extra live register across `EXL3_I8_STEP_K64` (`2.8 KiB` spill); single-SG scalar FP8 (`~11 GB/s`); Ozaki INT8 BF16 (`3–8×` slower) / Blelloch GDN / 2-stage DRAM-spilling Mamba-2 SSD (`+84 ms`) / non-exact verify-only BF16 WY GDN.
- **Tiling / multi-GPU:** `WY_SUB=512` on `1×` (`Hv=32`); BF16 VNNI HC weights / `hc_m_sub=512` on TP=2; tile-order MoE Hadamard (`gu_tile_i8`); N-strip-mined MoE `down_proj + reduce`; defaulting `StripInt4` ON for sparse MoE; short `~5 ms` `--ep 2` P2P spin cap; unconditional PP micro-chunking on NVMe MoE.

Attach regime + `% MBU`/TOPS, AB/BA + rollback result, `ndiff = 0`, `0 B` spill, disclosure tuple, and pass **`xe-serve-contracts §8`**.
