---
name: xe-serve-multi-gpu-and-graphs
description: Contributor guide to xe-serve 1x->Nx multi-GPU architecture (--devices, --tp 2, heterogeneous --pp auto, --ep 2, dual-server split fleet), direct P2P and Host-USM relay, Level-Zero command-list graph replay, cache keys/invalidation, multi-slot batching, and host profiling.
---

# xe-serve multi-GPU and graphs

Multi-GPU and graph replay are correctness systems built on fixed memory pointers, bounded peer waits, and deterministic arithmetic order. Every communication optimization must preserve `ndiff = 0` parity across both direct P2P and non-P2P Host-USM relay modes.

## 1. Subsystem map

| Area | Primary files | CPU tests |
|---|---|---|
| TP dependency scheduler & overlap | `src/qwen4_tp_pipeline.hpp`, `src/qwen4_model.cpp` | `test_qwen4_tp_ctor.cpp`, `test_non_p2p_tp_host.cpp`, `test_host_pipeline_cpu.cpp` |
| INT8 TP prefill collectives & `--tp-ratio` | `src/qwen4_tp_int8.hpp`, `src/qwen4_tp_ratio.hpp` | `test_qwen4_tp_int8_ratio_cpu.cpp` |
| Pipeline splitting (`1× → N×`) | `src/qwen4_pp_split.hpp`, `src/hardware_policy.hpp` | `test_qwen4_pp_split_cpu.cpp` |
| Graph keys & GDN dtype isolation | `src/qwen4_step_graph.hpp`, `src/qwen4_gdn_state.hpp` | `test_qwen4_qsa_score_stride_cpu.cpp`, `test_qwen4_multi_slot_graph_cache.cpp`, `test_gdn_bf16_sstate_cpu.cpp` |
| Multi-slot XMX dispatch | `src/qwen4_multislot_dispatch.hpp`, `kernels/xe2_ops.cl` | `test_qwen4_multislot_exactness_cpu.cpp` |
| Host profiling & bounded spin | `src/host_profile.hpp`, `src/spin_wait.hpp` | `XE_SERVE_HOST_PROFILE=1` / `XE_L0_SPIN_SYNC=1` |

## 2. Universal `1× → N×` multi-GPU modes

Use `--devices <id0,id1,...|all|auto>` (`src/device_topology.hpp`: physical Level-Zero ordinals, topology-aware homogeneous clique auto-selection for `--tp`, P2P preference, and `>15%` VRAM mismatch rejection) to bind exact GPUs. Never hardcode a 2-GPU cap on any new engine:

| Mode | Supported engines (`v0.17.0`+) | When to pick |
|---|---|---|
| **Homogeneous `--tp 2`** | **Qwen4 (`qwen4_moe`, `qwen4_exp` / `Qwen3.8-180B`)**, **Qwen3.5/3.8 Hybrid**, **Mistral 5 / NemoChonk** | Identical fast GPUs (`2× B580`, `2× B60`, `2× B70`) holding model 100% resident. Combined GDDR6 bandwidth (`2×`) beats `--pp` on latency/decode. |
| **Heterogeneous / N-stage `--pp auto`** (`2..8` GPUs) | **Qwen4 MoE**, **DeepSeek-V4.1-Flash**, **GLM-5.3-Flash**, **Mistral 5 / NemoChonk** | Mixed-VRAM or multi-slot/PCIe4 `x4` rigs (e.g. `2× B70 + 1× B580` unified `76 GB`): `--pp` transfers only **`~8–16 KiB/tok`** across stage boundaries instead of full per-layer TP collectives! |
| **Pure Expert Parallelism `--ep 2`** | **DeepSeek-V4.1-Flash**, **GLM-5.3-Flash** | Splits routed experts `50/50` across 2 GPUs; removes PP bubble and wins `16K–32K` prefill (excludes `--pp > 1`). |
| **Dual-server split fleet** | Any model pair | Run two independent servers on mixed rigs (e.g. `--devices 0,1` on `2× B70` + `--devices 2` on `1× B580`) to serve a giant model alongside a fast resident coding/draft model with zero cross-GPU stall. |

**Heterogeneous `--pp auto` weighting (`v0.17.0`, `src/qwen4_pp_split.hpp`):** stage placement balances **VRAM + GDDR6 bandwidth + heavy endpoints (`lm_head`/MTP)** so slower/narrower GPUs (e.g. PCIe4 `x4` B580 beside `2× B70`) sit on proportional interior layer slices while stronger GPUs anchor endpoints.

## 3. Homogeneous `--tp 2` invariants

- **Shared context & transport:** checks `zeDeviceCanAccessPeer` across every pair; uses direct P2P VRAM only when all peers pass, otherwise **GPU-direct Host-USM write-combining relay** (zero CPU sync). Always test both P2P and `XE_TP_NO_P2P=1`.
- **INT8 prefill collectives (`--tp-collective-dtype int8`):** `1.94×` fewer wire bytes via per-128-block INT8 + FP32 scale, strictly gated by `q4_tp_use_int8` to **`M > 32` prefill only**. Decode/verify (`M <= 32`) stays exact BF16.
- **Fused MoE reduce + INT8 RS quant (`qwen4_moe_reduce_add_shared_inv_w_rs_i8_bf16`):** must reside in `-cl-fp32-correctly-rounded-divide-sqrt` (`qwen4_ops.cl`) for `0-ULP` parity (`XE_NO_TP_RS_FUSE=1` rollback).
- **TP=2 overlap safety:** record all ranks before submitting any rank. On `!use_full_overlap`, compute `nk.qsa0` from `next_end1` before swapping `active_stage_bank_`. Use `std::jthread` with explicit `.join()` and RAII `StateGuard` around bank mutations (`XE_NO_BCS_REPLAY=1`, `XE_NO_TP_GATHER_OVERLAP=1`, `XE_NO_TP_PRERECORD=1`).
- **TP=2 MTP parity (`#159`):** keep `Qwen3.8` / `Qwen4` TP2 MTP logging honest (`prefill=all-reduce (MTP reads every prompt row)`) and preserve `ndiff = 0` parity against serial greedy. Note `XE_EXL3_DENSE_I8=0` restores exact 1-GPU ↔ TP=2 token identity on long EXL3 generations.
- **Batched DFlash-2 / Glimpse on `--tp 2` (`v0.17.0`):** resident multi-slot batched DFlash-2/Glimpse swarm (`2..16` slots, shared-weight per-slot drafters) is **enabled by default** on `--tp 2` (`XE_NO_TP2_SWARM=1` rollback). `XE_DFLASH_TP=1` optionally shards drafter Q/K/V/gate/up column-parallel and o/down row-parallel (`df_partition_compact_head` + deterministic `df_merge_vocab_topk`, `B=16` fails closed on 8-row AR slots); without it, rank 0 drafts with zero cross-GPU traffic.
- **`--tp-ratio`:** only symmetric `1:1` executes today; asymmetric ratios fail closed before load.

## 4. Pipeline parallelism (`--pp auto`) & direct P2P hand-off

- **`pp_auto_plan` (`src/qwen4_pp_split.hpp`):** fits on 1 GPU if resident; else fewest GPUs holding model resident; else all candidate GPUs with MoE streaming; else fail closed. Reserves `3 GiB` per stage (`kPPStageReserveBytes`) and `1 GiB` min slot room.
- **Adjacent-hop P2P + `N`-stage waves:** every adjacent pair `s -> s+1` uses independent `in_link_ready` / `out_link_ready` handles — GPU-Direct P2P when `can_access_peer` holds, automatic pinned-host fallback across dual-socket PCIe root complexes. Prefill waves use `2*(S-1)` double-buffered handoff buffers and `S` persistent worker threads (never per-chunk `std::async`).
- **Direct P2P `M >= 1` stage hand-off:** active on GLM-5.3, DeepSeek-V4.1 (`140 -> 24 µs` decode hand-off, `XE_PP_NO_P2P=1` / `XE_DSV41_LINK_SYNC=1` rollbacks), and NemoChonk. Include full hyper-connection/wide-residual streams in stage hand-off.
- **NVMe-aware micro-chunking:** branch on `nvme_expert_offloading()` (`C = 4/8` when VRAM+RAM-resident, `C = 1/2` when streaming from NVMe so cold sweeps are never multiplied).
- **Pure `--ep 2` safety:** widen GPU P2P spin cap (`0x3FFFFFFFu`) and run a host barrier across ranks immediately before P2P AllReduce so an asymmetric cold NVMe stall never diverges.

## 5. Level-Zero command-list replay & multi-slot batching

- **Fixed-pointer & shape-key invariant:** recorded command lists freeze device pointers and scalar kernel arguments; dynamic per-step values must live in device buffers or lifetime-managed staging.
- **`Q4StepGraphKey` (`src/qwen4_step_graph.hpp`):** keys on `M`, slot, `depth_bucket`, lm-head/verify flags, QSA shape (power-of-two `q4_qsa_replay_shape`), `gdn_state_dtype` (`FP32` vs `XE_GDN_SSTATE=bf16`), and staging bank.
- **Independent drafter replay:** `Qwen4DFlash2::use_graph_` stays decoupled from target `use_graph_replay_` (honors `--no-graph` / `XE_NO_GRAPH=1` / `XE_DFLASH_NO_GRAPH=1`) so drafter graphs stay ON under MoE cache, `--pp`, and `XE_ADAPTIVE_K_U=1`.
- **Eviction & exception safety:** `make_room_for_graph` waits for submission retirement before destroying any list. Partial recording failure destroys partial lists and clears transient state before rethrowing.
- **Replay bypasses:** `ts_enabled_` profiling, image-dependent MRoPE, host-dependent MoE cache routing, or `imm_dirty_` (sync before replay).
- **In-graph sampled top-K replay (`v0.17.0`):** single-sync `M == 1` recorded command lists record `topk_s1/s2` (+ `mass_s1/s2`) and compact `512 B` pinned D2H directly inside the graph across Qwen4, Llama, Gemma-4, and Inkling-2 (`2 → 1` host syncs/tok, zero full-vocab D2H).
- **Multi-slot XMX attention (`qwen4_ms_attn_gqa_xmx_d256_s1`):** `256-GRF` (`0 B` spill; `128-GRF` spilled `7,296 B`), `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE`, exact across bucket `0`, bucket `1`, and mixed `0+1` (`C=8/16/32` == `C=1`). `MultiSlotGraphKey` includes `M`, flags, every slot ID, and every row's depth bucket.

## 6. Runtime dispatch, `BCS1` & bounded waits

- All `zeKernelSetArgumentValue` calls go through `L0Runtime::launch()` (`KernelDispatchCache`, cleared on `free_*()`).
- Secondary `BCS1` (`copy_cl2_`, opt-out `XE_L0_SINGLE_BCS=1`) drains cleanly in `sync_bcs()` and `~L0Runtime()`.
- `src/spin_wait.hpp` (`XE_L0_SPIN_SYNC=1`) is always bounded: pause → yield → blocking wait. Never add unbounded peer spins.

## 7. Verification & PR checklist

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir> --tp2
```

State GPU count, device order, `--tp`/`--pp`/`--ep`, P2P vs `XE_TP_NO_P2P=1`, first-use vs steady-state timing, QSA `pos 2051` boundary parity, exception safety, and host-profile output when claiming lower sync overhead. Never include private PCI BDFs or hostnames.
