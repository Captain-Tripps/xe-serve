# Large MoE (`100B–1T+`) Shared Optimization Playbook & Architecture Matrix

Load this playbook whenever bringing up, profiling, or optimizing **any** large MoE model whose routed experts exceed single-card VRAM (e.g., `DeepSeek-V4.1-Flash 748B/763B`, `Z.AI GLM-5.3-Flash 318B`, `GPT-OSS 120B`, `Qwen3.8-Flash-Next 180B`, or future `100B–1T+` MoEs).

Every optimization below is **already implemented and 0-spill verified** in the shared kernel packs (`qwen4_exl3`, `qwen4_exl3_decode128`, `deepseek_v41_ops`, `deepseek_v41_ops_decode128`, `exl3_dense_prefill_l2`). New MoE engines should reuse all 7 pillars on **Day 0** rather than rediscovering them after a slow bring-up.

---

## 1. The 7 Mandatory Day-0 Pillars for Large MoEs on Xe2

### Pillar 1 — Exclusive 3-Tier Expert Slab (`VRAM → Zero-Copy Host RAM → NVMe`)
- **Never build an inclusive cache** (storing copies of VRAM-resident experts in Host RAM). On a `318B` model (`91 GiB` routed experts) with `49 GiB` VRAM + `38 GiB` RAM, inclusive caching covers only `55%` (`host_hits ~ 0%`), whereas **exclusive caching** covers **`~96%`** of all experts in VRAM + RAM!
- **Pre-allocate ONE fixed-stride VRAM slab** (`256`-byte aligned per tensor part, `4096`-byte aligned slab base). Never call `zeMemAllocDevice` / `zeMemFree` on the hot path.
- **Pre-allocate the Host RAM tier in `256`-slot (`<= 2 GiB`) `rt.alloc_host(..., 4096)` chunks** (exact DeepSeek-V4.1 pattern — **NEVER** pass a single `> 4 GiB` allocation to `alloc_imported_host()`, which hits `DEVICE_LOST (0x70000001)` on Intel `xe`! A single `18.35 GiB` imported-host slab crashed `rt.sync()` on Battlemage). Reserve `alloc_imported_host()` strictly for small (`<= 128 MiB`) raw cold-staging buffers (`h_raw_stage`). Avoid `std::vector<uint8_t>` per expert so host hits and victim demotions incur **zero CPU `memcpy`**.
- **Exact slot budgeting order:** allocate fixed scratch + KV/state + `d_raw_stage` + `d_demote_stage` *first*, then auto-size `slab_cap_slots = avail_vram / slab_slot_stride`, and cap `host_cap_slots = min(total_stage_experts - slab_cap_slots, host_budget / slab_slot_stride)`.

### Pillar 2 — Async BCS Copy Engine (`init_copy_engine`) + `d_demote_stage` + Hit-First Wave Split
- Initialize the Battlemage copy engine (`use_bcs = rt.init_copy_engine(4)`).
- **Victim demotion (exclusive cache):** When evicting a VRAM slot to Host RAM, `copy_bcs` the victim into a small VRAM staging buffer `d_demote_stage` (`608 GB/s` VRAM→VRAM, `~12 µs` per `7.5 MiB` expert), immediately overwrite the freed slab slot with the incoming expert, and drain `d_demote_stage → host_slab` asynchronously via `d2h_bcs` while CCS computes the layer and the next layer's attention!
- **Hit-first / Miss-second wave split:** Partition active layer experts into **Wave 0 (VRAM hits)** and **Wave 1 (VRAM misses)**. Launch **Wave 0 immediately on CCS** (keeping Wave 0 slots pinned in `extra_pinned`!), while CPU + BCS fetch/upload Wave 1 in parallel — hiding PCIe latency behind GPU compute.

### Pillar 3 — GPU-Side Cold EXL3 Repack (`dsv41_exl3_repack_expert`)
- **Never run CPU `exl3_pack_supertile()` on cold misses** when `H % 128 == 0 && I % 128 == 0` (CPU packing takes `~5 ms`/expert vs `~50 µs` on GPU!).
- Read raw safetensors `trellis`, `suh`, `svh` bytes in parallel threads (`SafetensorsStore::read_tensor` is `const` and thread-safe via `pread` + `POSIX_FADV_DONTNEED`) directly into pinned/imported `h_raw_stage`.
- Transfer `h_raw_stage → d_raw_stage` with one `h2d_bcs` call, then launch **`dsv41_exl3_repack_expert`** (`src/dsv41_repack.hpp`) to repack all 3 projections (`gate`, `up`, `down`) + copy `suh`/`svh` straight into the target VRAM slab slot in **one launch**.
- Keep the CPU `exl3_pack_supertile` path only as a fallback for FP8 or tiny synthetic unit-test dimensions (`K < 128`).

### Pillar 4 — Batched 5-Launch Slab-Indexed EXL3 MoE Decode (`M <= 16`)
- **Never loop `for (e : active_experts)` issuing separate dense GEMVs** (65 launches/layer for top-8!).
- Reuse the exact 5-launch batched slab pipeline from `deepseek_v41_model.cpp` (**zero new `.cl` kernels**, `13×` fewer launches, `8×` higher GPU parallelism):
  1. `exl3_moe_input_had128_slab_bf16` (`mod_exl3_128_`) — rotates both gate & up inputs for all `P` pairs in 1 launch (`z = 2`).
  2. `exl3_mul1_moe_dec_slab_b*` (`mod_exl3_128_`) — computes gate & up for all `ng` experts in 1 launch (`z = 2` when `bits2_g == bits2_u`).
  3. `dsv41_moe_swiglu_rot_slab` (`mod_ds_128_`) — fused clamped SwiGLU (`swiglu_limit`) + routing weight multiply (`has_w = 1`) + `down_proj` Hadamard-128 rotation in 1 launch (no intermediate DRAM round-trip!).
  4. `exl3_mul1_moe_dec_slab_b*` (`mod_exl3_128_`) — computes `down_proj` for all `ng` experts in 1 launch (`z = 1`).
  5. `dsv41_moe_combine` (`mod_ds_128_`) — sums each token's `top_k` expert outputs in deterministic ascending-expert order + `shared_expert` output straight into `out` in 1 launch.
- *Math note:* Multiplying the routing weight inside `dsv41_moe_swiglu_rot_slab` (`down_proj(w * swiglu(g, u))`) is algebraically identical to `w * down_proj(swiglu(g, u))` for every bias-free MoE `down_proj` (within 1 ULP BF16) and saves an extra pass over DRAM.

### Pillar 5 — Active-Row & Grouped INT8 XMX MoE Prefill (`M > 16`)
- **Never run every unique expert over all `M` prefill rows.** At `M = 64` with `288` experts (`top_k = 8`), `~200` unique experts activate; running each over all `64` rows wastes **`~25×` FLOPs** (`12,800` vs `512` token-expert pairs).
- Minimum Day-0 rule: gather only the `k_e` active rows for each expert `e` (average `1–3` rows).
- Ceiling rule (DeepSeek-V4.1): reuse `src/dsv41_moe_prefill.hpp` + `exl3_moe_input_had128_actq_slab_g128` + `exl3_mul1_moe_pre_i8_slab_*` + `exl3_dp_strip_i8_slab_*` for grouped INT8 DPAS XMX prefill across waves.
- **Prefill traps caught live (all silent or late-failing):**
  - **Auto-chunk trap (`chunk == 0`):** `std::max(1, std::min(chunk, kMaxPrefill))` clamps `chunk = 0` (`auto`) to `step = 1`, so prefill runs at decode speed (`14.8 tok/s` observed). Map `chunk <= 0` to `kMaxPrefill` before clamping.
  - **Activation scratch `max_exl3_k` overflow (`DEVICE_LOST`):** `max_exl3_k` must cover `attention_heads * v_head_dim` (`64 * 256 = 16,384` > `dense_intermediate = 12,288`). The bug only triggers once `M >= 32` (`M * 16384 > alloc`). Always assert `(size_t)M * l.K <= scratch_elems` fail-closed before launching `exl3_input_had128*`.
  - **Zero-D2H double-buffered `2×8` prefill streaming tail:** during prefill (`M >= 32`), stream clean RAM-resident experts through dedicated tail slots in `expert_slab` over BCS, eliminating D2H demotions and decode-cache thrashing (`H2D + D2H` becomes H2D-only, overlapped with CCS).
  - **Last-row-only `lm_head` + `64`-row tiled `ix_score`:** only the final row needs vocab logits. This shrank `logits_dev` from `317 MiB` to `9.9 MiB` at `M = 512` and avoids `M - 1` wasted vocab GEMMs.

### Pillar 6 — 128-GRF Decode Modules, Small-`M` BF16 GEMV & Split-KV Sparse Attention
- **128-GRF decode modules:** Always load `exl3_mul1_dense_dec_b*`, `exl3_mul1_lmhead_dec_b*`, `exl3_mul1_moe_dec_slab_b*`, and all `M <= 16` decode kernels from `*_decode128` (double Xe2 thread occupancy vs 256-GRF). Loading `exl3_mul1_dense_dec_b*` from the 256-GRF module silently halves decode occupancy!
- **Small-`M` BF16 projections (`M < 8`):** Dispatch `dsv41_bf16_linear_r4` (128-GRF) instead of `dsv41_bf16_linear_xmx` (`32×32` tiles) for routers, KDA low-rank gates, and indexer weights at decode (`M = 1`).
- **Sparse attention (`M <= 16`):** Any engine using absorbed-MLA sparse attention (`dsv41_sparse_attn`) should dispatch the Split-KV pair (`dsv41_sparse_attn_split` + `_s2`): `4.4–4.7×` faster at `M = 1` (`62.8–87.5 µs -> 14.1–20.0 µs` on `64` heads, `640` indices, `4K–128K` pools, hot and cold key rows), `2.8–3.1×` at `M = 6`, `0 B` spills. `256`-byte block loads helped `1.4×`; explicit key-row prefetch hurt `~10%` at `M = 6/16` and was removed.
- **LM head output dtype contract:** Always verify `lm_head` dispatches FP32-output `exl3_mul1_lmhead_dec_b*` (from `mod128`), NEVER BF16-output `exl3_mul1_dense_dec_b*` — reinterpreting BF16 pairs as FP32 produces silent gibberish!

### Pillar 7 — Pipeline Parallelism (`--pp auto`) Hygiene
- Allocate `embed_tokens` on Stage `0` (`lb == 0`) **only**, and `final_norm` + `lm_head` + `logits_dev` on the final stage (`le == layers`) **only** — saves `~1–2 GiB` VRAM per non-endpoint GPU for extra expert slots.
- Balance stage boundaries by **total expert weight bytes** (accounting for dense early layers vs sparse MoE layers and endpoint embedding/LM-head VRAM).

---

## 2. Shared vs Model-Specific Architecture Matrix

Use this matrix when bringing up a new large MoE to see **what is 100% shared** vs **what is genuinely model-specific**:

| Dimension | DeepSeek-V4.1-Flash (`748B`/`763B`) | Z.AI GLM-5.3-Flash (`318B`) | Qwen4-35B-A3B (`35B`) | OpenAI GPT-OSS (`20B`/`120B`) | Reusable Shared Building Block |
|---|---|---|---|---|---|
| **Quant formats** | EXL3 `mul1`/`mcg`, native FP8/MXFP4 | EXL3 `mul1` (`2.5bpw`), native FP8 | EXL3 `mul1`/`mcg`, XeBit4/6/8 | Native MXFP4, BF16 | `qwen4_exl3*.cl` + `dsv41_repack.hpp` |
| **Residual stream** | `mHC` (`4×`, Sinkhorn-20) | `mHC` (`4×`, Sinkhorn-20) | Standard residual (`1×`) | Standard residual (`1×`) | `dsv41_hc_mix_sinkhorn_x4`, `dsv41_hc_pre`, `dsv41_hc_post` |
| **Attention / Recurrence** | Absorbed MLA Sparse Attn + CED/YOCO shared KV | Hybrid **34 KDA linear attn** + **11 Absorbed MLA Sparse Attn** (`kpool=4`, `nope`) | Hybrid **30 GDN** + **10 QSA** sparse attn | GQA + learned sinks + sliding window + YaRN | `dsv41_sparse_attn*`, `dsv41_indexer_score`, `dsv41_topk_sorted` |
| **MoE geometry** | `256` experts, `top-8` + shared | `288` experts, `top-8` + shared (`E=42` sparse layers) | `256` experts, `top-8` + shared | `32`/`128` experts, `top-4` (no shared) | Exclusive 3-tier slab + 5-launch batched `exl3_mul1_moe_dec_slab` |
| **SwiGLU clamping** | Clamped (`swiglu_limit`) | Clamped (`swiglu_limit = 10.0`) | Standard SwiGLU | Clamped GPT-OSS SwiGLU | `dsv41_swiglu`, `dsv41_moe_swiglu_rot_slab` |
| **Host sidecar table** | Engram (`182 GiB` FP8 / `LM4`, X3D L3 prefetch) | None | PLE N-gram (`exl3_ngram_trellis` `K=1..8`, `LM4`/`INT8`/`BF16`) | None | `deepseek_v41_engram.*`, `qwen4_ngram.hpp` |
| **Speculative drafting** | DSpark (`--dspark 5`, `XE_DSPARK_CONF_CUM`) | MTP heads (future bring-up) | MTP `1207`, DFlash-2, Glimpse v1, SoloSpec | Future (SoloSpec / MTP) | `draft_pipeline.hpp` + `IDraftPipeline` |
| **Multi-GPU** | `--pp auto` (`2×–4×` GPUs) | `--pp auto` (`2×` B70 = `96%` VRAM+RAM!) | `--tp 2`, `--pp 2`, `--ep 2` | `1×` (future `--pp`/`--ep`) | Stage-aware `embed`/`lm_head` + exclusive slabs |
| **Tool calling** | Native DSML across all 3 HTTP APIs | Native GLM XML/JSON across all 3 HTTP APIs | Native Qwen XML/JSON across all 3 HTTP APIs | Native Harmony across all 3 HTTP APIs | `proto_common.hpp`, `anthropic_api.hpp`, `responses_api.hpp` |

## 3. Verified 2× B70 Receipts (Real Sampling `T = 1.0, P = 0.95`)

### 3.1 Exclusive 3-tier stack progression (`GLM-5.3-Flash-EXL3-2.5bpw`, `97 GiB`, `318B`, `2× Arc Pro B70`)

| Configuration | Pure warm serial decode | Notes |
|---|---:|---|
| Naive `384`-slot `alloc/free` | `0.88 tok/s` | Per-layer allocation churn |
| Fixed VRAM slab (inclusive) | `1.20 tok/s` | Host copies duplicate VRAM residents; coverage `~55%` |
| Exclusive VRAM+RAM (`std::vector` + `memcpy`) | `4.45 tok/s` | `h2d_sync = 51.8 s` |
| Full DeepSeek-parity stack (fixed slab + zero-copy pinned host + BCS + `d_demote_stage` + GPU repack + 5-launch batched decode + hit-first wave split) | **`9.09 -> 11.99 tok/s`** | **`13.6×`** over naive; `h2d_sync` `4×` lower at `13.2 s`; `97.1%` resident in `49.05 GiB` VRAM + `37.35 GiB` pinned RAM |

### 3.2 Split-KV sparse attention (`DeepSeek-V4.1-Flash 1214 2.5bpw`, `172 GiB` + `190 GiB` Engram + `3 bpw` DSpark `--dspark 5`, cold sweep without `--moe-hot-profile`)

| Context / shape | Before (prefill / decode `tok/s`) | After (`dsv41_sparse_attn_split` + `_s2`) | Delta |
|---|---|---|---|
| `Warm-Dec-128` | `8.30` | `9.25` | **`+11.4%`** |
| `5.9K` | `244.2 / 10.61` | `249.9 / 10.93` (`YOCO compact + CumGate`: `250.9 / 11.61`) | `+3.0%` dec (`+9.4%`) |
| `23.7K` | `644.5 / 11.56` | `643.4 / 14.12` | **`+22.1%`** dec |
| `47.3K` | `775.4 / 14.18` | `775.3 / 15.85` | **`+11.8%`** dec |

### 3.3 `GLM-5.3-Flash` `1M` native context math

`11.97 KiB/tok` total MLA latent + compressed indexer KV across `11` sparse layers -> a full `1M` context fits in **`11.97 GiB` BF16** on `2× B70`.

### 3.4 Prefill and decode receipts on `2× Arc Pro B70` (real sampling `T = 1.0, P = 0.95`)

| Model | Metric | Before | After | Delta | Lever |
|---|---|---:|---:|---:|---|
| `DeepSeek-V4.1-Flash 1214 2.5bpw` | `40K` (`39,531` tok) prefill (`--pp 2 --yoco-prefill-keep auto`) | `808 tok/s` | **`1,276.46 tok/s`** | **`+58%`** | `io_uring` 128-QD Engram (`6,260 -> 123 ms`, `50.8×`), zero cold D2H (`4,620 -> 0 ms`), free-slot host population (`take_free_unpinned()`), grouped `wo_a` |
| `DeepSeek-V4.1-Flash 1214 2.5bpw` | `40K` prefill (`--ep 2 --yoco-prefill-keep auto`) | `768 tok/s` (cold) | **`1,260.61` cold / `1,314.54` warm** | **`+64.1%` cold** | Pure EP2 (`e % 2 == rank`, P2P FP32 AllReduce + host barrier, bit-exact `ndiff = 0`, `30.07 s` on Gen3 NVMe) |
| `DeepSeek-V4.1-Flash 1214 2.5bpw` | warm decode (`--pp 2`, `Warmup-2`) | `14.18 tok/s` | **`16.33 tok/s`** (`13.60–14.55` Code) | **`+15.2%`** | `G=32` Split-D mHC (`10.64 -> 5.09 ms`), L0 spin-sync + cached group-size, GPU argmax/conf-dot (DSpark draft `20–30 -> 5.76 ms`), accepted-row LFU |
| `DeepSeek-V4.1-Flash 1214 2.5bpw` | post-40K decode (`--pp 2`) | `3.45–7.34 tok/s` | **`9.88–10.99 tok/s`** | **`+50%`** | Free-slot host RAM population (`take_free_unpinned()`, 0 evictions / 0 D2H once full) |
| `GLM-5.3-Flash 318B 2.5bpw` | pure serial decode (`--pp 2`) | `0.88 tok/s` | **`15.30 tok/s`** | **`17.4×`** | exclusive 3-tier slab + BCS demotion + GPU repack + 5-launch batched decode + hit-first waves + `XE_GLM5_INCLUSIVE_HOST=auto` |
| `GLM-5.3-Flash 318B 2.5bpw` | Layer-45 MTP acceptance (`K=3` / `K=2`) | `41.4%` (`K=3`) | **`56.7%` (`K=3`) / `67.2%` (`K=2`)** | **`+15.3 pp`** | `XE_GLM5_MTP_NORM=3` (`final_norm(hc_mean)` + recurrent `shared_head.norm`), `ndiff = 0` (FP8 8-SG `block_read2` + GPU `mtp_argmax` CPU-verified, pending GPU bench) |
| `GLM-5.3-Flash 318B 2.5bpw` | `32K` prefill | `14.8 tok/s` | **`719.5 tok/s`** | **`48.6×`** | auto-chunk fix, scratch assert, zero-D2H `2×8` tail, last-row `lm_head` (32K 1-sweep + chunkwise WY KDA + XMX `hc_mix` + P2P handoff CPU-verified, pending GPU bench) |

Same hardware, same sampling. The `0.88` and `14.8` baselines are the first working builds, so the multipliers describe the bring-up path, not a tuned competitor.

### 3.5 Verified gotchas from the same bring-up

- **Attention-input aliasing:** before reusing a scratch buffer as an attention input, assert it does not alias a buffer still in flight in the same layer (fail closed). The failure is valid-looking wrong output.
- **YOCO is a real CLI flag:** `--yoco-prefill-keep N|auto` (`0` = every layer runs every prompt token) plus `--yoco-prefill-mode exact|compact`. Use `exact` for receipts.
- **Prefetch reservation:** a whole-layer reservation holds the next layer's slots until the layer ends; a rolling credit returns slots as experts are consumed. Benchmark both and name which one produced a number.
- **Host-wait trap:** a trace with `1,554` host waits in a BCS -> CPU -> CCS chain serialised the queues. Use device-side events between engines; synchronise on the host only where the CPU must read the data.
- **NVMe roofline law:** miss-bound decode `tok/s <= read_GB_s / cold_GB_per_token`, with `2.4 GB/s` (Gen3 x4) vs `6.5 GB/s` (Gen4 x4). Check the drive link before tuning kernels.
- **Decode promotion threshold:** `DEC_PROMOTE=2` (stream on 1st hit, promote on 2nd) is optimal on both DeepSeek and GLM-5.3. Raising to `4` + `PIN_VRAM=1` regressed DeepSeek (`16.33 -> 15.65`, `+247` NVMe misses); freezing VRAM (`DEC_PROMOTE=0`) crashed GLM-5.3 (`13.78 -> 2.83–8.03`, hit rate `78.7% -> 54.2%`).
- **EP2 P2P spin timeout & host barrier:** short GPU spin caps (`2097152u`, ~5 ms) silently diverge when one rank stalls on a peer's cold NVMe miss. Always widen spin cap (`0x3FFFFFFFu`) AND call `host_barrier(2)` before launching P2P AllReduce (`ndiff = 0`).
- **Free-slot host population vs zero cold D2H:** blocking ALL prefill D2H leaves empty host RAM unpopulated (`l2 = 0`). Populate genuinely free host slots once (`take_free_unpinned()`), then allow zero evictions / zero D2H once full.
- **MTP full-VRAM host-copy OOM:** when an MTP layer's experts fit 100% in VRAM (`slots == E`), skip permanent pinned host allocation (`host_n = 0`) to avoid Level-Zero TTM `0x70000003` OOM.
- **EP2 vs PP2 selection rule:** on slow shared Gen3 NVMe with tight host RAM (DeepSeek `763B` + `48 GiB` RAM), `--ep 2` wins big on prefill (`+64%` cold `40K`, `+36–50%` short) while `--pp 2` slightly leads decode (`16.33` vs `14.55`) because replicating the 40L spine trims `-643` VRAM slots (`+291` NVMe misses). On fast Gen4/Gen5 NVMe, `128+ GiB` RAM, or 0-NVMe RAM-resident MoEs (`GLM-5.3`), `--ep 2` removes the 50% PP bubble and doubles RAM streaming bandwidth (`12.6 -> 25.2 GB/s`).

## 4. Implemented & CPU-Verified (Pending GPU Silicon Bench)

Treat these items as **implemented and CPU-verified, pending GPU bench** (do not cite unmeasured GPU speeds):
- **GLM-5.3 32K 1-sweep prefill + chunkwise WY XMX KDA + XMX `hc_mix` + P2P prefill handoff** (Strike 2, CPU lock-step oracle PASS).
- **GLM-5.3 8-SG coalesced `intel_sub_group_block_read2` FP8 linear + GPU `dsv41_argmax_rows` MTP argmax + `G=32` `hc_mix_split` (`M <= 16`)** (replaces ~11 GB/s scalar 1-byte FP8 kernel and 619 KiB × 3 CPU scans per draft round).
- **GLM-5.3 Pure Expert Parallelism (`--ep 2`)** (reuses DeepSeek's 0-spill P2P AllReduce kernels with `144` disjoint experts/GPU).

## 5. Quick Diagnostic Checklist When a Large MoE Feels Slow

Always run with tier telemetry enabled (e.g. `XE_GLM5_STATS=1`, `XE_DSV41_PROF=1`) before touching kernels:
1. **`cold_reads` > 10% after Turn 1?** Check that Host RAM caching is **exclusive** (not inclusive!) and `--moe-host-gb` leaves `>= 8 GiB` OS headroom while covering `total_experts - vram_slots`.
2. **`cold_io` > 5 ms/expert?** Verify GPU repack (`dsv41_exl3_repack_expert`) is active (not CPU `exl3_pack_supertile`) and reads run across `4–8` parallel `pread` threads.
3. **`h2d` > 0.5 ms/expert?** Verify `host_slab` is split into `256`-slot (`<= 2 GiB`) `alloc_host(..., 4096)` chunks (zero CPU `memcpy`, no `> 4 GiB` imported-host `DEVICE_LOST`), `use_bcs = on`, and Wave 0 (VRAM hits) overlaps Wave 1 (misses).
4. **Pure GPU compute > 40 ms/tok?** Verify:
   - `exl3_mul1_dense_dec_b*` is loaded from **`mod128`** (not `mod`!),
   - routed MoE decode uses **5-launch batched `exl3_mul1_moe_dec_slab`** (not a serial per-expert loop!),
   - BF16 projections at `M < 8` use **`dsv41_bf16_linear_r4`**,
   - sparse attention uses **Split-KV `dsv41_sparse_attn_split`**.
5. **Prefill slow?** Verify `M > 16` runs active rows only (or `dsv41_moe_prefill.hpp` grouped INT8 XMX), `chunk <= 0` maps to `kMaxPrefill` (never clamped to `1`), `(size_t)M * l.K <= scratch_elems` holds fail-closed, `lm_head` runs last-row-only, and `exl3_mul1_dense_pre_f16` / L2-Strip triggers at `M >= 16`.

## 6. Giant-MoE hardware selection matrix (GPU VRAM × host RAM × CPU ISA × NVMe)

Run `xe-serve doctor --model <model-dir>` first: it prints the detected CPU ISA, physical cores, L3, host memory bandwidth tier, NVMe link generation and drive fullness, then the exact command for this machine. Add `--json` for an agent (`hardware`, `cpu_cold`, `recommendation` objects). Evidence labels: **measured** (a receipt above), **fit-derived** (arithmetic from sizes, not run), **inferred**.

### 6.1 Fit matrix: what to run

| GPU VRAM (total) | Host RAM | Model and quant | Flags (`xe-serve serve --model <model-dir> ...`) | Evidence |
|---|---:|---|---|---|
| `2×` 32 GB | `64 GB` | `GLM-5.3-Flash 318B` EXL3 `2.5bpw` (`97 GiB`) | `--pp auto --devices all --moe-host-gb 40` | **measured** `15.20 tok/s` serial, `719.5 tok/s` `32K` prefill with a `37.35 GiB` pinned host tier (`97.1%` resident); the exact flag value is fit-derived |
| `2×` 32 GB | `64–128 GB` | `DeepSeek-V4.1-Flash 1214` EXL3 `2.5bpw` (`171.4 GiB` + `189 GiB` Engram) | `--engram-dir <engram-dir> --pp auto --devices all --moe-host-gb <RAM-24> --max-seq 131072 --dspark 5 --compact-threshold 0.85` | **measured** `15.85 tok/s` warm decode, `1,426.4 tok/s` `45.4K` prefill with `--yoco-prefill-keep 128 --yoco-prefill-mode exact` |
| `2×` 32 GB | `128 GB` | `DeepSeek-V4.1-Flash 1214` EXL3 `2.9bpw` (`199 GiB`) | same, `--moe-host-gb 96` | fit-derived |
| `1×` 32 GB | `64 GB` | `DeepSeek-V4.1-Flash 1214` EXL3 `2.5bpw` | `--engram-dir <engram-dir> --moe-host-gb 36 --max-seq 65536 --dspark 5 --moe-hot-profile <profile-path>` | fit-derived (see `deepseek/v41-flash.md`) |
| `4×` 32 GB | `128–256 GB` | `DeepSeek-V4.1-Flash 1214` EXL3 `2.9bpw` or high-residency `2.5bpw` | `--pp auto --devices all --moe-host-gb <RAM-24>` | fit-derived |
| `≤ 24 GB` single card | any | not practical for a `100B+` MoE | run `Qwen4-35B-A3B` EXL3 instead (Quick Card Picker in `AGENTS.md`) | n/a |

`--moe-host-gb = Total RAM GiB - 24 GiB` on every row; never above `Total - 24` on a machine that also runs a desktop.

### 6.2 Host-path modifiers: CPU and NVMe

| Host fact | Effect | Command change |
|---|---|---|
| `AVX2+FMA`, `<= 16` physical cores | CPU decodes about `0.6 GB/s` per core (`~5 GB/s` at 8 cores) vs about `15 GB/s` PCIe BCS | none: `--moe-cpu-cold auto` keeps PCIe BCS |
| `AVX2+FMA` or `AVX-512`, `>= 32` physical cores and measured read bandwidth `>= 40 GB/s` | CPU reaches `20–60 GB/s`, at least `1.25×` BCS | `--moe-cpu-cold auto` turns it on where the engine supports the format (Qwen4 today; DeepSeek/GLM once the engine calls the EXL3 CPU-cold module) |
| `AVX-512` | the shipped CPU-cold kernels are AVX2; AVX-512 hosts run that path | none |
| No `AVX2+FMA` (scalar) | about `0.12 GB/s` per core | none: stays on PCIe |
| NVMe Gen4 x4 | cold-expert reads about `6.5 GB/s` | none |
| NVMe Gen3 x4 or a drive `> 90%` full, offload `> 100 GiB` | cold reads about `2.4 GB/s`: miss-bound decode `tok/s <= 2.4 / cold_GB_per_token` | raise `--moe-host-gb`, pick a smaller bpw, or move the models to Gen4 |
| SATA SSD / HDD | several times slower than NVMe | smaller bpw, resident model, or move the models |

The policy is deterministic and names no CPU model: `src/hardware_policy.hpp` decides from ISA, physical cores, measured memory bandwidth and the GPU's PCIe link. It reports the chosen policy, the reason, the rejected alternative and whether the model format supports CPU-cold; `--moe-cpu-cold on` on an unsupported format fails closed.
