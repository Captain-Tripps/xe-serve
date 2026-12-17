# DeepSeek-V4.1-Flash focused playbook

Scope: DeepSeek-V4.1-Flash `763B 1214` and `748B 1017` in `xe-serve`: CED/YOCO encoder-decoder attention, shared compressed KV, sparse indexer attention, external FP8/LM4 Engram tables, EXL3/FP8/MXFP4 MoE offload, DSpark, and `--pp auto` multi-GPU wavefronts.

## Architecture invariants

- **CED/YOCO split:** layers `0..19` are encoder-style compressor layers; layers `20..39` are decoder-style sparse-attention layers. Do not treat all 40 layers as homogeneous full attention.
- **Shared KV sources:** decoder KV is derived from shared source layers `[2, 8, 14, 20]`. Compressor/decoder state ownership must match the checkpoint schema exactly.
- **Sliding window:** `128` tokens. Boundary rows at window edges and sparse top-k selection are correctness-critical.
- **Hyper-connections:** `hc_mult = 4` with Sinkhorn mixing (`20` iterations). Preserve stream ordering and exact mixing semantics.
- **MoE:** `384` routed experts, `6` per token, `1` shared expert. Routing uses the declared `sqrtsoftplus` / `noaux_tc` contract; do not substitute another router.
- **Engram:** external table data is part of the model. Hash metadata, row counts, dtype, and layer ownership fail closed.
- **DSpark:** uses bundled `mtp.*` draft blocks plus a varlen confidence head when present. Its target-layer taps may cross pipeline stages; missing or mismatched taps must fail closed.

## Never mix `1214` and `1017`

`1214` and `1017` are different model releases even when local config fields look similar. Never mix:

- a `1214` EXL3 checkpoint with `1017` Engram shards;
- a `1017` checkpoint with `1214` Engram shards;
- tokenizer/config/metadata across the two releases.

The external FP8 Engram shards are `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` from the matching official release, about `189 GiB`. If the EXL3 folder lacks inline `engram_meta.safetensors`, build it once with `tools/dsv41_engram_meta.py` as documented in `docs/HARDWARE-SETUP-GUIDE.md`.

## EXL3 checkpoint picker

| Checkpoint | Decoder weight size | DSpark `mtp.*` | Best use |
|---|---:|---|---|
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000` | `171.4 GiB` (`2.5 bpw` class, `mul1`) | **Included, `3 bpw`** | Best all-around sweet spot for `1×/2×/4×` 32 GB Arc Pro cards with `64–128 GB` RAM; about `365 GiB` disk with matching Engram. |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | `199 GiB` | Included | Maximum-quality `1214` EXL3 pick for `128 GB` RAM or `2×–4×` 32 GB cards. |
| `joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw` | `150 GiB` | **Absent** | Smallest `1214` download; run without `--dspark`. |
| `turboderp/DeepSeek-V4.1-Flash-1017-exl3` rev `2.25bpw` | about `145 GiB` | Included | Fastest out-of-box `1017` row on `64 GB` RAM. |

Before downloading, inspect the repo:

```bash
python3 tools/xe_check_hf_quant.py Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 --vram-gb 32 --gpus 2 --ram-gb 64
```

Compatibility gates: EXL3 `mul1` codebook, supported per-tensor bitrates, all required `.trellis/.suh/.svh/.mul1` groups, correct `mtp.*` presence for DSpark, matching external Engram release, and fail-closed rejection of `mcg`/hybrid unsupported formats.

## Memory and disk planner

Use three tiers deliberately:

1. **VRAM:** dense backbone, KV/scratch, hottest experts. `--pp auto --devices all` distributes stages across selected GPUs.
2. **Pinned host RAM:** warm routed-expert cache through `--moe-host-gb`.
3. **NVMe:** cold experts and Engram through `O_DIRECT`; never put Engram in host RAM by default.

Safe host-cache formula:

```text
--moe-host-gb = Total RAM GiB - 24 GiB
```

Examples: `36` on `64 GB` RAM (up to `40` only on a headless machine), `96` on `128 GB`, `208` on `256 GB`. On a `64 GB` RAM machine do not exceed the `36–40` range even with `4×` GPUs; the OS, pinned buffers, and runtime still need memory.

Disk guidance:

- `2.25 bpw` `1214` + Engram: about `340 GiB`.
- `2.5 bpw` `1214` + Engram: about `365 GiB`.
- `2.9 bpw` `1214` + Engram: about `390 GiB`.
- SATA SSD cold misses are several times slower than NVMe. On SATA, prefer smaller bpw, warm-profile reuse, and careful `--dspark 0` experiments on short cold prompts.

## Launch recipes

`1× 32 GB` card, `64 GB` RAM:

```bash
xe-serve serve --model <model-dir> --engram-dir <engram-dir> \
  --moe-host-gb 36 --max-seq 65536 --dspark 5 \
  --moe-hot-profile <profile-path> --compact-threshold 0.85
```

`2× 32 GB` cards, `64–128 GB` RAM:

```bash
xe-serve serve --model <model-dir> --engram-dir <engram-dir> \
  --pp auto --devices all --moe-host-gb 36 \
  --max-seq 131072 --dspark 5 --moe-hot-profile <profile-path> --compact-threshold 0.85
```

Use `--moe-host-gb 96` on `128 GB` RAM. Omit `--dspark 5` when the checkpoint has no `mtp.*` tensors.

## Optimization levers

- **YOCO prefill truncation:** after encoder-side shared KV extraction, encoder state outside the decoder-relevant window is dead. The verified architecture-specific experiment uses `KEEP_TOKENS=140`; validate the current schema and parity before enabling or widening it.
- **Split-KV sparse attention:** `dsv41_sparse_attn` must maintain enough occupancy at long context without changing reduction order. 128-GRF variants exist for decode-width work. The verified Split-KV pair (`dsv41_sparse_attn_split` + `_s2`) is `4.4–4.7×` faster at `M = 1` and `2.8–3.1×` at `M = 6` on `64` heads / `640` indices / `4K–128K` pools, `0 B` spills, both hot and cold key rows; `256`-byte block loads helped `1.4×`, while explicit key-row prefetch **hurt `~10%` at `M = 6/16`** and was removed. End-to-end `2× B70` (`1214 2.5bpw`, cold sweep without `--moe-hot-profile`, real sampling `T = 1.0, P = 0.95`):

  | Context / shape | Before (prefill / decode `tok/s`) | After | Delta |
  |---|---|---|---|
  | `Warm-Dec-128` | `8.30` | `9.25` | **`+11.4%`** |
  | `5.9K` | `244.2 / 10.61` | `249.9 / 10.93` (`YOCO compact + CumGate`: `250.9 / 11.61`) | `+3.0%` dec (`+9.4%`) |
  | `23.7K` | `644.5 / 11.56` | `643.4 / 14.12` | **`+22.1%`** dec |
  | `47.3K` | `775.4 / 14.18` | `775.3 / 15.85` | **`+11.8%`** dec |

- **Indexer scoring:** keep indexer score/candidate selection on GPU and use XMX shapes where possible; do not round-trip candidate ids through the host. Tile `ix_score` in `64`-row blocks.
- **Grouped EXL3 MoE prefill:** group expert work to reuse activation tiles and reduce launch count while preserving exact per-expert arithmetic. For `M >= 32`, use `dsv41_moe_prefill_block` (grouped INT8 DPAS + L2-Strip), never `16`-row decode sub-groups.
- **DSpark varlen confidence head:** use the confidence path to choose draft length dynamically. It is valid only when bundled `mtp.*` and confidence tensors match the checkpoint contract.
- **Pipeline wavefronts:** `--pp auto` overlaps stage work; device-linked hand-off is for decode/verify widths while host hand-off remains for large prefill wavefronts. Use diagonal wavefront scheduling so no GPU idles during multi-chunk prefill.
- **Hot profile:** `--moe-hot-profile` is a restart/warm-start optimization. Measure it; documented runs show `2.0–2.8×` faster restart TTFT.

## Silicon-verified war-room wins (`2× Arc Pro B70`, `1214 2.5bpw`, `48 GiB` RAM, Gen3 NVMe, real sampling `T = 1.0, P = 0.95`)

- **Engram `io_uring` 128-QD + full-prompt coalescing + 512 B `O_DIRECT` + persistent worker:** `39,524`-token Engram I/O dropped **`6,260 ms -> 123 ms` (`50.8×` faster)**.
- **Zero cold prefill D2H + free-slot host population (`take_free_unpinned()`):** cold prefill D2H dropped **`4,620 ms (5,930 demotes / 62.8 GiB) -> 0.00 ms`** while still populating genuinely free host slots once (0 evictions / 0 D2H once full): `40K` (`39,531` tok) `--pp 2 --yoco-prefill-keep auto` warm prefill **`808 -> 1,276.46 tok/s`** (`30.97 s`, `+58%`), post-40K decode **`3.45–7.34 -> 9.88–10.99 tok/s` (`+50%`)**.
- **`G=32` Split-D mHC (`dsv41_hc_mix_split_p1/_p2`, bit-exact `ndiff = 0`):** **`10.64 -> 5.09 ms` (`2.09×` faster)** at `S = 6`.
- **Decode wait elimination (`spin_sync_=true`, cached `(lx, ly, lz)`, GPU `dsv41_argmax_rows`/`dsv41_conf_dot_rows`, XMX `M >= 1`, accepted-row LFU):** warm DSpark draft **`20–30 ms -> 5.76 ms`**; DSpark `draft kv` after 40K prefill **`358.33 ms -> 0.00 ms`**; warm `--pp 2` decode **`16.33 tok/s`** (`Warmup-2`), `13.60–14.55 tok/s` (`Code-A/B`).
- **Pure Expert Parallelism (`--ep 2`, `e % 2 == rank`, P2P FP32 AllReduce + host barrier):** bit-exact greedy parity vs `--pp 2` (`EXACT_MATCH, ndiff = 0`, 0 spills `57/57` & `56/57`). `40K` prefill cold **`768 -> 1,260.61 tok/s` (`+64.1%`)**, warm **`1,314.54 tok/s`** (`30.07 s` on Gen3 NVMe), short prefill `+36–50%`. Decode note: on slow shared Gen3 NVMe with `48 GiB` RAM, replicating the 40L spine costs `-643` VRAM slots (`+291` NVMe misses -> `13.15–14.55` vs `13.60–16.33` `--pp 2`); `--ep 2` wins decode once NVMe is Gen4/Gen5 or host RAM is `128+ GiB`.
- **Dead ends (do not repeat):**
  - `XE_DSV41_DEC_PROMOTE=4` + `XE_DSPARK_PIN_VRAM=1` regressed decode (`16.33 -> 15.65`, `13.60 -> 12.63`, `+247` NVMe misses); keep `DEC_PROMOTE=2`.
  - Blocking ALL prefill D2H when host RAM is empty leaves `48 GiB` RAM unused (`l2 = 0`); keep `take_free_unpinned()`.
  - Short P2P spin timeout (`2097152u`, ~5 ms) silently diverged under asymmetric cold NVMe misses; always keep `0x3FFFFFFFu` cap + `host_barrier(2)` before P2P AllReduce.
  - Strike 5 EXL3 `b5/b10/b12` kernel changes (`select()` for `if (ch == 0)`, `m8+m4+m8` + `+8/+16` prefetches) regressed `-11%` to `-18%` on B70 silicon; dropped.
  - `XE_DSV41_DEC_LOOKAHEAD=1`: auto-throttle measured `6.8%` useful hit rate (`< 25%` gate) and paused; keep default `0` to avoid wasted cold NVMe reads.
  - `--dspark 10` on `60 GiB` offloaded `2× B70`: slower than `--dspark 5` (`16.25` vs `19.20 tok/s`), triggered `prob_full=23`, and hit `0x70000001` at `40K`; keep `--dspark 5`.

## Silicon-verified Gen4 NVMe war-room receipts (`2× Arc Pro B70`, `1214 2.5bpw`, `--moe-host-gb 42`, PCIe Gen4 x4 NVMe, `--yoco-prefill-keep auto --dspark 5`, real sampling `T = 1.0, P = 0.95`)

- **4-way greedy parity (`ndiff = 0`):** `--pp 2` base == `--pp 2` turbo (`COLD_URING=1`, `DEC_LOOKAHEAD=1`, `FUSED_DOWN=1`) == `--pp 2 --dspark 5` == `--ep 2 --dspark 5` (`EP_BARRIER_SPIN=1`) with real `1214` `engram_meta.safetensors` (`129,280` vocab, `[384006168, 384016682]` rows).
- **Gen4 `ds_pp2_base` -> `ds_pp2_turbo` (`XE_DSV41_COLD_URING=1`, `XE_DSV41_ASYNC_PREFETCH=1`, `XE_DS_MOE_FUSED_DOWN=1`, `S >= 512` whole-layer prefetch gate):**
  - `Code-warm2` (`72` tok): TTFT **`4.92 s`** (`S >= 512` fixed the `13.25 s` `S >= 64` over-prefetch regression), decode **`17.06–19.20 tok/s`** (`+17.6%` vs Gen3 `16.33 tok/s`; `Code-post40` **`17.14–18.00 tok/s`**).
  - `4K-warm` (`4,515` tok): TTFT **`19.82 s`** (`227.8 tok/s`), decode **`14.38–14.91 tok/s`** (`+13.6%` over Gen4 base `13.13`).
  - `16K-warm` (`17,483` tok): prefill **`695.9–737.0 tok/s`** (`+18.6%` over Gen4 base `596.7`), decode **`13.43–16.19 tok/s`** (`+30.7%` over Gen4 base `12.39`).
  - `40K-warm` (`41,135` tok): prefill **`1,212.8 tok/s`** (`33.92 s`, `+8.8%` over Gen4 base `1,114.2`), decode **`13.56 tok/s`** (`acc_rate = 89.7%`, `4.10 tok/step`).
- **Telemetry:** `io_uring` Engram reads `72` rows in `~1.3 ms` (`18 µs/row`); `COLD_URING=1` reduced cold expert read latency `2.62 -> 2.40 ms/expert` (`4.63 GB/s`). `--pp 2` still beats `--ep 2` on `60 GiB` RAM (`19.20` vs `17.48 tok/s` `Code-warm2`, `1,212.8` vs `1,180.5 tok/s` `40K`) because replicating the 40L spine costs VRAM expert slots (`2,024` vs `2,343`).

## Prefill traps verified on `2× B70`

- **Auto-chunk trap (`chunk == 0`):** `std::max(1, std::min(chunk, kMaxPrefill))` silently clamps `chunk = 0` (`auto`) to `step = 1`, running prefill at pure decode speed (`14.8 tok/s` on a `318B` sibling). Always map `chunk <= 0` to `kMaxPrefill` before clamping.
- **Activation scratch `max_exl3_k` overflow (`DEVICE_LOST`):** `max_exl3_k` must include `attention_heads * v_head_dim` (`64 * 256 = 16,384` > `dense_intermediate = 12,288`). The overflow only triggers once `M >= 32` (`M * 16384 > alloc`). Always assert `(size_t)M * l.K <= scratch_elems` fail-closed before launching `exl3_input_had128*`.
- **Zero-D2H double-buffered `2×8` prefill streaming tail:** during prefill (`M >= 32`), stream clean RAM-resident experts through dedicated tail slots in `expert_slab` over BCS; this removes D2H demotions and decode-cache thrashing (`H2D + D2H` becomes H2D-only, overlapped with CCS).
- **Last-row-only `lm_head` + `64`-row tiled `ix_score`:** only the final prefill row needs vocab logits. This shrinks `logits_dev` from `317 MiB` to `9.9 MiB` at `M = 512` and avoids `M - 1` wasted vocab GEMMs.

## Next-step architectural checklist (not yet benchmarked)

- **Diagonal wavefront PP prefill:** never leave one GPU idle during multi-chunk pipeline-parallel prefill.
- **`dsv41_moe_prefill_block` (INT8 DPAS + L2-Strip)** for `M >= 32` instead of `16`-row decode sub-groups.
- **Zero-copy ping-pong buffer swap** instead of per-layer `rt.d2d(x_hc, x_hc2)` (`90` copies/tok).
- **No per-layer `std::unordered_map` / `std::vector` heap churn** in hot MoE routing loops.

## Native tool calling and protocol notes

DeepSeek tool calling is native in the serving stack. Preserve literal reasoning/tool tag semantics exactly; do not reuse Qwen-style `<think>` parsing. Add protocol tests for argument ordering, streaming deltas, reasoning split, and tool-choice prefill before changing tokenizer or sampler behavior.

## Verification ladder

1. `DeepseekV41Model::validate` / checkpoint schema verifier without a GPU.
2. CPU dry-mode tests for EXL3 layout, cache policy, pipeline plan, Engram prefetch, tokenizer and tools.
3. GPU synthetic fixture parity for sparse attention, grouped MoE, DSpark, repack, and cache behavior.
4. End-to-end greedy parity: serial vs `--dspark` `ndiff = 0` when DSpark is present.
5. Real-sampling long-context benchmark only after correctness; label GPU count, RAM, bpw, NVMe type, and whether DSpark was active.
