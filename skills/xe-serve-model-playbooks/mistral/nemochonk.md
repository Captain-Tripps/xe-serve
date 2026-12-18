# Mistral 5 / NemoChonk (`Nano 95B-A7B` & `Flash 422B-A24B`) focused playbook

Scope: Native Mistral 5 / NemoChonk bring-up, Xe2 silicon roofline targets, and optimization contract for **Nano `95B-A7B`** (100% VRAM-resident on `2× Arc Pro B70` `--tp 2`) and **Flash `422B-A24B`** (`2× Arc Pro B70` `--pp auto` + `60 GiB` RAM + Gen4 NVMe 3-tier streaming).

Read `large-moe-shared.md` alongside this playbook for any `> VRAM` Flash 422B work.

---

## 1. Architecture summary

Both checkpoints are self-described via `params.json` (`NemoChonkConfig`, fail-closed in `src/nemochonk_config.hpp`) and use the **Tekken v15** tokenizer (`vocab_size = 262,144`, `unemb_logits_in_fp32 = true`, untied embeddings).

| Dimension | Nano `95B-A7B` | Flash `422B-A24B` |
|---|---:|---:|
| Hidden `dim` / dense FFN `hidden_dim` | `3,072` / `12,288` | `5,632` / `22,528` |
| Sublayers (`n_layers`) / logical blocks | `72` / `40` | `92` / `52` |
| Mixer split (`M` = GDP, `*` = DSA) | `32` GDP + `8` DSA | `40` GDP + `12` DSA |
| FFN split (`-` = Dense, `E` = ShortcutMoE) | `4` Dense + `28` ShortcutMoE | `4` Dense + `36` ShortcutMoE |
| **Gated DeltaProduct (GDP)** | `24` QK/V heads, `dk=128, dv=64`, `conv=4`, `H=3` Householder, `mamba2` gate, `softplus` decay | `40` QK/V heads, `dk=128, dv=64`, `conv=4`, `H=3`, `decay.lower_bound = -20.0` |
| **Wide Residual** | `num_residuals = 3`, `wide_embedding = false`, `max_forget = 0.1` | `num_residuals = 3`, `wide_embedding = false`, `max_forget = 0.1` |
| **DSA Sparse MQA** (`n_kv_heads=1, head_dim=256, NoPE`) | `16` Q heads, `4` FP8 indexer heads (`d=128`), `topk = 2,048`, `528 B` FP8 KV | `32` Q heads, `8` FP8 indexer heads (`d=128`), `topk = 2,048`, `528 B` FP8 KV |
| **Shortcut Latent MXFP4 MoE** | `512` routed (`top-10`) + `1` shared, `latent = 768`, `expert_hidden = 4,096`, `NORMALIZED_SIGMOID`, `routed_scale = 3.16`, `router_bias_space = "score"` | `512` routed (`top-10`) + `1` shared, `latent = 1,536`, `expert_hidden = 7,168`, `NORMALIZED_SIGMOID`, `routed_scale = 3.16`, `router_bias_space = "logit"` |
| Activation | Clamped squared ReLU (`tanh_clamp_scale = 16.0`) | Clamped squared ReLU (`tanh_clamp_scale = 16.0`) |
| **Built-in Depth-3 MoE MTP** | `1` layer, `depth = 3`, `is_moe = true`, `shortcut_moe = true`, `megatron` norm, BF16 DSA KV (`1,024 B/tok`) | `1` layer, `depth = 3`, `is_moe = true`, `shortcut_moe = false`, `megatron` norm, BF16 DSA KV (`1,024 B/tok`) |
| **Max native context** | `1,048,576` (`1M`) | `1,048,576` (`1M`) |

### `1M` native context KV + indexer math

Each main DSA layer stores `528 B/tok` for FP8 KV (`K[256] + V[256]` FP8 + `16 B` scales) plus `132 B/tok` for the FP8 Lightning Indexer (`128 B` FP8 keys + `4 B` FP32 scale) = **`660 B/tok` per DSA layer**:

- **Nano 95B (`8` DSA layers):** `8 × 660 B = 5.16 KiB/tok` -> full **`1M` context = `5.16 GiB`** (`+ 1.08 GiB` MTP BF16 KV/indexer).
- **Flash 422B (`12` DSA layers):** `12 × 660 B = 7.73 KiB/tok` -> full **`1M` context = `7.73 GiB`** (`+ 1.08 GiB` MTP BF16 KV/indexer).

---

## 2. Silicon roofline math (theoretical ceilings — gate is `>= 70%` achievable)

### 2.1 Nano `95B-A7B` on `2× Arc Pro B70` (`--tp 2`, `64 GiB` VRAM, `1,216 GB/s` aggregate GDDR6)

- **Footprint (100% VRAM-resident):**
  - Routed MXFP4 experts (`0.53125 B/param` = `0.5 B` E2M1 + `1/32 B` E8M0): `2 × 768 × 4,096 = 6.29M` params -> `3.34 MB` (`3.19 MiB`) / expert -> `28 × 512 = 14,336` experts = **`44.6 GiB`** (`22.3 GiB/GPU`) + MTP `512` experts (`1.6 GiB`).
  - Dense spine + GDP projections + `lm_head`: converting all dense/GDP projections to **FP8 `1×32 UE8M0`** saves **`~4.3 GiB/GPU` VRAM** vs leaving GDP in BF16, keeping the full model + MTP + large DSA KV cache comfortably VRAM-resident on `2× B70`.
- **Decode bandwidth roofline (`M = 1` serial):**
  - Routed MoE reads: `28 × 10 × 3.34 MB = 0.94 GB/tok` (`0.47 GB/GPU/tok`).
  - GDP dense projections (`32` layers): **`1.82 GiB/GPU/tok` in BF16** (`4.12 ms` alone — `35%` of decode!) vs **`~0.91 GiB/GPU/tok` in FP8 `1×32 UE8M0`** (`~2×` cut).
  - Total active bytes/GPU/tok with FP8 dense + MXFP4 MoE (`GDP + DSA + shared + 4 dense FFN + routed MoE + lm_head`): **`~2.4–2.8 GB/GPU/tok`** -> raw GDDR6 bandwidth ceiling **`~4.0–4.6 ms/tok` (`~215–250 tok/s` theoretical)** before P2P AllReduce and kernel launches.
  - With fused launches + default-ON `MTP-K3` small-M MoE grouping (`~1.6–2.0×` verify cost for `3–4` emitted tokens), MTP decode scales well above serial; never ship an unoptimized first pass sitting `< 70%` of achievable roofline.
- **Prefill compute/bandwidth roofline (`M = 4096`):**
  - At `step = 4096`, each of `512` routed experts sees `4096 × 10 / 512 = 80` tokens (`>= 64` threshold for full XMX tile amortization), vs only `20` tokens at `step = 1024` (`4×` wasted expert weight reads).
  - Chunkwise WY XMX DPAS GDP prefill cuts GDP recurrence from **`77.8 ms / 1K tok` (scalar) -> `~6–10 ms / 1K tok` (`8–10×` faster)**; hardware 2D block-read XMX GEMM replaces `90.9 ms / 1K tok` scalar `uint4` weight loads; zero-sync GPU MoE grouping eliminates `~95 ms`/chunk of host-sync gaps (`28` `d2h + sync` stalls).

### 2.2 Flash `422B-A24B` on `2× Arc Pro B70` (`--pp auto`, `64 GiB` VRAM + `60 GiB` RAM + Gen4 x4 NVMe `~6.5 GB/s`)

- **Footprint (`> VRAM` 3-tier MoE):**
  - Per routed MXFP4 expert: `2 × 1,536 × 7,168 = 22.02M` params × `0.53125 B` = **`11.70 MB` (`11.16 MiB`)**.
  - Total routed experts: `36 × 512 = 18,432` experts = **`~200.9 GiB`** (+ MTP `512` experts `~5.6 GiB`).
  - With `2× B70` (`64 GiB` VRAM) and `--moe-host-gb 36..40` (safe on `60 GiB` RAM; never exceed `Total - 20..24 GiB`), VRAM + pinned RAM hold `~70–80 GiB` of routed experts, leaving **`~122 GiB`** cold on NVMe.
- **Prefill NVMe roofline (`32K` prompt):**
  - At `32K` tokens, every layer activates all `512` experts (`~640` tok/expert).
  - **Broken multi-sweep (`step = 4096`):** `8` sweeps × `122 GiB` = `976 GiB` NVMe read -> `~150 s` (`~200 tok/s`).
  - **Required 1-sweep strip-layered prefill (`16K–32K` chunk + Prefill Slab Loans + `io_uring` `128-QD O_DIRECT` + `PRE_COLD`):** reads the `~122 GiB` cold set **once** -> `122 GiB / 6.5 GB/s ≈ 20 s` -> **`>= 1,000–1,600 tok/s`** at `32K` (`5–8×` faster).
- **Decode NVMe/PCIe roofline:**
  - `36 × 10 × 11.70 MB = 4.21 GB/tok` routed expert footprint.
  - Cold-miss ceiling: `tok/s <= NVMe_GB_s / (p_cold × 4.21 GB)`. Preloading hot experts via `--moe-hot-profile` (`deepseek_v41_model.cpp` pattern) + exclusive 3-tier VRAM/RAM/NVMe + BCS wave overlap is mandatory to minimize `p_cold` from token 1.

---

## 3. First-pass post-mortem & mandatory optimization playbook

Every optimization below is **mandatory** for NemoChonk (and any sibling hybrid GDP + DSA + MXFP4 MoE model) before publishing:

| Subsystem | First-Pass Failure (NEVER Repeat) | Required Xe2 Peak-Silicon Implementation |
|---|---|---|
| **Dense / GDP weights** | `dim >= 4096` guard disabled FP8 on Nano (`1.82 GiB/GPU/tok` BF16 GDP = `4.12 ms`, `35%` of decode, `+4.3 GiB/GPU` VRAM). | Quantize ALL dense & GDP projections to **FP8 `1×32 UE8M0`** (`use_fp8_dense = true`, no arbitrary `dim` cutoff) once KL/top-1 gate passes; verify `<= 25%` BF16 decode bytes in `[TS-MBU]`. |
| **GDP `H=3` linear-attn prefill** | Scalar token-by-token `for (t = 0; t < M)` recurrence (`77.8 ms / 1K tok`). | **Chunkwise WY XMX DPAS** prefill (`~6–10 ms / 1K tok`, `8–10×` faster), verified bit-exact / within declared FP32 tolerance against scalar reference. |
| **Dense prefill GEMM** | Scalar `uint4` B-matrix loads (`90.9 ms / 1K tok`). | Xe2 hardware 2D block reads (`intel_sub_group_2d_block_read_16b_32r16x2c` / `64M×128N`), `0 B` spill on `bmg_g21` & `bmg_g31`. |
| **Resident MoE prefill** | Host-synced CPU counting sort (`d2h(topk_ids) + rt->sync()` × `28` layers = `~95 ms` gaps + TP2 skew) and `step = 1024` (`20` tok/expert). | **100% GPU-side zero-sync MoE grouping** + wide **`step >= 4096`** chunks (`>= 64` tok/expert). |
| **MTP-K3 verify & decode launches** | `XE_NC_SMALL_GROUP` shipped OFF by default (`2×` MoE reads on verify) + `~100` unfused launches/tok (`~1 ms/tok` waste). | Enable `nc_moe_group_small_m` / small-M grouped MXFP4 kernels **ON by default** (`ndiff = 0`); fuse `moe_reduce + tp2_ar_latent` (`nc_tp2_ar_latent_rmsnorm`), `add + tp2_ar`, and `wide_write + wide_read` (`nc_wide_write_read_rmsnorm_bf16`). |
| **`> VRAM` MoE prefill (Flash 422B)** | `step = 4096` forced `8×` `122 GiB` NVMe sweeps (`~200 tok/s` @ `32K`). | Reuse `glm5_next_engine.cpp` **1-sweep strip-layered `16K–32K` prefill + Prefill Slab Loans** + raw-syscall **`io_uring` (`128-QD O_DIRECT` + `PRE_COLD`)** + **`--moe-hot-profile`** warm starts (`deepseek_v41_model.cpp`), hitting `>= 1,000 tok/s` @ `32K`. |
| **Showcase media / demos** | `reasoning_effort: "off"` caused GLSL/black-screen bugs in `3/4` quadrants without automated checks. | Keep reasoning enabled on complex shader/coding demos; run automated fail-closed `errors == 0`, non-black luminance, and frame-diff motion checks across `100%` of quadrants before posting. |

---

## 4. Architecture invariants (fail-closed)

- **`params.json` contract (`src/nemochonk_config.hpp`):**
  - `dim % 128 == 0`, `tied_embeddings == false`, `nope == "nope"`, `ffn_type == "squared_relu"`, `squared_relu_tanh_clamp_scale > 0`.
  - `num_residuals == 3`, `wide_embedding == false`.
  - `n_kv_heads == 1`, `head_dim == 256`, `dsa.head_dim == 128`, `dsa.rope_head_dim == 0`, `dsa.match_nope == true`.
  - `gdp`: `n_qk_heads == n_v_heads`, `qk_head_dim == 128`, `v_head_dim == 64`, `conv_kernel_size == 4`, `num_householder == 3`, `output_gate == "mamba2"`, `decay.activation == "softplus"`. Honor optional `decay.lower_bound` (`-20.0` on Flash, absent on Nano).
  - `moe`: `num_shared_experts == 1`, `expert_latent_dim % 32 == 0`, `expert_hidden_dim % 32 == 0`, `expert_latent_rms_norm == true`, `renorm_strategy == "NORMALIZED_SIGMOID"`, `experts_fake_quant == "mxfp4"`, `converted.PackMxfp4RoutedExperts == true`.
  - **Router bias space difference:** Nano uses `router_bias_space == "score"` (`router_bias_on_logits = false`); Flash uses `"logit"` (`router_bias_on_logits = true`). Never hardcode one for both.
  - **`shortcut_moe_pos1`:** when `true`, MoE weights live under `layers.<mixer_sublayer>.*` (not `ffn_sublayer`), whereas Dense FFN weights (`-`) live at `layers.<ffn_sublayer>.*`.
  - **MTP shortcut difference:** Nano sets `mtp.shortcut_moe = true`; Flash omits/sets `false`. MTP DSA uses **BF16** KV (`1,024 B/tok`, `mtp.dsa.fp8_kv_cache = false`), unlike main DSA layers (`528 B/tok` FP8).
- **Recurrent state rollback & prefix snapshots:** GDP FP32 state `[n_v_heads, 64, 128]` and conv ring `[3, conv_channels]` BF16 MUST snapshot cleanly for MTP rollback (`rollback(keep_pos)`) and lineage prefix caching (`StagePrefixSnap`) without mutating committed state on rejected draft tokens.
- **Zero-spill ABI:** Every kernel in `kernels/nemochonk_ops.cl` (`nemochonk_ops` 256-GRF and `nemochonk_ops_decode128` 128-GRF) MUST compile with **`0 B` spill on both `bmg_g21` and `bmg_g31`** and pass load-time `zeKernelGetProperties().spillMemSize == 0`.

---

## 5. Verification ladder (mandatory before publishing)

1. **CPU tests:** `test_nemochonk_cpu`, `test_nemochonk_tokenizer_cpu`, `test_nemochonk_tokenizer.py`, plus full `python3 tests/cpu_suites.py --group cpp,py`.
2. **Static & spill gates:** `python3 tests/audit_static.py`, `python3 tests/test_kernel_manifest.py`, and `./kernels/build_all.sh` (`0 B` spill on `bmg_g21` + `bmg_g31`).
3. **Bit-exact parity (`ndiff = 0`):**
   - Serial greedy vs built-in Depth-3 MTP greedy (`--mtp-k 3`, default-ON small-M grouping).
   - `1`-GPU vs `--tp 2` / `--pp 2` / `--ep 2` (direct P2P and `XE_TP_NO_P2P=1` host relay).
   - Scalar GDP recurrence vs Chunkwise WY XMX DPAS prefill.
   - BF16 dense vs FP8 `1×32 UE8M0` KL / top-1 fidelity check.
4. **Silicon Roofline Audit (`XE_SERVE_TS_PROFILE=1`):**
   - Decode `[TS-MBU]`: no major projection `< 80%` MBU, `<= 25%` BF16 decode bytes, zero per-layer host syncs.
   - Prefill `[TS-PROFILE]` (`M = 1024 / 4096`): zero CPU syncs on Nano; `>= 1,000 tok/s` @ `64K` 1-sweep on Flash.
   - Independent adversarial verification confirming **`>= 70%` of achievable GDDR6 / XMX / NVMe roofline** and `100%`-quadrant automated checks on any showcase media.

---

## 6. Verified multi-GPU scaling (`1×` → `8×+`), opt-in CPU-Cold & measured dead ends

- **Multi-GPU scaling (`1×` → `8×+` cards):**
  - `2× B70` Nano 95B (`58 GiB`): **`--tp 2`** (`100%` VRAM resident, `1,216 GB/s`, 2-half pipelined `up_proj` + fused `add_pack_i8`, `6,700 tok/s` @ `4K`, `166–172 tok/s` real-sampling MTP-K3, `ndiff = 0`).
  - `4×` / `8×` GPUs (`--pp auto --devices all`): auto-scales across all `N` GPUs with per-hop GPU-Direct P2P chains (`0→1→…→N-1`, automatic pinned-host fallback across PCIe root complexes) and `N`-stage wave-pipelined chunk prefill (`2*(S-1)` double-buffered handoff slots). On `8× B70` (`256 GB` VRAM), Flash 422B fits ~100% resident in VRAM with zero NVMe streaming.
  - `2× B70` Flash 422B (`241 GiB`, `64 GB` RAM): 1-sweep Wide Prefill with single shared pinned `h_streams` + Rank-0-only D2H + `ram→disk` barrier hits **`1,010.5 tok/s` @ `64K`** (`943.2 tok/s` @ `32K`) at `--moe-host-gb 42` with zero swap.
- **CPU-Cold (`XE_MOE_CPU_COLD=1`) is STRICTLY OPT-IN (NEVER default):**
  - Default (`0`) runs GPU+BCS only; always map hardware first (`xe-serve doctor --model <dir>`).
  - Opting into `XE_MOE_CPU_COLD=1` on a fast AVX2+FMA desktop/workstation CPU (runtime CPUID + scalar fallback, default `physical_cores / tp_size` threads/rank) hoists `down_proj` pre-mixer so RAM-resident experts evaluate in DDR4 during mixer+shared+Wave-0 AND evaluates cold `disk_misses` directly in L3 cache right after `io_uring` (`bcs_ms -> ~0 ms`), paired with lossless confidence-gated adaptive MTP (`XE_NC_MTP_CONF`, default `0.50` on 3-tier Flash).
- **Measured dead ends (do NOT re-attempt):**
  - `4 sg_m × 4 sg_n` interleaved `NC_MOE_XMX_64X128_BODY` (`202.2 ms` vs `171.3 ms` for `8 sg_m × 2 sg_n` `16r16x2c`).
  - `INT8 W8A8` MoE XMX, `32.9 KiB` double-buffered SLM, Zero-SLM MoE XMX, `64M` tile split, `2` WGs/head GDP WY, `K_slm` DSA round-trip.
  - SMT oversubscription (`8` threads/rank on 8C/16T with spin barrier) and `--moe-host-gb > 44` during 64K Wide Prefill on 64 GB RAM (triggers Linux swap).
  - Turning off reasoning (`reasoning_effort="off"`) on complex WebGL2/3D prompts.
