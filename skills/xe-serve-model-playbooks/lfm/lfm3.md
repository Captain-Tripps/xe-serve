# LiquidAI LFM3 focused playbook

Scope: LiquidAI LFM3 (`1.7B` and larger variants) bring-up and optimization on Xe2. This is a compact dense/hybrid-edge model where launch overhead, cache residency, and small-kernel fusion dominate.

## Architecture invariants

- Layer cadence follows the repeating **conv / conv / full / conv / sliding** pattern (read the exact schedule from config; do not infer it from layer count).
- **Sandwich RMSNorm** appears around the attention/convolution blocks. Fusion is profitable only if scale, epsilon, residual order, and dtype remain exact.
- Attention uses a **per-head sigmoid output gate**. The gate is per head, not per hidden channel group; shape mistakes silently change output.
- Sliding-window layers have exact window-boundary rows. Test position `window-1`, `window`, and `window+1` explicitly.
- Small model size means host launch overhead can be a larger share of token time than in large MoE models.

## Verified B70 receipts

These are LFM3 bring-up receipts on `1× Arc Pro B70`; reproduce them in the current checkout before using them as release claims:

| Measurement | Receipt |
|---|---|
| XMX prefill, `4K` | `22,758 tok/s` |
| XMX prefill, `20K` | `15,585 tok/s` |
| XMX speedup vs pre-XMX path | `2.67–3.46×` |
| BF16 decode with `--int8-lm-head` | `154.52 tok/s` |
| Greedy speculative/parity check | `ndiff = 0` |
| Native tool calling | `45/45` checks passing |

Do not generalize these numbers to other LFM sizes or cards without new measurements.

## Optimization priorities

1. **XMX sliding-window attention:** reuse the window across query rows, keep tiles in registers/L2, and split long context only where occupancy demands it.
2. **Fuse sandwich RMSNorm + residual + RMSNorm:** one fused pass removes both launches and memory traffic. Keep reduction order fixed.
3. **Graph replay aggressively:** small models pay proportionally more for eager Level-Zero launches. Include depth bucket, window boundary, slot, dtype, and batch width in the graph key.
4. **Compact head path:** `--int8-lm-head` or W8A16 head storage cuts one of the largest dense weight reads. Validate logits against BF16 head quality gates.
5. **Per-head gate fusion:** fuse sigmoid gate application into attention output epilogue when exact dtype/order permits.
6. **Convolution state layout:** keep short convolution rings contiguous per slot; speculative rollback must restore rings exactly.
7. **Avoid bandwidth-bound spin tuning:** `XE_L0_SPIN_SYNC=1` was noise-level on LFM3 when memory-bound; use it only if host sync is the measured bottleneck.

## Quantization roadmap

| Format | Status guidance |
|---|---|
| BF16 | Exact reference and first bring-up target. |
| EXL3 `mul1` | Preferred open trellis path for xe-serve once loader/kernel coverage exists. Validate supported bitrates and `0 B` spill. |
| EXL3 `mcg` | Not a drop-in target: current xe-serve EXL3 contracts are `mul1`-first and reject non-`mul1` codebooks. Treat `mcg` as a research/compat roadmap item, not a serving recommendation. |
| INT8/W8A16 pieces | Useful for lm-head and selected dense projections after KL/parity gates. |

## Tool calling

Native tool calling is part of the model contract. The bring-up receipt is `45/45` checks. Cover:

- single and parallel calls;
- argument key ordering and numeric/boolean/array types;
- streaming deltas without partial-tag leakage;
- reasoning separation;
- tool-choice forcing;
- malformed-call recovery/failure behavior.

## Verification ladder

1. CPU reference for conv state, sliding attention, full attention, per-head gate, and sandwich RMSNorm.
2. Offline chat-template/tool parser fixtures.
3. GPU kernel parity for XMX attention and fused norms at window boundaries.
4. Serial vs speculative `ndiff = 0` if drafting is enabled.
5. Real-sampling decode/prefill curves from short through maximum supported context, labeled by model size, quant, card, concurrency, and head dtype.
