# OpenAI GPT-OSS focused playbook

Scope: OpenAI GPT-OSS `20B` and `120B` checkpoints. Use this for MXFP4-native loading, attention sink correctness, YaRN long context, Harmony tool calling, and Xe2 optimization bring-up.

## Architecture invariants

- **Native MXFP4:** weights use `E2M1` values with `UE8M0` exponent scales. Do not treat them as generic INT4 or GPTQ.
- **Learned attention sinks:** sink tensors are model weights and participate in attention normalization/state. They are not a serving hyperparameter.
- **YaRN:** rope scaling fields are part of long-context arithmetic. Preserve original/max positions, factor, and frequency interpolation exactly.
- **Harmony tool format:** tool/control tokens have structural meaning. Prompt rendering and streaming parsers must preserve nesting and literal tags.
- `20B` and `120B` differ in memory pressure and batching behavior; do not copy a fit recipe across them.

## MXFP4 correctness checklist

1. Parse scale dtype, block size, packing order, and exponent semantics from the checkpoint contract.
2. Implement a scalar/vector CPU reference for one projection before writing XMX kernels.
3. Validate subnormal/zero/sign behavior and exact scale application.
4. Keep dequantization or native-low-bit arithmetic consistent between prefill and decode unless a documented precision split exists.
5. Count effective bits and bytes honestly: do not call MXFP4 equivalent to dense INT4 in quality or speed without measuring.

## Xe2 optimization targets

| Lever | Why | Guardrail |
|---|---|---|
| XMX prefill tiling | Dense projections can saturate XMX when strips stay L2-resident | Validate YaRN positions and attention-sink rows at chunk boundaries. |
| `_decode128` kernels | Decode is memory/latency-bound and needs occupancy | `0 B` spill on both `bmg_g21` and `bmg_g31`. |
| Graph replay | Removes per-layer eager launch overhead | Graph keys must include depth bucket, slot, YaRN state, dtype, and batch width. |
| Compact lm-head path | Large vocabulary reads dominate decode | Preserve sampling distribution exactly; compact GPU top-k only when the protocol allows it. |
| Fused norm/residual/output epilogues | Cuts memory round trips | Fixed reduction order and dtype. |
| Split-KV attention | Maintains occupancy at long context | Sink handling must remain exact in every split/reduction. |

## Harmony tool calling

The bring-up receipt target is **`40/40`** Harmony tool-calling checks. Cover:

- single and parallel tool calls;
- structured argument types and key ordering;
- streaming partial tags and no leakage into user-visible content;
- reasoning/channel separation;
- tool-choice forcing;
- malformed or incomplete control blocks.

Implement offline fixtures before live tests. Harmony parsing is not interchangeable with Qwen, DeepSeek, or GLM tool formats.

## Memory fit planning

| Hardware | `20B` guidance | `120B` guidance |
|---|---|---|
| `10–12 GB` Arc | Aggressive MXFP4/low-bit only; small context first | Not a practical single-card target. |
| `16 GB` Pro B50 | Plausible with careful KV and no vision/extra adapters | Multi-GPU or heavy offload planning required. |
| `24–32 GB` Arc Pro | Good single-card target depending on exact MXFP4 footprint | Evaluate `--pp auto` / multi-GPU and tiered offload. |
| `2×–4×` 32 GB | Concurrency and long-context headroom | Preferred large-card topology; validate pipeline hand-offs and expert/weight ownership. |

These are planning rows, not measured receipts. Publish speed only after native or clearly labeled simulation measurements.

## Verification ladder

1. MXFP4 scalar/vector CPU parity on real tensor shapes.
2. Attention-sink and YaRN boundary tests.
3. Harmony template/parser offline fixtures.
4. GPU kernel parity and zero-spill proof.
5. Serial greedy vs any batched/speculative path `ndiff = 0`.
6. Real-sampling speed curves across context depth and concurrency.
