# Z.AI GLM-5.3-Flash (`Glm5Next`) focused playbook

Scope: `318B` GLM-5.3-Flash / `Glm5Next` bring-up and optimization. This is a focused architecture playbook: if the engine symbols are absent in your checkout, treat the implementation notes as branch targets and verify them before citing shipped support.

## Architecture invariants

- `45` total layers: `34` KDA linear-attention layers plus `11` absorbed-MLA sparse-attention layers. The layer type schedule is architectural; read it from config and fail closed on unknown cadence.
- `hc_mult = 4` Hyper-Connections with Sinkhorn mixing (`20` iterations). Stream order, scaling, and iterative mixing are part of arithmetic.
- KDA state is recurrent state. Speculative proposals must not mutate committed state until acceptance/commit.
- Absorbed MLA sparse attention compresses latent KV/indexer state differently from Qwen QSA and DeepSeek MLA. Do not reuse either layout without a tensor-level mapping.
- MoE routing and expert layout are checkpoint contract. Routing order must remain stable across batch width and offload tier.

## Day-0 bring-up order

1. Parse `Glm5Next` config fail-closed: layer types, KDA/MLA dimensions, expert counts, router scalars, rope settings, vocab/EOS, tool tokens.
2. Build a CPU reference for one KDA layer, one absorbed-MLA layer, one MoE layer, and the Sinkhorn HC mixer.
3. Wire streaming safetensors loading with explicit EXL3/FP8/MXFP4/BF16 tensor contracts.
4. Bring up exact serial decode before speculative drafting or batching.
5. Add prefill only after recurrence rollback and sparse-attention boundary rows are correct.

## Wide-batch prefill

The high-value prefill lever is **64-row wide-batch XMX execution**:

- keep KDA recurrence chunks register/L2-resident;
- use wide tiles for absorbed MLA projections and sparse attention;
- group MoE tokens by expert without changing route order;
- stage expert weights through the same `VRAM → pinned RAM → O_DIRECT NVMe` tiering rules used by other large MoE engines.

Measured bring-up receipt: the 64-row wide-batch prefill path showed a **`4.9–5.3×`** prefill speedup over the initial narrow path on the GLM branch hardware configuration. Treat this as a branch receipt until the implementation and reproduction command are in the current checkout.

## Three-tier MoE offload

Use the large-MoE ladder deliberately:

1. **VRAM slots** for hot experts and shared dense tensors.
2. **Pinned host RAM** for warm experts; pin and touch pages before first use.
3. **`O_DIRECT` NVMe** for cold experts, with aligned reads and explicit buffered fallback.

Optimization rules:

- batch expert uploads on the copy engine behind events;
- compute route unions on GPU where possible;
- avoid router D2H → CPU planning → H2D in every layer;
- do not evict a pinned source while an upload is queued;
- expose hit-rate and tier counters in logs before tuning policy.

## Native tool calling

GLM tool calling is a protocol contract, not prompt decoration. The bring-up target is full Hugging Face chat-template parity; the branch receipt is **`44/44`** native tool-calling checks matching HF behavior. Preserve exact control tokens, argument ordering, streaming deltas, reasoning separation, and multi-tool behavior. Add offline template/parser tests before any live server test.

## Optimization levers

| Lever | Why it matters | Guardrail |
|---|---|---|
| Fused KDA recurrence + norm chain | Removes launches and hidden-state round trips | FP32 state accumulation order unchanged; speculative rollback intact. |
| 64-row XMX prefill tiles | Fills XMX units and amortizes weight reads | Validate boundary rows and L2 residency. |
| Split-KV absorbed-MLA attention | Keeps long-context occupancy high | Fixed reduction order across depth and batch width. |
| Device-side MoE planner | Avoids per-layer host synchronization | Expert ids/order bit-stable. |
| Graph replay | Removes hundreds of eager launches | Key must include layer-cadence state, dtype, depth, slot, and speculative width. |
| INT8/EXL3 XMX strips | Cuts weight bandwidth | Quality gate per architecture; do not copy Qwen defaults. |

## Verification ladder

1. CPU config/layout/HC/Sinkhorn tests.
2. CPU tokenizer/chat-template/tool parity fixtures.
3. Synthetic GPU kernel parity for KDA recurrence, absorbed MLA, router, MoE, and norm chains.
4. Serial greedy vs speculative `ndiff = 0` when a drafter exists.
5. Real-sampling long-context and concurrency curves only after correctness, with the exact quantization, card, RAM, and NVMe tier labeled.
