# Gemma-4 focused playbook

Scope: Gemma-4 `E4B`, dense `12B`, `26B-A4B`, and `31B` variants in xe-serve: dense/sparse attention layouts, shared-KV dtype contracts, DFlash/MTP drafting, XMX prefill, and Tier-2 COW prefix cache.

## Architecture invariants

- Read exact attention cadence and layer types from config. Gemma variants differ; do not copy sliding/full patterns across sizes.
- Dense `12B` has a deep residual path and logit softcap. This amplifies some low-precision activation noise; dtype choices are model-specific.
- `--kv-dtype bf16-shared` is a storage/layout contract for supported Gemma paths, not a generic cast.
- Sliding-window rings, shared-KV owners, and prefix-cache blocks must agree on layout before snapshot/restore.
- Speculative state (draft rings, attention state, KV blocks) is per slot even when multi-slot batching shares GPU work.

## Quantization and prefill

| Format | Guidance |
|---|---|
| XeBit4 | Shipped dense `12B` path; converter and manifest validation are strict. |
| EXL3 `mul1` | Native zero-conversion path where a compatible checkpoint exists. |
| EXL3 prefill dtype | `--exl3-prefill-dtype auto` keeps Gemma-4 `12B` on exact FP16 L2-Strip because the `48`-layer residual + softcap amplifies INT8 noise. INT8 is opt-in only after a declared KL/parity gate. |
| Vision/multimodal additions | Treat as separate memory and tensor contracts; do not hide their cost in text-only fit rows. |

Dense XMX prefill should use wide legal chunks (`--prefill-chunk` up to the engine limit) with L2-resident strips. Measure chunk-boundary parity and achieved bytes before increasing width.

## Drafters

| Variant / card | First drafter choice | Notes |
|---|---|---|
| Dense `12B`, `24–32 GB` | DFlash `--dflash-k 4..7` | Measure verify scaling first; dense verify should approach flat XMX GEMM scaling. |
| `E4B` / small dense | MTP or small DFlash | Lower overhead matters more than deep drafts. |
| Sparse `26B-A4B` / `31B` | MTP on tighter cards, DFlash when expert cache pressure allows | Preserve MoE hit rate before adding drafter VRAM. |

All greedy speculative paths must be `ndiff = 0` vs serial. Any opt-in approximate batch verify remains non-default and must be labeled.

## Tier-2 COW prefix cache

For standalone dense Gemma serving without a drafter, Tier-2 copy-on-write prefix cache is enabled by default in current xe-serve documentation. It shares immutable `1,024`-position blocks across sliding-window rings, shared-KV owners, and supported KV layouts.

Receipt: `4.96×` faster `4.8K` restore with `exact = True` on the documented Gemma-4 path. Preserve layout validation; a text-similarity check is not proof.

## Card recipes and receipts

| Hardware | Recipe | Receipt |
|---|---|---|
| `1× B580` (`12 GB`) | Gemma-4 `12B` XeBit/EXL3, `--kv-dtype bf16-shared --max-seq 32768`, optional DFlash | Native `#49`: `40.8 → 73.2 tok/s` with DFlash `K=4`. |
| `1× B70` (`32 GB`) | `xe-serve serve --model <dir> --dflash <drafter> --dflash-k 4 --max-seq 32768 --kv-dtype bf16-shared` | XeBit4 `53.9 → 77.3 tok/s` (`v0.8.0`); EXL3 `56.82` decode, `2,423` prefill at `4K`, `88.53` DFlash `K=4` (`v0.15.0`, `6.95 GiB`). |
| `10–16 GB` cards | Start `32K`, shared-KV dtype, no unnecessary adapters | Native B570/B50 speed rows are not yet measured; label any B70 cap run explicitly. |

Memory receipt for dense `12B`: `7.96 + 0.86 = 8.82 GiB` VRAM at `32K` with `--kv-dtype bf16-shared` in the documented configuration.

## Optimization checklist

1. Validate dense verify scaling `V(M)/V(1)` before deep drafting; a large drafter cannot compensate for a slow verify kernel.
2. Keep XMX prefill exact-FP16 by default on `12B`; sweep INT8 only behind a KL budget.
3. Preserve sliding-window ring ownership in COW snapshots.
4. Use graph replay after keys encode batch width, slot, depth, KV dtype, drafter state, and prefix-cache ownership.
5. Do not requantize small adapter-like tensors unless a separate quality and parity experiment proves it.
6. Report concurrency, context, quant, drafter depth, sampling, and card provenance next to every speed number.
