# Recipe: 262K agent workload on 1× Arc Pro B70 — `--mtp-k 3` + rc.2 + GDN bf16

A recipe for the workload most people actually run: an agent that pastes 30–250K of context,
fires tool-JSON, thinks for a bit, and streams. Not a synthetic single prompt repeated N times.

> Evidence tag: every number here is `[measured, real-traffic replay, 1× B70]` — 978 replay
> requests across 2 reps, weighted by the real context-length/task-class frequency of the host's
> own agent traffic, with a prompt-cache-miss assertion on every request. Where a number is
> contaminated or unreplicated it is labelled as such, including one lever this report *fails*
> to prove.

## Summary

> **Version note (added after measurement).** Every number below was measured on
> `v0.15.0-rc.2` with the `v0.15.0-rc.1` kernel pack. The released `v0.15.0` needs pack
> `v0.15.0-rc.3` (sha256 `376343817cc6…b8797`, 87 files) and adds three things that touch this
> recipe directly: batched MTP drafting is now default-on (`XE_MTP_BATCH_DRAFT=1`, `+13.9%` at
> `C=4`), `XE_GDN_SSTATE=bf16` is the configuration used in the release's own `C=16`/`C=32`
> XeBit4.9 receipts, and the Glimpse v1 drafter lands as an alternative to the built-in MTP head.
> Re-measure with the harness before copying these flags verbatim onto `v0.15.0`; the direction
> of each lever should hold, the magnitudes will shift.

| regime (weighted by real traffic) | v0.14.1, `--mtp-k 1` | v0.15.0-rc.2, `--mtp-k 3`, `XE_GDN_SSTATE=bf16` | Δ |
|---|---|---|---|
| single stream, all contexts | 126.4 tok/s | 151.7 tok/s | **+20.1%** |
| 6 concurrent, 32–200K ctx (per stream) | 33.6 tok/s | 46.7 tok/s | **+39.1%** |
| 6 concurrent, <32K ctx (per stream) | 54.2 tok/s | 72.0 tok/s | **+33.0%** |
| TTFT (weighted) | 10.62 s | 10.16 s | −4.3% |
| 6-way inter-token p99 | 195 ms | 128 ms | −34% |
| single-stream p99 | 13 ms | 16 ms | +3 ms |

The gain is **per stream**. A cold 6-slot batch is prefill-bound, so aggregate batch wall time
improves only +7.0% (long) / +5.5% (short). Do not read the per-stream column as fleet capacity.

## Hardware & flags

| | |
|---|---|
| GPU | 1× Intel Arc Pro B70 (`bmg_g31`), 230 W cap, 2800 MHz pinned |
| CPU / RAM | AMD Ryzen 7 1700X, 16 GiB DDR4 |
| Host | NixOS, kernel 6.x, btrfs |
| Model | `SergiioB/Qwen4-35B-A3B-XeBit4.9`, 1,452 tensors, 4.883 bpw, 18.74 GiB weights, PLE table 9.54 GiB on NVMe |
| Kernel pack | `v0.15.0-rc.1` AOT, sha256 `4bc82fc6…f18c27` |
| Engine | `xe-serve` `v0.15.0-rc.2` (`8a4b2b4`), clean build |
| Flags | `--mtp-k 3 --prefill-chunk 4096 --max-seq 262144 --max-concurrent 8 --kv-quant manifold_3b --thinking-token-budget 1024` |
| Env | `XE_GDN_SSTATE=bf16` |
| VRAM | 29.1 GiB allocated, KV pool 8.26 GiB, ~0 free (fully allocated by design) |

## What paid, in order

1. **`--mtp-k 3`** — the single largest lever. On agent traffic (tool JSON, diffs, formatted
   prose) acceptance stays 65–78% at K=3, so three verify rows amortise. K=3 > K=2 > K=1 in 6/6
   rep-cells on rc.2.
2. **`v0.15.0-rc.2`** — batched drafting at C>1 plus faster long-context prefill. At *equal*
   K=1 rc.2 is a wash (−0.1/−0.9%); the engine win only materialises together with the deeper
   draft path. Ship both.
3. **`XE_GDN_SSTATE=bf16`** — recurrent state in bf16. Consistent in 3/4 cells (+1.7% short C1,
   +2.0% long C6, +4.4% short C6, p99 −10…−16%) and it frees ~0.2 GiB that the KV pool absorbs.
   The single inconsistent cell is short-C6 r1 (−0.8%), inside the rep spread.
4. **`--prefill-chunk 2048 → 4096`** — −4.2…−4.9% cold TTFT (Welch t≈−2.65). Small but real.
5. **Keep `--max-concurrent 8`** — 16 raises aggregate decode 10–13% but costs per-stream
   streaming badly (23.5 vs 35.4 tok/s measured), which is what an interactive agent feels.

## Measurement method (the part that decides whether you learn anything)

The first pass of this work produced three headline numbers that were **wrong**, all from one
cause: repeated request bodies served from the prompt cache.

- Mine the corpus from the agent's own session logs, stratified by context bucket and task class
  (32 cases here).
- Send a **unique body per case per rep**; assert `cached_tokens == 0` before recording.
- **Weight** results by real traffic frequency, never by case count.
- Run **2 reps** and report the rep-paired delta; anything inside the spread is not a win.
- Record cold TTFT per request, not from a warm prefix.

Levers that died under that discipline:

| lever | measured | verdict |
|---|---|---|
| thinking-budget unset | −3.2% | rejected |
| `--decode-steps-per-prefill 4` | C6 long −1.7% with p99 +14%; short +7.4% but rep-paired +19.4/−2.6 | conditional short-fleet only |
| `--prefill-chunk 8192` | "−10.8% TTFT" collapsed to ~0% once cache contamination was removed | rejected |
| `--max-concurrent 16` | per-stream 23.5 vs 35.4 tok/s | rejected for interactive |
| `--kv-quant manifold_4b` / `5b` | worse | rejected |
| MTP sidecar `1207` | +0.44 GiB does not fit at 0 GiB free without dropping vision or KV | deferred |
| stock power caps 190 W / 150 W | slower | rejected |

## Pitfalls

1. **Prefix caching silently invalidates every A/B.** Assert a miss.
2. **`pkill -f "xe-serve serve"` matches the harness shell** and kills the run. Use
   `ss -ltnp | grep 8090` and kill the exact PID.
3. **`setsid … & echo $!` captures the wrapper, not the engine.** The orphan keeps answering
   `/health` while the unit's engine fails to bind. Recover by listener port, `TERM`, wait for
   `[http] Shutdown complete`, then `systemctl start`.
4. **Kernel pack resolves against `$PWD`**, not the binary path — launch from the worktree root.
5. **sysfs may report `2.5 GT/s x1` behind the card's PCIe bridge on a healthy B70.** Reference
   receipts show the same. Don't chase it when throughput matches the reference numbers.
6. **Long-context decode collapse is not universal.** On this host the old build fell 151 → ~50
   tok/s by 83K context while acceptance *rose*, i.e. 4.3× per-step cost; upstream is flat
   ±2.8% to 256K. Flags fixed most of it here. Measure before blaming the model.

## Quality gate

Needle-in-haystack 5/5 at 128K and 5/5 at 248K on the promoted candidate before the unit flip.
Any KV-quant or state-precision change must pass this.

## Reproduction

The harness (real-corpus miner, replay A/B runner, weighted rep-paired table, canaries) and the
four full write-ups, including the audit that caught the contaminated numbers, are published
separately as `mike1sa/arc-b70-qwen-recipe`. Nothing from a private session corpus is included —
only the miner, so you can build your own.
