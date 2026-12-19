# Muse Glimmer EXL3 continuous batching

For a single GPU, the text server can admit two to four independent requests.
One worker owns the GPU. It shares target-model projections across decode rows,
batches DFlash proposals, and projects the accepted hidden-state rows together.
Each request keeps its own sampling state, position, global KV, sliding window,
DFlash history and output queue. The scheduler restarts attention, RoPE and
grouped convolution at request boundaries. No new GPU modules are required.

## Try it locally

Use an EXL3 mul1 target and matching EXL3 assistant. Set MODEL and DRAFT to
their local directories. Start with a context limit that fits the GPU.

```bash
./build/xe-serve serve --model "$MODEL" --kernels kernels \
  --served-model-name Muse-Glimmer-1.5-30B --host 127.0.0.1 --port 18189 \
  --max-seq 32768 --kv-quant int4 --no-vision --no-prefix-cache \
  --max-concurrent 4 --dflash "$DRAFT" --dflash-k 3
```

- The default of one slot keeps the existing server path. For multiple slots
  use one device, automatic prefill chunk size and no TP or PP.
- The context limit is **per slot**. KV memory grows with the configured slot
  count even if fewer clients arrive. Model weights are shared.
- Omit both DFlash options for target-only batching. With an assistant and
  no explicit K, the maximum draft depth is seven, reduced by recent misses
  and the number of decoding slots. For one through four
  active decoders the respective caps are 7, 3, 4 and 3. Recent misses
  can reduce the cap to 3. Each group fits 16 rows including anchors.
  An explicit K must be at most seven and fit all configured slots,
  e.g. K=3 at four slots or K=7 at two. The existing speculative backoff
  can temporarily disable drafts after repeated rejections.
- Use greedy decoding or sampling with top_k from 1 through 64.
  For structured output, logprobs, penalties, logit bias, thinking budgets,
  vision or prefix caching, use the single-slot server. Enabling
  `repetition_guard` or `max_generation_seconds` also requires one slot.
  The multi-slot server rejects these options at startup or with HTTP 400
  before a stream starts. Explicit false and zero remain valid.
- One prompt chunk can run between decode steps. A prompt that fits in one
  chunk may bypass a runnable long prompt once. The last chunk of a long
  prompt keeps its original priority. Long
  prefills can still increase inter-token latency. During active decode,
  a 4,096-row prefill chunk yields after 2,048 rows if at least 1,536 rows
  remain in that chunk. Subsequent chunks keep their original boundaries.
- When two multi-chunk requests compete for decode and prefill, the worker
  normally reserves 100 ms of decode time between chunks. If pending input
  reaches 128 rows per remaining output token of the closest-to-finished
  decoder, the worker favors finishing one prompt and allows 400 ms between
  chunks or up to 4 s after a prompt completes. These B70 heuristics trade
  time to first token for fewer pauses in active streams. Short answers may
  finish sequentially. The worker keeps decoding during these windows and
  immediately resumes prefill when no long-context decoder is writable.
  During a window, further single-chunk arrivals may run without extending
  it. After a bypass, the waiting long prompt gets the next eligible turn.
- A GPU error terminates
  the scheduler and fails outstanding jobs. Restart the server after a GPU fault.

## Check correctness and throughput

```bash
python3 tools/muse_batch_check.py /tmp/muse-batch --parity --repeats 5
```

The client uses a loopback server and stores timings, counts and hashes.
Use a fresh output directory for each variant. The parity probes use greedy
decoding to cover window boundaries, short outputs, slot reuse and an SSE
disconnect. For an independent reference, run the same coding probes against
an unmodified server with one slot and the same sampling settings, omitting
`--parity`. Use `--adaptive` for adaptive K, which can change the sampled
sequence as other requests arrive. Compare greedy hashes separately.

The timed waves use the first one to four distinct coding prompts, 384 output
tokens each, temperature 1, top-p 0.95, top-k 64, fixed per-request seeds and
reasoning off. Throughput divides total returned tokens by wall time from
first submission to last completion, including queueing and prefill. Per-client
decode rate is a separate metric. These probes do not assess coding quality.
