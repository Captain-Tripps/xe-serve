---
name: xe-serve-serving-and-protocols
description: Contributor guide to xe-serve HTTP serving and API protocols across all 9 families: OpenAI Chat/Completions, Anthropic Messages, Responses API, Tekken v15/DSML/ChatML/Gemma tools (#203), thinking budgets/cues, batch schedulers, GpuRequestGate, 15s SSE keep-alive/anti-408, structured output, and telemetry.
---

# xe-serve serving and protocols

All protocols converge into one validated pipeline (`prepare_openai_request` → `run_generation` in `src/http_server.cpp`). Protocols differ only in wire encoding — never fork tokenization, sampling, reasoning, tool parsing, structured output, or prefix caching per endpoint.

## 1. Surface & file map

| Surface | Files | Notes |
|---|---|---|
| OpenAI APIs & discovery | `src/http_server.{hpp,cpp}` | `/v1/chat/completions`, `/v1/completions`, `/tokenize`, `/detokenize`, `/v1/models` (`#182` `meta.n_ctx` / modalities), `/v1/capabilities` (schema `v1`), reserved `501` `POST /v1/sessions/{id}/branches`, `/health`, `/metrics`. |
| Anthropic Messages | `src/anthropic_api.hpp` | `/v1/messages`, `/v1/messages/count_tokens` (`toolu_` IDs, FNV-1a thinking signatures, `cache_control` breakpoints). |
| OpenAI Responses | `src/responses_api.hpp`, `src/response_history.hpp` | Socket-free adapter, bounded in-memory `store: true` / `previous_response_id` history (`404`/`413`/`503`). |
| Tools & reasoning | `src/proto_common.hpp`, `src/gemma_tool_format.hpp`, `src/tokenizer.{hpp,cpp}` | Incremental `ToolCallStreamParser`, `ReasoningSplitter`, `PromptReasoning`, `partial_tag_suffix`. |
| Thinking budgets | `src/thinking_budget.hpp` | `--thinking-token-budget` + `--thinking-budget-message default|<text>|none` (and JSON aliases). |
| Structured output | `src/structured_output.{hpp,cpp}`, `src/structured_speculative.hpp` | Shared `JsonGrammar` DFA/`CachedMask` cache, opt-in `XE_STRUCTURED_SPEC=1` Agentic Turbo (`M <= 8`). |
| Schedulers & gate | `src/main.cpp` (`Qwen4BatchScheduler`), `src/dense_batch_scheduler.hpp` (`DenseBatchScheduler`), `src/http_worker_pool.hpp` (`GpuRequestGate`) | Zero-stall `--prefill-layer-slice N` on single-GPU Qwen4 (`~9×` lower `p99 TBT`), `DenseBatchScheduler` for multi-slot `Llama` (`C=1..32`) and `Inkling-2` (`C=1..16`), and FIFO `GpuRequestGate`. |
| Telemetry & bench | `src/http_metrics.hpp`, `src/http_observability.hpp`, `src/queue_wait_stats.hpp`, `tools/xe_release_bench.py` | Prometheus `/metrics`, cache-miss inspector, `X-Xe-*` headers, `--log-requests`. |

## 2. Anti-`408` hardening, `15s` SSE keep-alive & request gate

- **Connection & socket defaults (`v0.16.1`, `src/http_server.hpp`):** `--header-timeout 60` (`15→60s`), `--keep-alive-timeout 60` (`15→60s`), `SO_RCVTIMEO`/`SO_SNDTIMEO = 60s`, `64 KiB` HTTP read buffer, Linux TCP `SO_KEEPALIVE` (`IDLE=30`, `INTVL=10`, `CNT=3`), and `--request-timeout 300`.
- **SSE heartbeats:** `--sse-keep-alive-interval 15s` (`30→15s`) keeps proxies/SDKs alive during `30K–128K` prefills; partial non-blocking heartbeat writes drain cleanly without dropping streams.
- **Pre-header validation:** every client-input check runs in `prepare_openai_request` and returns real HTTP **400** (wrong JSON types, out-of-range sampling, bad grammar, tool schema errors, `prompt > max_seq` or `> kv_pool_capacity_tokens`, `n`/`best_of != 1`, `echo`, `suffix`, unsupported `logit_bias`, legacy `functions`). Parse request bodies with `JsonParser::parse_document`; check `--api-key` (401) before buffering body. Clamp `max_tokens` to remaining room (`finish_reason: "length"`).
- **Post-header errors:** emit one protocol error event (`data: {"error":...}` with no `[DONE]`, `event: error`, or `response.failed`) and increment `xe_serve_requests_failed_total`.
- **Mid-prefill cancellation:** DeepSeek-V4.1 and GLM-5.3 poll client disconnect at layer boundaries and abort cleanly instead of finishing the full prompt.
- **`GpuRequestGate` (`src/http_worker_pool.hpp`):** serializes single-sequence engines via a strict **FIFO** waiter queue with clean shutdown wake and client-disconnect cancellation (`peer_disconnected(fd)`), eliminating wake jitter and starvation under contention.

## 3. Reasoning tags, multi-effort & thinking budgets (all 9 families)

- **Structural tags (never interchange):**
  - Qwen4 / Qwen3.5/3.8 / DeepSeek-V4.1 / GLM-5.3 / NemotronH / Llama: `<think>` / `</think>` (once closed, repeated opens are literal content).
  - Mistral 5 / NemoChonk: `[THINK]` / `[/THINK]` (Tekken v15).
  - Gemma-4: `<|channel>thought\n` / `<channel|>` (repeated nonempty blocks reopen).
  - Inkling-2: `<|content_thinking|>` / `<|content_text|>`.
- **`PromptReasoning` (`None` / `Open` / `Closed` / `Unknown`):** derived once per request from final prompt token IDs. `Closed` vetoes the close tag (`suppressed_token_id`); `Unknown` refuses any explicit budget (`400`).
- **Multi-effort & DeepSeek numeric efforts:** `/v1/capabilities` advertises `["off","low","high","xhigh"]` on multi-effort families. On `deepseek_v41`, maps `low→50`, `high→75`, `xhigh→100`, `off→chat`, and accepts integer `[1, 100]` (`0`=off; out-of-range = `400`).
- **`--thinking-token-budget` & `--thinking-budget-message`:** applied or refused (never ignored). Supports `default`, custom text, or `none` wrap-up cue before the close tag across Qwen4, DeepSeek-V4.1, GLM-5.3, Gemma-4, and Mistral 5 / NemoChonk.

## 4. Tool calling across all 9 families (`#203` safety)

**Native tool calling ships whole:** before `Tokenizer::supports_tool_calling()` returns `true`, prove token-for-token prompt render parity against the official `chat_template.jinja` **and** streaming + non-streaming parse across OpenAI Chat, Anthropic Messages, and OpenAI Responses:

- **Formats (`tool_format_for`):** **ChatML/Qwen** (`<tool_call>`), **Tekken v15** (Mistral 5 / NemoChonk), **DeepSeek DSML** (`<｜DSML｜ invoke>`, joined encoding via `encode_spans_joined`, keeps `string="true"` as string), and **Gemma** (`src/gemma_tool_format.hpp`).
- **Truncated tool-call safety (`#170`, `#203`):** incomplete `<tool_call>` blocks stopped by `max_tokens` (`finish_reason: "length"`) are **kept out of visible `content`** — never leak partial raw markup.
- **Argument key order:** Qwen4/ChatML preserves generated parameter order end-to-end via `JsonVal::key_order` + `json_stringify_ordered` (`JsonParser::Order::Arguments` / `All`) so Turn 2 re-rendering matches Tier-1 strict prefix tokens (`tests/test_tool_call_arg_order_cpu.cpp`).
- Structured `response_format` cannot combine with `tools` or `stop` strings (`400`). Tool calls starting inside reasoning close the block cleanly (`#48`).

## 5. Hot-path zero-alloc invariants (structured output, BPE, sampler)

- **Structured output:** share syntax-only lazy `dfa_`, `CachedMask` (`Sparse <= 4096` / `FreeString` / capped `Dense <= 64`), and `ForcedSummary` on `JsonGrammar` (weak-ptr vocab isolation, 64-entry schema LRU). Never cache `248 KB` full-vocab masks per slot. Keep GPU `read_top64_and_mass` fast path while `is_thinking()` unless blocked or close-tag candidate appears.
- **Tokenizer BPE:** pre-resolved `MergeEntry{rank, merged_id}`, O(1) ASCII/byte tables, zero-copy `string_view` pretokenizers, `BpeWorkspace` memoization (`<= 16,384` pieces), `encode_chat_with_prefix()`.
- **Sampler & logits D2H:** GPU top-64 fast path supports positive `min_p` (`ndiff = 0`); `Sampler::build_dist()` uses deferred-heap partial top-K for `top_k <= 256` (`36.7×` faster than `std::sort` on `V=248K`, bit-identical); `Qwen4BatchScheduler` uses `read_top64_and_mass` for `M == 1` and single bulk `read_all_logits` for `M > 1`.
- **Observability headers & metrics:** preserve distinct `X-Xe-Cache-Status`, `X-Xe-Cache-Matched`, `X-Xe-Cache-Miss-Pos`, `X-Xe-Cache-Miss-Reason`, `X-Xe-Exact`, `X-Xe-Exact-Reason`, bounded-cardinality Prometheus series (`src/queue_wait_stats.hpp`), and privacy-free `--log-requests` (`[req] key=value`).

## 6. Verification

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir>
```

CPU tests: `test_http_boundary_cpu.cpp`, `test_http_observability.cpp`, `test_http_pool.cpp`, `test_protocols_and_agent.cpp`, `test_reasoning_splitter_cpu.cpp`, `test_thinking_budget_cpu.cpp`, `test_thinking_budget_families_cpu.cpp`, `test_thinking_close_mask_cpu.cpp`, `test_tool_calling.py`, `test_tool_call_arg_order_cpu.cpp`, `test_dsv41_tokenizer.py`, `test_dsv41_tools_cpu.cpp`, `test_structured_output.cpp`, `test_sampler_partial_sort_cpu.cpp`.
