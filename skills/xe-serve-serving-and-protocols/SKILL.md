---
name: xe-serve-serving-and-protocols
description: Use when touching HTTP serving, OpenAI Chat/Responses, Anthropic Messages, tool calling (#203/#119), reasoning splitters/thinking budgets, structured JSON grammar, Qwen4/Dense batch schedulers, GpuRequestGate, or /metrics.
---

# xe-serve serving and protocols

> **Jump:** §1 Surface map · §2 Anti-`408`, SSE, `SIGTERM` & schedulers · §3 Reasoning & thinking budgets · §4 Whole tool calling (`#203`/`#119`) · §5 Zero-alloc hot path & telemetry

All HTTP endpoints converge into **`prepare_openai_request` → `run_generation`** (`src/http_server.cpp`) — never fork tokenization, sampling, reasoning, tool parsing, structured output, or prefix caching per protocol.

## 1. Surface & file map

| Surface | Primary files | Key contracts |
|---|---|---|
| OpenAI Chat / Completions / discovery | `src/http_server.{hpp,cpp}` | `/v1/chat/completions`, `/v1/completions` (`#121` stop-seq logprob withholding), `/tokenize`, `/detokenize`, `/v1/models` (`#182` `meta.n_ctx`/modalities), `/v1/capabilities` (`v1`), opt-in residency unload/reload (`#194`), `/health`, `/metrics`. |
| Anthropic & Responses APIs | `src/anthropic_api.hpp`, `src/responses_api.hpp`, `src/response_history.hpp` | `/v1/messages` (`toolu_` IDs, FNV-1a thinking sigs, `cache_control`), `/v1/responses` (`store: true` / `previous_response_id`, optional `--response-token-cache-mb` `#134`). |
| Tools, reasoning & budgets | `src/proto_common.hpp`, `src/gemma_tool_format.hpp`, `src/tokenizer.*`, `src/thinking_budget.hpp` | `ToolCallStreamParser`, `ReasoningSplitter`, `PromptReasoning`, `--thinking-token-budget` + `--thinking-budget-message default\|<text>\|none`. |
| Schedulers, gate & limits | `src/main.cpp`, `src/dense_batch_scheduler.hpp`, `src/http_worker_pool.hpp` | `Qwen4BatchScheduler` (`--prefill-layer-slice N`, opt-in `--repetition-guard` & `--max-generation-seconds` `#168`), `DenseBatchScheduler` (`Llama C=2..32`, `Inkling-2 C=2..16`), strict FIFO zero-poll `GpuRequestGate`. |
| Structured output & telemetry | `src/structured_output.*`, `src/http_metrics.hpp`, `src/http_observability.hpp`, `src/queue_wait_stats.hpp` | Shared `JsonGrammar` DFA/`CachedMask` cache, `XE_STRUCTURED_SPEC=1`, `X-Xe-*` cache/compaction headers, `--log-requests`. |

## 2. Anti-`408` timeouts, `15s` SSE, clean `SIGTERM` (`#140`) & schedulers

- **Timeouts & heartbeats:** `--header-timeout 60`, `--keep-alive-timeout 60`, `SO_RCVTIMEO`/`SO_SNDTIMEO = 60s`, `64 KiB` read buffer, TCP `SO_KEEPALIVE` (`30/10/3`), `--sse-keep-alive-interval 15s` (non-blocking drain), and mid-prefill layer-boundary disconnect cancellation on DeepSeek/GLM.
- **HTTP 400 vs SSE errors:** validate all inputs in `prepare_openai_request` (`--api-key` 401 before body read; `JsonParser::parse_document`; prompt/pool bounds) and return HTTP **400** before SSE headers. Post-header failures emit one protocol error event (no `[DONE]`) and bump `xe_serve_requests_failed_total`.
- **Gate & `SIGTERM` (`#140`):** `http_worker_pool.hpp` shares a lock-free signal flag across load + serving, shuts down strict-FIFO `GpuRequestGate` (cancelling disconnected waiters via `peer_disconnected(fd)` with zero `200 ms` polling) before stopping workers, and exits code `0`. `DenseBatchScheduler` refuses `--prefix-cache`, `--dspark`, `--suffix-draft`, `--log-requests`, `--tp`, and `--pp` fail-closed.

## 3. Reasoning tags & thinking budgets (all 9 families)

- **Never interchange family tags:** `<think>`/`</think>` (Qwen4, Qwen3.5/3.8, DeepSeek, GLM-5.3, NemotronH, Llama — once closed, later opens are literal); `[THINK]`/`[/THINK]` (NemoChonk Tekken v15); `<|channel>thought\n`/`<channel|>` (Gemma-4, reopens); `<|content_thinking|>`/`<|content_text|>` (Inkling-2).
- **`PromptReasoning` & multi-effort:** derived from final prompt token IDs (`Closed` vetoes close tag; `Unknown` refuses budgets with `400`). Multi-effort maps `off/low/high/xhigh` (and `[0..100]` on `deepseek_v41`); `--thinking-token-budget` + `--thinking-budget-message` is enforced or refused (`400`), never ignored.

## 4. Whole tool calling (`#203`, `#119`)

Prove token-for-token `chat_template.jinja` render parity + streaming/non-streaming parse across **Chat, Messages, and Responses** before `supports_tool_calling() == true` (`ChatML/Qwen`, `Tekken v15`, `DeepSeek DSML` via `encode_spans_joined`, `Gemma`). Keep truncated `<tool_call>` blocks hit by `max_tokens` out of visible `content` (`#203`), distinguish control token IDs from literal `<tool_call>` strings inside JSON values (`#119`), preserve parameter key order (`JsonVal::key_order` for Tier-1 prefix hits), and reject `response_format` + `tools`/`stop` (`400`).

## 5. Zero-alloc hot path (`G3`) & observability

Warm decode/sampler/grammar steps perform **0 heap allocations** (`tests/test_hot_path_zero_alloc_cpu.cpp`): share lazy `dfa_` + `CachedMask` (`Sparse <= 4096` / `FreeString` / `Dense <= 64`) on `JsonGrammar` (keep GPU `read_top64_and_mass` while `is_thinking()`); use pre-resolved `MergeEntry` + `BpeWorkspace` in `Tokenizer`; use GPU top-64 + `min_p` or deferred-heap partial top-K (`top_k <= 256`, `36.7×` over `std::sort`); preserve distinct `X-Xe-Cache-*` / `X-Xe-Context-*` headers and bounded-cardinality `/metrics`.

**CPU tests:** `test_hot_path_zero_alloc_cpu`, `test_http_boundary_cpu`, `test_http_observability`, `test_http_pool`, `test_protocols_and_agent`, `test_reasoning_splitter_cpu`, `test_thinking_budget_cpu`, `test_thinking_budget_families_cpu`, `test_tool_calling.py`, `test_tool_call_arg_order_cpu`, `test_dsv41_tokenizer.py`, `test_nemochonk_tokenizer.py`, `test_structured_output`, plus **`xe-serve-contracts §8`**.
