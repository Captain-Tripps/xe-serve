// SPDX-License-Identifier: Apache-2.0

#pragma once

// One GPU worker owns the model. HTTP threads own their callbacks and drain bounded queues.
#include "spec_adaptive_backoff.hpp"
#include "http_server.hpp"
#include "muse_glimmer_model.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <utility>
#include <mutex>
#include <thread>
namespace xe2::muse_batch {
using namespace std;
using Clock = chrono::steady_clock;
using Model = MuseGlimmerModel;
static double since(Clock::time_point t) { return chrono::duration<double, milli>(Clock::now() - t).count(); }
struct Job {
    const GenerateRequest &req;
    mutex output_mu;
    condition_variable output_ready;
    deque<int> tokens;
    atomic<bool> cancelled{false};
    bool finished = false;
    exception_ptr error;
    // A slow client can buffer at most 64 tokens before the scheduler skips it.
    bool writable() {
        lock_guard lock(output_mu);
        return tokens.size() <= 56;
    }
    void finish(exception_ptr e = {}) {
        {
            lock_guard lock(output_mu);
            finished = true;
            error = e;
        }
        output_ready.notify_one();
    }
    GenerateStats consume(TokenCallback emit, const function<void()> &remove_pending) {
        exception_ptr failure;
        int observed = 0;
        bool notified = false;
        unique_lock lock(output_mu);
        while (true) {
            if (tokens.empty() && finished)
                break;
            if (tokens.empty())
                output_ready.wait_for(lock, chrono::milliseconds(100));
            if (tokens.empty() && finished)
                break;
            const bool has = !tokens.empty();
            int t = has ? tokens.front() : 0;
            if (has)
                tokens.pop_front();
            lock.unlock();
            try {
                if (!cancelled) {
                    if (has) {
                        ++observed;
                        if (req.on_generated_token) req.on_generated_token();
                        if (t < 0 || !emit(t, nullptr))
                            cancelled = true;
                    } else if (req.abort_probe && req.abort_probe())
                        cancelled = true;
                }
            } catch (...) {
                failure = current_exception();
                cancelled = true;
            }
            // The queue and the worker own mutually exclusive completion rights.
            // Never take the queue lock while holding output_mu.
            if (cancelled && !notified) {
                notified = true;
                remove_pending();
            }
            lock.lock();
        }
        if (failure)
            rethrow_exception(failure);
        if (error)
            rethrow_exception(error);
        // EOS counts as a generated token under the server contract.
        if (cancelled && observed < req.max_tokens) stats.finish_reason = "stop";
        stats.completion_tokens = observed;
        return stats;
    }
    GenerateStats stats;
    Sampler sampler;
    vector<int32_t> drafts;
    vector<vector<int>> ids;
    vector<vector<float>> probs;
    static SpecBackoffConfig config(int depth) {
        auto c = SpecAdaptiveBackoff::default_config();
        if (depth >= 4) {
            c.collapse_rate = .04;
            c.recover_rate = .065;
        }
        return c;
    }
    SpecAdaptiveBackoff backoff;
    int pressure = 0;
    bool reduced = false;
    int next = 0, pos = 0;
    Clock::time_point start, decode;
    Job(const GenerateRequest &r, int k) : req(r), sampler(r.sampling, r.prompt_ids), backoff(config(k)) {}
    int depth(int active, int K, bool adaptive) const {
        int cap = adaptive ? ((reduced || active > 1) ? 3 : 7) : K;
        return backoff.choose_k(min(cap, req.max_tokens - stats.completion_tokens - 1));
    }
    void observe(int k, int accepted) {
        if (k <= 0)
            return;
        backoff.on_round(k, accepted);
        pressure = clamp(pressure + (accepted == 0 ? 2 : accepted >= 2 ? -2 : -1), 0, 8);
        if (pressure >= 6)
            reduced = true;
        if (pressure == 0)
            reduced = false;
    }
};
// The caller owns the server lifetime. All HTTP workers finish before serve returns.
template<class Serve>
int run(Model& model, const HttpServerConfig& cfg, const std::set<int>& eos,
        int K, bool adaptive, Serve&& serve) {
    if (cfg.max_concurrent < 2 || cfg.max_concurrent > 4 || K < 0 || K > 7 ||
        (adaptive && K != 7) || (!adaptive && (1 + K) * cfg.max_concurrent > 16))
        throw invalid_argument("invalid Muse slot or draft budget");
    mutex mu;
    condition_variable wake;
    deque<shared_ptr<Job>> pending;
    bool done = false;
    thread gpu([&] {
        shared_ptr<Job> slots[4] = {};

        auto complete = [&](int i, exception_ptr err = nullptr) {
            auto j = exchange(slots[i], nullptr);
            if (j->stats.completion_tokens > 0)
                j->stats.decode_ms = since(j->decode);
            j->finish(err);
        };
        auto send = [&](int i, int token) {
            Job &j = *slots[i];
            auto &r = j.req;
            if (!j.stats.completion_tokens) {
                j.stats.prefill_ms = since(j.start);
                j.decode = Clock::now();
            }
            j.next = token;
            ++j.stats.completion_tokens;
            const bool stop = r.stop_on_eos && eos.count(j.next);
            {
                lock_guard lock(j.output_mu);
                j.tokens.push_back(stop ? -1 : token);
            }
            j.output_ready.notify_one();
            if (stop || j.cancelled) {
                complete(i);
                return;
            }
            if (j.stats.completion_tokens >= r.max_tokens || j.pos >= cfg.max_seq) {
                j.stats.finish_reason = "length";
                complete(i);
            }
        };
        int cursor = 0;
        bool gave_priority = false;
        for (;;) {
            {
                unique_lock lock(mu);
                if (none_of(begin(slots), end(slots), [](const auto &j) { return bool(j); }))
                    wake.wait(lock, [&] { return done || !pending.empty(); });
                if (done) {
                    auto err = make_exception_ptr(runtime_error("scheduler stopped"));
                    for (auto &j : pending)
                        j->finish(err);
                    for (int i = 0; i < 4; i++)
                        if (slots[i])
                            complete(i, err);
                    break;
                }
                for (int l = 0; l < cfg.max_concurrent; l++)
                    if (!slots[l] && !pending.empty()) {
                        auto &slot = slots[l];
                        slot = pending.front();
                        pending.pop_front();
                    }
            }
            try {
                vector<Model::Span> spans;
                vector<int> input;
                vector<MuseGlimmerTopKRow> rows;
                vector<int> decoding;
                int pre = -1, short_job = -1;
                for (int a = 0; a < 4; a++) {
                    int i = (cursor + a) % 4;
                    if (!slots[i])
                        continue;
                    auto &j = *slots[i];
                    if (j.cancelled) {
                        complete(i);
                        continue;
                    }
                    if (j.pos < (int)j.req.prompt_ids.size()) {
                        if (pre < 0)
                            pre = i;
                        if (short_job < 0 && int(j.req.prompt_ids.size()) - j.pos <= model.chunk_limit())
                            short_job = i;
                    } else if (j.writable())
                        decoding.push_back(i);
                }
                // Let a one-chunk request bypass a long prefill once, then return
                // to the interrupted cursor even under a stream of short arrivals.
                gave_priority = !gave_priority && short_job >= 0 && short_job != pre;
                if (gave_priority) pre = short_job;
                // One bounded prefill quantum per decode iteration. Favor first completion
                // while no stream is decoding. Rotate pending prompts under active decode.
                if (pre >= 0) {
                    auto &j = *slots[pre];
                    auto &r = j.req;
                    if (!j.pos) {
                        if (r.on_start)
                            r.on_start();
                        j.start = Clock::now();
                        j.stats.prompt_tokens = r.prompt_ids.size();
                    }
                    // Keep EXL3 dispatch identical across scheduling orders.
                    const int limit = model.chunk_limit();
                    int n = min(limit, int(r.prompt_ids.size()) - j.pos);
                    vector<int> ids(r.prompt_ids.begin() + j.pos, r.prompt_ids.begin() + j.pos + n);
                    model.prefill_batch({pre, j.pos, n}, ids, r.prompt_ids.size(), rows);
                    j.pos += n;
                    j.stats.prefill_tokens += n;
                    bool last = j.pos == (int)r.prompt_ids.size();
                    if (!gave_priority) cursor = last || !decoding.empty() ? (pre + 1) % 4 : pre;
                    if (last) {
                        const auto &row = rows.at(0);
                        send(pre, j.sampler.sample_from_topk(row.val, row.idx, row.count, r.sampling));
                    }
                } else if (decoding.empty()) {
                    this_thread::sleep_for(chrono::milliseconds(1));
                }
                vector<Model::Proposal> proposals;
                for (int i : decoding) {
                    auto &j = *slots[i];
                    auto &r = j.req;
                    int k = j.depth(decoding.size(), K, adaptive);
                    j.drafts.clear();
                    j.ids.clear();
                    j.probs.clear();
                    spans.push_back({i, j.pos, k + 1});
                    if (k) {
                        bool sample = r.sampling.temperature > 0;
                        proposals.push_back({spans.back(), j.next, sample ? &r.sampling : nullptr,
                                             sample ? &j.sampler : nullptr, &j.drafts,
                                             sample ? &j.ids : nullptr, sample ? &j.probs : nullptr});
                    } else if (j.backoff.blocked())
                        j.backoff.tick();
                }

                model.propose_batch(proposals);
                for (int i : decoding) {
                    auto &j = *slots[i];
                    input.push_back(j.next);
                    input.insert(input.end(), j.drafts.begin(), j.drafts.end());
                }
                if (!input.empty()) {
                    model.layout(spans);
                    model.forward_topk(input, 0, nullptr, true, rows);
                    vector<int> counts;
                    int off = 0;
                    for (auto span : spans) {
                        const int i = span.slot;
                        auto &j = *slots[i];
                        const auto &r = j.req;
                        const auto &sp = r.sampling;
                        int k = span.rows - 1, accepted = 0, bonus = -1;
                        for (; accepted < k; accepted++) {
                            const auto &row = rows.at(off + accepted);
                            if (sp.temperature <= 0) {
                                if (row.idx[0] != j.drafts[accepted]) {
                                    bonus = row.idx[0];
                                    break;
                                }
                            } else if (!j.sampler.verify_draft_token_dist_topk(
                                           row.val, row.idx, row.count, j.drafts.at(accepted),
                                           j.ids.at(accepted).data(), j.probs.at(accepted).data(),
                                           (int)j.ids.at(accepted).size(), sp, bonus))
                                break;
                        }
                        if (accepted == k) {
                            const auto &row = rows.at(off + k);
                            bonus = j.sampler.sample_from_topk(row.val, row.idx, row.count, sp);
                        }
                        j.observe(k, accepted);
                        int count = clamp_spec_accepted_tokens(j.drafts.data(), accepted, bonus,
                                                               j.stats.completion_tokens, r.max_tokens,
                                                               r.stop_on_eos, eos);
                        if (count < 1 || count > span.rows)
                            throw runtime_error("invalid commit");
                        counts.push_back(count);
                        j.stats.spec_drafted += k;
                        j.stats.spec_accepted += accepted;
                        j.stats.spec_rounds += k > 0;
                        j.stats.spec_batched_steps += k > 0 && proposals.size() > 1;
                        j.pos += count;
                        off += span.rows;
                        for (int t = 0; t < count && slots[i]; t++) {
                            int token = t < accepted ? j.drafts[t] : bonus;
                            send(i, token);
                        }
                        // Never retain an ended or disconnected request's assistant history.
                        if (!slots[i])
                            counts.back() = 0;
                    }
                    model.commit_batch(counts);
                }
            } catch (...) {
                // A failed shared GPU operation invalidates the device state. Fail closed.
                lock_guard lock(mu);
                done = true;
                for (int i = 0; i < 4; i++)
                    if (slots[i])
                        complete(i, current_exception());
                for (auto &j : pending)
                    j->finish(current_exception());
                pending.clear();
                break;
            }
        }
    });
    auto shutdown = [&] {
        {
            lock_guard lock(mu);
            done = true;
        }
        wake.notify_one();
        gpu.join();
    };
    auto submit = [&](const GenerateRequest &r, TokenCallback cb) {
        const auto &s = r.sampling;
        if (r.structured || s.has_penalties() || s.reports_logprobs() || s.suppressed_token_id >= 0 ||
            (s.temperature > 0 && (s.top_k <= 0 || s.top_k > 64)) || r.prompt_ids.empty() ||
            r.thinking_budget.enabled() || !r.images.empty() || r.max_tokens < 1 ||
            r.prompt_ids.size() + r.max_tokens > size_t(cfg.max_seq))
            throw runtime_error("Muse text batching: greedy or top_k 1..64 required");
        auto j = make_shared<Job>(r, K);
        {
            lock_guard lock(mu);
            if (done || pending.size() >= 16)
                throw runtime_error("scheduler unavailable");
            pending.push_back(j);
        }
        wake.notify_one();
        return j->consume(move(cb), [&] {
            lock_guard lock(mu);
            auto it = find(pending.begin(), pending.end(), j);
            if (it != pending.end()) {
                pending.erase(it);
                j->finish();
            }
        });
    };
    int rc;
    try {
        rc = serve(submit);
    } catch (...) {
        shutdown();
        throw;
    }
    shutdown();
    return rc;
}
} // namespace xe2::muse_batch
