// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// FIFO dense multi-slot scheduler shared by the Llama/Qwen dense and Inkling-2 engines.
// A single worker thread owns all engine access. HTTP worker threads only queue requests and
// drain per-job token queues, so request callbacks never run under scheduler or engine locks.

#include "http_server.hpp"
#include "llama_model.hpp"
#include "xe_core/step_graph_cache.hpp"
#include "xe_core/vmem_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace xe2 {

// Canonical multi-slot decode through the engine-owned recorded command lists. The cache is a
// non-owning key/index layer: recording is deliberately done by the engine's ordinary decode_slots
// call. That call has already produced this step's outputs, so a Recorded result must not be
// replayed a second time. Returns false when the caller must use the ordinary noncanonical path.
template <class Engine>
bool dense_decode_slots_step_graph(Engine& engine, core::StepGraphCache<uint32_t>& cache, int n,
                                   const int* slot_ids, const int* tok_ids, const int* positions,
                                   int* out, bool full_logits) {
    if (full_logits || n < 2 || !engine.use_graph_replay_) return false;
    bool canonical = true;
    int max_pos = 0;
    for (int i = 0; i < n; ++i) {
        canonical = canonical && slot_ids[i] == i;
        if (positions[i] > max_pos) max_pos = positions[i];
    }
    if (!canonical) return false;

    constexpr bool llama_shape = requires(Engine& e) {
        e.graph_slots_;
        e.h_graph_tok_;
        e.h_graph_pos_;
        e.h_graph_out_;
    };
    constexpr bool inkling_shape = requires(Engine& e) {
        e.slot_graphs_;
        e.h_slot_toks_;
        e.h_slot_pos_;
        e.h_slot_out_;
    };
    if constexpr (!llama_shape && !inkling_shape) {
        return false;
    } else {
        const uint32_t key = llama_shape
            ? (uint32_t)((n << 4) | llama_split_bucket_for_pos(max_pos))
            : (uint32_t)n;
        auto record = [&](uint32_t k) -> core::XeGraphHandle {
            engine.decode_slots(n, slot_ids, tok_ids, positions, out, nullptr);
            if constexpr (llama_shape) {
                auto it = engine.graph_slots_.find((int)k);
                return it == engine.graph_slots_.end() ? nullptr : it->second;
            } else {
                auto it = engine.slot_graphs_.find((int)k);
                return it == engine.slot_graphs_.end() ? nullptr : it->second;
            }
        };
        auto release = [](core::XeGraphHandle) {};
        const auto result = cache.get_or_record(key, record, release);
        // RecordFailed means the engine decode above already ran but did not publish a handle:
        // its outputs are complete and must not be produced a second time.
        if (result.status == core::XeGraphCacheStatus::Recorded ||
            result.status == core::XeGraphCacheStatus::RecordFailed) return true;
        if (result.status != core::XeGraphCacheStatus::Hit) return false;

        int vocab = 0;
        if constexpr (requires { engine.cfg_.unpadded_vocab_size; }) vocab = engine.cfg_.unpadded_vocab_size;
        else vocab = engine.cfg_.vocab_size;
        for (int i = 0; i < n; ++i) {
            if (tok_ids[i] < 0 || tok_ids[i] >= vocab) throw std::invalid_argument("dense graph decode token out of range");
            if (positions[i] < 0 || positions[i] >= engine.max_seq_) throw std::invalid_argument("dense graph decode position out of range");
        }
        if constexpr (requires(Engine& e) { e.imm_dirty_; e.l0_; }) {
            if (engine.imm_dirty_) {
                engine.l0_.sync();
                engine.imm_dirty_ = false;
            }
        }
        if constexpr (llama_shape) {
            for (int i = 0; i < n; ++i) {
                engine.h_graph_tok_[i] = tok_ids[i];
                engine.h_graph_pos_[i] = positions[i];
            }
            engine.l0_.execute_recorded(result.graph);
            for (int i = 0; i < n; ++i) out[i] = engine.h_graph_out_[i];
        } else {
            for (int i = 0; i < n; ++i) {
                engine.h_slot_toks_[i] = tok_ids[i];
                engine.h_slot_pos_[i] = positions[i];
            }
            engine.l0_.execute_recorded(result.graph);
            for (int i = 0; i < n; ++i) out[i] = engine.h_slot_out_[i];
        }
        return true;
    }
}

template <class Engine>
class DenseBatchScheduler {
    using Clock = std::chrono::steady_clock;
    static constexpr bool ring = requires(Engine& e) { e.reset_slot(0); };

    struct Token {
        int id = 0;
        std::optional<TokenLogprobInfo> report;
        bool deliver = true;
    };

    struct Job {
        GenerateRequest req;
        Sampler sampler;
        GenerateStats stats;
        int slot = -1;
        int pos = 0;          // prefill cursor until admission completes, then current decode position
        int token = 0;        // latest generated token fed to decode_slots
        int prefill_pos = 0;
        Clock::time_point start, first;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<Token> tokens;
        std::atomic<bool> cancelled{false};
        bool done = false;
        std::exception_ptr error;

        explicit Job(const GenerateRequest& r) : req(r), sampler(r.sampling, r.prompt_ids) {
            stats.prompt_tokens = (int)r.prompt_ids.size();
        }
    };

    Engine& engine_;
    int chunk_ = 0;
    int vocab_ = 0;
    int interval_ = 1;
    std::set<int> eos_;
    core::XePagePool slots_;
    core::StepGraphCache<uint32_t> graphs_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> pending_;
    std::atomic<bool> stopping_{false};
    std::atomic<size_t> cancel_marks_{0};
    std::thread worker_;

    std::vector<std::shared_ptr<Job>> active_;
    std::vector<int> prefill_pos_buf_;
    std::vector<int> prefill_out_buf_;
    std::vector<int> dec_slots_, dec_toks_, dec_pos_, dec_out_;
    std::vector<std::shared_ptr<Job>> decode_jobs_;
    std::vector<std::pair<std::shared_ptr<Job>, std::exception_ptr>> decode_finish_;
    std::vector<float> full_logits_;
    std::vector<float> topk_vals_;
    std::vector<int> topk_idxs_;
    size_t prefill_cursor_ = 0;
    uint64_t decode_ticks_ = 0;

    static int engine_slots(Engine& e) {
        if constexpr (requires { e.num_slots_; }) return e.num_slots_;
        return 1;
    }
    static int engine_vocab(Engine& e) {
        if constexpr (requires { e.cfg_.unpadded_vocab_size; }) return e.cfg_.unpadded_vocab_size;
        else return e.cfg_.vocab_size;
    }

    static double ms_since(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    void enqueue_token(const std::shared_ptr<Job>& j, int id, const TokenLogprobInfo* report, bool deliver) {
        std::lock_guard<std::mutex> lk(j->mu);
        Token t;
        t.id = id;
        t.deliver = deliver;
        if (report) t.report = *report;
        j->tokens.push_back(std::move(t));
        j->cv.notify_one();
    }

    void mark_done_locked_job(const std::shared_ptr<Job>& j, std::exception_ptr error = {}) {
        std::lock_guard<std::mutex> lk(j->mu);
        if (error) j->error = error;
        j->done = true;
        j->cv.notify_all();
    }

    void release_slot_locked(std::shared_ptr<Job> j) {
        if (j->slot >= 0 && (size_t)j->slot < active_.size() && active_[(size_t)j->slot] == j) {
            active_[(size_t)j->slot].reset();
            slots_.release((core::XePageId)j->slot);
        }
        j->slot = -1;
    }

    // Worker-thread completion. No callback runs here.
    void finish_job(std::shared_ptr<Job> j, std::exception_ptr error = {}) {
        release_slot_locked(j);
        const Clock::time_point now = Clock::now();
        if (j->stats.completion_tokens > 0) {
            j->stats.decode_ms = ms_since(j->first, now);
        }
        mark_done_locked_job(j, error);
        cv_.notify_all();
    }

    void discard_cancelled_active() {
        for (auto& j : active_) {
            if (j && j->cancelled.load(std::memory_order_relaxed)) finish_job(j);
        }
    }

    void admit_pending(std::unique_lock<std::mutex>& lk) {
        for (auto it = pending_.begin(); it != pending_.end();) {
            if ((*it)->cancelled.load(std::memory_order_relaxed)) {
                auto j = *it;
                it = pending_.erase(it);
                finish_job(j);
            } else {
                ++it;
            }
        }
        while (!pending_.empty()) {
            auto j = pending_.front();
            const core::XePageId page = slots_.acquire(core::XePageOwner::Kv);
            if (page == core::kXeNoPage) break;
            pending_.pop_front();
            const int slot = (int)page;
            if ((size_t)slot >= active_.size()) {
                slots_.release(page);
                lk.unlock();
                finish_job(j, std::make_exception_ptr(std::logic_error("dense scheduler slot lease outside engine slots")));
                lk.lock();
                continue;
            }
            j->slot = slot;
            j->start = Clock::now();
            active_[(size_t)slot] = j;
            lk.unlock();
            std::exception_ptr admission_error;
            if constexpr (ring) {
                try {
                    engine_.reset_slot(slot);
                } catch (...) {
                    admission_error = std::current_exception();
                }
            }
            if (!admission_error && j->req.on_start) {
                try {
                    j->req.on_start();
                } catch (...) {
                    admission_error = std::current_exception();
                }
            }
            if (admission_error) finish_job(j, admission_error);
            lk.lock();
        }
    }

    int select_token(const std::shared_ptr<Job>& j, float* row, int engine_token) {
        bool forced = false;
        const int pick = j->req.thinking_budget.step([&] {
            const bool cpu = j->req.sampling.needs_cpu_selection() || j->req.structured != nullptr;
            if (!cpu) return engine_token;
            if (!row) throw std::logic_error("dense scheduler missing logits row for sampled/structured request");
            return sample_structured_target(j->sampler, row, vocab_, j->req.sampling, j->req.structured.get(), eos_);
        }, forced);
        if (forced && j->req.structured) j->req.structured->accept(pick);
        return pick;
    }

    void account_generated(const std::shared_ptr<Job>& j, int pick, bool first_token) {
        ++j->stats.completion_tokens;
        if (first_token) {
            j->first = Clock::now();
            j->stats.prefill_ms = ms_since(j->start, j->first);
        }
        if (j->req.stop_on_eos && eos_.count(pick)) {
            enqueue_token(j, pick, j->sampler.logprobs(j->req.sampling), false);
            return;
        }
        enqueue_token(j, pick, j->sampler.logprobs(j->req.sampling), true);
    }

    bool generation_finished(const std::shared_ptr<Job>& j, int pick) {
        if (j->req.stop_on_eos && eos_.count(pick)) {
            j->stats.finish_reason = "stop";
            return true;
        }
        if (j->stats.completion_tokens >= j->req.max_tokens || j->pos >= engine_.max_seq_) {
            j->stats.finish_reason = "length";
            return true;
        }
        return false;
    }

    bool prefill_one() {
        std::shared_ptr<Job> chosen;
        size_t scans = 0;
        const size_t nslots = active_.size();
        for (; scans < nslots; ++scans) {
            const size_t idx = (prefill_cursor_ + scans) % nslots;
            auto& j = active_[idx];
            if (j && j->prefill_pos < (int)j->req.prompt_ids.size() &&
                !j->cancelled.load(std::memory_order_relaxed)) {
                chosen = j;
                prefill_cursor_ = (idx + 1) % nslots;
                break;
            }
        }
        if (!chosen) return false;

        auto j = chosen;
        try {
            const int total = (int)j->req.prompt_ids.size();
            const int begin = j->prefill_pos;
            const int m = std::min(chunk_, total - begin);
            const bool last = begin + m == total;
            if ((int)prefill_pos_buf_.size() < m) prefill_pos_buf_.resize((size_t)m);
            if ((int)prefill_out_buf_.size() < m) prefill_out_buf_.resize((size_t)m);
            for (int k = 0; k < m; ++k) prefill_pos_buf_[(size_t)k] = begin + k;

            const bool need_logits = last && (j->req.sampling.needs_cpu_selection() || j->req.structured != nullptr);
            if (need_logits && full_logits_.size() < (size_t)vocab_) full_logits_.resize((size_t)vocab_);
            float* row = need_logits ? full_logits_.data() : nullptr;
            engine_.prefill_slot(j->slot, j->req.prompt_ids.data() + begin, prefill_pos_buf_.data(), m,
                                 last ? prefill_out_buf_.data() : nullptr, ring ? false : last, row);
            j->prefill_pos = begin + m;
            j->stats.prefill_tokens = j->prefill_pos;
            if (!last) return true;

            int engine_token;
            if constexpr (ring) engine_token = prefill_out_buf_[0];
            else engine_token = prefill_out_buf_[(size_t)m - 1];
            const int pick = select_token(j, row, engine_token);
            j->token = pick;
            j->pos = total;
            account_generated(j, pick, true);
            if (generation_finished(j, pick)) finish_job(j);
        } catch (...) {
            finish_job(j, std::current_exception());
        }
        return true;
    }

    bool decode_ready() {
        dec_slots_.clear(); dec_toks_.clear(); dec_pos_.clear();
        decode_jobs_.clear();
        for (auto& j : active_) {
            if (!j || j->prefill_pos < (int)j->req.prompt_ids.size()) continue;
            if (j->cancelled.load(std::memory_order_relaxed)) continue;
            if (j->stats.completion_tokens >= j->req.max_tokens || j->pos >= engine_.max_seq_) continue;
            decode_jobs_.push_back(j);
            dec_slots_.push_back(j->slot);
            dec_toks_.push_back(j->token);
            dec_pos_.push_back(j->pos);
        }
        const int n = (int)decode_jobs_.size();
        if (!n) return false;
        ++decode_ticks_;
        if ((int)dec_out_.size() < n) dec_out_.resize((size_t)n);

        bool need_full = false;
        bool any_sampled = false;
        bool all_gpu_topk = true;
        constexpr bool has_topk = requires(Engine& e) { e.read_topk_logits(0, 0, (float*)nullptr, (int*)nullptr); };
        bool topk_rows_ok = true;
        if constexpr (has_topk && requires { engine_.max_logits_rows_; }) topk_rows_ok = n <= engine_.max_logits_rows_;
        for (auto& j : decode_jobs_) {
            const bool cpu = j->req.sampling.needs_cpu_selection() || j->req.structured != nullptr;
            any_sampled = any_sampled || cpu;
            const bool gpu_row = has_topk && topk_rows_ok && !j->req.structured && j->req.sampling.uses_gpu_topk();
            if (cpu && !gpu_row) need_full = true;
            if (j->req.structured) all_gpu_topk = false;
            if (j->req.sampling.temperature > 0.0f && !j->req.sampling.uses_gpu_topk()) all_gpu_topk = false;
        }
        const bool use_gpu_topk = has_topk && topk_rows_ok && any_sampled && !need_full && all_gpu_topk;

        try {
            float* logits = nullptr;
            if (need_full) {
                if (full_logits_.size() < (size_t)n * (size_t)vocab_) full_logits_.resize((size_t)n * (size_t)vocab_);
                logits = full_logits_.data();
            }
            bool executed = false;
            if (!need_full) executed = dense_decode_slots_step_graph(engine_, graphs_, n, dec_slots_.data(), dec_toks_.data(),
                                                                   dec_pos_.data(), dec_out_.data(), false);
            if (!executed) {
                engine_.decode_slots(n, dec_slots_.data(), dec_toks_.data(), dec_pos_.data(), dec_out_.data(), logits);
            }

            if constexpr (has_topk) {
                if (use_gpu_topk) {
                    if (topk_vals_.size() < (size_t)n * 64) topk_vals_.resize((size_t)n * 64);
                    if (topk_idxs_.size() < (size_t)n * 64) topk_idxs_.resize((size_t)n * 64);
                    engine_.read_topk_logits(n, 64, topk_vals_.data(), topk_idxs_.data());
                }
            }

            decode_finish_.clear();
            for (int r = 0; r < n; ++r) {
                auto& j = decode_jobs_[(size_t)r];
                try {
                    int pick;
                    if constexpr (has_topk) {
                        if (use_gpu_topk && j->req.sampling.uses_gpu_topk() && !j->req.structured) {
                            bool forced = false;
                            pick = j->req.thinking_budget.step([&] {
                                return j->sampler.sample_from_topk(topk_vals_.data() + (size_t)r * 64,
                                                                   topk_idxs_.data() + (size_t)r * 64, 64,
                                                                   j->req.sampling);
                            }, forced);
                            if (forced && j->req.structured) j->req.structured->accept(pick);
                        } else {
                            float* row = need_full ? full_logits_.data() + (size_t)r * (size_t)vocab_ : nullptr;
                            pick = select_token(j, row, dec_out_[(size_t)r]);
                        }
                    } else {
                        float* row = need_full ? full_logits_.data() + (size_t)r * (size_t)vocab_ : nullptr;
                        pick = select_token(j, row, dec_out_[(size_t)r]);
                    }
                    j->token = pick;
                    ++j->pos;
                    account_generated(j, pick, false);
                    if (generation_finished(j, pick)) decode_finish_.emplace_back(j, std::exception_ptr{});
                } catch (...) {
                    decode_finish_.emplace_back(j, std::current_exception());
                }
            }
            for (auto& [j, err] : decode_finish_) finish_job(j, err);
        } catch (...) {
            const std::exception_ptr shared = std::current_exception();
            for (auto& j : decode_jobs_) finish_job(j, shared);
        }
        return true;
    }

    void worker_loop() {
        while (!stopping_.load(std::memory_order_relaxed)) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                discard_cancelled_active();
                admit_pending(lk);
            }

            bool decoding_present = false;
            for (auto& j : active_) {
                if (j && j->prefill_pos >= (int)j->req.prompt_ids.size() &&
                    !j->cancelled.load(std::memory_order_relaxed)) {
                    decoding_present = true;
                    break;
                }
            }
            const bool prefill_due = !decoding_present || interval_ <= 1 || (decode_ticks_ % (uint64_t)interval_) == 0;
            bool progressed = false;
            if (prefill_due) progressed = prefill_one();
            progressed = decode_ready() || progressed;

            if (!progressed && slots_.free_count() == active_.size()) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    return stopping_.load(std::memory_order_relaxed) || !pending_.empty();
                });
            }
        }

        std::lock_guard<std::mutex> lk(mu_);
        while (!pending_.empty()) {
            finish_job(pending_.front(), std::make_exception_ptr(std::runtime_error("dense scheduler stopped")));
            pending_.pop_front();
        }
        for (auto& j : active_) {
            if (j) finish_job(j, std::make_exception_ptr(std::runtime_error("dense scheduler stopped")));
        }
    }

public:
    DenseBatchScheduler(Engine& engine, int chunk, const std::set<int>& eos, int interval = 1)
        : engine_(engine), chunk_(chunk), vocab_(engine_vocab(engine)), interval_(std::max(1, interval)), eos_(eos),
          slots_((size_t)engine_slots(engine)) {
        if (chunk_ <= 0) throw std::invalid_argument("dense scheduler prefill chunk must be positive");
        if (vocab_ <= 0) throw std::invalid_argument("dense scheduler engine vocab must be positive");
        active_.resize((size_t)engine_slots(engine));
        dec_slots_.reserve(active_.size());
        dec_toks_.reserve(active_.size());
        dec_pos_.reserve(active_.size());
        dec_out_.reserve(active_.size());
        decode_jobs_.reserve(active_.size());
        decode_finish_.reserve(active_.size());
        worker_ = std::thread([this] { worker_loop(); });
    }

    DenseBatchScheduler(const DenseBatchScheduler&) = delete;
    DenseBatchScheduler& operator=(const DenseBatchScheduler&) = delete;

    ~DenseBatchScheduler() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_.store(true, std::memory_order_relaxed);
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    size_t pending_count() {
        std::lock_guard<std::mutex> lock(mu_);
        return pending_.size();
    }

    size_t cancel_marks() const {
        return cancel_marks_.load(std::memory_order_acquire);
    }

    GenerateStats submit(const GenerateRequest& req, TokenCallback cb) {
        if (stopping_.load(std::memory_order_relaxed)) throw std::runtime_error("dense scheduler is stopping");
        if (req.prompt_ids.empty()) throw std::invalid_argument("dense scheduler requires a nonempty prompt");
        if (req.max_tokens <= 0) throw std::invalid_argument("dense scheduler requires max_tokens > 0");
        if ((int)req.prompt_ids.size() >= engine_.max_seq_) {
            throw std::invalid_argument("dense scheduler prompt must leave room for one generated token");
        }
        if (!req.images.empty()) throw std::invalid_argument("dense scheduler does not accept images");

        auto j = std::make_shared<Job>(req);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_.load(std::memory_order_relaxed)) throw std::runtime_error("dense scheduler is stopping");
            pending_.push_back(j);
        }
        cv_.notify_one();

        std::exception_ptr callback_error;
        bool callback_stopped = false;
        bool callback_refused = false;
        auto cancel_local = [&](std::exception_ptr error = {}) {
            if (error && !callback_error) callback_error = error;
            const bool first_cancel = !callback_stopped;
            if (first_cancel) callback_stopped = true;
            j->cancelled.store(true, std::memory_order_release);
            if (first_cancel) cancel_marks_.fetch_add(1, std::memory_order_release);
            cv_.notify_all();
        };
        auto probe_abort = [&] {
            if (callback_stopped || !req.abort_probe) return;
            try {
                if (req.abort_probe()) cancel_local();
            } catch (...) {
                cancel_local(std::current_exception());
            }
        };

        for (;;) {
            Token t;
            bool have_token = false;
            bool done = false;
            bool empty = false;
            {
                std::unique_lock<std::mutex> lk(j->mu);
                if (j->tokens.empty() && !j->done) {
                    if (!j->cv.wait_for(lk, std::chrono::milliseconds(250), [&] { return !j->tokens.empty() || j->done; })) {
                        lk.unlock();
                        probe_abort();
                        continue;
                    }
                }
                if (!j->tokens.empty()) {
                    t = std::move(j->tokens.front());
                    j->tokens.pop_front();
                    have_token = true;
                }
                done = j->done;
                empty = j->tokens.empty();
            }

            if (have_token && !callback_stopped) {
                try {
                    if (req.on_generated_token) req.on_generated_token();
                    if (t.deliver && cb) {
                        const TokenLogprobInfo* lp = t.report ? &*t.report : nullptr;
                        if (!cb((int32_t)t.id, lp)) {
                            callback_refused = true;
                            cancel_local();
                        }
                    }
                } catch (...) {
                    cancel_local(std::current_exception());
                }
            }
            probe_abort();
            if (done && empty) break;
        }

        if (callback_error) std::rethrow_exception(callback_error);
        if (j->error) std::rethrow_exception(j->error);
        if (callback_refused) j->stats.finish_reason = "stop";
        return j->stats;
    }

};

} // namespace xe2
