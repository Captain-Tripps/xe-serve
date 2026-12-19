// SPDX-License-Identifier: Apache-2.0
#include "muse_batch.hpp"
#include <cassert>
#include <future>
#include <latch>

namespace {
using Model = xe2::MuseGlimmerModel;
using Row = xe2::MuseGlimmerTopKRow;
struct Events {
    // Only the GPU worker advances the window clock. Timing metrics still
    // use steady_clock, but a paused test never consumes a decode window.
    xe2::muse_batch::Clock::time_point now{std::chrono::seconds(10)};
    auto window_now() const noexcept { return now; }
    mutable std::latch cancelled_once{1}, stalled_once{1};
    void cancelled() const noexcept {
        if (!cancelled_once.try_wait()) cancelled_once.count_down();
    }
    void stalled() const noexcept {
        if (!stalled_once.try_wait()) stalled_once.count_down();
    }
};
struct Fake {
    std::function<void()> on_forward;
    std::function<void(Model::Span)> on_prefill;
    std::vector<Model::Span> layout_rows;
    std::vector<int> committed;
    int token = 7;
    int chunk_limit() const { return 64; }
    Row row() const {
        Row r{};
        r.count = 1;
        r.idx[0] = token;
        return r;
    }
    void prefill_batch(Model::Span part, const std::vector<int>&, int total, std::vector<Row>& out) {
        if (on_prefill) on_prefill(part);
        if (part.position + part.rows == total) out.assign(1, row());
    }
    void propose_batch(const std::vector<Model::Proposal>& proposals) {
        for (auto& p : proposals) p.drafts->assign(p.span.rows - 1, token);
    }
    void layout(const std::vector<Model::Span>& spans) { layout_rows = spans; }
    void forward_topk(const std::vector<int>& tokens, int, void*, bool, std::vector<Row>& out) {
        if (on_forward) on_forward();
        out.assign(tokens.size(), row());
    }
    void commit_batch(const std::vector<int>& counts) {
        assert(counts.size() == layout_rows.size());
        for (size_t i = 0; i < counts.size(); ++i)
            assert(counts[i] >= 0 && counts[i] <= layout_rows[i].rows);
        committed = counts;
    }
};
GenerateRequest request(int n) {
    GenerateRequest req;
    req.prompt_ids = {42};
    req.max_tokens = n;
    return req;
}
bool emit(int token, const xe2::TokenLogprobInfo*) { return token == 7; }

void test_decode_window() {
    using namespace std::chrono_literals;
    using xe2::muse_batch::Clock;
    xe2::muse_batch::DecodeWindow window;
    const auto t = Clock::time_point{} + 10s;
    assert(!window.under_pressure(16383, 128));
    assert(window.under_pressure(16384, 128));
    assert(!window.under_pressure(16384, 512));
    assert(!window.under_pressure(16384, 0));
    window.after_chunk(true, true, false, t - 1s);
    assert(!window.defer(true, true, t));
    window.after_chunk(true, true, true, t);
    assert(window.defer(true, true, t + 3999ms));
    assert(!window.defer(false, true, t + 3999ms));
    window.after_chunk(false, true, true, t + 3999ms);
    assert(!window.defer(true, true, t + 4s));
    window.after_chunk(true, false, true, t + 5s);
    assert(window.defer(true, true, t + 5399ms));
    assert(!window.defer(true, true, t + 5400ms));
    window.after_chunk(true, true, true, t + 6s);
    assert(!window.defer(true, false, t + 6s));
    assert(!window.defer(true, true, t + 6s));
}

void test_scheduler() {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    auto rc = xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        for (int n : {1, 2, 4, 5, 6, 20}) {
            auto result = submit(request(n), emit);
            assert(result.finish_reason == "length" && result.completion_tokens == n);
        }
        for (int i = 0; i < 2; ++i) {
            auto req = request(10);
            if (i) req.sampling.max_generation_seconds = 1;
            else req.sampling.repetition_guard = true;
            bool rejected = false;
            try { submit(req, emit); } catch (const std::invalid_argument&) { rejected = true; }
            assert(rejected);
        }
        // Block a client callback until the worker has filled its output queue.
        // Another slot must continue and the stalled slot must resume on drain.
        std::promise<void> blocked, drain;
        auto drained = drain.get_future();
        auto slow = std::async(std::launch::async, [&] {
            bool first = true;
            return submit(request(256), [&](int, auto*) {
                if (first) {
                    first = false;
                    blocked.set_value();
                    drained.wait();
                }
                return true;
            });
        });
        blocked.get_future().wait();
        auto fast = submit(request(128), emit);
        assert(fast.completion_tokens == 128);
        drain.set_value();
        auto resumed = slow.get();
        assert(resumed.completion_tokens == 256);
        auto cancelled = submit(request(128), [](int, auto*) { return false; });
        assert(cancelled.completion_tokens == 1 && cancelled.finish_reason == "stop");
        auto reused = submit(request(6), emit);
        assert(reused.completion_tokens == 6);
        return 42;
    });
    assert(rc == 42);
    assert(!model.committed.empty() && model.committed.back() == 0);
    model.token = 9;
    xe2::muse_batch::run(model, cfg, {9}, 0, false, [&](auto submit) {
        auto result = submit(request(9), [](int, auto*) { throw std::logic_error("EOS emitted"); return false; });
        assert(result.completion_tokens == 1 && result.finish_reason == "stop");
        return 0;
    });
}

// Hold the first chunk until a second request has entered the scheduler.
// This makes the queue order deterministic without sleeps or GPU timing.
void test_prefill(bool cancel, bool both_long = false) {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch entered(1), queued(1);
    Events events;
    std::vector<int> order;
    model.on_prefill = [&](auto part) {
        if (both_long && part.slot == 1 && order.size() == 3) {
            // The first short answer fits in the initial decode window.
            assert(model.committed == std::vector<int>{0});
        }
        order.push_back(part.slot);
        if (order.size() == 1) {
            entered.count_down();
            queued.wait();
            if (cancel) events.cancelled_once.wait();
        }
    };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        auto first = std::async(std::launch::async, [&] {
            auto req = request(10);
            req.prompt_ids.assign(192, 42);
            req.abort_probe = [&] {
                if (!entered.try_wait()) return false;
                return cancel;
            };
            return submit(req, emit);
        });
        entered.wait();
        auto req = request(2);
        if (both_long) req.prompt_ids.assign(1152, 42);
        // Signal admission even when the GPU worker cannot pick up the request yet.
        bool signalled{false};
        req.abort_probe = [&] {
            if (!signalled) { queued.count_down(); signalled = true; }
            return false;
        };
        auto second = submit(req, emit);
        auto result = first.get();
        assert(second.completion_tokens == 2);
        assert(result.completion_tokens == (cancel ? 0 : 10));
        return 0;
    }, events);
    if (cancel) assert((order == std::vector<int>{0, 1}));
    else if (both_long) {
        std::vector<int> expected(3, 0);
        expected.insert(expected.end(), 18, 1);
        assert(order == expected);
    }
    else assert((order == std::vector<int>{0, 1, 0, 0}));
}

enum class PriorityCase { LongTail, TwoShort, WindowExpiry };

// Slot 0 decodes while other slots compete for prefill. Hold its first
// and last chunks to control admission without relying on thread timing.
void test_priority(PriorityCase scenario) {
    const bool short_arrivals = scenario != PriorityCase::LongTail;
    using namespace std::chrono_literals;
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 4;
    cfg.max_seq = 4096;
    std::latch entered(1), ready(1), last_chunk(1), shorts_ready(1);
    std::vector<int> order;
    int rounds = 0;
    model.on_forward = [&] {
        ++rounds;
        if (!short_arrivals) events.now += 100ms;
        if (scenario == PriorityCase::WindowExpiry && rounds == 1) events.now += 4s;
    };
    model.on_prefill = [&](auto part) {
        order.push_back(part.slot);
        if (part.slot == 0 && !part.position) {
            entered.count_down();
            ready.wait();
        } else if (part.slot == 0 && short_arrivals) {
            last_chunk.count_down();
            shorts_ready.wait();
        }
        // Both short prompts must start before the long decoder finishes.
        if (scenario == PriorityCase::TwoShort && part.slot >= 2) assert(rounds < 2);
    };
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto launch = [&](int rows, int tokens, std::latch* queued) {
            return std::async(std::launch::async, [&, rows, tokens, queued] {
                auto req = request(tokens);
                req.prompt_ids.assign(rows, 42);
                bool signalled = false;
                req.abort_probe = [&] {
                    if (queued && !signalled) {
                        signalled = true;
                        queued->count_down();
                    }
                    return false;
                };
                return submit(req, emit);
            });
        };
        auto active = launch(128, 10, nullptr);
        entered.wait();
        std::latch one(1), two(1), three(1);
        auto first = launch(short_arrivals ? 1152 : 128, 1, &one);
        one.wait();
        if (short_arrivals) {
            ready.count_down();
            last_chunk.wait();
        }
        auto second = launch(short_arrivals ? 64 : 192, 1, &two);
        two.wait();
        if (short_arrivals) {
            auto third = launch(1, 1, &three);
            three.wait();
            shorts_ready.count_down();
            third.get();
        } else {
            ready.count_down();
        }
        second.get();
        first.get();
        active.get();
        return 0;
    }, events);
    assert(order.size() >= 4);
    if (scenario == PriorityCase::LongTail) {
        // Slot 1 has one 64-row chunk left. It must not bypass slot 2.
        assert(order[2] == 1 && order[3] == 2);
    } else if (scenario == PriorityCase::TwoShort) {
        assert(order[2] == 2 && order[3] == 3);
    } else {
        // At expiry the waiting long prompt wins over the second arrival.
        assert(order[2] == 2 && order[3] == 1);
    }
}

// The sole consumer cannot drain until the worker has checked the wait
// predicate under the queue mutex. No new request can wake it incidentally.
void test_idle_wakeup() {
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch consuming(1);
    model.on_forward = [&] { consuming.wait(); };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        int seen = 0;
        auto result = submit(request(128), [&](int, auto*) {
            if (++seen == 1) {
                consuming.count_down();
                events.stalled_once.wait();
            }
            return true;
        });
        assert(seen == 128 && result.completion_tokens == 128);
        return 0;
    }, events);
}

void test_disconnect_during_decode() {
    Fake model;
    Events events;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch verifying(1);
    int rounds = 0;
    model.on_forward = [&] {
        if (++rounds == 2) {
            verifying.count_down();
            events.cancelled_once.wait();
        }
    };
    xe2::muse_batch::run(model, cfg, {}, 3, false, [&](auto submit) {
        int seen = 0;
        auto result = submit(request(128), [&](int, auto*) {
            if (++seen == 1) return true;
            verifying.wait();
            return false;
        });
        assert(result.completion_tokens == 2 && result.finish_reason == "stop");
        return 0;
    }, events);
    // Inspect after worker join, before any other job can overwrite the count.
    assert(rounds == 2 && model.committed == std::vector<int>{0});
}

void test_failed_worker() {
    Fake model;
    HttpServerConfig cfg;
    cfg.max_concurrent = 2;
    cfg.max_seq = 4096;
    std::latch entered(1), release(1), queued(16);
    model.on_prefill = [&](auto) {
        entered.count_down();
        release.wait();
        throw std::runtime_error("injected device failure");
    };
    xe2::muse_batch::run(model, cfg, {}, 0, false, [&](auto submit) {
        auto client = [&](bool wait) {
            auto req = request(10);
            bool signalled = false;
            req.abort_probe = [&] {
                if (wait && !signalled) { queued.count_down(); signalled = true; }
                return false;
            };
            try { submit(req, emit); }
            catch (const std::runtime_error& e) { return std::string(e.what()); }
            return std::string("unexpected success");
        };
        auto active = std::async(std::launch::async, client, false);
        entered.wait();
        std::vector<std::future<std::string>> waiting;
        for (int i = 0; i < 16; ++i) waiting.push_back(std::async(std::launch::async, client, true));
        queued.wait();
        auto overflow = client(false);
        release.count_down();
        assert(overflow == "scheduler unavailable");
        auto failure = active.get();
        assert(failure == "injected device failure");
        for (auto& f : waiting) {
            auto message = f.get();
            assert(message == failure);
        }
        auto rejected = client(false);
        assert(rejected == "scheduler unavailable");
        return 0;
    });
}
} // namespace

int main() {
    using xe2::muse_batch::prefill_rows;
    assert(prefill_rows(4096, 0, 8192, false) == 4096);
    assert(prefill_rows(4096, 0, 8192, true) == 2048);
    assert(prefill_rows(4096, 2048, 6144, false) == 2048);
    assert(prefill_rows(4096, 4096, 3584, true) == 2048);
    assert(prefill_rows(4096, 6144, 1536, true) == 1536);
    assert(prefill_rows(4096, 4096, 3583, true) == 3583);
    assert(prefill_rows(2048, 0, 4096, true) == 2048);
    test_decode_window();
    test_priority(PriorityCase::LongTail);
    test_priority(PriorityCase::TwoShort);
    test_priority(PriorityCase::WindowExpiry);
    test_idle_wakeup();
    test_disconnect_during_decode();
    test_scheduler();
    test_failed_worker();
    test_prefill(false);
    test_prefill(true);
    test_prefill(false, true);
    using xe2::muse_batch::Job;
    GenerateRequest req;
    req.prompt_ids = {42};
    req.max_tokens = 128;
    int reported = 0;
    req.on_generated_token = [&] { ++reported; };
    Job j(req, 7);
    for (int active = 1; active <= 4; ++active) {
        const int depth = j.depth(active, 7, true);
        assert(depth > 0 && active * (depth + 1) <= 16);
        constexpr int limits[] = {7, 3, 4, 3};
        assert(depth == limits[active - 1]);
        assert(j.depth(active, 3, false) == 3);
        j.reduced = true;
        assert(j.depth(active, 7, true) == 3);
        j.reduced = false;
    }
    j.stats.completion_tokens = 126;
    assert(j.depth(1, 7, true) == 1);
    j.stats.completion_tokens = 127;
    assert(j.depth(1, 7, true) == 0);

    // A slow reader may fill the queue to exactly 64 during a K=7 step.
    j.tokens.assign(56, 1);
    assert(j.writable());
    j.tokens.insert(j.tokens.end(), 8, 2);
    assert(!j.writable());
    j.finish();
    int removed = 0;
    auto stop = j.consume([](int, auto*) { return false; }, [&](bool cancel) { removed += cancel; });
    assert(removed == 1 && j.cancelled && reported == 1);
    assert(stop.completion_tokens == 1 && stop.finish_reason == "stop");

    // A cancelled queue entry can be finished from the callback. No output lock held.
    req.abort_probe = [] { return true; };
    Job waiting(req, 3);
    // A non-copyable lvalue cannot be wrapped in std::function or copied
    // after admission. The consumer must borrow it directly.
    struct Wake {
        Job& job;
        explicit Wake(Job& j) : job(j) {}
        Wake(const Wake&) = delete;
        void operator()(bool cancel) {
            assert(cancel);
            job.finish();
        }
    } wake(waiting);
    auto cancelled = waiting.consume([](int, auto*) { return true; }, wake);
    assert(cancelled.completion_tokens == 0 && waiting.cancelled);

    Job eos(req, 3);
    eos.tokens = {7, -1};
    eos.finish();
    int emitted = 0;
    auto stats = eos.consume([&](int t, auto*) { ++emitted; return t == 7; }, [](bool) {});
    assert(emitted == 1 && stats.completion_tokens == 2 && reported == 3);
}
