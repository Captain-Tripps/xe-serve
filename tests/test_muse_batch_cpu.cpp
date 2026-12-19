// SPDX-License-Identifier: Apache-2.0
#include "muse_batch.hpp"
#include <cassert>

int main() {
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
        assert(depth == (active == 1 ? 7 : 3));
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
    auto stop = j.consume([](int, auto*) { return false; }, [&] { ++removed; });
    assert(removed == 1 && j.cancelled && reported == 1);
    assert(stop.completion_tokens == 1 && stop.finish_reason == "stop");

    // A cancelled queue entry can be finished from the callback. No output lock held.
    req.abort_probe = [] { return true; };
    Job waiting(req, 3);
    auto cancelled = waiting.consume([](int, auto*) { return true; }, [&] { waiting.finish(); });
    assert(cancelled.completion_tokens == 0 && waiting.cancelled);

    Job eos(req, 3);
    eos.tokens = {7, -1};
    eos.finish();
    int emitted = 0;
    auto stats = eos.consume([&](int t, auto*) { ++emitted; return t == 7; }, [] {});
    assert(emitted == 1 && stats.completion_tokens == 2 && reported == 3);
}
