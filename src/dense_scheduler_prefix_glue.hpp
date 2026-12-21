// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Engine-optional Tier-2 prefix-cache hooks shared by the dense batch scheduler. Kept in a small
// header so dense_batch_scheduler.hpp stays within the G6 header size budget.

#include "llama_prefix_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace xe2 {

template <class Engine>
inline constexpr bool dense_has_planned_v = requires(Engine& e, int n, const int* s, const int* t,
                                                     const int* p, int* o, int mode, float mt) {
    e.decode_slots_planned(n, s, t, p, o, mode, mt);
};

template <class Engine>
inline constexpr bool dense_has_t2_v = requires(Engine& e, const std::vector<int>& p, int s) {
    e.restore_t2_prefix(p, 0, s);
    e.capture_t2_prefix(p, s);
    e.t2_prefix_cache_enabled();
};

// Restores a cached prefix longer than the live-slot match. Returns {effective_len, restored}.
template <class Engine>
inline std::pair<size_t, bool> dense_scheduler_t2_restore(Engine& e, bool enabled,
                                                           const std::vector<int>& prompt,
                                                           size_t matched, int slot) {
    if constexpr (dense_has_t2_v<Engine>) {
        if (enabled && e.t2_prefix_cache_enabled()) {
            const int min_len = std::min<int>((int)prompt.size() - 1,
                                              std::max<int>((int)matched + 1, kLlamaT2BlockTokens));
            const auto hit = e.restore_t2_prefix(prompt, min_len, slot);
            if (hit.len > (int)matched) return {(size_t)hit.len, true};
        }
    } else {
        (void)e; (void)enabled; (void)prompt; (void)matched; (void)slot;
    }
    return {matched, false};
}

template <class Engine>
inline void dense_scheduler_t2_capture(Engine& e, bool enabled,
                                       const std::vector<int32_t>& hist, int slot) {
    if constexpr (dense_has_t2_v<Engine>) {
        if (enabled && !hist.empty() && e.t2_prefix_cache_enabled()) {
            std::vector<int> toks(hist.begin(), hist.end());
            try {
                (void)e.capture_t2_prefix(toks, slot);
            } catch (...) {
            }
        }
    } else {
        (void)e; (void)enabled; (void)hist; (void)slot;
    }
}

} // namespace xe2
