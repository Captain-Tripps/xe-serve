// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Bounded user-space polling wait (XE_L0_SPIN_SYNC=1).
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace xe2 {

// Waits until query() stops returning `busy`: polls with a CPU pause for `spin`, then yields between polls until
// `limit`, then calls block(). Returns what query() or block() returned.
template <class Clock = std::chrono::steady_clock, class R, class Query, class Block>
R spin_then_block(R busy, std::chrono::microseconds spin, std::chrono::microseconds limit, Query&& query,
                  Block&& block) {
    const auto t0 = Clock::now();
    for (;;) {
        const R r = query();
        if (r != busy) return r;
        const auto waited = Clock::now() - t0;
        if (waited >= limit) return block();
        if (waited >= spin) {
            std::this_thread::yield();
            continue;
        }
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
}

// Batched variant: checks Clock::now() every `Batch` polls to cut clock_gettime overhead ~32x on hot GPU waits.
template <class Clock = std::chrono::steady_clock, int Batch = 32, class R, class Query, class Block>
R spin_then_block_batched(R busy, std::chrono::microseconds spin, std::chrono::microseconds limit,
                          Query&& query, Block&& block) {
    if (spin.count() <= 0 && limit.count() <= 0) return block();
    const auto t0 = Clock::now();
    for (;;) {
        for (int i = 0; i < Batch; ++i) {
            const R r = query();
            if (r != busy) return r;
            if (i + 1 < Batch) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
        }
        const auto waited = Clock::now() - t0;
        if (waited >= limit) return block();
        if (waited >= spin) {
            std::this_thread::yield();
            continue;
        }
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
}

// Fail-closed parser for bounded microsecond wait budgets from environment variables.
inline uint32_t parse_wait_us_env(const char* name, const char* val, uint32_t default_us, uint32_t max_us) {
    if (!val || !*val) return default_us;
    if (!std::isdigit(static_cast<unsigned char>(val[0]))) {
        throw std::runtime_error(std::string("Fail-closed: ") + name + " must be an integer in [0, " +
                                 std::to_string(max_us) + "] (got '" + val + "')");
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0' || parsed > max_us) {
        throw std::runtime_error(std::string("Fail-closed: ") + name + " must be an integer in [0, " +
                                 std::to_string(max_us) + "] (got '" + val + "')");
    }
    return static_cast<uint32_t>(parsed);
}

// NemoChonk multi-writer rendezvous cap (default 500 us; 0 dispatches immediately; 5000 restores legacy wait).
inline uint32_t nc_rendezvous_wait_us(const char* val) {
    return parse_wait_us_env("XE_NC_RENDEZVOUS_US", val, 500u, 20000u);
}

} // namespace xe2
