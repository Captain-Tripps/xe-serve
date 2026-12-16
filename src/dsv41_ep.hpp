// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1-Flash pure Expert Parallelism (--ep 2, XE_DSV41_EP): CPU-side contract and shared peer coordinator.
//
// Owned (sharded) routed experts are partitioned by `expert_id % ep_size == ep_rank` (interleaved hot-expert balance).
// Attention, mHC, dense MLPs, shared MLPs, Engram and lm_head stay replicated on both ranks; each rank computes only
// its local routed-MoE partial, then the pair all-reduces that partial (FP32) before adding the shared expert once.
//
// This header is device-free so the ownership/filter/parse contracts run in the GPU-free CPU suites.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Dsv41EpConfig {
    int rank = 0;
    int size = 1;
};

// Row-parallel peer-store AllReduce handles at most this many rows as one work-group per row (co-resident on Xe2).
// Larger MoE calls run the tiled d2d + barrier + reduce path in kDsv41EpArTileRows-row chunks.
inline constexpr int kDsv41EpSmallMaxRows = 32;
inline constexpr int kDsv41EpArTileRows = 1024;

// True when `expert_id` belongs to `rank` of an `size`-way shard, interleaved by expert id.
inline bool dsv41_ep_owns(int expert_id, int rank, int size) {
    if (expert_id < 0 || size <= 0 || rank < 0 || rank >= size) return false;
    return (expert_id % size) == rank;
}

// Number of owned experts in [0, E) for `rank`. Since ownership is interleaved, the local index of an owned expert e
// is e / size: the local key range of a layer is dense [0, local_count).
inline int dsv41_ep_local_count(int E, int rank, int size) {
    if (E <= 0 || size <= 0 || rank < 0 || rank >= size || E <= rank) return 0;
    return (E - 1 - rank) / size + 1;
}

// Parses one --ep value or XE_DSV41_EP value. Only "1" and "2" are accepted; anything else fails closed.
inline int dsv41_ep_parse_value(const std::string& text, const char* what) {
    if (text == "1") return 1;
    if (text == "2") return 2;
    throw std::runtime_error(std::string("Fail-closed: ") + what + " must be 1 or 2 (got '" + text + "')");
}

// --ep flag (non-empty) wins over XE_DSV41_EP (unset/empty means 1). Fails closed on any other value.
inline int dsv41_ep_parse_flag(const std::string& flag, const char* env_value) {
    if (!flag.empty()) return dsv41_ep_parse_value(flag, "--ep");
    if (env_value && *env_value) return dsv41_ep_parse_value(std::string(env_value), "XE_DSV41_EP");
    return 1;
}

// Validates the DeepSeek-V4.1 EP topology. Fails closed on an unknown ep, combining --ep 2 with --pp > 1 / --tp > 1,
// or when fewer than two devices exist (an explicit --devices list must name exactly two).
inline Dsv41EpConfig dsv41_ep_validate(int ep, int pp, int tp, int num_devices, bool explicit_devices = false) {
    if (ep != 1 && ep != 2) {
        throw std::runtime_error("Fail-closed: --ep must be 1 or 2 (got " + std::to_string(ep) + ")");
    }
    if (ep == 1) return Dsv41EpConfig{0, 1};
    if (pp > 1) {
        throw std::runtime_error("Fail-closed: --ep 2 cannot combine with --pp " + std::to_string(pp) +
                                 " (expert parallelism runs every layer on both GPUs)");
    }
    if (tp > 1) {
        throw std::runtime_error("Fail-closed: --ep 2 cannot combine with --tp " + std::to_string(tp));
    }
    if (num_devices < 2) {
        throw std::runtime_error("Fail-closed: --ep 2 requires 2 devices (found " + std::to_string(num_devices) + ")");
    }
    if (explicit_devices && num_devices != 2) {
        throw std::runtime_error("Fail-closed: --ep 2 requires an explicit --devices list of exactly 2 devices (got " +
                                 std::to_string(num_devices) + ")");
    }
    return Dsv41EpConfig{0, 2};
}

// One routed (token, expert, weight) pair. Input to the filter is expected in the MoE's ascending (expert, token) order.
struct Dsv41EpPair {
    int tok = 0;
    int expert = 0;
    float weight = 0.0f;
};

struct Dsv41EpFiltered {
    std::vector<Dsv41EpPair> pairs;   // owned pairs, in ascending expert order (local pair id = index)
    std::vector<int> order;           // [S * top_k] local pair index per token position, or local_pairs sentinel
    std::vector<int> counts;          // [S] owned pairs per token (0..top_k)
    int local_pairs = 0;
};

// Filters routed pairs to this rank's owned experts, keeping ascending expert order. Per token the owned pair ids fill
// the first `counts[t]` slots of order; the remaining slots take `local_pairs` (a zero-row sentinel the combine kernels
// skip / read as an all-zero row), so a token with zero owned experts contributes an exact zero vector.
inline Dsv41EpFiltered dsv41_ep_filter_pairs(const std::vector<Dsv41EpPair>& in, int S, int top_k, int rank, int size) {
    if (S < 0 || top_k < 0 || size <= 0 || rank < 0 || rank >= size) {
        throw std::runtime_error("Fail-closed: dsv41_ep_filter_pairs bad shape");
    }
    Dsv41EpFiltered out;
    out.counts.assign((size_t)S, 0);
    out.order.assign((size_t)S * (size_t)top_k, 0);
    out.pairs.reserve(in.size());
    for (const auto& p : in) {
        if (p.tok < 0 || p.tok >= S) throw std::runtime_error("Fail-closed: dsv41_ep_filter_pairs token out of range");
        if (p.expert < 0) throw std::runtime_error("Fail-closed: dsv41_ep_filter_pairs negative expert id");
        if (!dsv41_ep_owns(p.expert, rank, size)) continue;
        int& c = out.counts[(size_t)p.tok];
        if (c >= top_k) throw std::runtime_error("Fail-closed: dsv41_ep_filter_pairs token has more than top_k owned pairs");
        const int id = (int)out.pairs.size();
        out.pairs.push_back(p);
        out.order[(size_t)p.tok * (size_t)top_k + (size_t)c] = id;
        ++c;
    }
    out.local_pairs = (int)out.pairs.size();
    for (int t = 0; t < S; ++t) {
        const int c = out.counts[(size_t)t];
        for (int j = c; j < top_k; ++j)
            out.order[(size_t)t * (size_t)top_k + (size_t)j] = out.local_pairs;
    }
    return out;
}

// Shared coordinator between the two DeepSeek-V4.1 EP ranks (owned by DeepseekV41Pipeline, handed to both models via
// DeepseekV41Options::ep_peer). Each model publishes its unmanaged peer-written device buffers here during init;
// link_ep_peers() then resolves the remote pointer and uploads the device pointer tables.
struct Dsv41EpPeer {
    int size = 0;
    bool p2p = false;                 // direct peer VRAM path (else host-USM staging fallback)
    size_t recv_bytes = 0;            // 2 slots of recv buffer per rank
    int slot_rows = 0;                // rows per slot (max(kDsv41EpSmallMaxRows, kDsv41EpArTileRows))
    size_t slot_elems = 0;            // floats per slot (slot_rows * H)
    void* rank_recv[2] = {nullptr, nullptr};   // each rank's peer-written recv buffer
    void* rank_flags[2] = {nullptr, nullptr};  // each rank's published-epoch flag array
    void* rank_host[2] = {nullptr, nullptr};   // each rank's host-fallback staging buffer (!p2p only)
    bool linked[2] = {false, false};
    // Host-fallback barrier between the two worker threads (no device syncs; abort wakes a peer on failure).
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int generation = 0;
    bool abort = false;

    void publish_rank(int rank, void* recv, void* flags, void* host, size_t bytes, int rows, size_t elems, int ep_size) {
        std::lock_guard<std::mutex> lk(mu);
        if (rank < 0 || rank >= 2) throw std::runtime_error("Fail-closed: bad Dsv41EpPeer rank");
        if (recv_bytes == 0) {
            if (size != 0 && size != ep_size) {
                throw std::runtime_error("Fail-closed: Dsv41EpPeer rank configurations disagree");
            }
            size = ep_size;
            recv_bytes = bytes;
            slot_rows = rows;
            slot_elems = elems;
        } else if (size != ep_size || recv_bytes != bytes || slot_rows != rows || slot_elems != elems) {
            throw std::runtime_error("Fail-closed: Dsv41EpPeer rank configurations disagree");
        }
        rank_recv[rank] = recv;
        rank_flags[rank] = flags;
        rank_host[rank] = host;
    }
    void mark_linked(int rank) {
        std::lock_guard<std::mutex> lk(mu);
        linked[rank] = true;
    }
    // Waits until all `n` ranks reach the barrier. Throws if the peer thread failed and called notify_failure().
    void host_barrier(int n) {
        std::unique_lock<std::mutex> lk(mu);
        if (abort) throw std::runtime_error("Fail-closed: DeepSeek-V4.1 EP peer rank aborted");
        const int gen = generation;
        if (++arrived >= n) {
            arrived = 0;
            ++generation;
            cv.notify_all();
            return;
        }
        cv.wait(lk, [&] { return generation != gen || abort; });
        if (abort) throw std::runtime_error("Fail-closed: DeepSeek-V4.1 EP peer rank aborted");
    }
    void notify_failure() {
        std::lock_guard<std::mutex> lk(mu);
        abort = true;
        cv.notify_all();
    }
};

} // namespace xe2
