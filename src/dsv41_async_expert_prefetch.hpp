// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1 cross-layer async NVMe expert prefetcher (CPU-only, header-only).
//
// During a prefill sweep every layer activates nearly all of its routed experts, so layer l+1's cold experts are known
// before layer l finishes computing. This prefetcher takes a layer's cold expert descriptors, sorts all of their file
// extents ascending by (file_idx, file_off), merges adjacent extents into multi-MB sequential runs (gap <=
// max_merge_gap, aligned span <= max_span_bytes), and reads them on a background thread pool into a bounded aligned
// staging ring. The main GPU thread keeps computing layer l and later calls take_ready(layer, expert_id) for a
// zero-copy pointer into the already-read raw buffer (blocking only while that expert is still in flight).
//
// Staging memory is strictly bounded by `max_staging_bytes` (default 1.5 GiB): a layer whose plan exceeds the cap is
// rejected synchronously, and when two layers are active the scheduler waits for released staging bytes before
// allocating the next layer. Lifecycle: prefetch_layer() -> take_ready() -> release()/release_layer(), with cancel()
// and drain() for aborts and shutdown. Descriptors mirror Exl3ExpertMeta/StageEntry:
//   contiguous expert: 1 extent { file_idx, file_off = ext_file_off, bytes = ext_bytes, dst_off = 0 }, raw_bytes =
//                       ext_bytes; take_ready returns a pointer whose part offsets equal Exl3ExpertMeta::raw_off.
//   split expert:      one extent per part { file_idx, file_off = tensor file_off, bytes = tensor nbytes,
//                       dst_off = packed part offset }, raw_bytes = packed total; take_ready returns the packed buffer.
// The raw I/O backend is shared with dsv41_engram_coalesce.hpp (io_uring when the kernel exposes it, else a parallel
// pread worker pool).

#include "dsv41_engram_coalesce.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {

struct Dsv41ExpertExtent {
    uint32_t file_idx = 0;
    uint64_t file_off = 0;   // exact byte offset in the shard file
    size_t bytes = 0;        // exact byte length
    size_t dst_off = 0;      // offset inside the expert's raw buffer (0 for a contiguous expert)
};

struct Dsv41ColdExpert {
    int expert_id = 0;
    size_t raw_bytes = 0;    // bytes exposed by take_ready(layer, expert_id)
    std::vector<Dsv41ExpertExtent> extents;
};

struct Dsv41PrefetchConfig {
    int io_threads = 12;
    size_t max_staging_bytes = 1536ull << 20;  // hard cap on all live staging buffers
    uint32_t align_bytes = 4096;
    uint64_t max_merge_gap = 64ull << 10;
    uint64_t max_span_bytes = 16ull << 20;     // merged sequential read cap (0 = unlimited)
    size_t max_single_read_bytes = 4ull << 20; // stripe cap per read task (0 = one read per run)
    bool use_io_uring = true;
    int max_layers = 2;                        // current + one lookahead layer
    bool drop_cache = true;                    // buffered fallback: posix_fadvise(DONTNEED)
    // Optional custom staging allocator (e.g. pinned Level Zero host memory). It must return align_bytes-aligned
    // memory and stay valid until free_host is called. Leave both empty to use posix_memalign/free.
    std::function<uint8_t*(size_t bytes, size_t align)> alloc_host;
    std::function<void(uint8_t* ptr, size_t bytes)> free_host;
};

inline void dsv41_validate_prefetch_config(const Dsv41PrefetchConfig& c) {
    if (c.io_threads < 1) throw std::invalid_argument("Dsv41PrefetchConfig: io_threads must be >= 1");
    if (!dsv41_is_pow2(c.align_bytes) || c.align_bytes < 512)
        throw std::invalid_argument("Dsv41PrefetchConfig: align_bytes must be a power of two >= 512");
    if (c.max_staging_bytes == 0)
        throw std::invalid_argument("Dsv41PrefetchConfig: max_staging_bytes must be > 0");
    if (c.max_layers < 1) throw std::invalid_argument("Dsv41PrefetchConfig: max_layers must be >= 1");
    if (c.max_single_read_bytes != 0 &&
        (c.max_single_read_bytes < c.align_bytes || (c.max_single_read_bytes % c.align_bytes) != 0))
        throw std::invalid_argument("Dsv41PrefetchConfig: max_single_read_bytes must be 0 or a multiple of align_bytes");
    if (c.max_span_bytes != 0 && c.max_span_bytes < c.align_bytes)
        throw std::invalid_argument("Dsv41PrefetchConfig: max_span_bytes must be 0 or >= align_bytes");
    if ((bool)c.alloc_host != (bool)c.free_host)
        throw std::invalid_argument("Dsv41PrefetchConfig: alloc_host and free_host must be set together");
}

struct Dsv41PrefetchStats {
    uint64_t layers_queued = 0;
    uint64_t layers_completed = 0;
    uint64_t experts_requested = 0;
    uint64_t experts_ready = 0;
    uint64_t raw_extent_reads = 0;   // extents before merging
    uint64_t merged_reads = 0;       // merged runs + unmerged multi-part extents
    uint64_t read_tasks = 0;         // actual read tasks (runs split by max_single_read_bytes)
    uint64_t raw_bytes = 0;          // sum of raw_bytes of queued experts
    uint64_t actual_read_bytes = 0;  // aligned bytes issued
    uint64_t staging_bytes_peak = 0;
    double io_ms = 0.0;
    double wait_ms = 0.0;
    bool io_uring = false;
};

struct Dsv41PrefetchPlan {
    struct BufferSpec {
        size_t bytes = 0;
        uint32_t refs = 0;   // experts sharing this buffer (run buffers > 1)
    };
    struct Run {
        uint32_t buffer_idx = 0;
        uint32_t file_idx = 0;
        uint32_t remaining_tasks = 0;
        std::vector<uint32_t> experts;
    };
    struct Task {
        int fd = -1;
        int fd_buf = -1;
        bool direct = false;
        uint32_t align = 4096;
        uint64_t off = 0;
        size_t len = 0;
        size_t need = 0;
        uint32_t buffer_idx = 0;
        size_t buffer_off = 0;
        int32_t run_idx = -1;             // >= 0: single-extent run task
        uint32_t expert_idx = UINT32_MAX; // multi-extent task
        uint32_t slot_buffer_idx = UINT32_MAX;
        size_t copy_dst_off = 0;
        size_t copy_src_off = 0;
        size_t copy_bytes = 0;
        uint32_t file_idx = 0;
    };
    struct Expert {
        uint32_t buffer_idx = 0;       // single: run buffer; multi: slot buffer
        size_t ptr_off = 0;            // offset of the raw pointer inside buffer_idx
        uint32_t remaining_tasks = 0;  // multi only
        uint32_t slot_buffer_idx = UINT32_MAX;
        bool multi = false;
        std::vector<uint32_t> buffer_refs;   // buffers this expert holds (freed on release)
    };
    std::vector<BufferSpec> buffers;
    std::vector<Run> runs;
    std::vector<Task> tasks;
    std::vector<Expert> experts;
    size_t total_buffer_bytes = 0;
    uint64_t raw_extent_reads = 0;
    uint64_t merged_reads = 0;
    uint64_t raw_bytes = 0;
    uint64_t actual_read_bytes = 0;
};

inline Dsv41PrefetchPlan dsv41_plan_expert_prefetch(const Dsv41PrefetchConfig& cfg,
                                                    const std::vector<int>& fds_direct,
                                                    const std::vector<int>& fds_buffered,
                                                    const std::vector<Dsv41ColdExpert>& experts) {
    dsv41_validate_prefetch_config(cfg);
    Dsv41PrefetchPlan plan;
    plan.experts.resize(experts.size());
    const uint64_t align = cfg.align_bytes;
    auto fdd_of = [&](uint32_t fi) -> int {
        return fi < fds_direct.size() ? fds_direct[fi] : -1;
    };
    auto fdb_of = [&](uint32_t fi) -> int {
        return fi < fds_buffered.size() ? fds_buffered[fi] : -1;
    };

    std::unordered_map<int, uint32_t> seen_ids;
    seen_ids.reserve(experts.size() * 2);
    struct SingleRec {
        uint32_t file_idx;
        uint64_t file_off;
        size_t bytes;
        size_t raw_bytes;
        uint32_t expert_idx;
    };
    std::vector<SingleRec> singles;
    std::vector<uint32_t> multis;
    singles.reserve(experts.size());
    multis.reserve(experts.size());

    for (size_t ei = 0; ei < experts.size(); ++ei) {
        const Dsv41ColdExpert& e = experts[ei];
        if (!seen_ids.emplace(e.expert_id, (uint32_t)ei).second)
            throw std::invalid_argument("Dsv41PrefetchPlan: duplicate expert_id " + std::to_string(e.expert_id));
        if (e.raw_bytes == 0)
            throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                        " has raw_bytes = 0");
        if (e.extents.empty())
            throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                        " has no extents");
        plan.raw_bytes += (uint64_t)e.raw_bytes;
        std::vector<std::pair<size_t, size_t>> dst_ranges;
        dst_ranges.reserve(e.extents.size());
        for (const Dsv41ExpertExtent& x : e.extents) {
            if (x.bytes == 0)
                throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                            " has a zero-length extent");
            if (x.dst_off > e.raw_bytes || x.bytes > e.raw_bytes - x.dst_off)
                throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                            " extent exceeds raw_bytes");
            if (fdd_of(x.file_idx) < 0 && fdb_of(x.file_idx) < 0)
                throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                            " references file_idx " + std::to_string(x.file_idx) +
                                            " with no open descriptor");
            dst_ranges.emplace_back(x.dst_off, x.dst_off + x.bytes);
            ++plan.raw_extent_reads;
        }
        std::sort(dst_ranges.begin(), dst_ranges.end());
        for (size_t i = 1; i < dst_ranges.size(); ++i) {
            if (dst_ranges[i].first < dst_ranges[i - 1].second)
                throw std::invalid_argument("Dsv41PrefetchPlan: expert " + std::to_string(e.expert_id) +
                                            " has overlapping destination extents");
        }
        const bool single = e.extents.size() == 1 && e.extents[0].dst_off == 0 && e.raw_bytes >= e.extents[0].bytes;
        if (single) {
            const auto& x = e.extents[0];
            singles.push_back({x.file_idx, x.file_off, x.bytes, e.raw_bytes, (uint32_t)ei});
        } else {
            multis.push_back((uint32_t)ei);
        }
    }

    std::sort(singles.begin(), singles.end(), [](const SingleRec& a, const SingleRec& b) {
        if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
        if (a.file_off != b.file_off) return a.file_off < b.file_off;
        return a.expert_idx < b.expert_idx;
    });

    struct RunAcc {
        uint32_t file_idx = 0;
        uint64_t start = 0, end = 0;
        std::vector<uint32_t> experts;
    };
    std::vector<RunAcc> run_accs;
    for (const SingleRec& r : singles) {
        if (run_accs.empty() || run_accs.back().file_idx != r.file_idx) {
            RunAcc a;
            a.file_idx = r.file_idx;
            a.start = r.file_off;
            a.end = r.file_off + r.bytes;
            a.experts.push_back(r.expert_idx);
            run_accs.push_back(std::move(a));
            continue;
        }
        RunAcc& cur = run_accs.back();
        if (r.file_off < cur.end)
            throw std::invalid_argument("Dsv41PrefetchPlan: overlapping expert extents in file_idx " +
                                        std::to_string(r.file_idx));
        const uint64_t gap = r.file_off - cur.end;
        const uint64_t new_end = r.file_off + r.bytes;
        const uint64_t span = dsv41_align_up_u64(new_end, align) - dsv41_align_down_u64(cur.start, align);
        if (gap <= cfg.max_merge_gap && (cfg.max_span_bytes == 0 || span <= cfg.max_span_bytes)) {
            cur.end = new_end;
            cur.experts.push_back(r.expert_idx);
        } else {
            RunAcc a;
            a.file_idx = r.file_idx;
            a.start = r.file_off;
            a.end = new_end;
            a.experts.push_back(r.expert_idx);
            run_accs.push_back(std::move(a));
        }
    }

    auto push_buffer = [&](size_t bytes, uint32_t refs) -> uint32_t {
        Dsv41PrefetchPlan::BufferSpec bs;
        bs.bytes = bytes;
        bs.refs = refs;
        const uint32_t idx = (uint32_t)plan.buffers.size();
        plan.buffers.push_back(bs);
        return idx;
    };

    for (const RunAcc& a : run_accs) {
        const uint64_t read_start = dsv41_align_down_u64(a.start, align);
        const uint64_t read_end = dsv41_align_up_u64(a.end, align);
        const size_t read_len = (size_t)(read_end - read_start);
        size_t buf_bytes = read_len;
        for (uint32_t ei : a.experts) {
            const auto& x = experts[ei].extents[0];
            const size_t ptr_off = (size_t)(x.file_off - read_start);
            const size_t need = ptr_off + std::max(x.bytes, experts[ei].raw_bytes);
            if (need > buf_bytes) buf_bytes = need;
        }
        buf_bytes = (size_t)dsv41_align_up_u64(buf_bytes, align);
        const uint32_t buf_idx = push_buffer(buf_bytes, (uint32_t)a.experts.size());
        const uint32_t run_idx = (uint32_t)plan.runs.size();
        Dsv41PrefetchPlan::Run run;
        run.buffer_idx = buf_idx;
        run.file_idx = a.file_idx;
        run.experts = a.experts;
        plan.runs.push_back(std::move(run));
        for (uint32_t ei : a.experts) {
            const auto& x = experts[ei].extents[0];
            plan.experts[ei].buffer_idx = buf_idx;
            plan.experts[ei].ptr_off = (size_t)(x.file_off - read_start);
            plan.experts[ei].multi = false;
            plan.experts[ei].buffer_refs.push_back(buf_idx);
        }
        const int fdd = fdd_of(a.file_idx);
        const int fdb = fdb_of(a.file_idx);
        const size_t stripe = cfg.max_single_read_bytes != 0 ? cfg.max_single_read_bytes : read_len;
        for (size_t soff = 0; soff < read_len; soff += stripe) {
            const uint64_t off = read_start + soff;
            if (off >= a.end) break;
            const size_t chunk_len = std::min(stripe, read_len - soff);
            const size_t need = (size_t)std::min<uint64_t>(chunk_len, a.end - off);
            Dsv41PrefetchPlan::Task t;
            t.direct = fdd >= 0;
            if (fdd >= 0) {
                t.fd = fdd;
                t.fd_buf = fdb;
                t.align = (uint32_t)align;
                t.off = off;
                t.len = chunk_len;
                t.need = need;
            } else {
                t.fd = fdb;
                t.fd_buf = -1;
                t.align = (uint32_t)align;
                t.off = off;
                t.len = need;
                t.need = need;
            }
            t.buffer_idx = buf_idx;
            t.buffer_off = soff;
            t.run_idx = (int32_t)run_idx;
            t.file_idx = a.file_idx;
            plan.tasks.push_back(t);
            ++plan.runs[(size_t)run_idx].remaining_tasks;
        }
    }

    for (uint32_t ei : multis) {
        const Dsv41ColdExpert& e = experts[ei];
        const size_t slot_bytes = (size_t)dsv41_align_up_u64(e.raw_bytes, align);
        const uint32_t slot_idx = push_buffer(slot_bytes, 1);
        plan.experts[ei].buffer_idx = slot_idx;
        plan.experts[ei].ptr_off = 0;
        plan.experts[ei].multi = true;
        plan.experts[ei].slot_buffer_idx = slot_idx;
        plan.experts[ei].buffer_refs.push_back(slot_idx);
        for (const Dsv41ExpertExtent& x : e.extents) {
            const int fdd = fdd_of(x.file_idx);
            const int fdb = fdb_of(x.file_idx);
            const size_t skew = (size_t)(x.file_off % align);
            const uint64_t aligned_off = dsv41_align_down_u64(x.file_off, align);
            const size_t aligned_len = (size_t)dsv41_align_up_u64(skew + x.bytes, align);
            const size_t bounce_bytes = fdd >= 0 ? aligned_len : x.bytes;
            const uint32_t bounce_idx = push_buffer(bounce_bytes, 1);
            plan.experts[ei].buffer_refs.push_back(bounce_idx);
            Dsv41PrefetchPlan::Task t;
            t.direct = fdd >= 0;
            if (fdd >= 0) {
                t.fd = fdd;
                t.fd_buf = fdb;
                t.align = (uint32_t)align;
                t.off = aligned_off;
                t.len = aligned_len;
                t.need = skew + x.bytes;
                t.copy_src_off = skew;
            } else {
                t.fd = fdb;
                t.fd_buf = -1;
                t.align = (uint32_t)align;
                t.off = x.file_off;
                t.len = x.bytes;
                t.need = x.bytes;
                t.copy_src_off = 0;
            }
            t.buffer_idx = bounce_idx;
            t.buffer_off = 0;
            t.run_idx = -1;
            t.expert_idx = ei;
            t.slot_buffer_idx = slot_idx;
            t.copy_dst_off = x.dst_off;
            t.copy_bytes = x.bytes;
            t.file_idx = x.file_idx;
            plan.tasks.push_back(t);
            ++plan.experts[ei].remaining_tasks;
        }
    }

    std::sort(plan.tasks.begin(), plan.tasks.end(), [](const Dsv41PrefetchPlan::Task& a,
                                                       const Dsv41PrefetchPlan::Task& b) {
        if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
        if (a.off != b.off) return a.off < b.off;
        if (a.buffer_idx != b.buffer_idx) return a.buffer_idx < b.buffer_idx;
        return a.buffer_off < b.buffer_off;
    });

    for (const auto& b : plan.buffers) plan.total_buffer_bytes += b.bytes;
    plan.merged_reads = (uint64_t)plan.runs.size() + (uint64_t)multis.size();
    for (const auto& t : plan.tasks)
        plan.actual_read_bytes += (uint64_t)(t.direct ? t.len : t.need);
    return plan;
}

class Dsv41AsyncExpertPrefetcher {
public:
    Dsv41AsyncExpertPrefetcher(std::vector<int> fds_direct, std::vector<int> fds_buffered,
                               Dsv41PrefetchConfig cfg = {})
        : cfg_(cfg),
          fds_direct_(std::move(fds_direct)),
          fds_buffered_(std::move(fds_buffered)),
          executor_(std::max(1, cfg.io_threads), cfg.use_io_uring) {
        dsv41_validate_prefetch_config(cfg_);
        stats_.io_uring = executor_.io_uring_active();
        scheduler_ = std::thread([this] { scheduler_loop(); });
    }
    ~Dsv41AsyncExpertPrefetcher() {
        cancel();
        if (scheduler_.joinable()) scheduler_.join();
    }
    Dsv41AsyncExpertPrefetcher(const Dsv41AsyncExpertPrefetcher&) = delete;
    Dsv41AsyncExpertPrefetcher& operator=(const Dsv41AsyncExpertPrefetcher&) = delete;

    bool io_uring_active() const noexcept { return executor_.io_uring_active(); }

    // Queues a layer's cold experts and returns immediately. Validates descriptors and the staging cap synchronously.
    void prefetch_layer(int layer, const std::vector<Dsv41ColdExpert>& experts) {
        Dsv41PrefetchPlan plan = dsv41_plan_expert_prefetch(cfg_, fds_direct_, fds_buffered_, experts);
        if (plan.total_buffer_bytes > cfg_.max_staging_bytes)
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: layer " + std::to_string(layer) + " needs " +
                                     std::to_string(plan.total_buffer_bytes) + " staging bytes > cap " +
                                     std::to_string(cfg_.max_staging_bytes));
        std::lock_guard<std::mutex> g(m_);
        if (cancelled_ || cancel_flag_.load(std::memory_order_relaxed))
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: cancelled");
        if (layers_.find(layer) != layers_.end())
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: layer " + std::to_string(layer) +
                                     " is already active");
        if ((int)layers_.size() >= cfg_.max_layers)
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: max_layers (" + std::to_string(cfg_.max_layers) +
                                     ") exceeded");
        auto ls = std::make_shared<LayerState>();
        ls->layer = layer;
        ls->plan = std::move(plan);
        ls->ready.assign(experts.size(), 0);
        ls->released.assign(experts.size(), 0);
        ls->raw_ptrs.assign(experts.size(), nullptr);
        ls->run_remaining.resize(ls->plan.runs.size());
        for (size_t i = 0; i < ls->plan.runs.size(); ++i) ls->run_remaining[i] = ls->plan.runs[i].remaining_tasks;
        ls->remaining_tasks.resize(ls->plan.experts.size());
        for (size_t i = 0; i < ls->plan.experts.size(); ++i)
            ls->remaining_tasks[i] = ls->plan.experts[i].remaining_tasks;
        ls->buffer_refs.resize(ls->plan.buffers.size());
        ls->buffer_sizes.resize(ls->plan.buffers.size());
        for (size_t i = 0; i < ls->plan.buffers.size(); ++i) {
            ls->buffer_refs[i] = ls->plan.buffers[i].refs;
            ls->buffer_sizes[i] = ls->plan.buffers[i].bytes;
        }
        ls->single_extent_bytes.assign(experts.size(), 0);
        ls->single_raw_bytes.assign(experts.size(), 0);
        for (size_t i = 0; i < experts.size(); ++i) {
            if (!ls->plan.experts[i].multi) {
                ls->single_extent_bytes[i] = experts[i].extents[0].bytes;
                ls->single_raw_bytes[i] = experts[i].raw_bytes;
            }
        }
        ls->id_to_index.reserve(experts.size() * 2);
        for (size_t i = 0; i < experts.size(); ++i) ls->id_to_index.emplace(experts[i].expert_id, (uint32_t)i);
        layers_.emplace(layer, ls);
        queue_.push_back(ls);
        ++stats_.layers_queued;
        stats_.experts_requested += experts.size();
        stats_.raw_extent_reads += ls->plan.raw_extent_reads;
        stats_.merged_reads += ls->plan.merged_reads;
        stats_.read_tasks += ls->plan.tasks.size();
        stats_.raw_bytes += ls->plan.raw_bytes;
        stats_.actual_read_bytes += ls->plan.actual_read_bytes;
        cv_.notify_all();
    }

    // Zero-copy pointer to the expert's raw buffer; blocks only while that expert is still in flight.
    const uint8_t* take_ready(int layer, int expert_id) {
        std::unique_lock<std::mutex> lk(m_);
        const auto t0 = std::chrono::steady_clock::now();
        auto it = layers_.find(layer);
        if (it == layers_.end())
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: layer " + std::to_string(layer) +
                                     " is not active");
        std::shared_ptr<LayerState> L = it->second;
        auto eit = L->id_to_index.find(expert_id);
        if (eit == L->id_to_index.end())
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: expert " + std::to_string(expert_id) +
                                     " is not part of layer " + std::to_string(layer));
        const uint32_t ei = eit->second;
        cv_.wait(lk, [&] {
            return L->ready[ei] || L->failed || L->cancelled || cancelled_;
        });
        const double waited =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.wait_ms += waited;
        if (cancelled_ || L->cancelled)
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: cancelled");
        if (L->failed)
            throw std::runtime_error(L->error.empty() ? "Dsv41AsyncExpertPrefetcher: I/O failed" : L->error);
        if (L->released[ei])
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: expert " + std::to_string(expert_id) +
                                     " of layer " + std::to_string(layer) + " was released");
        if (L->raw_ptrs[ei] == nullptr)
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: expert " + std::to_string(expert_id) +
                                     " has no buffer");
        return L->raw_ptrs[ei];
    }

    // Frees one expert's staging buffer once the caller is done with the pointer from take_ready.
    void release(int layer, int expert_id) {
        std::lock_guard<std::mutex> g(m_);
        auto it = layers_.find(layer);
        if (it == layers_.end())
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: layer " + std::to_string(layer) +
                                     " is not active");
        LayerState& L = *it->second;
        auto eit = L.id_to_index.find(expert_id);
        if (eit == L.id_to_index.end())
            throw std::runtime_error("Dsv41AsyncExpertPrefetcher: expert " + std::to_string(expert_id) +
                                     " is not part of layer " + std::to_string(layer));
        const uint32_t ei = eit->second;
        if (L.released[ei]) return;
        if (!L.ready[ei] && !L.failed && !L.cancelled)
            throw std::logic_error("Dsv41AsyncExpertPrefetcher: release before take_ready for expert " +
                                   std::to_string(expert_id));
        L.released[ei] = 1;
        L.raw_ptrs[ei] = nullptr;
        for (uint32_t bi : L.plan.experts[ei].buffer_refs) {
            if (bi >= L.buffer_refs.size()) continue;
            if (L.buffer_refs[bi] > 0) --L.buffer_refs[bi];
            if (L.buffer_refs[bi] == 0 && L.buffers[bi].ptr != nullptr) {
                const size_t sz = L.buffer_sizes[bi];
                if (budget_used_ >= sz) budget_used_ -= sz;
                else budget_used_ = 0;
                if (L.budget_charged >= sz) L.budget_charged -= sz;
                else L.budget_charged = 0;
                free_staging(L.buffers[bi].ptr, L.buffers[bi].bytes);
                L.buffers[bi].ptr = nullptr;
            }
        }
        cv_.notify_all();
    }

    // Frees all staging buffers of a layer and removes it (idempotent). Waits for an in-flight read of that layer.
    void release_layer(int layer) {
        std::shared_ptr<LayerState> L;
        {
            std::unique_lock<std::mutex> lk(m_);
            auto it = layers_.find(layer);
            if (it == layers_.end()) return;
            L = it->second;
            if (L->processing) {
                L->cancelled = true;
                L->abort_flag.store(true, std::memory_order_release);
                cv_.notify_all();
                cv_.wait(lk, [&] { return !L->processing || scheduler_exited_; });
            }
            L->cancelled = true;
            L->abort_flag.store(true, std::memory_order_release);
            free_layer_buffers_locked(*L);
            layers_.erase(it);
            for (auto qit = queue_.begin(); qit != queue_.end(); ++qit) {
                if (qit->get() == L.get()) {
                    queue_.erase(qit);
                    break;
                }
            }
        }
        cv_.notify_all();
    }

    // Aborts all queued/in-flight work, unblocks waiters, and frees staging buffers. Idempotent.
    void cancel() {
        {
            std::lock_guard<std::mutex> g(m_);
            cancelled_ = true;
            cancel_flag_.store(true, std::memory_order_release);
            for (auto& kv : layers_) kv.second->abort_flag.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return scheduler_exited_; });
        }
        {
            std::lock_guard<std::mutex> g(m_);
            for (auto& kv : layers_) {
                LayerState& L = *kv.second;
                L.cancelled = true;
                L.abort_flag.store(true, std::memory_order_release);
                free_layer_buffers_locked(L);
            }
            queue_.clear();
        }
        cv_.notify_all();
    }

    // Waits until all queued layers have finished reading (or the scheduler exited after cancel()).
    void drain() {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] {
            if (cancelled_ || scheduler_exited_) return scheduler_exited_;
            return queue_.empty() && !scheduler_busy_;
        });
    }

    bool has_layer(int layer) const {
        std::lock_guard<std::mutex> g(m_);
        return layers_.find(layer) != layers_.end();
    }

    bool has_expert(int layer, int expert_id) const {
        std::lock_guard<std::mutex> g(m_);
        auto it = layers_.find(layer);
        if (it == layers_.end()) return false;
        return it->second->id_to_index.find(expert_id) != it->second->id_to_index.end();
    }

    Dsv41PrefetchStats stats() const {
        std::lock_guard<std::mutex> g(m_);
        return stats_;
    }

private:
    struct LayerState {
        int layer = -1;
        Dsv41PrefetchPlan plan;
        std::unordered_map<int, uint32_t> id_to_index;
        std::vector<uint8_t> ready;
        std::vector<uint8_t> released;
        std::vector<const uint8_t*> raw_ptrs;
        struct StagingBuffer {
            uint8_t* ptr = nullptr;
            size_t bytes = 0;
        };
        std::vector<StagingBuffer> buffers;
        std::vector<uint32_t> buffer_refs;
        std::vector<size_t> buffer_sizes;
        std::vector<uint32_t> run_remaining;
        std::vector<uint32_t> remaining_tasks;
        std::vector<size_t> single_extent_bytes;
        std::vector<size_t> single_raw_bytes;
        size_t budget_charged = 0;
        bool processing = false;
        bool completed = false;
        bool failed = false;
        bool cancelled = false;
        std::atomic<bool> abort_flag{false};
        std::string error;
    };

    uint8_t* alloc_staging(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (cfg_.alloc_host) {
            uint8_t* p = cfg_.alloc_host(bytes, cfg_.align_bytes);
            if (p == nullptr) throw std::bad_alloc();
            if ((reinterpret_cast<uintptr_t>(p) % cfg_.align_bytes) != 0) {
                cfg_.free_host(p, bytes);
                throw std::runtime_error("Dsv41AsyncExpertPrefetcher: staging allocator returned misaligned memory");
            }
            return p;
        }
        void* p = nullptr;
        if (::posix_memalign(&p, cfg_.align_bytes, bytes) != 0) throw std::bad_alloc();
        return static_cast<uint8_t*>(p);
    }

    void free_staging(uint8_t* p, size_t bytes) noexcept {
        if (p == nullptr) return;
        if (cfg_.free_host) cfg_.free_host(p, bytes);
        else std::free(p);
    }

    void free_layer_buffers_locked(LayerState& L) {
        for (size_t i = 0; i < L.buffers.size(); ++i) {
            if (L.buffers[i].ptr != nullptr) {
                const size_t sz = L.buffer_sizes[i];
                if (budget_used_ >= sz) budget_used_ -= sz;
                else budget_used_ = 0;
                if (L.budget_charged >= sz) L.budget_charged -= sz;
                else L.budget_charged = 0;
                free_staging(L.buffers[i].ptr, L.buffers[i].bytes);
                L.buffers[i].ptr = nullptr;
            }
            if (i < L.buffer_refs.size()) L.buffer_refs[i] = 0;
        }
        if (L.budget_charged > 0) {
            if (budget_used_ >= L.budget_charged) budget_used_ -= L.budget_charged;
            else budget_used_ = 0;
            L.budget_charged = 0;
        }
        for (auto& p : L.raw_ptrs) p = nullptr;
    }

    void scheduler_loop() {
        for (;;) {
            std::shared_ptr<LayerState> L;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return cancelled_ || !queue_.empty(); });
                if (cancelled_) break;
                L = queue_.front();
                queue_.pop_front();
                if (L->cancelled || layers_.find(L->layer) == layers_.end()) continue;
                L->processing = true;
                scheduler_busy_ = true;
            }
            process_layer(L);
            {
                std::lock_guard<std::mutex> g(m_);
                L->processing = false;
                scheduler_busy_ = false;
            }
            cv_.notify_all();
        }
        {
            std::lock_guard<std::mutex> g(m_);
            scheduler_busy_ = false;
            scheduler_exited_ = true;
        }
        cv_.notify_all();
    }

    void process_layer(const std::shared_ptr<LayerState>& L) {
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] {
                return cancelled_ || cancel_flag_.load(std::memory_order_relaxed) || L->cancelled ||
                       layers_.find(L->layer) == layers_.end() ||
                       budget_used_ + L->plan.total_buffer_bytes <= cfg_.max_staging_bytes;
            });
            if (cancelled_ || cancel_flag_.load(std::memory_order_relaxed) || L->cancelled ||
                layers_.find(L->layer) == layers_.end()) {
                L->cancelled = true;
                cv_.notify_all();
                return;
            }
            budget_used_ += L->plan.total_buffer_bytes;
            L->budget_charged += L->plan.total_buffer_bytes;
            if (budget_used_ > stats_.staging_bytes_peak) stats_.staging_bytes_peak = budget_used_;
        }
        try {
            L->buffers.resize(L->plan.buffers.size());
            for (size_t i = 0; i < L->plan.buffers.size(); ++i) {
                L->buffers[i].bytes = L->plan.buffers[i].bytes;
                L->buffers[i].ptr = alloc_staging(L->buffers[i].bytes);
            }
            for (size_t ei = 0; ei < L->plan.experts.size(); ++ei) {
                const auto& pe = L->plan.experts[ei];
                if (pe.multi) {
                    uint8_t* slot = L->buffers[pe.buffer_idx].ptr;
                    std::memset(slot, 0, L->buffer_sizes[pe.buffer_idx]);
                }
            }
            for (size_t ei = 0; ei < L->single_extent_bytes.size(); ++ei) {
                const size_t raw = L->single_raw_bytes[ei];
                const size_t disk = L->single_extent_bytes[ei];
                if (raw > disk) {
                    const auto& pe = L->plan.experts[ei];
                    uint8_t* p = L->buffers[pe.buffer_idx].ptr + pe.ptr_off;
                    std::memset(p + disk, 0, raw - disk);
                }
            }
            {
                std::lock_guard<std::mutex> g(m_);
                for (size_t ei = 0; ei < L->plan.experts.size(); ++ei) {
                    const auto& pe = L->plan.experts[ei];
                    L->raw_ptrs[ei] = L->buffers[pe.buffer_idx].ptr + pe.ptr_off;
                }
                if (L->cancelled || layers_.find(L->layer) == layers_.end()) {
                    free_layer_buffers_locked(*L);
                    return;
                }
            }
        } catch (const std::exception& ex) {
            std::lock_guard<std::mutex> g(m_);
            free_layer_buffers_locked(*L);
            L->failed = true;
            L->error = std::string("Dsv41AsyncExpertPrefetcher: staging allocation failed: ") + ex.what();
            cv_.notify_all();
            return;
        }

        std::vector<Dsv41ReadTask> tasks(L->plan.tasks.size());
        for (size_t i = 0; i < tasks.size(); ++i) {
            const auto& pt = L->plan.tasks[i];
            Dsv41ReadTask& t = tasks[i];
            t.fd = pt.fd;
            t.fd_buf = pt.fd_buf;
            t.direct = pt.direct;
            t.align = pt.align;
            t.off = pt.off;
            t.len = pt.len;
            t.need = pt.need;
            t.dst = L->buffers[pt.buffer_idx].ptr + pt.buffer_off;
            t.drop_cache = cfg_.drop_cache;
        }
        auto on_done = [this, L](size_t ti) {
            const auto& pt = L->plan.tasks[ti];
            if (pt.run_idx >= 0) {
                std::lock_guard<std::mutex> g(m_);
                if (L->cancelled || L->failed) return;
                uint32_t& rem = L->run_remaining[(size_t)pt.run_idx];
                if (rem > 0) --rem;
                if (rem == 0) {
                    for (uint32_t ei : L->plan.runs[(size_t)pt.run_idx].experts) {
                        if (!L->ready[ei]) {
                            L->ready[ei] = 1;
                            ++stats_.experts_ready;
                        }
                    }
                    cv_.notify_all();
                }
            } else if (pt.expert_idx != UINT32_MAX) {
                const uint8_t* src = L->buffers[pt.buffer_idx].ptr + pt.copy_src_off;
                uint8_t* dst = L->buffers[pt.slot_buffer_idx].ptr + pt.copy_dst_off;
                if (pt.copy_bytes != 0) std::memcpy(dst, src, pt.copy_bytes);
                std::lock_guard<std::mutex> g(m_);
                if (L->cancelled || L->failed) return;
                uint32_t& rem = L->remaining_tasks[pt.expert_idx];
                if (rem > 0) --rem;
                if (rem == 0 && !L->ready[pt.expert_idx]) {
                    L->ready[pt.expert_idx] = 1;
                    ++stats_.experts_ready;
                    cv_.notify_all();
                }
            }
        };
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        bool was_cancelled = false;
        try {
            executor_.run(tasks, on_done, &L->abort_flag);
            if (cancel_flag_.load(std::memory_order_relaxed) || L->cancelled ||
                L->abort_flag.load(std::memory_order_relaxed))
                was_cancelled = true;
        } catch (const std::exception& ex) {
            err = ex.what();
        }
        const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::lock_guard<std::mutex> g(m_);
        stats_.io_ms += elapsed;
        if (was_cancelled || L->cancelled) {
            L->cancelled = true;
        } else if (!err.empty()) {
            L->failed = true;
            L->error = err;
        } else {
            for (size_t ei = 0; ei < L->ready.size(); ++ei) {
                if (!L->ready[ei]) {
                    L->ready[ei] = 1;
                    ++stats_.experts_ready;
                }
            }
            L->completed = true;
            ++stats_.layers_completed;
        }
        cv_.notify_all();
    }

    Dsv41PrefetchConfig cfg_;
    std::vector<int> fds_direct_;
    std::vector<int> fds_buffered_;
    Dsv41IoExecutor executor_;
    mutable std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<LayerState>> queue_;
    std::unordered_map<int, std::shared_ptr<LayerState>> layers_;
    std::atomic<bool> cancel_flag_{false};
    bool cancelled_ = false;
    bool scheduler_busy_ = false;
    bool scheduler_exited_ = false;
    size_t budget_used_ = 0;
    Dsv41PrefetchStats stats_;
    std::thread scheduler_;
};

}  // namespace xe2
