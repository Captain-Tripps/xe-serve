// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the DeepSeek-V4.1 coalesced Engram I/O and async cross-layer expert prefetcher.
//  C1  split FP8 (payload + scale) and combined LM4 coalescing: bit-exact scatter, dedup, out-of-order rows,
//      telemetry, plan ordering, buffered and O_DIRECT (when the filesystem allows it), 512-byte alignment
//  C2  merge boundaries: max_merge_gap, max_span_bytes, dedup, out-of-order mapping, split vs combined streams
//  C3  realistic 49K-token Zipfian Engram trace: measured IOPS/byte reduction and sorted extent order
//  P1  async expert prefetcher: bit-exact single-extent and multi-extent raw buffers, zero-copy take_ready,
//      double-buffered layer lookahead, release/release_layer, plan merging and ascending file-offset task order
//  P2  validation failures, async I/O error propagation, staging byte cap and budget backpressure
//  P3  cancel()/drain()/destructor safety under concurrency and early teardown

#include "../src/dsv41_engram_coalesce.hpp"
#include "../src/dsv41_async_expert_prefetch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else {                                                                                                    \
            ++g_fail;                                                                                             \
            std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond);                                       \
            std::printf(__VA_ARGS__);                                                                             \
            std::printf("\n");                                                                                    \
        }                                                                                                         \
    } while (0)

struct FdPair {
    int direct = -1;
    int buffered = -1;
    FdPair() = default;
    FdPair(const FdPair&) = delete;
    FdPair& operator=(const FdPair&) = delete;
    FdPair(FdPair&& o) noexcept : direct(o.direct), buffered(o.buffered) {
        o.direct = -1;
        o.buffered = -1;
    }
    FdPair& operator=(FdPair&& o) noexcept {
        if (this != &o) {
            close_all();
            direct = o.direct;
            buffered = o.buffered;
            o.direct = -1;
            o.buffered = -1;
        }
        return *this;
    }
    ~FdPair() { close_all(); }
    void close_all() noexcept {
        if (direct >= 0) ::close(direct);
        if (buffered >= 0) ::close(buffered);
        direct = -1;
        buffered = -1;
    }
};

static FdPair open_pair(const fs::path& p) {
    FdPair f;
    f.buffered = ::open(p.c_str(), O_RDONLY);
    if (f.buffered < 0) throw std::runtime_error("test: cannot open " + p.string());
    f.direct = ::open(p.c_str(), O_RDONLY | O_DIRECT);
    return f;
}

static void write_bytes(const fs::path& p, const std::vector<uint8_t>& data) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("test: cannot write " + p.string());
    if (!data.empty()) ofs.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)data.size());
    ofs.close();
    if (!ofs) throw std::runtime_error("test: short write " + p.string());
}

static std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = (uint8_t)(((i * 131u) + (i >> 7) * 29u + seed * 17u + 0x5Au) & 0xFFu);
    return v;
}

static uint64_t span4k(uint64_t start, uint64_t len) {
    if (len == 0) return 0;
    return dsv41_align_up_u64(start + len, 4096) - dsv41_align_down_u64(start, 4096);
}

// ------------------------------------------------------------------------------------------------------------------
// C1: coalescer parity
// ------------------------------------------------------------------------------------------------------------------

static void test_coalesce_split_fp8(const fs::path& root) {
    const uint64_t rows = 4096;
    const uint32_t rb = 256, sb = 8;
    auto w = pattern((size_t)rows * rb, 11);
    auto s = pattern((size_t)rows * sb, 23);
    const fs::path wp = root / "c1_w.bin", sp = root / "c1_s.bin";
    write_bytes(wp, w);
    write_bytes(sp, s);
    FdPair wf = open_pair(wp), sf = open_pair(sp);
    std::printf("[C1] split FP8: O_DIRECT %s\n", (wf.direct >= 0 && sf.direct >= 0) ? "available" : "unavailable (buffered fallback)");

    std::mt19937 rng(20261216u);
    const size_t n = 20000;
    std::vector<int64_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = (int64_t)(rng() % rows);
    for (size_t i = 0; i < 100; ++i) ids[i] = (int64_t)((i * 37) % rows);   // duplicates
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<uint8_t> exp_c(n * rb), exp_s(n * sb);
    for (size_t i = 0; i < n; ++i) {
        const size_t r = (size_t)ids[i];
        std::memcpy(exp_c.data() + i * rb, w.data() + r * rb, rb);
        std::memcpy(exp_s.data() + i * sb, s.data() + r * sb, sb);
    }

    Dsv41EngramGeometry g;
    g.file_offset = 0;
    g.row_bytes = rb;
    g.scale_bytes = sb;
    g.split_scale = true;
    g.scale_file_offset = 0;
    g.align_bytes = 4096;
    g.max_merge_gap = 32u << 10;
    g.max_span_bytes = 1u << 20;
    g.num_rows = rows;

    const Dsv41EngramPlan plan = dsv41_plan_engram_fetch(g, ids.data(), n);
    CHECK(plan.unique_rows.size() > 0 && plan.unique_rows.size() <= rows, "unique rows %zu", plan.unique_rows.size());
    CHECK(std::is_sorted(plan.unique_rows.begin(), plan.unique_rows.end()), "unique rows not ascending");
    for (size_t i = 0; i < n; ++i)
        CHECK(plan.unique_rows[plan.unique_index[i]] == ids[i], "unique_index mismatch at %zu", i);
    for (const auto& e : plan.payload.extents) {
        CHECK(e.io_start % 4096 == 0 && e.io_len % 4096 == 0, "payload extent not aligned");
        CHECK(e.io_start <= e.start && e.end <= e.io_start + e.io_len, "payload extent does not cover rows");
    }
    for (const auto& e : plan.scale.extents) {
        CHECK(e.io_start % 4096 == 0 && e.io_len % 4096 == 0, "scale extent not aligned");
        CHECK(e.io_start <= e.start && e.end <= e.io_start + e.io_len, "scale extent does not cover rows");
    }
    CHECK(plan.raw_io_ops == (uint64_t)n * 2, "raw_io_ops %llu", (unsigned long long)plan.raw_io_ops);
    CHECK(plan.raw_bytes_at_4k == (uint64_t)n * 8192, "raw_bytes_at_4k %llu", (unsigned long long)plan.raw_bytes_at_4k);
    CHECK(plan.merged_reads < plan.raw_io_ops, "coalescing did not reduce reads");
    std::vector<uint64_t> uids(ids.begin(), ids.end());
    const Dsv41EngramPlan uplan = dsv41_plan_engram_fetch(g, uids.data(), n);
    CHECK(uplan.unique_rows == plan.unique_rows && uplan.merged_reads == plan.merged_reads &&
              uplan.raw_bytes_at_4k == plan.raw_bytes_at_4k,
          "uint64 row-id overload differs");

    for (int mode = 0; mode < 2; ++mode) {
        const bool use_uring = mode != 0;
        Dsv41EngramCoalescer co(g, /*threads=*/4, use_uring);
        const bool direct = wf.direct >= 0 && sf.direct >= 0;
        std::vector<uint8_t> c(n * rb, 0xEE), sc(n * sb, 0xEE);
        const Dsv41EngramIoStats st = co.fetch(
            ids.data(), n,
            direct ? wf.direct : wf.buffered, wf.buffered, direct,
            direct ? sf.direct : sf.buffered, sf.buffered, direct,
            c.data(), sc.data());
        CHECK(c == exp_c, "split codes mismatch (mode=%d direct=%d)", mode, (int)direct);
        CHECK(sc == exp_s, "split scales mismatch (mode=%d direct=%d)", mode, (int)direct);
        CHECK(st.raw_rows == n && st.unique_rows == plan.unique_rows.size(), "stats rows mismatch");
        CHECK(st.merged_reads == plan.merged_reads, "stats merged_reads mismatch");
        CHECK(st.iops_reduction_x > 1.0, "iops reduction %.2f", st.iops_reduction_x);
        CHECK(st.byte_reduction_x > 1.0, "byte reduction %.2f", st.byte_reduction_x);
        CHECK(st.raw_bytes_at_4k == plan.raw_bytes_at_4k && st.actual_bytes_read == plan.actual_bytes,
              "stats byte mismatch");
        CHECK(st.useful_bytes == (uint64_t)plan.unique_rows.size() * (rb + sb), "useful bytes %llu",
              (unsigned long long)st.useful_bytes);
        CHECK(std::fabs(st.amplification_x - (double)st.actual_bytes_read / (double)st.useful_bytes) < 1e-9,
              "amplification %.4f", st.amplification_x);
        CHECK(st.io_uring == co.io_uring_active(), "stats backend");
        // Both streams fit one batch here (<= 64 extents, <= 16 MiB): a fetch that drained the payload stream before
        // it started the scale stream would need two.
        CHECK(plan.merged_reads <= 64 && plan.actual_bytes <= (16u << 20), "fixture no longer fits one batch");
        CHECK(!plan.payload.extents.empty() && !plan.scale.extents.empty(), "fixture needs both streams");
        CHECK(st.read_batches == 1, "payload and scale extents must share a batch (%llu batches)",
              (unsigned long long)st.read_batches);
        if (mode == 1)
            std::printf("  [C1] split fetch uring=%d direct=%d: raw=%llu unique=%llu reads=%llu "
                        "iops=%.1fx bytes=%llu->%llu (%.1fx) read=%.2fms scatter=%.2fms\n",
                        (int)co.io_uring_active(), (int)direct, (unsigned long long)st.raw_rows,
                        (unsigned long long)st.unique_rows, (unsigned long long)st.merged_reads,
                        st.iops_reduction_x, (unsigned long long)st.raw_bytes_at_4k,
                        (unsigned long long)st.actual_bytes_read, st.byte_reduction_x, st.read_ms, st.scatter_ms);
    }

    // 512-byte aligned fallback path.
    Dsv41EngramGeometry g512 = g;
    g512.align_bytes = 512;
    g512.max_span_bytes = 64u << 10;
    const Dsv41EngramPlan p512 = dsv41_plan_engram_fetch(g512, ids.data(), n);
    for (const auto& e : p512.payload.extents)
        CHECK(e.io_start % 512 == 0 && e.io_len % 512 == 0, "512 payload alignment");
    for (const auto& e : p512.scale.extents)
        CHECK(e.io_start % 512 == 0 && e.io_len % 512 == 0, "512 scale alignment");
    Dsv41EngramCoalescer co512(g512, 3, false);
    std::vector<uint8_t> c512(n * rb), s512(n * sb);
    co512.fetch(uids.data(), n, wf.buffered, -1, false, sf.buffered, -1, false, c512.data(), s512.data());
    CHECK(c512 == exp_c && s512 == exp_s, "512-byte alignment fetch mismatch");

    // Empty batch.
    Dsv41EngramIoStats empty = co512.fetch(static_cast<const int64_t*>(nullptr), 0, wf.buffered, -1, false,
                                           sf.buffered, -1, false, nullptr, nullptr);
    CHECK(empty.raw_rows == 0 && empty.merged_reads == 0, "empty batch stats");

    // Out-of-range / null rows fail closed.
    auto throws = [](auto&& fn) {
        try { fn(); } catch (const std::exception&) { return true; } catch (...) { return false; }
        return false;
    };
    int64_t bad_row = (int64_t)rows;
    CHECK(throws([&] { dsv41_plan_engram_fetch(g, &bad_row, 1); }), "row >= num_rows must throw");
    int64_t neg_row = -1;
    CHECK(throws([&] { dsv41_plan_engram_fetch(g, &neg_row, 1); }), "negative row must throw");
    CHECK(throws([&] { dsv41_plan_engram_fetch(g, static_cast<const int64_t*>(nullptr), 1); }),
          "null rows must throw");
    Dsv41EngramGeometry bad_align = g;
    bad_align.align_bytes = 1000;
    CHECK(throws([&] { dsv41_plan_engram_fetch(bad_align, ids.data(), n); }), "non-power-of-two align must throw");
    Dsv41EngramGeometry bad_geom = g;
    bad_geom.row_bytes = 0;
    CHECK(throws([&] { dsv41_plan_engram_fetch(bad_geom, ids.data(), n); }), "row_bytes = 0 must throw");
}

static void test_coalesce_combined_lm4(const fs::path& root) {
    const uint64_t rows = 1024;
    const uint32_t rb = 128, sb = 8, stride = 136;
    const uint64_t base = 4096;
    auto payload = pattern((size_t)rows * rb, 31);
    auto scales = pattern((size_t)rows * sb, 47);
    std::vector<uint8_t> file(base + (size_t)rows * stride, 0);
    for (uint64_t r = 0; r < rows; ++r) {
        std::memcpy(file.data() + base + r * stride, payload.data() + r * rb, rb);
        std::memcpy(file.data() + base + r * stride + rb, scales.data() + r * sb, sb);
    }
    const fs::path p = root / "c1_lm4.bin";
    write_bytes(p, file);
    FdPair f = open_pair(p);

    std::mt19937 rng(998877u);
    const size_t n = 5000;
    std::vector<int64_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = (int64_t)(rng() % rows);
    for (size_t i = 0; i < 64; ++i) ids[i] = (int64_t)((i * 11) % rows);
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<uint8_t> exp_c(n * rb), exp_s(n * sb);
    uint64_t exp_raw4k = 0;
    for (size_t i = 0; i < n; ++i) {
        const size_t r = (size_t)ids[i];
        std::memcpy(exp_c.data() + i * rb, payload.data() + r * rb, rb);
        std::memcpy(exp_s.data() + i * sb, scales.data() + r * sb, sb);
        exp_raw4k += span4k(base + r * stride, stride);
    }

    Dsv41EngramGeometry g;
    g.file_offset = base;
    g.row_bytes = rb;
    g.scale_bytes = sb;
    g.split_scale = false;
    g.row_stride = 0;
    g.align_bytes = 4096;
    g.max_merge_gap = 32u << 10;
    g.max_span_bytes = 1u << 20;
    g.num_rows = rows;

    Dsv41EngramCoalescer co(g, 4, false);
    const bool direct = f.direct >= 0;
    std::vector<uint8_t> c(n * rb, 0xEE), sc(n * sb, 0xEE);
    const Dsv41EngramIoStats st = co.fetch_combined(
        ids.data(), n, direct ? f.direct : f.buffered, f.buffered, direct, c.data(), sc.data());
    CHECK(c == exp_c, "LM4 codes mismatch");
    CHECK(sc == exp_s, "LM4 scales mismatch");
    CHECK(st.raw_io_ops == n, "LM4 raw_io_ops %llu", (unsigned long long)st.raw_io_ops);
    CHECK(st.raw_bytes_at_4k == exp_raw4k, "LM4 raw_bytes_at_4k %llu vs %llu",
          (unsigned long long)st.raw_bytes_at_4k, (unsigned long long)exp_raw4k);
    CHECK(st.actual_bytes_read <= st.raw_bytes_at_4k, "LM4 actual bytes");
    std::printf("[C1] combined LM4: raw=%llu unique=%llu reads=%llu iops=%.1fx bytes=%llu->%llu (%.1fx)\n",
                (unsigned long long)st.raw_rows, (unsigned long long)st.unique_rows,
                (unsigned long long)st.merged_reads, st.iops_reduction_x,
                (unsigned long long)st.raw_bytes_at_4k, (unsigned long long)st.actual_bytes_read,
                st.byte_reduction_x);
}

// ------------------------------------------------------------------------------------------------------------------
// C2: merge boundaries
// ------------------------------------------------------------------------------------------------------------------

static void test_coalesce_boundaries() {
    Dsv41EngramGeometry g;
    g.file_offset = 0;
    g.row_bytes = 100;
    g.scale_bytes = 0;
    g.split_scale = false;
    g.row_stride = 0;
    g.align_bytes = 4096;
    g.max_merge_gap = 4000;
    g.max_span_bytes = 1u << 20;
    g.num_rows = 1000;

    // Row 0 ends at 100, row 41 starts at 4100: gap == 4000 -> merge at the exact boundary.
    int64_t r0[2] = {0, 41};
    Dsv41EngramPlan p = dsv41_plan_engram_fetch(g, r0, 2);
    CHECK(p.payload.extents.size() == 1 && p.payload.extents[0].count == 2, "gap == max_merge_gap must merge");
    g.max_merge_gap = 3999;
    p = dsv41_plan_engram_fetch(g, r0, 2);
    CHECK(p.payload.extents.size() == 2, "gap > max_merge_gap must split");
    g.max_merge_gap = 4000;

    // max_span_bytes boundary: merged aligned span is 8192.
    g.max_span_bytes = 8192;
    p = dsv41_plan_engram_fetch(g, r0, 2);
    CHECK(p.payload.extents.size() == 1, "span == max_span_bytes must merge");
    g.max_span_bytes = 4096;
    p = dsv41_plan_engram_fetch(g, r0, 2);
    CHECK(p.payload.extents.size() == 2, "span > max_span_bytes must split");
    g.max_span_bytes = 1u << 20;

    // Dedup and caller-order mapping.
    int64_t dup[7] = {10, 2, 10, 0, 2, 10, 41};
    p = dsv41_plan_engram_fetch(g, dup, 7);
    CHECK(p.unique_rows == std::vector<int64_t>({0, 2, 10, 41}), "unique rows");
    CHECK(p.raw_rows == 7 && p.unique_rows.size() == 4, "dedup counts");
    for (size_t i = 0; i < 7; ++i) CHECK(p.unique_rows[p.unique_index[i]] == dup[i], "dup mapping %zu", i);
    for (size_t u = 0; u < p.unique_rows.size(); ++u) {
        for (uint32_t k = p.occurrence_begin[u]; k < p.occurrence_begin[u + 1]; ++k)
            CHECK(dup[p.occurrence_pos[k]] == p.unique_rows[u], "occurrence mapping");
    }
    // Duplicates only need one read.
    int64_t all_same[5] = {7, 7, 7, 7, 7};
    p = dsv41_plan_engram_fetch(g, all_same, 5);
    CHECK(p.merged_reads == 1 && p.unique_rows.size() == 1, "duplicate rows must coalesce to one read");
    CHECK(p.raw_io_ops == 5 && p.raw_bytes_at_4k == 5u * 4096u, "duplicate baseline bytes");

    // Split streams count both payload and scale extents.
    Dsv41EngramGeometry gs = g;
    gs.split_scale = true;
    gs.scale_bytes = 8;
    gs.row_bytes = 256;
    gs.num_rows = 1000;
    int64_t sr[4] = {0, 1, 2, 3};
    Dsv41EngramPlan ps = dsv41_plan_engram_fetch(gs, sr, 4);
    CHECK(ps.payload.extents.size() == 1 && ps.scale.extents.size() == 1, "split streams should each merge");
    CHECK(ps.merged_reads == 2, "split merged_reads %llu", (unsigned long long)ps.merged_reads);
    CHECK(ps.raw_io_ops == 8, "split raw_io_ops %llu", (unsigned long long)ps.raw_io_ops);
    // Scale rows are contiguous 8-byte rows; a 1 MiB span cap should still merge rows 0..3.
    CHECK(ps.scale.extents[0].io_start == 0 && ps.scale.extents[0].io_len == 4096, "scale extent");
}

// ------------------------------------------------------------------------------------------------------------------
// C3: realistic 49K-token Zipfian trace
// ------------------------------------------------------------------------------------------------------------------

static void test_coalesce_zipf_trace(const fs::path& root) {
    const uint64_t rows = 262144;   // 64 MiB payload + 2 MiB scales
    const uint32_t rb = 256, sb = 8;
    const fs::path wp = root / "zipf_w.bin", sp = root / "zipf_s.bin";
    auto make_sparse = [](const fs::path& p, uint64_t bytes) {
        const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) throw std::runtime_error("test: cannot create sparse " + p.string());
        if (::ftruncate(fd, (off_t)bytes) != 0) {
            ::close(fd);
            throw std::runtime_error("test: ftruncate " + p.string());
        }
        ::close(fd);
    };
    make_sparse(wp, rows * rb);
    make_sparse(sp, rows * sb);
    FdPair wf = open_pair(wp), sf = open_pair(sp);

    const size_t tokens = 49 * 1024;
    const int hashes = 24;
    const size_t n = tokens * (size_t)hashes;
    std::vector<double> weights((size_t)rows);
    for (uint64_t i = 0; i < rows; ++i) weights[(size_t)i] = 1.0 / std::pow((double)i + 1.0, 1.1);
    std::discrete_distribution<int> zipf(weights.begin(), weights.end());

    Dsv41EngramGeometry g;
    g.file_offset = 0;
    g.row_bytes = rb;
    g.scale_bytes = sb;
    g.split_scale = true;
    g.scale_file_offset = 0;
    g.align_bytes = 4096;
    g.max_merge_gap = 32u << 10;
    g.max_span_bytes = 1u << 20;
    g.num_rows = rows;
    Dsv41EngramCoalescer co(g, 4, true);
    const bool direct = wf.direct >= 0 && sf.direct >= 0;

    std::vector<uint8_t> codes(n * rb), scales(n * sb);
    std::printf("[C3] 49K-token Zipf Engram trace (24 hashes/layer, 262144-row table, uring=%d direct=%d):\n",
                (int)co.io_uring_active(), (int)direct);
    uint64_t total_raw_ops = 0, total_reads = 0, total_raw_bytes = 0, total_actual = 0;
    for (int layer = 0; layer < 2; ++layer) {
        std::mt19937 rng(0xC0FFEEu + (uint32_t)layer * 7919u);
        std::vector<int64_t> ids(n);
        for (size_t i = 0; i < n; ++i) ids[i] = (int64_t)zipf(rng);
        if (layer == 0) {
            const Dsv41EngramPlan plan = dsv41_plan_engram_fetch(g, ids.data(), n);
            bool sorted = true;
            for (size_t i = 1; i < plan.payload.extents.size(); ++i)
                sorted = sorted && plan.payload.extents[i - 1].io_start <= plan.payload.extents[i].io_start;
            for (size_t i = 1; i < plan.scale.extents.size(); ++i)
                sorted = sorted && plan.scale.extents[i - 1].io_start <= plan.scale.extents[i].io_start;
            CHECK(sorted, "Zipf extents not ascending");
            CHECK(plan.merged_reads < plan.raw_io_ops / 10, "Zipf coalescing reduction too small");
            std::printf("  [C3] layer %d plan: raw_rows=%llu unique=%llu reads=%llu iops=%.1fx "
                        "bytes=%llu->%llu (%.1fx) sorted=%d\n",
                        layer, (unsigned long long)plan.raw_rows, (unsigned long long)plan.unique_rows.size(),
                        (unsigned long long)plan.merged_reads,
                        plan.merged_reads ? (double)plan.raw_io_ops / (double)plan.merged_reads : 0.0,
                        (unsigned long long)plan.raw_bytes_at_4k, (unsigned long long)plan.actual_bytes,
                        plan.actual_bytes ? (double)plan.raw_bytes_at_4k / (double)plan.actual_bytes : 0.0,
                        (int)sorted);
        }
        const Dsv41EngramIoStats st = co.fetch(
            ids.data(), n,
            direct ? wf.direct : wf.buffered, wf.buffered, direct,
            direct ? sf.direct : sf.buffered, sf.buffered, direct,
            codes.data(), scales.data());
        total_raw_ops += st.raw_io_ops;
        total_reads += st.merged_reads;
        total_raw_bytes += st.raw_bytes_at_4k;
        total_actual += st.actual_bytes_read;
        CHECK(st.merged_reads > 0 && st.actual_bytes_read > 0, "Zipf fetch stats");
        std::printf("  [C3] layer %d fetch: raw=%llu unique=%llu reads=%llu iops=%.1fx bytes=%llu->%llu (%.1fx) "
                    "read=%.1fms scatter=%.1fms\n",
                    layer, (unsigned long long)st.raw_rows, (unsigned long long)st.unique_rows,
                    (unsigned long long)st.merged_reads, st.iops_reduction_x,
                    (unsigned long long)st.raw_bytes_at_4k, (unsigned long long)st.actual_bytes_read,
                    st.byte_reduction_x, st.read_ms, st.scatter_ms);
    }
    const double iops = total_reads ? (double)total_raw_ops / (double)total_reads : 0.0;
    const double bytes = total_actual ? (double)total_raw_bytes / (double)total_actual : 0.0;
    std::printf("  [C3] both layers: raw_ops=%llu merged_reads=%llu -> %.1fx IOPS reduction, "
                "%.1fx byte reduction\n",
                (unsigned long long)total_raw_ops, (unsigned long long)total_reads, iops, bytes);
    CHECK(iops > 10.0, "Zipf IOPS reduction %.2fx", iops);
    CHECK(bytes > 1.0, "Zipf byte reduction %.2fx", bytes);
}

// ------------------------------------------------------------------------------------------------------------------
// P1: async prefetcher
// ------------------------------------------------------------------------------------------------------------------

struct PrefetchFixture {
    std::vector<uint8_t> shard0, shard1;
    fs::path p0, p1;
    FdPair f0, f1;
    std::vector<Dsv41ColdExpert> layer0, layer1;
};

static std::vector<uint8_t> expected_raw(const Dsv41ColdExpert& e, const std::vector<uint8_t>& s0,
                                         const std::vector<uint8_t>& s1) {
    std::vector<uint8_t> out(e.raw_bytes, 0);
    for (const auto& x : e.extents) {
        const auto& src = x.file_idx == 0 ? s0 : s1;
        if (x.file_off + x.bytes > src.size())
            throw std::runtime_error("test fixture: extent out of shard range");
        std::memcpy(out.data() + x.dst_off, src.data() + x.file_off, x.bytes);
    }
    return out;
}

static PrefetchFixture make_prefetch_fixture(const fs::path& root) {
    PrefetchFixture fx;
    fx.shard0 = pattern(8u << 20, 5);
    fx.shard1 = pattern(4u << 20, 9);
    fx.p0 = root / "shard0.bin";
    fx.p1 = root / "shard1.bin";
    write_bytes(fx.p0, fx.shard0);
    write_bytes(fx.p1, fx.shard1);
    fx.f0 = open_pair(fx.p0);
    fx.f1 = open_pair(fx.p1);

    // Layer 0: 8 adjacent single-extent experts (merge into one run), 4 separated single experts (separate runs),
    // 2 multi-part experts, and 1 single expert with trailing padding.
    for (int e = 0; e < 8; ++e) {
        Dsv41ColdExpert x;
        x.expert_id = e;
        x.raw_bytes = 0x2000;
        x.extents.push_back({0, 0x1000 + (uint64_t)e * 0x2000, 0x2000, 0});
        fx.layer0.push_back(x);
    }
    for (int e = 0; e < 4; ++e) {
        Dsv41ColdExpert x;
        x.expert_id = 8 + e;
        x.raw_bytes = 0x4000;
        x.extents.push_back({0, 0x20000 + (uint64_t)e * 0x20000, 0x4000, 0});
        fx.layer0.push_back(x);
    }
    for (int e = 0; e < 2; ++e) {
        Dsv41ColdExpert x;
        x.expert_id = 12 + e;
        x.raw_bytes = 8192;
        x.extents.push_back({(uint32_t)(e & 1), 0x30011 + (uint64_t)e * 0x1000, 1000, 0});
        x.extents.push_back({(uint32_t)((e + 1) & 1), 0x40103 + (uint64_t)e * 0x800, 2000, 1024});
        x.extents.push_back({0, 0x12345 + (uint64_t)e * 0x400, 3000, 3072});
        fx.layer0.push_back(x);
    }
    {
        Dsv41ColdExpert x;
        x.expert_id = 14;
        x.raw_bytes = 0x3000 + 32;
        x.extents.push_back({1, 0x5000, 0x3000, 0});
        fx.layer0.push_back(x);
    }

    // Layer 1: 6 adjacent single experts in shard1, 1 multi-part expert.
    for (int e = 0; e < 6; ++e) {
        Dsv41ColdExpert x;
        x.expert_id = 100 + e;
        x.raw_bytes = 0x1000;
        x.extents.push_back({1, 0x80000 + (uint64_t)e * 0x1000, 0x1000, 0});
        fx.layer1.push_back(x);
    }
    {
        Dsv41ColdExpert x;
        x.expert_id = 106;
        x.raw_bytes = 3072;
        x.extents.push_back({0, 0x70000, 512, 0});
        x.extents.push_back({1, 0x90000, 1024, 512});
        x.extents.push_back({0, 0x71001, 1024, 2048});
        fx.layer1.push_back(x);
    }
    return fx;
}

static void test_prefetch_plan_and_basic(PrefetchFixture& fx) {
    std::vector<int> fdd = {fx.f0.direct, fx.f1.direct};
    std::vector<int> fdb = {fx.f0.buffered, fx.f1.buffered};
    Dsv41PrefetchConfig cfg;
    cfg.io_threads = 4;
    cfg.max_staging_bytes = 64u << 20;
    cfg.align_bytes = 4096;
    cfg.max_merge_gap = 64u << 10;
    cfg.max_span_bytes = 16u << 20;
    cfg.max_single_read_bytes = 4u << 20;
    cfg.max_layers = 2;

    const Dsv41PrefetchPlan plan = dsv41_plan_expert_prefetch(cfg, fdd, fdb, fx.layer0);
    CHECK(plan.experts.size() == fx.layer0.size(), "plan experts size");
    // Experts 0..7 merge with expert 8 (gap 0xF000 <= 64 KiB), experts 9..11 stay separate, and expert 14 is a
    // separate shard-1 run: 5 runs + 2 multi-part experts = 7 merged reads from 19 raw extents.
    CHECK(plan.runs.size() == 5, "layer0 runs %zu (expected 5)", plan.runs.size());
    CHECK(plan.merged_reads == 7, "layer0 merged_reads %llu (expected 7)", (unsigned long long)plan.merged_reads);
    CHECK(plan.raw_extent_reads == 19, "layer0 raw_extent_reads %llu", (unsigned long long)plan.raw_extent_reads);
    CHECK(plan.tasks.size() >= plan.merged_reads, "tasks");
    bool asc = true;
    for (size_t i = 1; i < plan.tasks.size(); ++i) {
        const auto& a = plan.tasks[i - 1];
        const auto& b = plan.tasks[i];
        if (a.file_idx > b.file_idx) asc = false;
        if (a.file_idx == b.file_idx && a.off > b.off) asc = false;
    }
    CHECK(asc, "plan tasks not ascending by (file_idx, off)");
    std::printf("[P1] prefetch plan: raw_extents=%llu -> merged_reads=%llu -> tasks=%zu (ascending=%d)\n",
                (unsigned long long)plan.raw_extent_reads, (unsigned long long)plan.merged_reads,
                plan.tasks.size(), (int)asc);

    for (int mode = 0; mode < 2; ++mode) {
        cfg.use_io_uring = mode != 0;
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        pf.prefetch_layer(1, fx.layer1);
        CHECK(pf.has_layer(0) && pf.has_layer(1), "layers not active");
        pf.drain();

        // Take experts in a shuffled order and check bit-exact raw buffers and zero-copy identity.
        std::vector<int> order(fx.layer0.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(4242u + (uint32_t)mode);
        std::shuffle(order.begin(), order.end(), rng);
        for (int idx : order) {
            const auto& e = fx.layer0[(size_t)idx];
            const auto exp = expected_raw(e, fx.shard0, fx.shard1);
            const uint8_t* p = pf.take_ready(0, e.expert_id);
            CHECK(p != nullptr, "null ready pointer");
            CHECK(std::memcmp(p, exp.data(), exp.size()) == 0, "layer0 expert %d raw mismatch", e.expert_id);
            CHECK(pf.take_ready(0, e.expert_id) == p, "take_ready must return the same zero-copy pointer");
            pf.release(0, e.expert_id);
        }
        pf.release_layer(0);
        for (const auto& e : fx.layer1) {
            const auto exp = expected_raw(e, fx.shard0, fx.shard1);
            const uint8_t* p = pf.take_ready(1, e.expert_id);
            CHECK(std::memcmp(p, exp.data(), exp.size()) == 0, "layer1 expert %d raw mismatch", e.expert_id);
        }
        pf.release_layer(1);
        CHECK(!pf.has_layer(0) && !pf.has_layer(1), "released layers still active");
        const Dsv41PrefetchStats st = pf.stats();
        CHECK(st.layers_queued == 2 && st.layers_completed == 2, "prefetch layer stats");
        CHECK(st.experts_requested == fx.layer0.size() + fx.layer1.size(), "experts_requested");
        CHECK(st.experts_ready == fx.layer0.size() + fx.layer1.size(), "experts_ready");
        CHECK(st.staging_bytes_peak <= cfg.max_staging_bytes, "staging peak %llu > cap",
              (unsigned long long)st.staging_bytes_peak);
        std::printf("  [P1] uring=%d direct=%d: layers=%llu experts=%llu io=%.2fms wait=%.2fms peak=%llu B\n",
                    (int)pf.io_uring_active(), (int)(fx.f0.direct >= 0 && fx.f1.direct >= 0),
                    (unsigned long long)st.layers_completed, (unsigned long long)st.experts_ready, st.io_ms,
                    st.wait_ms, (unsigned long long)st.staging_bytes_peak);
    }

    // Blocking take_ready immediately after prefetch_layer (no drain).
    {
        cfg.use_io_uring = false;
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        const auto& last = fx.layer0.back();
        const auto exp = expected_raw(last, fx.shard0, fx.shard1);
        const uint8_t* p = pf.take_ready(0, last.expert_id);
        CHECK(std::memcmp(p, exp.data(), exp.size()) == 0, "blocking take_ready mismatch");
        pf.release_layer(0);
    }

    // Buffered-only descriptors (no O_DIRECT fds).
    {
        std::vector<int> no_direct(fdd.size(), -1);
        cfg.use_io_uring = false;
        Dsv41AsyncExpertPrefetcher pf(no_direct, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        pf.drain();
        for (const auto& e : fx.layer0) {
            const auto exp = expected_raw(e, fx.shard0, fx.shard1);
            const uint8_t* p = pf.take_ready(0, e.expert_id);
            CHECK(std::memcmp(p, exp.data(), exp.size()) == 0, "buffered expert %d mismatch", e.expert_id);
        }
        pf.release_layer(0);
    }

    // Custom (pinned-style) staging allocator path: every allocation is aligned and freed exactly once.
    {
        std::atomic<size_t> live{0}, allocs{0}, frees{0}, max_live{0};
        Dsv41PrefetchConfig ccfg = cfg;
        ccfg.use_io_uring = false;
        ccfg.alloc_host = [&](size_t bytes, size_t align) -> uint8_t* {
            void* p = nullptr;
            if (::posix_memalign(&p, align, bytes) != 0) return nullptr;
            const size_t now = live.fetch_add(bytes) + bytes;
            allocs.fetch_add(1);
            size_t prev = max_live.load();
            while (now > prev && !max_live.compare_exchange_weak(prev, now)) {}
            return static_cast<uint8_t*>(p);
        };
        ccfg.free_host = [&](uint8_t* p, size_t bytes) {
            live.fetch_sub(bytes);
            frees.fetch_add(1);
            std::free(p);
        };
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, ccfg);
        pf.prefetch_layer(0, fx.layer0);
        pf.drain();
        for (const auto& e : fx.layer0) {
            const auto exp = expected_raw(e, fx.shard0, fx.shard1);
            const uint8_t* p = pf.take_ready(0, e.expert_id);
            CHECK(std::memcmp(p, exp.data(), exp.size()) == 0, "custom-alloc expert %d mismatch", e.expert_id);
        }
        pf.release_layer(0);
        CHECK(allocs.load() > 0 && allocs.load() == frees.load(), "custom allocator allocs=%zu frees=%zu",
              allocs.load(), frees.load());
        CHECK(live.load() == 0, "custom allocator live bytes %zu", live.load());
        CHECK(max_live.load() <= ccfg.max_staging_bytes, "custom allocator peak %zu", max_live.load());
        std::printf("  [P1] custom allocator: allocs=%zu frees=%zu peak=%zu B\n", allocs.load(), frees.load(),
                    max_live.load());
    }
}

static void test_prefetch_validation_and_errors(PrefetchFixture& fx) {
    std::vector<int> fdd = {fx.f0.direct, fx.f1.direct};
    std::vector<int> fdb = {fx.f0.buffered, fx.f1.buffered};
    Dsv41PrefetchConfig cfg;
    cfg.io_threads = 2;
    cfg.max_staging_bytes = 64u << 20;
    cfg.use_io_uring = false;
    auto throws_invalid = [](auto&& fn) {
        try { fn(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
        return false;
    };
    auto throws_runtime = [](auto&& fn) {
        try { fn(); } catch (const std::runtime_error&) { return true; } catch (...) { return false; }
        return false;
    };

    Dsv41PrefetchConfig bad = cfg;
    bad.align_bytes = 1000;
    CHECK(throws_invalid([&] { dsv41_validate_prefetch_config(bad); }), "align_bytes not pow2");
    bad = cfg;
    bad.max_single_read_bytes = 1000;
    CHECK(throws_invalid([&] { dsv41_validate_prefetch_config(bad); }), "max_single_read_bytes unaligned");
    bad = cfg;
    bad.alloc_host = [](size_t, size_t) -> uint8_t* { return nullptr; };
    CHECK(throws_invalid([&] { dsv41_validate_prefetch_config(bad); }), "alloc_host without free_host");

    // Duplicate expert id.
    std::vector<Dsv41ColdExpert> dup = fx.layer0;
    dup.push_back(dup[0]);
    CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, dup); }), "duplicate expert_id");
    // raw_bytes = 0 / empty extents / zero-length extent / dst exceeds raw_bytes / overlapping dst.
    {
        Dsv41ColdExpert e;
        e.expert_id = 1;
        e.raw_bytes = 0;
        e.extents.push_back({0, 0, 16, 0});
        std::vector<Dsv41ColdExpert> v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "raw_bytes=0");
        e.raw_bytes = 16;
        e.extents.clear();
        v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "empty extents");
        e.extents.push_back({0, 0, 0, 0});
        v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "zero extent");
        e.extents.clear();
        e.extents.push_back({0, 0, 32, 0});
        v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "extent exceeds raw_bytes");
        e.extents.clear();
        e.raw_bytes = 64;
        e.extents.push_back({0, 0, 32, 0});
        e.extents.push_back({0, 64, 32, 16});
        v = {e};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, fdd, fdb, v); }), "overlapping dst");
        e.extents.clear();
        e.extents.push_back({0, 0, 16, 0});
        std::vector<int> missing = {-1, -1};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, missing, missing, v); }), "missing fd");
        std::vector<int> bad_fi = {fdb[0], fdb[1]};
        Dsv41ColdExpert e2 = e;
        e2.extents[0].file_idx = 5;
        v = {e2};
        CHECK(throws_invalid([&] { dsv41_plan_expert_prefetch(cfg, bad_fi, bad_fi, v); }), "file_idx out of range");
    }

    // Cap validation: a layer larger than max_staging_bytes must fail synchronously.
    Dsv41PrefetchConfig small_cap = cfg;
    small_cap.max_staging_bytes = 4096;
    Dsv41AsyncExpertPrefetcher pf(fdd, fdb, small_cap);
    CHECK(throws_runtime([&] { pf.prefetch_layer(0, fx.layer0); }), "layer over cap must throw");
    CHECK(throws_runtime([&] { pf.take_ready(99, 0); }), "unknown layer take_ready");
    pf.cancel();

    // Async I/O error: extent runs past EOF.
    const fs::path tiny = fs::temp_directory_path() / "xe_test_dsv41_io_coalesce_prefetch" / "tiny.bin";
    write_bytes(tiny, pattern(4096, 3));
    FdPair tf = open_pair(tiny);
    std::vector<int> tdd = {tf.direct}, tdb = {tf.buffered};
    std::vector<Dsv41ColdExpert> bad_experts = {Dsv41ColdExpert{7, 8192, {{0, 0, 8192, 0}}}};
    Dsv41PrefetchConfig ecfg = cfg;
    ecfg.max_staging_bytes = 1u << 20;
    Dsv41AsyncExpertPrefetcher epf(tdd, tdb, ecfg);
    epf.prefetch_layer(0, bad_experts);
    CHECK(throws_runtime([&] { epf.take_ready(0, 7); }), "short read must propagate");
    epf.release_layer(0);

    // Budget backpressure: two layers that only fit one at a time; releasing the first unblocks the second.
    const Dsv41PrefetchPlan p0 = dsv41_plan_expert_prefetch(cfg, fdd, fdb, fx.layer0);
    Dsv41PrefetchConfig bcfg2 = cfg;
    bcfg2.max_staging_bytes = p0.total_buffer_bytes;
    Dsv41AsyncExpertPrefetcher bpf(fdd, fdb, bcfg2);
    bpf.prefetch_layer(0, fx.layer0);
    bpf.prefetch_layer(1, fx.layer1);
    bpf.release_layer(0);
    bpf.drain();
    for (const auto& e : fx.layer1) {
        const auto exp = expected_raw(e, fx.shard0, fx.shard1);
        const uint8_t* p = bpf.take_ready(1, e.expert_id);
        CHECK(std::memcmp(p, exp.data(), exp.size()) == 0, "backpressure layer1 mismatch");
    }
    bpf.release_layer(1);
    CHECK(bpf.stats().staging_bytes_peak <= bcfg2.max_staging_bytes, "backpressure peak");

    // max_layers validation.
    Dsv41PrefetchConfig lcfg = cfg;
    lcfg.max_layers = 1;
    Dsv41AsyncExpertPrefetcher lpf(fdd, fdb, lcfg);
    lpf.prefetch_layer(0, fx.layer0);
    CHECK(throws_runtime([&] { lpf.prefetch_layer(1, fx.layer1); }), "max_layers exceeded");
    lpf.cancel();
}

static void test_prefetch_cancel_and_teardown(PrefetchFixture& fx) {
    std::vector<int> fdd = {fx.f0.direct, fx.f1.direct};
    std::vector<int> fdb = {fx.f0.buffered, fx.f1.buffered};
    Dsv41PrefetchConfig cfg;
    cfg.io_threads = 4;
    cfg.max_staging_bytes = 128u << 20;
    cfg.max_layers = 2;

    for (int mode = 0; mode < 2; ++mode) {
        cfg.use_io_uring = mode != 0;
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        std::atomic<int> waiter_result{0};
        std::thread waiter([&] {
            try {
                const uint8_t* p = pf.take_ready(0, fx.layer0.back().expert_id);
                waiter_result.store(p != nullptr ? 1 : 2);
            } catch (const std::exception&) {
                waiter_result.store(3);
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        pf.cancel();
        waiter.join();
        CHECK(waiter_result.load() == 1 || waiter_result.load() == 3, "waiter result %d", waiter_result.load());
        bool threw = false;
        try {
            (void)pf.take_ready(0, fx.layer0.front().expert_id);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "take_ready after cancel must throw");
        pf.release_layer(0);
        pf.cancel();   // idempotent
    }

    // Destroying the prefetcher while a large layer is still in flight must join cleanly and promptly.
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) {
        cfg.use_io_uring = (i % 2) != 0;
        Dsv41AsyncExpertPrefetcher pf(fdd, fdb, cfg);
        pf.prefetch_layer(0, fx.layer0);
        if (i % 2) pf.prefetch_layer(1, fx.layer1);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 15000.0, "early destroy took %.1f ms", ms);
    std::printf("[P3] cancel/teardown: 10 early destroys in %.1f ms\n", ms);
}

// ------------------------------------------------------------------------------------------------------------------
// Sequential-order informational benchmark
// ------------------------------------------------------------------------------------------------------------------

static void test_sequential_order_benchmark(const fs::path& root) {
    const size_t file_bytes = 8u << 20;
    const fs::path p = root / "seq_bench.bin";
    write_bytes(p, pattern(file_bytes, 77));
    FdPair f = open_pair(p);
    const size_t chunk = 32u << 10;
    const size_t n = 128;
    std::vector<size_t> offs(n);
    std::mt19937 rng(1234u);
    for (size_t i = 0; i < n; ++i) offs[i] = (size_t)(rng() % (file_bytes / chunk)) * chunk;
    std::vector<size_t> sorted_offs = offs;
    std::sort(sorted_offs.begin(), sorted_offs.end());
    std::vector<size_t> shuffled = sorted_offs;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);

    Dsv41IoExecutor ex(4, false);
    auto run_order = [&](const std::vector<size_t>& order) {
        std::vector<Dsv41AlignedBuffer> bufs(n);
        std::vector<Dsv41ReadTask> tasks(n);
        for (size_t i = 0; i < n; ++i) {
            bufs[i].reset(chunk, 4096);
            Dsv41ReadTask& t = tasks[i];
            t.fd = f.buffered;
            t.direct = false;
            t.align = 4096;
            t.off = order[i];
            t.len = chunk;
            t.need = chunk;
            t.dst = bufs[i].data();
            t.drop_cache = true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        ex.run(tasks);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    const double shuffled_ms = run_order(shuffled);
    const double sorted_ms = run_order(sorted_offs);
    std::printf("[SEQ] 128 x 32 KiB buffered reads: shuffled=%.2f ms sorted=%.2f ms (informational)\n",
                shuffled_ms, sorted_ms);
}

int main() {
    std::printf("=== DeepSeek-V4.1 Engram Coalesce + Async Expert Prefetch CPU Tests ===\n");
    const fs::path root = fs::temp_directory_path() / "xe_test_dsv41_io_coalesce_prefetch";
    fs::remove_all(root);
    fs::create_directories(root);
    try {
        test_coalesce_split_fp8(root);
        test_coalesce_combined_lm4(root);
        test_coalesce_boundaries();
        test_coalesce_zipf_trace(root);
        PrefetchFixture fx = make_prefetch_fixture(root);
        test_prefetch_plan_and_basic(fx);
        test_prefetch_validation_and_errors(fx);
        test_prefetch_cancel_and_teardown(fx);
        test_sequential_order_benchmark(root);
    } catch (const std::exception& e) {
        std::printf("  FAIL exception: %s\n", e.what());
        ++g_fail;
    }
    fs::remove_all(root);
    std::printf("%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
