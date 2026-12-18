// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "nemochonk_model.hpp"
#include "env_flag.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <list>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace xe2 {

namespace {

inline float nc_bf2f_cpu(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint8_t nc_f_to_e4m3_cpu(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 24) & 0x80u;
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;
    if (a < 0.015625f) {
        uint32_t m = (uint32_t)std::nearbyint(a * 512.0f);
        return (uint8_t)(sign | m);
    }
    uint32_t b = 0;
    std::memcpy(&b, &a, sizeof(b));
    uint32_t r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    uint32_t e = (r >> 23) - 120u;
    return (uint8_t)(sign | (e << 3) | ((r >> 20) & 7u));
}

inline uint8_t nc_pow2_ceil_ue8m0_cpu(float v) {
    if (v <= 0.0f) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t bits = (u + 0x007FFFFFu) & 0x7F800000u;
    uint32_t exp = bits >> 23;
    return (uint8_t)(exp > 254u ? 254u : exp);
}

inline float nc_ue8m0_to_f_cpu(uint8_t c) {
    if (c == 0u) return std::ldexp(1.0f, -127);
    uint32_t u = (uint32_t)c << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Quantize BF16 [N, K] (K % 32 == 0) -> FP8 E4M3FN [N, K] + UE8M0 [N, K/32] on CPU (multi-threaded for large mats).
void quantize_bf16_to_fp8_1x32(const uint16_t* src, int N, int K,
                               std::vector<uint8_t>& out_q, std::vector<uint8_t>& out_sc) {
    const int K32 = K / 32;
    out_q.resize((size_t)N * (size_t)K);
    out_sc.resize((size_t)N * (size_t)K32);
    auto worker = [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint16_t* srow = src + (size_t)n * (size_t)K;
            uint8_t* qrow = out_q.data() + (size_t)n * (size_t)K;
            uint8_t* scrow = out_sc.data() + (size_t)n * (size_t)K32;
            for (int b = 0; b < K32; ++b) {
                float amax = 0.0f;
                float vals[32];
                for (int i = 0; i < 32; ++i) {
                    float v = nc_bf2f_cpu(srow[b * 32 + i]);
                    vals[i] = v;
                    float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                uint8_t e8 = nc_pow2_ceil_ue8m0_cpu(amax / 448.0f);
                scrow[b] = e8;
                float sc = nc_ue8m0_to_f_cpu(e8);
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    qrow[b * 32 + i] = nc_f_to_e4m3_cpu(vals[i] * inv);
                }
            }
        }
    };
    const int nth = ((size_t)N * (size_t)K >= (1ULL << 20) && N >= 256)
                        ? std::min<int>(8, std::max<int>(1, (int)std::thread::hardware_concurrency()))
                        : 1;
    if (nth <= 1) {
        worker(0, N);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve((size_t)nth);
    for (int t = 0; t < nth; ++t) {
        int n0 = (int)((int64_t)N * t / nth);
        int n1 = (int)((int64_t)N * (t + 1) / nth);
        if (n0 < n1) ts.emplace_back(worker, n0, n1);
    }
    for (auto& th : ts) th.join();
}

void pread_exact(int fd, uint64_t off, void* dst, size_t nbytes) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = ::pread(fd, p + done, nbytes - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("NemoChonk pread failed: ") + std::strerror(errno));
        }
        if (n == 0) throw std::runtime_error("NemoChonk pread unexpected EOF");
        done += (size_t)n;
    }
}

void pread_odirect_or_buf(int fd_dir, int fd_buf, uint64_t off, void* dst, size_t nbytes,
                          uint8_t* aligned_buf, size_t aligned_cap) {
    if (fd_dir >= 0 && aligned_buf != nullptr) {
        const uint64_t aoff = off & ~4095ULL;
        const size_t skew = (size_t)(off - aoff);
        const size_t alen = (skew + nbytes + 4095ULL) & ~4095ULL;
        if (alen <= aligned_cap) {
            size_t done = 0;
            bool ok = true;
            while (done < alen) {
                ssize_t n = ::pread(fd_dir, aligned_buf + done, alen - done, (off_t)(aoff + done));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    break;
                }
                if (n == 0) break; // EOF on final partial filesystem block
                done += (size_t)n;
            }
            if (ok && done >= skew + nbytes) {
                std::memcpy(dst, aligned_buf + skew, nbytes);
                return;
            }
        }
    }
    pread_exact(fd_buf, off, dst, nbytes);
    (void)::posix_fadvise(fd_buf, (off_t)off, (off_t)nbytes, POSIX_FADV_DONTNEED);
}

struct DevLinear {
    int N = 0;
    int K = 0;
    bool is_fp8 = false;
    bool is_i8_row = false;
    void* w_dev = nullptr;      // BF16 [N, K], FP8 E4M3 [N, K], or INT8 [N, K]
    void* w_sc_dev = nullptr;   // UE8M0 [N, K/32] when is_fp8, or FP32 [N] when is_i8_row
    size_t bytes = 0;
};

struct ExpertDiskLoc {
    uint32_t w1_fidx = 0, w1s_fidx = 0, w2_fidx = 0, w2s_fidx = 0;
    uint64_t w1_off = 0, w1s_off = 0, w2_off = 0, w2s_off = 0;
};

struct MoeLayerWeights {
    int moe_idx = 0;
    int ffn_sublayer = 0;
    void* ffn_read_logit = nullptr;
    void* ffn_write_logit = nullptr;
    void* ffn_ret_logit = nullptr;
    void* ffn_norm_w = nullptr;
    void* sc_read_logit = nullptr;
    void* sc_pre_norm_w = nullptr;
    DevLinear gate;             // [E, D] BF16
    void* router_bias = nullptr;// [E] F32
    DevLinear down_proj;        // [L, D] BF16
    void* latent_norm_w = nullptr; // [L] BF16
    DevLinear up_proj;          // [D, L] BF16
    DevLinear shared_w1;        // [I, D] BF16 or FP8
    DevLinear shared_w2;        // [D, I] BF16 or FP8

    // Routed MXFP4 experts (either 100%-resident per-layer slab OR global 3-tier LRU slab).
    bool resident = true;
    int local_E = 0;
    void* w1_u8 = nullptr;      // [local_E, I, L/2] when resident
    void* w1_sc_u8 = nullptr;   // [local_E, I, L/32] when resident
    void* w2_u8 = nullptr;      // [local_E, L, I/2] when resident
    void* w2_sc_u8 = nullptr;   // [local_E, L, I/32] when resident
    void* slot_map_dev = nullptr; // [E] int32 -> slot id (>=0) or -1
    std::vector<ExpertDiskLoc> disk; // [E] for 3-tier streaming when !resident
};

struct DenseFfnWeights {
    void* ffn_read_logit = nullptr;
    void* ffn_write_logit = nullptr;
    void* ffn_ret_logit = nullptr;
    void* ffn_norm_w = nullptr;
    DevLinear w1;               // [hidden_dim, D]
    DevLinear w2;               // [D, hidden_dim]
};

struct GdpWeights {
    int gdp_idx = 0;
    DevLinear wqkv_gate;        // [Q+K+V+O, D] BF16
    DevLinear w_decay_beta;     // [Hv + Hv*3, D] BF16
    DevLinear wo;               // [D, O] BF16
    void* qkv_conv_w = nullptr; // [Q+K+V, 4] BF16
    void* a_log = nullptr;      // [Hv] BF16
    void* dt_bias = nullptr;    // [Hv] BF16
    void* o_norm_w = nullptr;   // [O] BF16

    // Live recurrent states (per GDP layer)
    void* s_state = nullptr;    // [Hv, 64, 128] FP32
    void* conv_ring = nullptr;  // [3, Q+K+V] BF16
    // Verify rollback backup & per-token verify snapshots (allocated when opt.rollback == true)
    static constexpr int kVerifySnapCap = 4; // Depth-3 MTP verify runs M <= 4 (writes slots 0..M-1)
    void* s_state_bak = nullptr;
    void* conv_ring_bak = nullptr;
    void* s_state_snap = nullptr;   // [kVerifySnapCap, Hv, 64, 128] FP32
    void* conv_ring_snap = nullptr; // [kVerifySnapCap, 3, Q+K+V] BF16
};

struct DsaWeights {
    int dsa_idx = 0;
    bool has_indexer = false;
    DevLinear wqkv;             // [H*256 + 256 + 256, D]
    DevLinear wo;               // [D, H*256]
    // Indexer
    void* idx_q_ln_w = nullptr; // [D] BF16
    void* idx_q_ln_b = nullptr; // [D] BF16
    DevLinear idx_wq_b;         // [H_idx*128, D]
    DevLinear idx_wk_wproj;     // [128 + H_idx, D] BF16
    void* idx_k_ln_w = nullptr; // [128] BF16
    void* idx_k_ln_b = nullptr; // [128] BF16

    // KV + Indexer caches
    void* kv_cache = nullptr;   // [max_seq, 528] U8 (FP8) or [max_seq, 512] BF16
    void* idx_k_fp8 = nullptr;  // [max_seq, 128] U8
    void* idx_k_sc = nullptr;   // [max_seq] F32
};

struct BlockRuntime {
    NemoChonkBlockSpec spec;
    void* attn_read_logit = nullptr;
    void* attn_write_logit = nullptr;
    void* attn_ret_logit = nullptr;
    void* attn_norm_w = nullptr;
    GdpWeights gdp;
    DsaWeights dsa;
    DenseFfnWeights dense_ffn;
    MoeLayerWeights moe;
};

struct MtpRuntime {
    bool loaded = false;
    DevLinear mtp_linear;       // [D, 2*D]
    void* mtp_norm_w = nullptr;
    void* mtp_norm_e_w = nullptr;
    void* mtp_norm_h_w = nullptr;
    void* attn_norm_w = nullptr;
    void* ffn_norm_w = nullptr;
    void* sc_pre_norm_w = nullptr;
    DsaWeights dsa;             // BF16 KV cache [max_seq, 512] BF16 + FP8 indexer
    MoeLayerWeights moe;        // routed MXFP4 + shared BF16/FP8

    // State tracking across generation
    void* recent_h_dev = nullptr; // [kRecentHCap, D] BF16 (recent target post-norm hidden states)
    int recent_h_start = 0;
    int recent_h_count = 0;
    static constexpr int kRecentHCap = 64;
    void* mtp_h_cur_dev = nullptr; // [D] BF16 (output hidden state of previous MTP depth step)
    int synced_pos = 0;         // number of tokens already pushed into MTP DSA KV/indexer cache
    int synced_pos_bak = 0;
    uint64_t proposed_total = 0;
    uint64_t calls_total = 0;
};

// Global 3-tier VRAM -> Pinned RAM -> NVMe LRU expert cache (used when free VRAM < total routed experts,
// e.g. 1x B70 Nano 95B or 2x B70 Flash 422B).
struct ExpertTierPool {
    bool active = false;
    int num_slots = 0;
    size_t w1_bytes = 0, w1s_bytes = 0, w2_bytes = 0, w2s_bytes = 0, expert_bytes = 0;
    void* w1_slab = nullptr;
    void* w1s_slab = nullptr;
    void* w2_slab = nullptr;
    void* w2s_slab = nullptr;

    // VRAM layout: [0 .. main_slots-1] = hot LRU main pool; [main_slots .. num_slots-1] = probation/prefill ring!
    int main_slots = 0;
    int prob_slots = 0;
    int prob_cursor = 0;
    int stripe_cap = 0; // <= prob_slots / 2 for double-buffered prefill stripes
    bool use_bcs = false;
    void* d_demote_stage = nullptr; // [expert_bytes] VRAM bounce for transactional VRAM->RAM demotion (18 us @ 608 GB/s!)

    // Pinned host RAM tier split into <= 1.5 GiB chunks (kHostChunkSlots = 128, strictly EXCLUSIVE from Main VRAM!)
    static constexpr int kHostChunkSlots = 128;
    int host_slots = 0;
    int host_usable_slots = 0; // reserves >= 1 spare slot for zero-memcpy transactional VRAM<->RAM swap
    std::vector<uint8_t*> host_chunks;
    uint8_t* prefill_stage[2] = {nullptr, nullptr}; // [stripe_cap * expert_bytes] each, double-buffered pinned USM
    std::vector<int> free_host_slots;
    std::vector<uint8_t> tmp_read;

    uint8_t* host_slot_ptr(int hslot) const {
        return host_chunks[(size_t)(hslot / kHostChunkSlots)] +
               (size_t)(hslot % kHostChunkSlots) * expert_bytes;
    }

    // Persistent multi-threaded O_DIRECT NVMe reader pool (single-call coalesced read when contiguous on disk!)
    struct ReadJob {
        int w1_fd = -1, w1s_fd = -1, w2_fd = -1, w2s_fd = -1;
        int w1_dfd = -1, w1s_dfd = -1, w2_dfd = -1, w2s_dfd = -1;
        uint64_t w1_off = 0, w1s_off = 0, w2_off = 0, w2s_off = 0;
        bool contiguous = false;
        uint8_t* dst = nullptr;
    };
    struct NvmeReadPool {
        explicit NvmeReadPool(int n_threads, size_t w1b, size_t w1sb, size_t w2b, size_t w2sb)
            : w1_b_(w1b), w1s_b_(w1sb), w2_b_(w2b), w2s_b_(w2sb), total_b_(w1b + w1sb + w2b + w2sb) {
            n_threads = std::max(1, std::min(16, n_threads));
            workers_.reserve((size_t)n_threads);
            for (int t = 0; t < n_threads; ++t) workers_.emplace_back([this] { loop(); });
        }
        ~NvmeReadPool() {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                cv_.notify_all();
            }
            for (auto& th : workers_) if (th.joinable()) th.join();
        }
        void submit(std::vector<ReadJob> jobs) {
            if (jobs.empty()) return;
            std::lock_guard<std::mutex> lk(mu_);
            jobs_ = std::move(jobs);
            total_ = jobs_.size();
            next_idx_.store(0, std::memory_order_relaxed);
            done_ = 0;
            err_ = nullptr;
            busy_ = true;
            ++gen_;
            cv_.notify_all();
        }
        void wait() {
            std::exception_ptr err;
            {
                std::unique_lock<std::mutex> lk(mu_);
                done_cv_.wait(lk, [this] { return !busy_; });
                err = err_;
                err_ = nullptr;
            }
            if (err) std::rethrow_exception(err);
        }
    private:
        void loop() {
            const size_t cap = ((total_b_ + 8192ULL + 4095ULL) & ~4095ULL);
            void* raw_bounce = nullptr;
            uint8_t* bounce = nullptr;
            if (::posix_memalign(&raw_bounce, 4096, cap) == 0 && raw_bounce != nullptr) {
                bounce = static_cast<uint8_t*>(raw_bounce);
            }
            uint64_t seen = 0;
            for (;;) {
                size_t total = 0;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                    if (stop_) break;
                    seen = gen_;
                    total = total_;
                }
                for (;;) {
                    size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total) break;
                    const ReadJob& j = jobs_[idx];
                    try {
                        if (j.contiguous) {
                            pread_odirect_or_buf(j.w1_dfd, j.w1_fd, j.w1_off, j.dst, total_b_, bounce, cap);
                        } else {
                            pread_odirect_or_buf(j.w1_dfd, j.w1_fd, j.w1_off, j.dst, w1_b_, bounce, cap);
                            pread_odirect_or_buf(j.w1s_dfd, j.w1s_fd, j.w1s_off, j.dst + w1_b_, w1s_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2_dfd, j.w2_fd, j.w2_off, j.dst + w1_b_ + w1s_b_, w2_b_, bounce, cap);
                            pread_odirect_or_buf(j.w2s_dfd, j.w2s_fd, j.w2s_off, j.dst + w1_b_ + w1s_b_ + w2_b_, w2s_b_, bounce, cap);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (!err_) err_ = std::current_exception();
                    }
                    std::lock_guard<std::mutex> lk(mu_);
                    if (++done_ == total) {
                        busy_ = false;
                        done_cv_.notify_one();
                    }
                }
            }
            if (raw_bounce) std::free(raw_bounce);
        }
        size_t w1_b_, w1s_b_, w2_b_, w2s_b_, total_b_;
        std::mutex mu_;
        std::condition_variable cv_, done_cv_;
        std::vector<std::thread> workers_;
        std::vector<ReadJob> jobs_;
        std::atomic<size_t> next_idx_{0};
        size_t total_ = 0, done_ = 0;
        uint64_t gen_ = 0;
        bool busy_ = false, stop_ = false;
        std::exception_ptr err_;
    };
    std::unique_ptr<NvmeReadPool> io_pool;

    // LRU + LFU tracking: key = (uint64_t(layer_tag) << 32) | uint32_t(expert_id)
    std::list<uint64_t> vram_lru;
    std::unordered_map<uint64_t, std::pair<int, std::list<uint64_t>::iterator>> vram_map;
    std::vector<uint64_t> slot_owner; // [num_slots] key or UINT64_MAX
    // Probation ring live index (key -> slot in [main_slots..num_slots-1]): turns repeat probation hits into 0-byte VRAM hits!
    std::unordered_map<uint64_t, int> prob_map;
    std::unordered_map<uint64_t, uint32_t> freq_map;
    int dec_promote_override = -1; // XE_NC_DEC_PROMOTE override (-1 = auto: 2 serial, 3 verify)

    std::list<uint64_t> host_lru;
    std::unordered_map<uint64_t, std::pair<int, std::list<uint64_t>::iterator>> host_map;

    std::vector<int> shard_fds;
    std::vector<int> shard_direct_fds;
    uint64_t hits_vram = 0, hits_host = 0, hits_disk = 0, demotes_vram_to_ram = 0;
    double io_wait_ms = 0.0, bcs_sync_ms = 0.0;

    ~ExpertTierPool() {
        io_pool.reset();
        for (int fd : shard_fds) if (fd >= 0) ::close(fd);
        for (int fd : shard_direct_fds) if (fd >= 0) ::close(fd);
    }

    static uint64_t make_key(int layer_tag, int e) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer_tag)) << 32) | static_cast<uint32_t>(e);
    }

    ReadJob make_read_job(const ExpertDiskLoc& loc, uint8_t* dst) const {
        ReadJob j;
        j.w1_fd = shard_fds.at(loc.w1_fidx);
        j.w1s_fd = shard_fds.at(loc.w1s_fidx);
        j.w2_fd = shard_fds.at(loc.w2_fidx);
        j.w2s_fd = shard_fds.at(loc.w2s_fidx);
        j.w1_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1_fidx);
        j.w1s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w1s_fidx);
        j.w2_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2_fidx);
        j.w2s_dfd = shard_direct_fds.empty() ? -1 : shard_direct_fds.at(loc.w2s_fidx);
        j.w1_off = loc.w1_off;
        j.w1s_off = loc.w1s_off;
        j.w2_off = loc.w2_off;
        j.w2s_off = loc.w2s_off;
        j.contiguous = (loc.w1_fidx == loc.w1s_fidx && loc.w1s_fidx == loc.w2_fidx && loc.w2_fidx == loc.w2s_fidx &&
                        loc.w1_off + w1_bytes == loc.w1s_off &&
                        loc.w1s_off + w1s_bytes == loc.w2_off &&
                        loc.w2_off + w2_bytes == loc.w2s_off);
        j.dst = dst;
        return j;
    }

    void h2d_expert(L0Runtime& rt, int slot, const uint8_t* src_ptr, bool prefer_bcs = false) const {
        if (prefer_bcs && use_bcs) {
            rt.h2d_bcs(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, src_ptr, w1_bytes, nullptr);
            rt.h2d_bcs(static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, src_ptr + w1_bytes, w1s_bytes, nullptr);
            rt.h2d_bcs(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, src_ptr + w1_bytes + w1s_bytes, w2_bytes, nullptr);
            rt.h2d_bcs(static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, src_ptr + w1_bytes + w1s_bytes + w2_bytes, w2s_bytes, nullptr);
            return;
        }
        rt.h2d(static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, src_ptr, w1_bytes);
        rt.h2d(static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, src_ptr + w1_bytes, w1s_bytes);
        rt.h2d(static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, src_ptr + w1_bytes + w1s_bytes, w2_bytes);
        rt.h2d(static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, src_ptr + w1_bytes + w1s_bytes + w2_bytes, w2s_bytes);
    }

    void demote_slot_to_host(L0Runtime& rt, int slot, uint8_t* dst_host, bool prefer_bcs) const {
        if (prefer_bcs && use_bcs) {
            rt.d2h_bcs(dst_host, static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, w1_bytes, nullptr);
            rt.d2h_bcs(dst_host + w1_bytes, static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, w1s_bytes, nullptr);
            rt.d2h_bcs(dst_host + w1_bytes + w1s_bytes, static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, w2_bytes, nullptr);
            rt.d2h_bcs(dst_host + w1_bytes + w1s_bytes + w2_bytes, static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, w2s_bytes, nullptr);
        } else {
            rt.d2h(dst_host, static_cast<uint8_t*>(w1_slab) + (size_t)slot * w1_bytes, w1_bytes);
            rt.d2h(dst_host + w1_bytes, static_cast<uint8_t*>(w1s_slab) + (size_t)slot * w1s_bytes, w1s_bytes);
            rt.d2h(dst_host + w1_bytes + w1s_bytes, static_cast<uint8_t*>(w2_slab) + (size_t)slot * w2_bytes, w2_bytes);
            rt.d2h(dst_host + w1_bytes + w1s_bytes + w2_bytes, static_cast<uint8_t*>(w2s_slab) + (size_t)slot * w2s_bytes, w2s_bytes);
        }
    }

    int alloc_host_slot_unprotected(const std::unordered_set<int>& protected_hslots) {
        if (!free_host_slots.empty()) {
            int h = free_host_slots.back();
            free_host_slots.pop_back();
            return h;
        }
        for (auto rit = host_lru.rbegin(); rit != host_lru.rend(); ++rit) {
            int cand = host_map.at(*rit).first;
            if (protected_hslots.count(cand) == 0) {
                host_map.erase(*rit);
                host_lru.erase(std::next(rit).base());
                return cand;
            }
        }
        return -1;
    }

    // Scan the coldest tail of main VRAM LRU and pick the lowest-frequency unprotected victim (true LFU-LRU gate).
    int find_lfu_vram_victim(const std::unordered_set<int>& protected_vslots,
                             uint64_t* victim_key_out, uint32_t* victim_freq_out,
                             int window = 32) const {
        if (victim_key_out) *victim_key_out = UINT64_MAX;
        if (victim_freq_out) *victim_freq_out = UINT32_MAX;
        int best_slot = -1;
        uint64_t best_key = UINT64_MAX;
        uint32_t best_freq = UINT32_MAX;
        int scanned = 0;
        for (auto rit = vram_lru.rbegin(); rit != vram_lru.rend() && scanned < window; ++rit) {
            int cand = vram_map.at(*rit).first;
            if (protected_vslots.count(cand) != 0) continue;
            auto fit = freq_map.find(*rit);
            const uint32_t cf = (fit != freq_map.end()) ? fit->second : 0u;
            if (best_slot < 0 || cf < best_freq) {
                best_slot = cand;
                best_key = *rit;
                best_freq = cf;
                if (best_freq <= 1u) break;
            }
            ++scanned;
        }
        if (victim_key_out) *victim_key_out = best_key;
        if (victim_freq_out) *victim_freq_out = best_freq;
        return best_slot;
    }

    int alloc_main_vram_slot(const std::unordered_set<int>& protected_vslots, uint64_t* evicted_key_out = nullptr) {
        if (evicted_key_out) *evicted_key_out = UINT64_MAX;
        if ((int)vram_map.size() < main_slots) {
            return (int)vram_map.size();
        }
        uint64_t vkey = UINT64_MAX;
        uint32_t vfreq = UINT32_MAX;
        int cand = find_lfu_vram_victim(protected_vslots, &vkey, &vfreq, 32);
        if (cand >= 0 && vkey != UINT64_MAX) {
            auto vit = vram_map.find(vkey);
            if (vit != vram_map.end()) {
                if (evicted_key_out) *evicted_key_out = vkey;
                vram_lru.erase(vit->second.second);
                vram_map.erase(vit);
                return cand;
            }
        }
        for (auto rit = vram_lru.rbegin(); rit != vram_lru.rend(); ++rit) {
            int c2 = vram_map.at(*rit).first;
            if (protected_vslots.count(c2) == 0) {
                if (evicted_key_out) *evicted_key_out = *rit;
                vram_map.erase(*rit);
                vram_lru.erase(std::next(rit).base());
                return c2;
            }
        }
        return -1;
    }

    // Two-wave hit-first decode/verify batch state (allows CCS Wave 0 VRAM hits to overlap O_DIRECT NVMe + BCS!).
    struct DecodeWaveState {
        struct RamHit { int e; uint64_t key; int hslot; };
        struct DiskMiss { int e; uint64_t key; int hslot; uint8_t* buf; };
        std::unordered_set<int> prot_vslots;
        std::unordered_set<int> prot_hslots;
        std::vector<RamHit> ram_hits;
        std::vector<DiskMiss> disk_misses;
        int n_vram_hits = 0;
        bool used_tmp_stage = false;
    };

    // Wave 0 setup: fills smap_w0 with Main-VRAM + Probation-VRAM hits AND immediately kicks off 8-thread O_DIRECT NVMe reads!
    DecodeWaveState begin_decode_waves(int layer_tag, const std::vector<int>& unique_exps,
                                       const std::vector<ExpertDiskLoc>& disk_locs, int32_t* smap_w0) {
        DecodeWaveState st;
        for (int e : unique_exps) {
            const uint64_t key = make_key(layer_tag, e);
            ++freq_map[key];
            auto vit = vram_map.find(key);
            if (vit != vram_map.end()) {
                vram_lru.erase(vit->second.second);
                vram_lru.push_front(key);
                vit->second.second = vram_lru.begin();
                smap_w0[e] = vit->second.first;
                st.prot_vslots.insert(vit->second.first);
                ++st.n_vram_hits;
                ++hits_vram;
                continue;
            }
            auto pit = prob_map.find(key);
            if (pit != prob_map.end() && slot_owner[(size_t)pit->second] == key) {
                smap_w0[e] = pit->second;
                st.prot_vslots.insert(pit->second);
                ++st.n_vram_hits;
                ++hits_vram;
                continue;
            }
            auto hit = host_map.find(key);
            if (hit != host_map.end()) {
                st.ram_hits.push_back({e, key, hit->second.first});
                st.prot_hslots.insert(hit->second.first);
            } else {
                st.disk_misses.push_back({e, key, -1, nullptr});
            }
        }
        std::vector<ReadJob> jobs;
        jobs.reserve(st.disk_misses.size());
        size_t tmp_cursor = 0;
        for (auto& dm : st.disk_misses) {
            if (host_slots > 0 && !host_chunks.empty()) {
                int hs = alloc_host_slot_unprotected(st.prot_hslots);
                if (hs >= 0) {
                    dm.hslot = hs;
                    dm.buf = host_slot_ptr(hs);
                    st.prot_hslots.insert(hs);
                }
            }
            if (!dm.buf) {
                if (prefill_stage[0] && (int)tmp_cursor < stripe_cap) {
                    dm.buf = prefill_stage[0] + tmp_cursor * expert_bytes;
                } else {
                    if (tmp_read.size() < st.disk_misses.size() * expert_bytes) {
                        tmp_read.resize(st.disk_misses.size() * expert_bytes);
                    }
                    dm.buf = tmp_read.data() + tmp_cursor * expert_bytes;
                }
                ++tmp_cursor;
                st.used_tmp_stage = true;
            }
            jobs.push_back(make_read_job(disk_locs[(size_t)dm.e], dm.buf));
        }
        if (!jobs.empty() && io_pool) io_pool->submit(std::move(jobs));
        return st;
    }

    int alloc_prob_slot_unprotected(const std::unordered_set<int>& prot_vslots) {
        for (int tries = 0; tries < prob_slots; ++tries) {
            int cand = main_slots + prob_cursor;
            prob_cursor = (prob_cursor + 1) % prob_slots;
            if (prot_vslots.count(cand) == 0) {
                uint64_t old_k = slot_owner[(size_t)cand];
                if (old_k != UINT64_MAX) {
                    auto pit = prob_map.find(old_k);
                    if (pit != prob_map.end() && pit->second == cand) prob_map.erase(pit);
                }
                return cand;
            }
        }
        return -1;
    }

    // Wave 1 setup (runs while CCS computes Wave 0!):
    //   - LFU-gated promotion (DEC_PROMOTE=2 serial / 3 verify): promotes warm RAM hits with freq >= thresh
    //     (or free Main VRAM) via transactional BCS swap, and streams lower-freq RAM hits through probation ring
    //     with ZERO demotion / ZERO D2H!
    //   - Waits for O_DIRECT NVMe reads -> uploads cold misses into probation VRAM ring via BCS!
    bool finish_decode_waves(L0Runtime& rt, DecodeWaveState& st, int32_t* smap_w1, int M) {
        if (st.ram_hits.empty() && st.disk_misses.empty()) return false;
        const uint32_t promote_thresh = (uint32_t)((dec_promote_override >= 0) ? dec_promote_override : (M > 1 ? 3 : 2));

        std::vector<int> promoted_hslots;
        promoted_hslots.reserve(st.ram_hits.size());
        for (const auto& rh : st.ram_hits) {
            const uint32_t f = freq_map[rh.key];
            const bool have_free_main = ((int)vram_map.size() < main_slots);
            bool want_promote = have_free_main;
            if (!want_promote && promote_thresh > 0 && f >= promote_thresh) {
                uint32_t vfreq = UINT32_MAX;
                int vslot = find_lfu_vram_victim(st.prot_vslots, nullptr, &vfreq, 32);
                // True LFU victim gate: only pay D2H+H2D swap when candidate is strictly hotter than coldest tail victim!
                want_promote = (vslot >= 0 && f > vfreq);
            }
            int slot = -1;
            if (!want_promote && prob_slots > 0) {
                slot = alloc_prob_slot_unprotected(st.prot_vslots);
            }
            if (slot >= main_slots) {
                // Probation stream: H2D ONLY (0 D2H, 0 Main VRAM evictions!)
                h2d_expert(rt, slot, host_slot_ptr(rh.hslot), use_bcs);
                slot_owner[(size_t)slot] = rh.key;
                prob_map[rh.key] = slot;
                st.prot_vslots.insert(slot);
                smap_w1[rh.e] = slot;
                auto hit = host_map.find(rh.key);
                if (hit != host_map.end()) {
                    host_lru.erase(hit->second.second);
                    host_lru.push_front(rh.key);
                    hit->second.second = host_lru.begin();
                }
                ++hits_host;
                continue;
            }
            uint64_t victim_key = UINT64_MAX;
            slot = alloc_main_vram_slot(st.prot_vslots, &victim_key);
            if (slot < 0) throw std::runtime_error("NemoChonk 3-tier main VRAM pool exhausted");
            // Transactional exclusive VRAM->RAM demotion so hot victims NEVER drop back to NVMe!
            if (victim_key != UINT64_MAX && d_demote_stage != nullptr && host_slots > 0 && !host_chunks.empty()) {
                int dst_hs = alloc_host_slot_unprotected(st.prot_hslots);
                if (dst_hs >= 0) {
                    demote_slot_to_host(rt, slot, host_slot_ptr(dst_hs), use_bcs);
                    host_lru.push_front(victim_key);
                    host_map[victim_key] = {dst_hs, host_lru.begin()};
                    st.prot_hslots.insert(dst_hs);
                    ++demotes_vram_to_ram;
                }
            }
            h2d_expert(rt, slot, host_slot_ptr(rh.hslot), use_bcs);
            vram_lru.push_front(rh.key);
            vram_map[rh.key] = {slot, vram_lru.begin()};
            slot_owner[(size_t)slot] = rh.key;
            st.prot_vslots.insert(slot);
            smap_w1[rh.e] = slot;
            auto hit = host_map.find(rh.key);
            if (hit != host_map.end()) {
                host_lru.erase(hit->second.second);
                host_map.erase(hit);
                promoted_hslots.push_back(rh.hslot);
            }
            ++hits_host;
        }
        if (!st.disk_misses.empty()) {
            const auto ti0 = std::chrono::steady_clock::now();
            if (io_pool) io_pool->wait();
            io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
            for (const auto& dm : st.disk_misses) {
                int slot = -1;
                if ((int)vram_map.size() < main_slots) {
                    // Main VRAM still has empty startup slots -> populate directly!
                    slot = alloc_main_vram_slot(st.prot_vslots);
                    vram_lru.push_front(dm.key);
                    vram_map[dm.key] = {slot, vram_lru.begin()};
                } else if (prob_slots > 0) {
                    slot = alloc_prob_slot_unprotected(st.prot_vslots);
                }
                if (slot < 0) {
                    slot = alloc_main_vram_slot(st.prot_vslots);
                    if (slot < 0) throw std::runtime_error("NemoChonk 3-tier VRAM pool exhausted");
                    vram_lru.push_front(dm.key);
                    vram_map[dm.key] = {slot, vram_lru.begin()};
                }
                h2d_expert(rt, slot, dm.buf, use_bcs);
                slot_owner[(size_t)slot] = dm.key;
                if (slot >= main_slots) prob_map[dm.key] = slot;
                st.prot_vslots.insert(slot);
                smap_w1[dm.e] = slot;
                if (dm.hslot >= 0 && slot >= main_slots) {
                    host_lru.push_front(dm.key);
                    host_map[dm.key] = {dm.hslot, host_lru.begin()};
                } else if (dm.hslot >= 0) {
                    st.used_tmp_stage = true;
                    promoted_hslots.push_back(dm.hslot);
                }
                ++hits_disk;
            }
        }
        const auto tb1 = std::chrono::steady_clock::now();
        if (use_bcs) rt.sync_bcs();
        else if (st.used_tmp_stage || !promoted_hslots.empty()) rt.sync();
        bcs_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb1).count();
        // Release promoted host slots only AFTER BCS/CCS H2D has finished reading them!
        for (int hs : promoted_hslots) free_host_slots.push_back(hs);
        return true;
    }
};

} // namespace

// ============================================================================================================
// NemoChonkModel::Impl
// ============================================================================================================

struct NemoChonkModel::Impl {
    L0Runtime* rt = nullptr;
    NemoChonkConfig cfg;
    NemoChonkOptions opt;
    int bb = 0, be = 0;

    // Kernels
    ze_module_handle_t mod256 = nullptr;
    ze_module_handle_t mod128 = nullptr;
    ze_kernel_handle_t k_wide_init = nullptr;
    ze_kernel_handle_t k_wide_read_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_read2_rmsnorm = nullptr;
    ze_kernel_handle_t k_wide_write = nullptr;
    ze_kernel_handle_t k_wide_write_read_rmsnorm = nullptr;
    ze_kernel_handle_t k_rmsnorm = nullptr;
    ze_kernel_handle_t k_layernorm = nullptr;
    ze_kernel_handle_t k_mtp_concat_rmsnorm = nullptr;
    ze_kernel_handle_t k_bf16_xmx_gemm = nullptr;
    ze_kernel_handle_t k_fp8_xmx_gemm = nullptr;
    ze_kernel_handle_t k_fp8_dequant_bf16 = nullptr;
    ze_kernel_handle_t k_moe_gather_bf16 = nullptr;
    ze_kernel_handle_t k_bf16_gemv = nullptr;
    ze_kernel_handle_t k_bf16_narrow_gemv_f32 = nullptr;
    ze_kernel_handle_t k_i8_row_gemv = nullptr;
    ze_kernel_handle_t k_fp8_gemv = nullptr;
    ze_kernel_handle_t k_clamped_relu2 = nullptr;
    ze_kernel_handle_t k_gdp_conv_silu = nullptr;
    ze_kernel_handle_t k_gdp_recur_h3 = nullptr;
    ze_kernel_handle_t k_gdp_gated_rmsnorm = nullptr;
    ze_kernel_handle_t k_router_topk = nullptr;
    ze_kernel_handle_t k_moe_w1_relu2 = nullptr;
    ze_kernel_handle_t k_moe_w2 = nullptr;
    ze_kernel_handle_t k_moe_group_small_m = nullptr;
    ze_kernel_handle_t k_moe_w1_small_grouped = nullptr;
    ze_kernel_handle_t k_moe_w2_small_grouped = nullptr;
    ze_kernel_handle_t k_moe_w1_grouped = nullptr;
    ze_kernel_handle_t k_moe_w2_grouped = nullptr;
    ze_kernel_handle_t k_moe_reduce_rmsnorm = nullptr;
    ze_kernel_handle_t k_ep2_latent_sum_rmsnorm = nullptr;
    ze_kernel_handle_t k_dsa_kv_store_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_kv_store_bf16 = nullptr;
    ze_kernel_handle_t k_dsa_idx_k_store_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_idx_q_quant_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_idx_score_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_topk_sorted = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8 = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_xmx = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16 = nullptr;
    ze_kernel_handle_t k_dsa_attn_fp8_splitk = nullptr;
    ze_kernel_handle_t k_dsa_attn_bf16_splitk = nullptr;
    ze_kernel_handle_t k_dsa_splitk_reduce = nullptr;
    ze_kernel_handle_t k_add_bf16 = nullptr;
    ze_kernel_handle_t k_argmax_s1 = nullptr;
    ze_kernel_handle_t k_argmax_s2 = nullptr;
    ze_kernel_handle_t k_argmax_s2_val = nullptr;
    ze_kernel_handle_t k_tp2_ar_bf16 = nullptr;
    ze_kernel_handle_t k_tp2_ar_latent_rmsnorm = nullptr;
    ze_kernel_handle_t k_tp2_barrier_peer = nullptr;
    ze_kernel_handle_t k_tp2_reduce_bf16 = nullptr;

    int tp_size() const { return std::max(1, opt.tp_size); }
    int tp_rank() const { return (opt.tp_size > 1) ? opt.tp_rank : 0; }
    int eff_ep_size() const { return std::max(opt.ep_size, tp_size()); }
    int eff_ep_rank() const { return (opt.tp_size > 1) ? opt.tp_rank : opt.ep_rank; }
    int local_gdp_hv() const { return cfg.gdp_n_v_heads / tp_size(); }
    int local_gdp_qkv() const { return cfg.gdp_conv_channels() / tp_size(); }
    int local_gdp_out() const { return cfg.gdp_out_dim() / tp_size(); }
    int local_dsa_heads() const { return cfg.n_heads / tp_size(); }
    int local_hd() const { return cfg.hidden_dim / tp_size(); }
    int local_shared_i() const { return cfg.expert_hidden_dim / tp_size(); }
    int local_lat_k() const { return cfg.expert_latent_dim / tp_size(); }
    int local_vocab() const { return cfg.vocab_size / tp_size(); }
    int vocab_off() const { return tp_rank() * local_vocab(); }

    // Embeddings (host RAM!) + final norm / readout / lm_head
    std::vector<uint16_t> tok_emb_host; // [vocab, dim] BF16 (kept on host -> saves 1.5 GiB VRAM)
    void* final_read_logit = nullptr;   // [3] BF16
    void* final_norm_w = nullptr;       // [dim] BF16
    DevLinear lm_head;                  // [vocab, dim] BF16 (last stage, rank 0 in EP=2)

    std::vector<BlockRuntime> blocks;
    MtpRuntime mtp;
    ExpertTierPool tier;

    // Scratch buffers (resized dynamically for prefill chunks, sized for kMaxVerify initially)
    int scratch_rows = 0;
    void* s_emb = nullptr;              // [M, dim] BF16
    void* s_streams = nullptr;          // [M, 3*dim] BF16
    void* s_x = nullptr;                // [M, dim] BF16
    void* s_sc_x = nullptr;             // [M, dim] BF16 (pre-mixer shortcut MoE input)
    void* s_mixer_out = nullptr;        // [M, dim] BF16
    void* s_ffn_out = nullptr;          // [M, dim] BF16
    void* s_shared_out = nullptr;       // [M, dim] BF16
    void* s_gdp_qkvg = nullptr;         // [M, Q+K+V+O] BF16
    void* s_gdp_conv = nullptr;         // [M, Q+K+V] BF16
    void* s_gdp_db = nullptr;           // [M, Hv*4] BF16
    void* s_gdp_o = nullptr;            // [M, O] BF16
    void* s_dsa_qkv = nullptr;          // [M, H*256+512] BF16
    void* s_dsa_attn = nullptr;         // [M, H*256] BF16
    void* s_idx_q_in = nullptr;         // [M, dim] BF16
    void* s_idx_q = nullptr;            // [M, H_idx*128] BF16
    void* s_idx_kw = nullptr;           // [M, 128 + H_idx] BF16
    void* s_idx_q_fp8 = nullptr;        // [M, H_idx*128] U8
    void* s_idx_w_sc = nullptr;         // [M, H_idx] F32
    void* s_idx_scores = nullptr;       // [M, max_seq] F32
    void* s_idx_topk = nullptr;         // [M, dsa_topk] I32
    void* s_dense_h = nullptr;          // [M, hidden_dim] BF16
    void* s_moe_logits = nullptr;       // [M, E] F32
    void* s_moe_ids = nullptr;          // [M, top_k] I32
    void* s_moe_w = nullptr;            // [M, top_k] F32
    void* s_moe_u = nullptr;            // [M, L] BF16
    void* s_moe_u_sorted = nullptr;     // [M * top_k, L] contiguous BF16 for 2D-block-read MXFP4 prefill
    void* s_moe_h = nullptr;            // [M * top_k, I] BF16
    void* s_moe_y = nullptr;            // [M * top_k, L] BF16
    void* s_w_bf16 = nullptr;           // [s_w_bf16_elems] BF16 L2-strip dequant scratch for FP8 prefill
    size_t s_w_bf16_elems = 0;
    int32_t* moe_ids_pinned = nullptr;
    int32_t* moe_tiles_pinned = nullptr;
    int32_t* moe_ptok_pinned = nullptr;
    int32_t* moe_pmk_pinned = nullptr;
    int32_t* moe_smap_pinned[2] = {nullptr, nullptr};
    void* s_moe_smap_w1 = nullptr;
    int moe_pinned_cap = 0;
    size_t moe_subset_pairs_cap = 0;
    static constexpr int kIdxScoreRows = 32;
    static constexpr int kSplitKMaxM = 64;
    static constexpr int kSplitKChunk = 64;
    void* s_dsa_part_max = nullptr;     // [kSplitKMaxM, H, max_splits] F32
    void* s_dsa_part_sum = nullptr;     // [kSplitKMaxM, H, max_splits] F32
    void* s_dsa_part_out = nullptr;     // [kSplitKMaxM, H, max_splits, 256] F32
    void* s_moe_tiles = nullptr;        // [M * top_k * 3] I32 (grouped prefill/verify tiles)
    void* s_moe_ptok = nullptr;         // [M * top_k] I32
    void* s_moe_pmk = nullptr;          // [M * top_k] I32
    void* s_moe_tile_cnt = nullptr;     // [1] I32 (GPU-side small-M tile count)
    void* s_moe_lat_f32 = nullptr;      // [M, L] F32
    void* s_moe_lat_bf16 = nullptr;     // [M, L] BF16
    void* s_shared_h = nullptr;         // [M, I] BF16
    void* s_mtp_cat = nullptr;          // [M, 2*D] BF16
    void* s_mtp_x = nullptr;            // [M, D] BF16
    void* s_mtp_res = nullptr;          // [M, D] BF16
    void* s_logits = nullptr;           // [M_logits, vocab] F32
    void* s_argmax_v = nullptr;         // [M_logits, 256] F32
    void* s_argmax_i = nullptr;         // [M_logits, 256] I32
    void* s_argmax_tok = nullptr;       // [M_logits] I32
    void* s_argmax_val = nullptr;       // [M_logits] F32
    void* emb_pinned_host = nullptr;    // [kMaxVerify, D] BF16 pinned host staging for zero-sync decode embed
    std::vector<std::pair<void*, size_t>> scratch_allocs;

    // P2P stage link & EP-2/TP-2 peer buffers (double-buffered zero-CPU-sync P2P AllReduce)
    NemoChonkModel* next_stage = nullptr;
    ze_event_handle_t link_ready = nullptr;
    ze_event_handle_t link_free = nullptr;
    void* link_inbox_dev = nullptr;
    size_t link_inbox_bytes = 0;

    static constexpr int kTpArMaxRows = 1024;
    size_t tp_slot_bytes = 0;
    void* tp_recv_dev = nullptr;        // [2 * tp_slot_bytes] peer-written double-buffered recv
    void* tp_flags_dev = nullptr;       // [64 B] peer-written uint32[2] epoch flags
    void* tp_sync_dev = nullptr;        // [128 B] local [0]=epoch, [8]=arrival, [16]=err
    void* tp_peer_bufs_dev = nullptr;   // [2 * uint64]
    void* tp_peer_flags_dev = nullptr;  // [2 * uint64]
    void* tp_host_buf = nullptr;        // [tp_slot_bytes] host-USM relay for XE_TP_NO_P2P=1
    uint32_t tp_epoch = 0;

    // Runtime state tracking
    int cur_pos = 0;
    int bak_pos = 0;
    int verify_len = 0;
    bool bak_valid = false;
    bool using_fp8_dense = false;
    float last_argmax_v = -std::numeric_limits<float>::infinity();
    uint64_t weight_vram_bytes = 0;
    uint64_t kv_vram_bytes = 0;

    ~Impl() {
        if (rt) rt->sync();
        for (auto& p : scratch_allocs) {
            if (p.first && rt) rt->free_device(p.first, p.second);
        }
        if (link_inbox_dev && rt) rt->free_device(link_inbox_dev, link_inbox_bytes);
        if (emb_pinned_host && rt) rt->free_host(emb_pinned_host);
        if (tp_host_buf && rt) rt->free_host(tp_host_buf);
        if (moe_ids_pinned && rt) rt->free_host(moe_ids_pinned);
        if (moe_tiles_pinned && rt) rt->free_host(moe_tiles_pinned);
        if (moe_ptok_pinned && rt) rt->free_host(moe_ptok_pinned);
        if (moe_pmk_pinned && rt) rt->free_host(moe_pmk_pinned);
        if (moe_smap_pinned[0] && rt) rt->free_host(moe_smap_pinned[0]);
        if (moe_smap_pinned[1] && rt) rt->free_host(moe_smap_pinned[1]);
        if (s_moe_smap_w1 && rt) rt->free_device(s_moe_smap_w1, 1024 * sizeof(int32_t));
        if (tier.io_pool) tier.io_pool.reset();
        if (tier.prefill_stage[0] && rt) rt->free_host(tier.prefill_stage[0]);
        if (tier.prefill_stage[1] && rt) rt->free_host(tier.prefill_stage[1]);
        for (uint8_t* ch : tier.host_chunks) {
            if (ch && rt) rt->free_host(ch);
        }
        tier.host_chunks.clear();
        if (tier.d_demote_stage && rt) rt->free_device(tier.d_demote_stage, tier.expert_bytes);
    }

    void* alloc_scratch(size_t bytes) {
        bytes = std::max<size_t>(bytes, 64);
        void* p = rt->alloc_device(bytes);
        scratch_allocs.push_back({p, bytes});
        return p;
    }

    void ensure_scratch(int rows) {
        const int want = std::max(rows, kMaxVerify);
        if (want <= scratch_rows) return;
        rt->sync();
        for (auto& p : scratch_allocs) rt->free_device(p.first, p.second);
        scratch_allocs.clear();

        const size_t M = (size_t)want;
        const size_t D = (size_t)cfg.dim;
        const size_t QKV = (size_t)local_gdp_qkv();
        const size_t GO = (size_t)local_gdp_out();
        const size_t Hv = (size_t)local_gdp_hv();
        const size_t H_loc = (size_t)local_dsa_heads();
        const size_t H256 = H_loc * (size_t)cfg.head_dim;
        const size_t H_idx = (size_t)std::max(cfg.dsa_n_heads, cfg.mtp_dsa_n_heads);
        const size_t topk_dsa = (size_t)std::max(cfg.dsa_topk, cfg.mtp_dsa_topk);
        const size_t E = (size_t)cfg.num_experts;
        const size_t TK = (size_t)cfg.num_experts_per_tok;
        const size_t L = (size_t)cfg.expert_latent_dim;
        const size_t I = (size_t)cfg.expert_hidden_dim;
        const size_t I_sh = (size_t)local_shared_i();
        const size_t HD = (size_t)local_hd();
        const size_t V_loc = (size_t)local_vocab();
        const size_t M_log = (size_t)std::min(want, kMaxVerify);

        s_emb = alloc_scratch(M * D * 2);
        s_streams = alloc_scratch(M * 3 * D * 2);
        s_x = alloc_scratch(M * D * 2);
        s_sc_x = alloc_scratch(M * D * 2);
        s_mixer_out = alloc_scratch(M * D * 2);
        s_ffn_out = alloc_scratch(M * D * 2);
        s_shared_out = alloc_scratch(M * D * 2);
        // Disjoint mixer arena: GDP (qkvg + conv) and DSA (qkv + attn) never execute concurrently -> saves ~132 MiB at M=4096!
        const size_t gdp_qkvg_b = (M * (QKV + GO + Hv * 4) * 2 + 255) & ~255ULL;
        const size_t gdp_conv_b = (M * QKV * 2 + 255) & ~255ULL;
        const size_t dsa_qkv_b = (M * (H256 + 512) * 2 + 255) & ~255ULL;
        const size_t dsa_attn_b = (M * H256 * 2 + 255) & ~255ULL;
        uint8_t* mixer_arena = static_cast<uint8_t*>(alloc_scratch(std::max(gdp_qkvg_b + gdp_conv_b, dsa_qkv_b + dsa_attn_b)));
        s_gdp_qkvg = mixer_arena;
        s_gdp_conv = mixer_arena + gdp_qkvg_b;
        s_gdp_db = alloc_scratch(M * (Hv * 4) * 2);
        s_gdp_o = alloc_scratch(M * GO * 2);
        s_dsa_qkv = mixer_arena;
        s_dsa_attn = mixer_arena + dsa_qkv_b;
        s_idx_q_in = alloc_scratch(M * D * 2);
        s_idx_q = alloc_scratch(M * H_idx * 128 * 2);
        s_idx_kw = alloc_scratch(M * (128 + H_idx) * 2);
        s_idx_q_fp8 = alloc_scratch(M * H_idx * 128);
        s_idx_w_sc = alloc_scratch(M * H_idx * 4);
        const size_t idx_score_m = std::min<size_t>(M, kIdxScoreRows);
        const size_t max_splits = (topk_dsa + kSplitKChunk - 1) / kSplitKChunk;
        s_idx_scores = alloc_scratch(idx_score_m * (size_t)opt.max_seq_len * 4);
        s_idx_topk = alloc_scratch(M * topk_dsa * 4);
        s_dsa_part_max = alloc_scratch((size_t)kSplitKMaxM * H_loc * max_splits * 4);
        s_dsa_part_sum = alloc_scratch((size_t)kSplitKMaxM * H_loc * max_splits * 4);
        s_dsa_part_out = alloc_scratch((size_t)kSplitKMaxM * H_loc * max_splits * 256 * 4);
        s_moe_logits = alloc_scratch(M * E * 4);
        s_moe_ids = alloc_scratch(M * TK * 4);
        s_moe_w = alloc_scratch(M * TK * 4);
        s_moe_u = alloc_scratch(M * L * 2);
        // Bound 3-tier intermediate MoE buffers (s_moe_u_sorted, s_moe_h) to <= 16,384 pairs so M=4096 fits in 2.4 GiB!
        // Also alias disjoint s_dense_h with s_moe_h -> saves ~176 MiB at M=4096!
        moe_subset_pairs_cap = tier.active ? std::min<size_t>(M * TK, std::max<size_t>(M, 16384ULL)) : (M * TK);
        s_moe_u_sorted = (want > kMaxVerify) ? alloc_scratch(moe_subset_pairs_cap * L * 2) : nullptr;
        s_moe_h = alloc_scratch(std::max(moe_subset_pairs_cap * I * 2, M * HD * 2));
        s_dense_h = s_moe_h;
        s_moe_y = alloc_scratch(M * TK * L * 2);
        s_w_bf16_elems = (want > kMaxVerify) ? (2048ULL * 6144ULL) : 0ULL;
        s_w_bf16 = (s_w_bf16_elems > 0) ? alloc_scratch(s_w_bf16_elems * 2) : nullptr;
        if (want > kMaxVerify && (int)(M * TK) > moe_pinned_cap) {
            if (moe_ids_pinned) rt->free_host(moe_ids_pinned);
            if (moe_tiles_pinned) rt->free_host(moe_tiles_pinned);
            if (moe_ptok_pinned) rt->free_host(moe_ptok_pinned);
            if (moe_pmk_pinned) rt->free_host(moe_pmk_pinned);
            moe_pinned_cap = (int)(M * TK);
            moe_ids_pinned = static_cast<int32_t*>(rt->alloc_host((size_t)moe_pinned_cap * sizeof(int32_t)));
            moe_tiles_pinned = static_cast<int32_t*>(rt->alloc_host((size_t)moe_pinned_cap * 3 * sizeof(int32_t)));
            moe_ptok_pinned = static_cast<int32_t*>(rt->alloc_host((size_t)moe_pinned_cap * sizeof(int32_t)));
            moe_pmk_pinned = static_cast<int32_t*>(rt->alloc_host((size_t)moe_pinned_cap * sizeof(int32_t)));
        }
        s_moe_tiles = alloc_scratch(M * TK * 3 * 4);
        s_moe_ptok = alloc_scratch(M * TK * 4);
        s_moe_pmk = alloc_scratch(M * TK * 4);
        s_moe_tile_cnt = alloc_scratch(64);
        s_moe_lat_f32 = alloc_scratch(M * L * 4);
        s_moe_lat_bf16 = alloc_scratch(M * L * 2);
        s_shared_h = alloc_scratch(M * I_sh * 2);
        if (mtp.loaded) {
            s_mtp_cat = alloc_scratch(M * 2 * D * 2);
            s_mtp_x = alloc_scratch(M * D * 2);
            s_mtp_res = alloc_scratch(M * D * 2);
        } else {
            s_mtp_cat = nullptr;
            s_mtp_x = nullptr;
            s_mtp_res = nullptr;
        }
        if (be == cfg.num_blocks() && (opt.tp_size > 1 || opt.ep_size == 1 || opt.ep_rank == 0)) {
            s_logits = alloc_scratch(M_log * V_loc * 4);
            s_argmax_v = alloc_scratch(M_log * 256 * 4);
            s_argmax_i = alloc_scratch(M_log * 256 * 4);
            s_argmax_tok = alloc_scratch(M_log * 4);
            s_argmax_val = alloc_scratch(M_log * 4);
        }
        scratch_rows = want;
    }

    void* upload_tensor(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream, const std::string& name) {
        const auto& tv = st.get(name);
        void* dev = rt->alloc_device(tv.nbytes);
        stream.upload(st, tv, dev);
        weight_vram_bytes += tv.nbytes;
        return dev;
    }

    void* upload_tensor_slice(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                              const std::string& name, size_t byte_off, size_t byte_cnt) {
        const auto& tv = st.get(name);
        if (byte_off == 0 && byte_cnt == tv.nbytes) return upload_tensor(st, stream, name);
        std::vector<uint8_t> full(tv.nbytes);
        stream.read_host(st, tv, full.data());
        void* dev = rt->alloc_device(byte_cnt);
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(dev, full.data() + byte_off, byte_cnt);
            rt->sync();
        }
        weight_vram_bytes += byte_cnt;
        return dev;
    }

    DevLinear upload_linear_sharded(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                    const std::string& base_name, bool allow_fp8,
                                    int row_start, int row_cnt, int col_start, int col_cnt) {
        const auto& tv = st.get(base_name + ".weight");
        const int full_N = (int)tv.shape.at(0);
        const int full_K = (int)tv.shape.at(1);
        if (row_cnt <= 0) row_cnt = full_N;
        if (col_cnt <= 0) col_cnt = full_K;
        if (row_start == 0 && row_cnt == full_N && col_start == 0 && col_cnt == full_K) {
            return upload_linear(st, stream, base_name, allow_fp8);
        }
        std::vector<uint16_t> full((size_t)full_N * (size_t)full_K);
        stream.read_host(st, tv, full.data());
        std::vector<uint16_t> sub((size_t)row_cnt * (size_t)col_cnt);
        for (int r = 0; r < row_cnt; ++r) {
            std::memcpy(sub.data() + (size_t)r * (size_t)col_cnt,
                        full.data() + (size_t)(row_start + r) * (size_t)full_K + (size_t)col_start,
                        (size_t)col_cnt * sizeof(uint16_t));
        }
        DevLinear lin;
        lin.N = row_cnt;
        lin.K = col_cnt;
        const bool want_fp8 = allow_fp8 && using_fp8_dense && (lin.K % 32 == 0);
        if (want_fp8) {
            std::vector<uint8_t> q, sc;
            quantize_bf16_to_fp8_1x32(sub.data(), lin.N, lin.K, q, sc);
            lin.is_fp8 = true;
            lin.w_dev = rt->alloc_device(q.size());
            lin.w_sc_dev = rt->alloc_device(sc.size());
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(lin.w_dev, q.data(), q.size());
                rt->h2d(lin.w_sc_dev, sc.data(), sc.size());
                rt->sync();
            }
            lin.bytes = q.size() + sc.size();
        } else {
            lin.is_fp8 = false;
            lin.bytes = sub.size() * sizeof(uint16_t);
            lin.w_dev = rt->alloc_device(lin.bytes);
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(lin.w_dev, sub.data(), lin.bytes);
                rt->sync();
            }
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    struct ConcatSliceSpec {
        std::string base_name;
        int row_start = 0;
        int row_cnt = -1; // -1 = all rows
    };

    DevLinear upload_concat_linears_sharded(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                            const std::vector<ConcatSliceSpec>& specs, bool allow_fp8) {
        int K = 0, total_N = 0;
        const bool all_have_qscale = allow_fp8 && using_fp8_dense;
        bool any_sliced = false;
        for (const auto& sp : specs) {
            const auto& tv = st.get(sp.base_name + ".weight");
            const int full_N = (int)tv.shape.at(0);
            const int rc = (sp.row_cnt > 0) ? sp.row_cnt : full_N;
            if (sp.row_start != 0 || rc != full_N) any_sliced = true;
            if (K == 0) K = (int)tv.shape.at(1);
            else if (K != (int)tv.shape.at(1)) throw std::runtime_error("NemoChonk: concat K mismatch on " + sp.base_name);
            total_N += rc;
        }
        if (!any_sliced) {
            std::vector<std::string> names;
            names.reserve(specs.size());
            for (const auto& sp : specs) names.push_back(sp.base_name);
            return upload_concat_linears(st, stream, names, allow_fp8);
        }
        DevLinear lin;
        lin.N = total_N;
        lin.K = K;
        if (all_have_qscale && (K % 32 == 0)) {
            lin.is_fp8 = true;
            const size_t q_bytes = (size_t)total_N * (size_t)K;
            const size_t sc_bytes = (size_t)total_N * (size_t)(K / 32);
            lin.w_dev = rt->alloc_device(q_bytes);
            lin.w_sc_dev = rt->alloc_device(sc_bytes);
            size_t row_off = 0;
            for (const auto& sp : specs) {
                const auto& tv = st.get(sp.base_name + ".weight");
                const int full_N = (int)tv.shape.at(0);
                const int rc = (sp.row_cnt > 0) ? sp.row_cnt : full_N;
                std::vector<uint16_t> full((size_t)full_N * (size_t)K);
                stream.read_host(st, tv, full.data());
                std::vector<uint8_t> q, sc;
                quantize_bf16_to_fp8_1x32(full.data() + (size_t)sp.row_start * (size_t)K, rc, K, q, sc);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(static_cast<uint8_t*>(lin.w_dev) + row_off * (size_t)K, q.data(), q.size());
                    rt->h2d(static_cast<uint8_t*>(lin.w_sc_dev) + row_off * (size_t)(K / 32), sc.data(), sc.size());
                    rt->sync();
                }
                row_off += (size_t)rc;
            }
            lin.bytes = q_bytes + sc_bytes;
        } else {
            lin.is_fp8 = false;
            const size_t total_bytes = (size_t)total_N * (size_t)K * 2;
            lin.w_dev = rt->alloc_device(total_bytes);
            size_t row_off = 0;
            for (const auto& sp : specs) {
                const auto& tv = st.get(sp.base_name + ".weight");
                const int full_N = (int)tv.shape.at(0);
                const int rc = (sp.row_cnt > 0) ? sp.row_cnt : full_N;
                std::vector<uint16_t> full((size_t)full_N * (size_t)K);
                stream.read_host(st, tv, full.data());
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(static_cast<uint8_t*>(lin.w_dev) + row_off * (size_t)K * 2,
                            full.data() + (size_t)sp.row_start * (size_t)K,
                            (size_t)rc * (size_t)K * 2);
                    rt->sync();
                }
                row_off += (size_t)rc;
            }
            lin.bytes = total_bytes;
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_i8_row_linear_sharded(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                           const std::string& base_name, int row_start, int row_cnt) {
        const auto& tv = st.get(base_name + ".weight");
        const int full_N = (int)tv.shape.at(0);
        const int K = (int)tv.shape.at(1);
        if (row_cnt <= 0) row_cnt = full_N;
        if (row_start == 0 && row_cnt == full_N) return upload_i8_row_linear(st, stream, base_name);
        std::vector<uint16_t> full((size_t)full_N * (size_t)K);
        stream.read_host(st, tv, full.data());
        const uint16_t* src_base = full.data() + (size_t)row_start * (size_t)K;
        DevLinear lin;
        lin.N = row_cnt;
        lin.K = K;
        lin.is_i8_row = true;
        std::vector<int8_t> q((size_t)lin.N * (size_t)K);
        std::vector<float> sc((size_t)lin.N);
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int ti = 0; ti < n_threads; ++ti) {
            const int r0 = (lin.N * ti) / n_threads;
            const int r1 = (lin.N * (ti + 1)) / n_threads;
            workers.emplace_back([&, r0, r1] {
                for (int n = r0; n < r1; ++n) {
                    const uint16_t* srow = src_base + (size_t)n * (size_t)K;
                    int8_t* qrow = q.data() + (size_t)n * (size_t)K;
                    float amax = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        float av = std::fabs(nc_bf2f_cpu(srow[k]));
                        if (av > amax) amax = av;
                    }
                    float s = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    sc[(size_t)n] = s;
                    for (int k = 0; k < K; ++k) {
                        int v = (int)std::nearbyint(nc_bf2f_cpu(srow[k]) * inv);
                        qrow[k] = (int8_t)std::clamp(v, -127, 127);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        lin.w_dev = rt->alloc_device(q.size());
        lin.w_sc_dev = rt->alloc_device(sc.size() * sizeof(float));
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(lin.w_dev, q.data(), q.size());
            rt->h2d(lin.w_sc_dev, sc.data(), sc.size() * sizeof(float));
            rt->sync();
        }
        lin.bytes = q.size() + sc.size() * sizeof(float);
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_linear(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                            const std::string& base_name, bool allow_fp8) {
        const auto& tv = st.get(base_name + ".weight");
        DevLinear lin;
        lin.N = (int)tv.shape.at(0);
        lin.K = (int)tv.shape.at(1);
        const bool want_fp8 = allow_fp8 && using_fp8_dense && (lin.K % 32 == 0);
        if (want_fp8) {
            std::vector<uint16_t> bf16((size_t)lin.N * (size_t)lin.K);
            stream.read_host(st, tv, bf16.data());
            std::vector<uint8_t> q, sc;
            quantize_bf16_to_fp8_1x32(bf16.data(), lin.N, lin.K, q, sc);
            lin.is_fp8 = true;
            lin.w_dev = rt->alloc_device(q.size());
            lin.w_sc_dev = rt->alloc_device(sc.size());
            {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(lin.w_dev, q.data(), q.size());
                rt->h2d(lin.w_sc_dev, sc.data(), sc.size());
                rt->sync();
            }
            lin.bytes = q.size() + sc.size();
        } else {
            lin.is_fp8 = false;
            lin.w_dev = rt->alloc_device(tv.nbytes);
            stream.upload(st, tv, lin.w_dev);
            lin.bytes = tv.nbytes;
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_concat_linears(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                    const std::vector<std::string>& base_names, bool allow_fp8) {
        int K = 0, total_N = 0;
        const bool all_have_qscale = allow_fp8 && using_fp8_dense;
        for (const auto& bn : base_names) {
            const auto& tv = st.get(bn + ".weight");
            if (K == 0) K = (int)tv.shape.at(1);
            else if (K != (int)tv.shape.at(1)) throw std::runtime_error("NemoChonk: concat K mismatch on " + bn);
            total_N += (int)tv.shape.at(0);
        }
        DevLinear lin;
        lin.N = total_N;
        lin.K = K;
        if (all_have_qscale && (K % 32 == 0)) {
            lin.is_fp8 = true;
            const size_t q_bytes = (size_t)total_N * (size_t)K;
            const size_t sc_bytes = (size_t)total_N * (size_t)(K / 32);
            lin.w_dev = rt->alloc_device(q_bytes);
            lin.w_sc_dev = rt->alloc_device(sc_bytes);
            size_t row_off = 0;
            for (const auto& bn : base_names) {
                const auto& tv = st.get(bn + ".weight");
                const int n_i = (int)tv.shape.at(0);
                std::vector<uint16_t> bf16((size_t)n_i * (size_t)K);
                stream.read_host(st, tv, bf16.data());
                std::vector<uint8_t> q, sc;
                quantize_bf16_to_fp8_1x32(bf16.data(), n_i, K, q, sc);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->h2d(static_cast<uint8_t*>(lin.w_dev) + row_off * (size_t)K, q.data(), q.size());
                    rt->h2d(static_cast<uint8_t*>(lin.w_sc_dev) + row_off * (size_t)(K / 32), sc.data(), sc.size());
                    rt->sync();
                }
                row_off += (size_t)n_i;
            }
            lin.bytes = q_bytes + sc_bytes;
        } else {
            lin.is_fp8 = false;
            const size_t total_bytes = (size_t)total_N * (size_t)K * 2;
            lin.w_dev = rt->alloc_device(total_bytes);
            size_t byte_off = 0;
            for (const auto& bn : base_names) {
                const auto& tv = st.get(bn + ".weight");
                stream.upload(st, tv, static_cast<uint8_t*>(lin.w_dev) + byte_off);
                byte_off += tv.nbytes;
            }
            lin.bytes = total_bytes;
        }
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    DevLinear upload_i8_row_linear(const SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                                   const std::string& base_name) {
        const auto& tv = st.get(base_name + ".weight");
        DevLinear lin;
        lin.N = (int)tv.shape.at(0);
        lin.K = (int)tv.shape.at(1);
        lin.is_i8_row = true;
        std::vector<uint16_t> bf16((size_t)lin.N * (size_t)lin.K);
        stream.read_host(st, tv, bf16.data());
        std::vector<int8_t> q((size_t)lin.N * (size_t)lin.K);
        std::vector<float> sc((size_t)lin.N);
        const int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        for (int ti = 0; ti < n_threads; ++ti) {
            const int r0 = (lin.N * ti) / n_threads;
            const int r1 = (lin.N * (ti + 1)) / n_threads;
            workers.emplace_back([&, r0, r1] {
                for (int n = r0; n < r1; ++n) {
                    const uint16_t* srow = bf16.data() + (size_t)n * (size_t)lin.K;
                    int8_t* qrow = q.data() + (size_t)n * (size_t)lin.K;
                    float amax = 0.0f;
                    for (int k = 0; k < lin.K; ++k) {
                        float av = std::fabs(nc_bf2f_cpu(srow[k]));
                        if (av > amax) amax = av;
                    }
                    float s = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    sc[(size_t)n] = s;
                    for (int k = 0; k < lin.K; ++k) {
                        int v = (int)std::nearbyint(nc_bf2f_cpu(srow[k]) * inv);
                        qrow[k] = (int8_t)std::clamp(v, -127, 127);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        lin.w_dev = rt->alloc_device(q.size());
        lin.w_sc_dev = rt->alloc_device(sc.size() * sizeof(float));
        {
            L0Runtime::DmaUnwindGuard guard(*rt);
            rt->h2d(lin.w_dev, q.data(), q.size());
            rt->h2d(lin.w_sc_dev, sc.data(), sc.size() * sizeof(float));
            rt->sync();
        }
        lin.bytes = q.size() + sc.size() * sizeof(float);
        weight_vram_bytes += lin.bytes;
        return lin;
    }

    // Dispatch BF16, W8A16 per-row INT8, or FP8 linear: C[M, c_stride] (at c_col_off) = A[M, a_stride] @ W[N, K]^T.
    // For M <= 4 (decode & Depth-3 MTP verify): uses high-bandwidth 128-GRF vectorized multi-row GEMV
    // (8 SGs/WG = 8 rows/WG; or 1 row/WG 4-SG K-split for narrow BF16 routers) reading weights ONCE across M=1..4
    // with fixed ascending K order -> bit-exact M-invariance (ndiff=0)!
    // For M > 4 (prefill): uses 256-GRF XMX Tensor Core blocked GEMM!
    void run_linear(const DevLinear& W, void* A, void* C, int M, int a_stride,
                    int c_stride, int c_col_off = 0, bool out_f32 = false,
                    int ts_layer = -2, const char* ts_name = nullptr) {
        auto dispatch = [&]() {
            if (W.is_i8_row) {
                const uint32_t n_wg = (uint32_t)((W.N + 7) / 8);
                for (int r0 = 0; r0 < M; r0 += 4) {
                    const int nr = std::min(4, M - r0);
                    void* a_ptr = static_cast<uint8_t*>(A) + (size_t)r0 * (size_t)a_stride * 2;
                    void* c_ptr = static_cast<uint8_t*>(C) + (size_t)r0 * (size_t)c_stride * (out_f32 ? 4 : 2);
                    rt->launch(k_i8_row_gemv, n_wg, 1, 1, 128, 1, 1,
                               a_ptr, W.w_dev, W.w_sc_dev, c_ptr, nr, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
                }
                return;
            }
            if (out_f32 && !W.is_fp8 && M <= 4 && W.N <= 1024 && (W.K % 512 == 0)) {
                rt->launch(k_bf16_narrow_gemv_f32, (uint32_t)W.N, 1, 1, 64, 1, 1,
                           A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                return;
            }
            if (M <= 4 && (W.K % 128 == 0)) {
                const uint32_t n_wg = (uint32_t)((W.N + 7) / 8);
                if (W.is_fp8) {
                    if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                    rt->launch(k_fp8_gemv, n_wg, 1, 1, 128, 1, 1,
                               A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
                } else {
                    rt->launch(k_bf16_gemv, n_wg, 1, 1, 128, 1, 1,
                               A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
                }
                return;
            }
            // Small prefill tail chunks (M=5..8) on FP8 weights run faster as 2 batched 4-row GEMVs than underfilled 32-row XMX
            if (W.is_fp8 && M <= 8 && (W.K % 128 == 0)) {
                if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                const uint32_t n_wg = (uint32_t)((W.N + 7) / 8);
                for (int r0 = 0; r0 < M; r0 += 4) {
                    const int nr = std::min(4, M - r0);
                    void* a_ptr = static_cast<uint8_t*>(A) + (size_t)r0 * (size_t)a_stride * 2;
                    void* c_ptr = static_cast<uint8_t*>(C) + (size_t)r0 * (size_t)c_stride * 2;
                    rt->launch(k_fp8_gemv, n_wg, 1, 1, 128, 1, 1,
                               a_ptr, W.w_dev, W.w_sc_dev, c_ptr, nr, W.N, W.K, a_stride, c_stride, c_col_off);
                }
                return;
            }
            const uint32_t m_groups = (uint32_t)((M + 31) / 32);
            if (W.is_fp8) {
                if (out_f32) throw std::runtime_error("NemoChonk: FP8 linear does not support FP32 output");
                if (s_w_bf16 != nullptr && (W.K % 256 == 0) && s_w_bf16_elems >= (size_t)128 * (size_t)W.K) {
                    const int strip_n = std::max(128, (int)((s_w_bf16_elems / (size_t)W.K) & ~127ULL));
                    const int K32 = W.K >> 5;
                    for (int n0 = 0; n0 < W.N; n0 += strip_n) {
                        const int nr = std::min(strip_n, W.N - n0);
                        void* wp = static_cast<uint8_t*>(W.w_dev) + (size_t)n0 * (size_t)W.K;
                        void* sp = static_cast<uint8_t*>(W.w_sc_dev) + (size_t)n0 * (size_t)K32;
                        rt->launch(k_fp8_dequant_bf16, (uint32_t)nr, (uint32_t)(W.K / 256), 1, 256, 1, 1,
                                   wp, sp, s_w_bf16, nr, W.K);
                        const uint32_t ng = (uint32_t)((nr + 127) / 128);
                        rt->launch(k_bf16_xmx_gemm, m_groups * ng, 1, 1, 128, 1, 1,
                                   A, s_w_bf16, C, M, nr, W.K, a_stride, c_stride, c_col_off + n0, 0);
                    }
                    return;
                }
                const uint32_t n_groups = (uint32_t)((W.N + 127) / 128);
                rt->launch(k_fp8_xmx_gemm, m_groups * n_groups, 1, 1, 128, 1, 1,
                           A, W.w_dev, W.w_sc_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off);
            } else {
                const uint32_t n_groups = (uint32_t)((W.N + 127) / 128);
                rt->launch(k_bf16_xmx_gemm, m_groups * n_groups, 1, 1, 128, 1, 1,
                           A, W.w_dev, C, M, W.N, W.K, a_stride, c_stride, c_col_off, out_f32 ? 1 : 0);
            }
        };
        if (ts_name != nullptr) {
            rt->ts_project(M, ts_layer, ts_name, [&] { return W.bytes; }, dispatch);
        } else {
            dispatch();
        }
    }

    void tp2_allreduce_bf16(int M, int H, void* buf) {
        Dsv41EpPeer* peer = opt.ep_peer;
        const int rank = tp_rank();
        const int other = 1 - rank;
        if (peer->p2p) {
            if (M <= kDsv41EpSmallMaxRows && (H % 8 == 0)) {
                ++tp_epoch;
                const int slot_bf16_stride = (int)(tp_slot_bytes / sizeof(uint16_t));
                rt->launch(k_tp2_ar_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                           buf, tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                           rank, M, H, slot_bf16_stride);
                return;
            }
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t elems = (size_t)nr * (size_t)H;
                const size_t bytes = elems * sizeof(uint16_t);
                void* src = static_cast<uint8_t*>(buf) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
                const uint32_t ep = ++tp_epoch;
                const uint32_t slot = ep & 1u;
                void* peer_slot = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)slot * tp_slot_bytes;
                void* my_slot = static_cast<uint8_t*>(tp_recv_dev) + (size_t)slot * tp_slot_bytes;
                rt->d2d(peer_slot, src, bytes);
                rt->barrier();
                rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rank);
                rt->barrier();
                rt->launch(k_tp2_reduce_bf16, (uint32_t)((elems + 255) / 256), 1, 1, 256, 1, 1,
                           src, my_slot, (int64_t)elems, rank);
            }
        } else {
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t elems = (size_t)nr * (size_t)H;
                const size_t bytes = elems * sizeof(uint16_t);
                void* src = static_cast<uint8_t*>(buf) + (size_t)r0 * (size_t)H * sizeof(uint16_t);
                rt->d2h(tp_host_buf, src, bytes);
                rt->sync();
                peer->host_barrier(2);
                rt->h2d(tp_recv_dev, peer->rank_host[other], bytes);
                rt->launch(k_tp2_reduce_bf16, (uint32_t)((elems + 255) / 256), 1, 1, 256, 1, 1,
                           src, tp_recv_dev, (int64_t)elems, rank);
                rt->sync();
                peer->host_barrier(2);
            }
        }
    }

    void run_dsa(DsaWeights& dsa, void* x_norm, void* out_buf, int M, int start_pos, bool fp8_kv, int topk,
                 int ts_layer = -2) {
        const int D = cfg.dim;
        const int H = local_dsa_heads();
        const int H256 = H * cfg.head_dim;
        const int qkv_stride = H256 + 512;
        const int seq_len = start_pos + M;

        // 1. Fused QKV projection -> [M, H*256 + 256 + 256]
        run_linear(dsa.wqkv, x_norm, s_dsa_qkv, M, D, qkv_stride, 0, false, ts_layer, "dsa_wqkv");

        // 2. Store K & V into KV cache
        if (fp8_kv) {
            rt->launch(k_dsa_kv_store_fp8, (uint32_t)M, 4, 1, 128, 1, 1,
                       s_dsa_qkv, s_dsa_qkv, dsa.kv_cache, start_pos,
                       qkv_stride, H256, qkv_stride, H256 + 256);
        } else {
            rt->launch(k_dsa_kv_store_bf16, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_dsa_qkv, s_dsa_qkv, dsa.kv_cache, start_pos,
                       qkv_stride, H256, qkv_stride, H256 + 256);
        }

        // 3. Always update Indexer K cache so future long-context steps (> topk) have exact keys (zero d2d_2d!).
        const int n_idx_heads = dsa.idx_wq_b.N / 128;
        const int kw_stride = 128 + n_idx_heads;
        if (dsa.has_indexer) {
            run_linear(dsa.idx_wk_wproj, x_norm, s_idx_kw, M, D, kw_stride, 0, false);
            rt->launch(k_dsa_idx_k_store_fp8, (uint32_t)M, 1, 1, 128, 1, 1,
                       s_idx_kw, dsa.idx_k_ln_w, dsa.idx_k_ln_b, dsa.idx_k_fp8, dsa.idx_k_sc,
                       start_pos, kw_stride, cfg.dsa_norm_eps);
        }

        // 4. Only run indexer Q + scoring + radix top-k when seq_len > topk!
        //    Sub-batch scoring+topk in <= kIdxScoreRows (32) rows so s_idx_scores stays bounded even at 256K-1M!
        const bool is_sparse = dsa.has_indexer && (seq_len > topk);
        if (is_sparse) {
            rt->launch(k_layernorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       x_norm, dsa.idx_q_ln_w, dsa.idx_q_ln_b, s_idx_q_in, D, cfg.dsa_norm_eps);
            run_linear(dsa.idx_wq_b, s_idx_q_in, s_idx_q, M, D, n_idx_heads * 128, 0, false);
            const float w_scale = 1.0f / (std::sqrt(128.0f) * std::sqrt((float)n_idx_heads));
            rt->launch(k_dsa_idx_q_quant_fp8, (uint32_t)M, (uint32_t)n_idx_heads, 1, 128, 1, 1,
                       s_idx_q, s_idx_kw, s_idx_q_fp8, s_idx_w_sc, n_idx_heads, kw_stride, 128, w_scale);
            const uint32_t score_gx = (uint32_t)((seq_len + 127) / 128);
            for (int m0 = 0; m0 < M; m0 += kIdxScoreRows) {
                const int nm = std::min(kIdxScoreRows, M - m0);
                void* q_ptr = static_cast<uint8_t*>(s_idx_q_fp8) + (size_t)m0 * (size_t)n_idx_heads * 128;
                void* w_ptr = static_cast<uint8_t*>(s_idx_w_sc) + (size_t)m0 * (size_t)n_idx_heads * 4;
                void* tk_ptr = static_cast<uint8_t*>(s_idx_topk) + (size_t)m0 * (size_t)topk * 4;
                rt->launch(k_dsa_idx_score_fp8, score_gx, (uint32_t)nm, 1, 128, 1, 1,
                           q_ptr, w_ptr, dsa.idx_k_fp8, dsa.idx_k_sc, s_idx_scores,
                           start_pos + m0, seq_len, n_idx_heads);
                rt->launch(k_dsa_topk_sorted, (uint32_t)nm, 1, 1, 256, 1, 1,
                           s_idx_scores, tk_ptr, start_pos + m0, seq_len, topk);
            }
        }

        // 5. Split-K FlashDecoding for decode/verify (M <= 8: 64-key chunks -> saturates all 32 Xe-cores, 100% M-invariant!)
        //    256-GRF XMX DPAS MQA FlashAttention for FP8 KV prefill (M > 8 -> 8x lower KV traffic + Tensor Cores!).
        const float attn_scale = 1.0f / std::sqrt((float)cfg.head_dim);
        if (M <= kSplitKMaxM) {
            const int max_steps = is_sparse ? topk : seq_len;
            const int n_splits = std::max(1, (max_steps + kSplitKChunk - 1) / kSplitKChunk);
            ze_kernel_handle_t k_sk = fp8_kv ? k_dsa_attn_fp8_splitk : k_dsa_attn_bf16_splitk;
            rt->launch(k_sk, (uint32_t)((H + 3) / 4), (uint32_t)M, (uint32_t)n_splits, 64, 1, 1,
                       s_dsa_qkv, dsa.kv_cache, s_idx_topk, s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out,
                       start_pos, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale, n_splits);
            rt->launch(k_dsa_splitk_reduce, (uint32_t)H, (uint32_t)M, 1, 64, 1, 1,
                       s_dsa_part_max, s_dsa_part_sum, s_dsa_part_out, s_dsa_attn, H, n_splits);
        } else if (fp8_kv && (H % 8 == 0)) {
            rt->launch(k_dsa_attn_fp8_xmx, (uint32_t)(H / 8), (uint32_t)M, 1, 32, 1, 1,
                       s_dsa_qkv, dsa.kv_cache, s_idx_topk, s_dsa_attn,
                       start_pos, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale);
        } else {
            ze_kernel_handle_t k_attn = fp8_kv ? k_dsa_attn_fp8 : k_dsa_attn_bf16;
            rt->launch(k_attn, (uint32_t)((H + 3) / 4), (uint32_t)M, 1, 64, 1, 1,
                       s_dsa_qkv, dsa.kv_cache, s_idx_topk, s_dsa_attn,
                       start_pos, H, qkv_stride, topk, is_sparse ? 1 : 0, attn_scale);
        }

        // 6. Output projection (+ TP-2 AllReduce)
        run_linear(dsa.wo, s_dsa_attn, out_buf, M, H256, D, 0, false, ts_layer, "dsa_wo");
        if (tp_size() > 1) {
            tp2_allreduce_bf16(M, D, out_buf);
        }
    }

    void ep2_allreduce_latent(int M, int L, void* local_f32_buf, void* norm_w, void* out_bf16) {
        Dsv41EpPeer* peer = opt.ep_peer;
        const int rank = eff_ep_rank();
        const int other = 1 - rank;
        if (peer->p2p) {
            if (M <= kDsv41EpSmallMaxRows && (L % 4 == 0)) {
                ++tp_epoch;
                const int slot_f32_stride = (int)(tp_slot_bytes / sizeof(float));
                rt->launch(k_tp2_ar_latent_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           local_f32_buf, norm_w, out_bf16,
                           tp_peer_bufs_dev, tp_peer_flags_dev, tp_sync_dev,
                           rank, L, slot_f32_stride, cfg.norm_eps);
                return;
            }
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t bytes = (size_t)nr * (size_t)L * sizeof(float);
                void* src_chunk = static_cast<uint8_t*>(local_f32_buf) + (size_t)r0 * (size_t)L * sizeof(float);
                void* dst_bf16 = static_cast<uint8_t*>(out_bf16) + (size_t)r0 * (size_t)L * sizeof(uint16_t);
                const uint32_t ep = ++tp_epoch;
                const uint32_t slot = ep & 1u;
                void* peer_slot = static_cast<uint8_t*>(peer->rank_recv[other]) + (size_t)slot * tp_slot_bytes;
                void* my_slot = static_cast<uint8_t*>(tp_recv_dev) + (size_t)slot * tp_slot_bytes;
                rt->d2d(peer_slot, src_chunk, bytes);
                rt->barrier();
                rt->launch(k_tp2_barrier_peer, 1, 1, 1, 1, 1, 1, tp_peer_flags_dev, tp_sync_dev, rank);
                rt->barrier();
                rt->launch(k_ep2_latent_sum_rmsnorm, (uint32_t)nr, 1, 1, 256, 1, 1,
                           src_chunk, my_slot, norm_w, dst_bf16, L, cfg.norm_eps);
            }
        } else {
            for (int r0 = 0; r0 < M; r0 += kTpArMaxRows) {
                const int nr = std::min(kTpArMaxRows, M - r0);
                const size_t bytes = (size_t)nr * (size_t)L * sizeof(float);
                void* src_chunk = static_cast<uint8_t*>(local_f32_buf) + (size_t)r0 * (size_t)L * sizeof(float);
                void* dst_bf16 = static_cast<uint8_t*>(out_bf16) + (size_t)r0 * (size_t)L * sizeof(uint16_t);
                rt->d2h(tp_host_buf, src_chunk, bytes);
                rt->sync();
                peer->host_barrier(2);
                rt->h2d(tp_recv_dev, peer->rank_host[other], bytes);
                rt->launch(k_ep2_latent_sum_rmsnorm, (uint32_t)nr, 1, 1, 256, 1, 1,
                           src_chunk, tp_recv_dev, norm_w, dst_bf16, L, cfg.norm_eps);
                rt->sync();
                peer->host_barrier(2);
            }
        }
    }

    void run_moe(MoeLayerWeights& moe, void* routed_in, void* shared_in, void* out_routed, void* out_shared,
                 int M, int layer_tag) {
        const int D = cfg.dim;
        const int E = cfg.num_experts;
        const int TK = cfg.num_experts_per_tok;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int I_sh = local_shared_i();
        const int ep_sz = eff_ep_size();
        const int ep_rk = eff_ep_rank();

        // 1. Shared expert (runs on shared_in; sharded across hidden dim I_sh in --tp 2!)
        run_linear(moe.shared_w1, shared_in, s_shared_h, M, D, I_sh, 0, false, layer_tag, "moe_sh_w1");
        const int64_t sh_tot = (int64_t)M * I_sh;
        rt->launch(k_clamped_relu2, (uint32_t)((sh_tot + 255) / 256), 1, 1, 256, 1, 1,
                   s_shared_h, s_shared_h, sh_tot, cfg.squared_relu_tanh_clamp_scale,
                   1.0f / cfg.squared_relu_tanh_clamp_scale);
        run_linear(moe.shared_w2, s_shared_h, out_shared, M, I_sh, D, 0, false, layer_tag, "moe_sh_w2");

        // 2. Router logits [M, E] FP32 + top-k sigmoid selection
        run_linear(moe.gate, routed_in, s_moe_logits, M, D, E, 0, true, layer_tag, "moe_router");
        rt->launch(k_router_topk, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_moe_logits, moe.router_bias, s_moe_ids, s_moe_w,
                   E, TK, cfg.routed_scale, cfg.router_bias_on_logits ? 1 : 0);

        // 3. Latent down-projection u = routed_in @ down_proj^T [M, L]
        run_linear(moe.down_proj, routed_in, s_moe_u, M, D, L, 0, false, layer_tag, "moe_down");

        // 4. Routed MXFP4 experts:
        //    - M <= 4 (decode & verify): direct 2-row vectorized uint2 kernel (zero host sync when resident, ndiff=0!)
        //    - M > 4 (prefill): 32M x 128N SLM-shared XMX DPAS grouped MXFP4 (32 tokens/tile)!
        void* w1_ptr = moe.resident ? moe.w1_u8 : tier.w1_slab;
        void* w1s_ptr = moe.resident ? moe.w1_sc_u8 : tier.w1s_slab;
        void* w2_ptr = moe.resident ? moe.w2_u8 : tier.w2_slab;
        void* w2s_ptr = moe.resident ? moe.w2_sc_u8 : tier.w2s_slab;

        const size_t one_exp_b = (size_t)I * (size_t)(L / 2) + (size_t)I * (size_t)(L / 32)
                               + (size_t)L * (size_t)(I / 2) + (size_t)L * (size_t)(I / 32);
        const bool use_grouped = (M > 4) && (s_moe_u_sorted != nullptr);
        if (!moe.resident || use_grouped) {
            const int total_mk = M * TK;
            std::vector<int32_t> host_ids_vec;
            int32_t* host_ids = nullptr;
            if (moe_ids_pinned != nullptr && total_mk <= moe_pinned_cap) {
                host_ids = moe_ids_pinned;
                rt->d2h(host_ids, s_moe_ids, (size_t)total_mk * sizeof(int32_t));
                rt->sync();
            } else {
                host_ids_vec.resize((size_t)total_mk);
                host_ids = host_ids_vec.data();
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->d2h(host_ids, s_moe_ids, (size_t)total_mk * sizeof(int32_t));
                rt->sync();
            }
            int32_t smap[1024];
            if (E > 1024) throw std::runtime_error("NemoChonk: E > 1024 unsupported in fast smap");
            for (int e = 0; e < E; ++e) smap[e] = -1;

            // Fast path A: 3-tier zero-thrash double-buffered stripe prefill (M > 4, !moe.resident)!
            // Partitions touched experts into {VRAM hits, RAM stripes, NVMe stripes} with 8-thread parallel
            // NVMe reads overlapped against GPU XMX compute -> zero hot VRAM eviction, 100% bit-exact ndiff=0!
            if (!moe.resident && use_grouped && tier.stripe_cap > 0) {
                std::vector<int32_t> exp_counts((size_t)E, 0);
                std::vector<int> touched;
                touched.reserve((size_t)std::min(E, total_mk));
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                        if (exp_counts[(size_t)e] == 0) touched.push_back(e);
                        ++exp_counts[(size_t)e];
                    }
                }
                std::vector<int32_t> exp_offs((size_t)E, 0);
                int run_e = 0;
                for (int e = 0; e < E; ++e) {
                    exp_offs[(size_t)e] = run_e;
                    run_e += exp_counts[(size_t)e];
                }
                std::vector<int32_t> exp_pmk((size_t)run_e), exp_ptok((size_t)run_e);
                std::vector<int32_t> cur_e = exp_offs;
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && dsv41_ep_owns(e, ep_rk, ep_sz)) {
                        const int pos = cur_e[(size_t)e]++;
                        exp_pmk[(size_t)pos] = mk;
                        exp_ptok[(size_t)pos] = mk / TK;
                    }
                }

                // Partition touched experts into VRAM hits, Host-RAM hits, and Cold NVMe misses
                std::vector<std::pair<int, int>> vram_pairs;
                std::vector<std::pair<int, int>> ram_list;
                std::vector<int> disk_list;
                vram_pairs.reserve(touched.size());
                ram_list.reserve(touched.size());
                disk_list.reserve(touched.size());
                for (int e : touched) {
                    const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                    auto vit = tier.vram_map.find(key);
                    if (vit != tier.vram_map.end()) {
                        tier.vram_lru.erase(vit->second.second);
                        tier.vram_lru.push_front(key);
                        vit->second.second = tier.vram_lru.begin();
                        vram_pairs.push_back({e, vit->second.first});
                        ++tier.hits_vram;
                        continue;
                    }
                    auto hit = tier.host_map.find(key);
                    if (hit != tier.host_map.end()) {
                        tier.host_lru.erase(hit->second.second);
                        tier.host_lru.push_front(key);
                        hit->second.second = tier.host_lru.begin();
                        ram_list.push_back({e, hit->second.first});
                        ++tier.hits_host;
                    } else {
                        disk_list.push_back(e);
                    }
                }

                // Helper to run grouped XMX w1+w2 for an arbitrary subset of (expert_id, vram_slot) pairs,
                // automatically chunking into <= moe_subset_pairs_cap mini-batches so M=4096 uses fixed 224 MiB s_moe_h!
                auto dispatch_chunk = [&](const std::pair<int, int>* sub_ptr, size_t sub_n, int sub_pairs) {
                    if (sub_n == 0 || sub_pairs == 0) return;
                    std::vector<int32_t> tiles_v, ptok_v, pmk_v;
                    int32_t* tiles_p = moe_tiles_pinned;
                    int32_t* ptok_p = moe_ptok_pinned;
                    int32_t* pmk_p = moe_pmk_pinned;
                    const bool use_pinned = (tiles_p != nullptr && sub_pairs <= moe_pinned_cap);
                    if (!use_pinned) {
                        tiles_v.resize((size_t)sub_pairs * 3);
                        ptok_v.resize((size_t)sub_pairs);
                        pmk_v.resize((size_t)sub_pairs);
                        tiles_p = tiles_v.data();
                        ptok_p = ptok_v.data();
                        pmk_p = pmk_v.data();
                    }
                    int out_pos = 0;
                    int n_tiles = 0;
                    for (size_t k = 0; k < sub_n; ++k) {
                        const int e = sub_ptr[k].first;
                        const int sl = sub_ptr[k].second;
                        const int c = exp_counts[(size_t)e];
                        const int src_base = exp_offs[(size_t)e];
                        const int dst_base = out_pos;
                        std::memcpy(ptok_p + dst_base, exp_ptok.data() + src_base, (size_t)c * sizeof(int32_t));
                        std::memcpy(pmk_p + dst_base, exp_pmk.data() + src_base, (size_t)c * sizeof(int32_t));
                        out_pos += c;
                        for (int off = 0; off < c; off += 32) {
                            const int np = std::min(32, c - off);
                            tiles_p[3 * n_tiles + 0] = sl;
                            tiles_p[3 * n_tiles + 1] = dst_base + off;
                            tiles_p[3 * n_tiles + 2] = np;
                            ++n_tiles;
                        }
                    }
                    if (use_pinned) {
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)sub_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)sub_pairs * sizeof(int32_t));
                        rt->sync();
                    }
                    rt->launch(k_moe_gather_bf16, (uint32_t)sub_pairs, 1, 1, 256, 1, 1,
                               s_moe_u, s_moe_ptok, s_moe_u_sorted, L);
                    rt->launch(k_moe_w1_grouped, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                               s_moe_u_sorted, s_moe_tiles, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_grouped, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_pmk, w2_ptr, w2s_ptr, s_moe_y, L, I);
                };
                auto dispatch_subset = [&](const std::vector<std::pair<int, int>>& sub) {
                    if (sub.empty()) return;
                    const int pair_cap = (int)moe_subset_pairs_cap;
                    size_t start = 0;
                    while (start < sub.size()) {
                        size_t end = start;
                        int acc = 0;
                        while (end < sub.size()) {
                            const int c = exp_counts[(size_t)sub[end].first];
                            if (end > start && acc + c > pair_cap) break;
                            acc += c;
                            ++end;
                        }
                        dispatch_chunk(sub.data() + start, end - start, acc);
                        if (end < sub.size() && moe_tiles_pinned != nullptr) {
                            // Sync before overwriting pinned tile/ptok/pmk buffers for the next mini-batch.
                            rt->sync();
                        }
                        start = end;
                    }
                };

                const int S = tier.stripe_cap;
                const int n_disk = (int)disk_list.size();
                const int n_stripes = (n_disk + S - 1) / S;

                struct StripeTarget { int e; uint64_t key; int hslot; uint8_t* ptr; };
                std::vector<StripeTarget> stripe_targets[2];

                // Kick off stripe si of cold NVMe reads DIRECTLY into free host_slab slots (zero memcpy!) when available!
                auto submit_disk_stripe = [&](int si) {
                    const int i0 = si * S;
                    const int i1 = std::min(n_disk, i0 + S);
                    const int bank = si & 1;
                    stripe_targets[bank].clear();
                    stripe_targets[bank].reserve((size_t)(i1 - i0));
                    std::vector<ExpertTierPool::ReadJob> jobs;
                    jobs.reserve((size_t)(i1 - i0));
                    for (int i = i0; i < i1; ++i) {
                        const int e = disk_list[(size_t)i];
                        const uint64_t key = ExpertTierPool::make_key(layer_tag, e);
                        int hs = -1;
                        uint8_t* dst = nullptr;
                        if (tier.host_usable_slots > 0 && !tier.host_chunks.empty() &&
                            tier.free_host_slots.size() > 1 &&
                            tier.host_map.count(key) == 0 && tier.vram_map.count(key) == 0) {
                            hs = tier.free_host_slots.back();
                            tier.free_host_slots.pop_back();
                            dst = tier.host_slot_ptr(hs);
                        } else {
                            dst = tier.prefill_stage[bank] + (size_t)(i - i0) * tier.expert_bytes;
                        }
                        stripe_targets[bank].push_back({e, key, hs, dst});
                        jobs.push_back(tier.make_read_job(moe.disk[(size_t)e], dst));
                    }
                    if (tier.io_pool) tier.io_pool->submit(std::move(jobs));
                };
                if (n_stripes > 0) submit_disk_stripe(0);

                // Overlap 1: Run all Main-VRAM-resident experts while NVMe reads stripe 0!
                dispatch_subset(vram_pairs);
                if (!ram_list.empty() || n_stripes > 0) rt->sync();

                // Overlap 2: Stream Host-RAM-resident experts in stripes through probation VRAM banks!
                for (size_t ri = 0; ri < ram_list.size(); ri += (size_t)S) {
                    const size_t r1 = std::min(ram_list.size(), ri + (size_t)S);
                    const int bank = ((int)(ri / (size_t)S)) & 1;
                    std::vector<std::pair<int, int>> sub;
                    sub.reserve(r1 - ri);
                    for (size_t j = ri; j < r1; ++j) {
                        const int slot = tier.main_slots + bank * S + (int)(j - ri);
                        const uint8_t* src = tier.host_slot_ptr(ram_list[j].second);
                        tier.h2d_expert(*rt, slot, src, false);
                        sub.push_back({ram_list[j].first, slot});
                    }
                    dispatch_subset(sub);
                    rt->sync();
                }

                // Overlap 3: Double-buffered cold O_DIRECT NVMe stripes (read stripe si+1 while GPU computes stripe si!)
                for (int si = 0; si < n_stripes; ++si) {
                    const auto ti0 = std::chrono::steady_clock::now();
                    if (tier.io_pool) tier.io_pool->wait();
                    tier.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                    const int bank = si & 1;
                    const auto cur_targets = stripe_targets[bank];
                    for (const auto& t : cur_targets) {
                        if (t.hslot >= 0) {
                            tier.host_lru.push_front(t.key);
                            tier.host_map[t.key] = {t.hslot, tier.host_lru.begin()};
                        }
                    }
                    // Start O_DIRECT NVMe read for stripe si+1 into opposite bank BEFORE launching GPU compute on stripe si!
                    if (si + 1 < n_stripes) submit_disk_stripe(si + 1);

                    std::vector<std::pair<int, int>> sub;
                    sub.reserve(cur_targets.size());
                    for (size_t idx = 0; idx < cur_targets.size(); ++idx) {
                        const int slot = tier.main_slots + bank * S + (int)idx;
                        tier.h2d_expert(*rt, slot, cur_targets[idx].ptr, false);
                        sub.push_back({cur_targets[idx].e, slot});
                        ++tier.hits_disk;
                    }
                    dispatch_subset(sub);
                    // Sync so bank `bank` and pinned staging buffers are free before next stripe!
                    rt->sync();
                }
                tier.prob_map.clear();
            } else if (!moe.resident && !use_grouped) {
                // Fast path B: Hit-First Two-Wave Decode/Verify (M <= 4)!
                // Wave 0 (VRAM hits) runs immediately on CCS while 8-thread O_DIRECT NVMe + BCS handle misses!
                std::vector<int> unique_exps;
                unique_exps.reserve((size_t)std::min(E, total_mk));
                std::vector<uint8_t> seen((size_t)E, 0);
                for (int i = 0; i < total_mk; ++i) {
                    const int32_t e = host_ids[i];
                    if (e < 0 || e >= E) continue;
                    if (!dsv41_ep_owns(e, ep_rk, ep_sz)) continue;
                    if (seen[(size_t)e]) continue;
                    seen[(size_t)e] = 1;
                    unique_exps.push_back(e);
                }
                const uint32_t mk = (uint32_t)(M * TK);
                auto wstate = tier.begin_decode_waves(layer_tag, unique_exps, moe.disk, smap);
                if (wstate.n_vram_hits > 0) {
                    if (moe_smap_pinned[0] != nullptr) {
                        std::memcpy(moe_smap_pinned[0], smap, (size_t)E * sizeof(int32_t));
                        rt->h2d(moe.slot_map_dev, moe_smap_pinned[0], (size_t)E * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(moe.slot_map_dev, smap, (size_t)E * sizeof(int32_t));
                        rt->sync();
                    }
                    rt->launch(k_moe_w1_relu2, (uint32_t)((I + 31) / 32), mk, 1, 128, 1, 1,
                               s_moe_u, s_moe_ids, moe.slot_map_dev, w1_ptr, w1s_ptr, s_moe_h,
                               TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2, (uint32_t)((L + 31) / 32), mk, 1, 128, 1, 1,
                               s_moe_h, s_moe_ids, moe.slot_map_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    // CCS now executes Wave 0 asynchronously with ZERO host sync while O_DIRECT NVMe + BCS prepare Wave 1!
                }
                int32_t smap_w1[1024];
                for (int e = 0; e < E; ++e) smap_w1[e] = -1;
                if (tier.finish_decode_waves(*rt, wstate, smap_w1, M)) {
                    // Invalidate CCS L1/L2 caches after BCS copy engine writes into reused VRAM/probation slots!
                    if (tier.use_bcs) rt->barrier();
                    void* w1_smap_dev = s_moe_smap_w1 ? s_moe_smap_w1 : moe.slot_map_dev;
                    if (moe_smap_pinned[1] != nullptr && s_moe_smap_w1 != nullptr) {
                        std::memcpy(moe_smap_pinned[1], smap_w1, (size_t)E * sizeof(int32_t));
                        rt->h2d(w1_smap_dev, moe_smap_pinned[1], (size_t)E * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(w1_smap_dev, smap_w1, (size_t)E * sizeof(int32_t));
                        rt->sync();
                    }
                    rt->launch(k_moe_w1_relu2, (uint32_t)((I + 31) / 32), mk, 1, 128, 1, 1,
                               s_moe_u, s_moe_ids, w1_smap_dev, w1_ptr, w1s_ptr, s_moe_h,
                               TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2, (uint32_t)((L + 31) / 32), mk, 1, 128, 1, 1,
                               s_moe_h, s_moe_ids, w1_smap_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                }
            } else {
            if (moe.resident) {
                for (int e = 0; e < E; ++e) {
                    if (dsv41_ep_owns(e, ep_rk, ep_sz)) smap[e] = e / ep_sz;
                }
            } else {
                std::vector<int> unique_exps;
                unique_exps.reserve((size_t)std::min(E, total_mk));
                std::vector<uint8_t> seen((size_t)E, 0);
                for (int i = 0; i < total_mk; ++i) {
                    const int32_t e = host_ids[i];
                    if (e < 0 || e >= E) continue;
                    if (!dsv41_ep_owns(e, ep_rk, ep_sz)) continue;
                    if (seen[(size_t)e]) continue;
                    seen[(size_t)e] = 1;
                    unique_exps.push_back(e);
                }
                auto wstate = tier.begin_decode_waves(layer_tag, unique_exps, moe.disk, smap);
                (void)tier.finish_decode_waves(*rt, wstate, smap, M);
                if (tier.use_bcs) rt->barrier();
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(moe.slot_map_dev, smap, (size_t)E * sizeof(int32_t));
                rt->sync();
            }

            if (use_grouped) {
                // Zero-alloc flat counting sort into pinned host buffers!
                const int n_slots = moe.resident ? moe.local_E : tier.num_slots;
                std::vector<int32_t> counts((size_t)n_slots, 0);
                int n_pairs = 0;
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && smap[e] >= 0) {
                        ++counts[(size_t)smap[e]];
                        ++n_pairs;
                    }
                }
                std::vector<int32_t> offs((size_t)n_slots, 0);
                int run = 0;
                for (int sl = 0; sl < n_slots; ++sl) {
                    offs[(size_t)sl] = run;
                    run += counts[(size_t)sl];
                }
                std::vector<int32_t> tiles_v, ptok_v, pmk_v;
                int32_t* tiles_p = moe_tiles_pinned;
                int32_t* ptok_p = moe_ptok_pinned;
                int32_t* pmk_p = moe_pmk_pinned;
                const bool use_pinned = (tiles_p != nullptr && total_mk <= moe_pinned_cap);
                if (!use_pinned) {
                    tiles_v.resize((size_t)total_mk * 3);
                    ptok_v.resize((size_t)total_mk);
                    pmk_v.resize((size_t)total_mk);
                    tiles_p = tiles_v.data();
                    ptok_p = ptok_v.data();
                    pmk_p = pmk_v.data();
                }
                std::vector<int32_t> cur = offs;
                for (int mk = 0; mk < total_mk; ++mk) {
                    const int32_t e = host_ids[mk];
                    if (e >= 0 && e < E && smap[e] >= 0) {
                        const int pos = cur[(size_t)smap[e]]++;
                        pmk_p[pos] = mk;
                        ptok_p[pos] = mk / TK;
                    }
                }
                int n_tiles = 0;
                for (int sl = 0; sl < n_slots; ++sl) {
                    const int c = counts[(size_t)sl];
                    const int base = offs[(size_t)sl];
                    for (int off = 0; off < c; off += 32) {
                        const int np = std::min(32, c - off);
                        tiles_p[3 * n_tiles + 0] = sl;
                        tiles_p[3 * n_tiles + 1] = base + off;
                        tiles_p[3 * n_tiles + 2] = np;
                        ++n_tiles;
                    }
                }
                if (n_tiles > 0) {
                    if (use_pinned) {
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)n_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)n_pairs * sizeof(int32_t));
                    } else {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->h2d(s_moe_tiles, tiles_p, (size_t)n_tiles * 3 * sizeof(int32_t));
                        rt->h2d(s_moe_ptok, ptok_p, (size_t)n_pairs * sizeof(int32_t));
                        rt->h2d(s_moe_pmk, pmk_p, (size_t)n_pairs * sizeof(int32_t));
                        rt->sync();
                    }
                    rt->launch(k_moe_gather_bf16, (uint32_t)n_pairs, 1, 1, 256, 1, 1,
                               s_moe_u, s_moe_ptok, s_moe_u_sorted, L);
                    rt->launch(k_moe_w1_grouped, (uint32_t)((I + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                               s_moe_u_sorted, s_moe_tiles, w1_ptr, w1s_ptr, s_moe_h,
                               I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2_grouped, (uint32_t)((L + 127) / 128), (uint32_t)n_tiles, 1, 128, 1, 1,
                               s_moe_h, s_moe_tiles, s_moe_pmk, w2_ptr, w2s_ptr, s_moe_y, L, I);
                }
            } else {
                const uint32_t mk = (uint32_t)(M * TK);
                rt->ts_project(M, layer_tag, "moe_routed_mxfp4",
                    [&] { return (size_t)TK * one_exp_b / (size_t)ep_sz; },
                    [&] {
                        rt->launch(k_moe_w1_relu2, (uint32_t)((I + 31) / 32), mk, 1, 128, 1, 1,
                                   s_moe_u, s_moe_ids, moe.slot_map_dev, w1_ptr, w1s_ptr, s_moe_h,
                                   TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                        rt->launch(k_moe_w2, (uint32_t)((L + 31) / 32), mk, 1, 128, 1, 1,
                                   s_moe_h, s_moe_ids, moe.slot_map_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                    });
            }
            }
        } else if (M >= 2 && M <= 4 && (M * TK <= 64) && env_flag_on("XE_NC_SMALL_GROUP")) {
            const uint32_t mk = (uint32_t)(M * TK);
            rt->launch(k_moe_group_small_m, 1, 1, 1, 64, 1, 1,
                       s_moe_ids, moe.slot_map_dev, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, M, TK);
            rt->launch(k_moe_w1_small_grouped, (uint32_t)((I + 3) / 4), mk, 1, 64, 1, 1,
                       s_moe_u, s_moe_tiles, s_moe_ptok, s_moe_pmk, s_moe_tile_cnt, w1_ptr, w1s_ptr, s_moe_h,
                       I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
            rt->launch(k_moe_w2_small_grouped, (uint32_t)((L + 3) / 4), mk, 1, 64, 1, 1,
                       s_moe_h, s_moe_tiles, s_moe_pmk, s_moe_tile_cnt, w2_ptr, w2s_ptr, s_moe_y, L, I);
        } else {
            const uint32_t mk = (uint32_t)(M * TK);
            rt->ts_project(M, layer_tag, "moe_routed_mxfp4",
                [&] { return (size_t)TK * one_exp_b / (size_t)ep_sz; },
                [&] {
                    rt->launch(k_moe_w1_relu2, (uint32_t)((I + 31) / 32), mk, 1, 128, 1, 1,
                               s_moe_u, s_moe_ids, moe.slot_map_dev, w1_ptr, w1s_ptr, s_moe_h,
                               TK, I, L, cfg.squared_relu_tanh_clamp_scale, 1.0f / cfg.squared_relu_tanh_clamp_scale);
                    rt->launch(k_moe_w2, (uint32_t)((L + 31) / 32), mk, 1, 128, 1, 1,
                               s_moe_h, s_moe_ids, moe.slot_map_dev, w2_ptr, w2s_ptr, s_moe_y, L, I);
                });
        }

        // 5. Weighted reduce over top-k (+ EP-2/TP-2 zero-CPU-sync P2P AllReduce) + latent RMSNorm
        const int do_norm = (ep_sz == 1) ? 1 : 0;
        rt->launch(k_moe_reduce_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_moe_y, s_moe_w, s_moe_ids, moe.latent_norm_w,
                   s_moe_lat_f32, s_moe_lat_bf16, TK, L, cfg.norm_eps,
                   ep_rk, ep_sz, do_norm);
        if (ep_sz > 1) {
            ep2_allreduce_latent(M, L, s_moe_lat_f32, moe.latent_norm_w, s_moe_lat_bf16);
        }

        // 6. Latent up-projection -> [M, D] (+ in --tp 2: combine partial routed + shared and run ONE AllReduce!)
        if (tp_size() > 1) {
            const int L_loc = local_lat_k();
            void* lat_slice = static_cast<uint8_t*>(s_moe_lat_bf16) + (size_t)tp_rank() * (size_t)L_loc * 2;
            run_linear(moe.up_proj, lat_slice, out_routed, M, L, D, 0, false, layer_tag, "moe_up");
            const int64_t tot = (int64_t)M * D;
            rt->launch(k_add_bf16, (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1,
                       out_routed, out_shared, out_routed, tot);
            tp2_allreduce_bf16(M, D, out_routed);
        } else {
            run_linear(moe.up_proj, s_moe_lat_bf16, out_routed, M, L, D, 0, false, layer_tag, "moe_up");
        }
    }

    void snapshot_verify_state() {
        if (!opt.rollback) return;
        const size_t s_bytes = (size_t)local_gdp_hv() * 64 * 128 * sizeof(float);
        const size_t c_bytes = 3ULL * (size_t)local_gdp_qkv() * sizeof(uint16_t);
        for (auto& b : blocks) {
            if (!b.spec.is_gdp) continue;
            rt->d2d(b.gdp.s_state_bak, b.gdp.s_state, s_bytes);
            rt->d2d(b.gdp.conv_ring_bak, b.gdp.conv_ring, c_bytes);
        }
        bak_pos = cur_pos;
        bak_valid = true;
        if (mtp.loaded) {
            mtp.synced_pos_bak = mtp.synced_pos;
        }
    }

    void restore_verify_state(int keep_pos) {
        if (!opt.rollback || !bak_valid) return;
        const size_t s_bytes = (size_t)local_gdp_hv() * 64 * 128 * sizeof(float);
        const size_t c_bytes = 3ULL * (size_t)local_gdp_qkv() * sizeof(uint16_t);
        if (keep_pos == bak_pos) {
            for (auto& b : blocks) {
                if (!b.spec.is_gdp) continue;
                rt->d2d(b.gdp.s_state, b.gdp.s_state_bak, s_bytes);
                rt->d2d(b.gdp.conv_ring, b.gdp.conv_ring_bak, c_bytes);
            }
            cur_pos = keep_pos;
        } else if (keep_pos > bak_pos && keep_pos < bak_pos + verify_len) {
            const int slot = keep_pos - bak_pos - 1;
            for (auto& b : blocks) {
                if (!b.spec.is_gdp) continue;
                rt->d2d(b.gdp.s_state, static_cast<const uint8_t*>(b.gdp.s_state_snap) + (size_t)slot * s_bytes, s_bytes);
                rt->d2d(b.gdp.conv_ring, static_cast<const uint8_t*>(b.gdp.conv_ring_snap) + (size_t)slot * c_bytes, c_bytes);
            }
            cur_pos = keep_pos;
        }
    }

    void reset_states() {
        const size_t s_bytes = (size_t)local_gdp_hv() * 64 * 128 * sizeof(float);
        const size_t c_bytes = 3ULL * (size_t)local_gdp_qkv() * sizeof(uint16_t);
        for (auto& b : blocks) {
            if (!b.spec.is_gdp) continue;
            rt->memset_zero(b.gdp.s_state, s_bytes);
            rt->memset_zero(b.gdp.conv_ring, c_bytes);
        }
        cur_pos = 0;
        bak_pos = 0;
        bak_valid = false;
        if (mtp.loaded) {
            mtp.synced_pos = 0;
            mtp.synced_pos_bak = 0;
        }
    }

    void embed_tokens_to_dev(const std::vector<int32_t>& tokens, void* dst_dev) {
        const int M = (int)tokens.size();
        const int D = cfg.dim;
        if (M <= kMaxVerify && emb_pinned_host != nullptr) {
            uint16_t* dst = static_cast<uint16_t*>(emb_pinned_host);
            for (int m = 0; m < M; ++m) {
                const int32_t tid = tokens[(size_t)m];
                if (tid < 0 || tid >= cfg.vocab_size) {
                    throw std::runtime_error("NemoChonk: token id out of vocab range: " + std::to_string(tid));
                }
                std::memcpy(dst + (size_t)m * (size_t)D,
                            tok_emb_host.data() + (size_t)tid * (size_t)D,
                            (size_t)D * sizeof(uint16_t));
            }
            rt->h2d(dst_dev, emb_pinned_host, (size_t)M * (size_t)D * sizeof(uint16_t));
            return;
        }
        std::vector<uint16_t> host_emb((size_t)M * (size_t)D);
        for (int m = 0; m < M; ++m) {
            const int32_t tid = tokens[(size_t)m];
            if (tid < 0 || tid >= cfg.vocab_size) {
                throw std::runtime_error("NemoChonk: token id out of vocab range: " + std::to_string(tid));
            }
            std::memcpy(host_emb.data() + (size_t)m * (size_t)D,
                        tok_emb_host.data() + (size_t)tid * (size_t)D,
                        (size_t)D * sizeof(uint16_t));
        }
        L0Runtime::DmaUnwindGuard guard(*rt);
        rt->h2d(dst_dev, host_emb.data(), host_emb.size() * sizeof(uint16_t));
        rt->sync();
    }

    // Run one forward step of the built-in Depth-3 MoE MTP block on (tokens, h_in_dev) at start_pos.
    // Produces post-mtp_norm hidden states in s_mtp_x [M, D] BF16.
    void run_mtp_forward(const std::vector<int32_t>& tokens, void* h_in_dev, int start_pos) {
        const int M = (int)tokens.size();
        const int D = cfg.dim;
        ensure_scratch(M);
        embed_tokens_to_dev(tokens, s_emb);

        // 1. [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> s_mtp_cat [M, 2*D]
        rt->launch(k_mtp_concat_rmsnorm, (uint32_t)M, 2, 1, 256, 1, 1,
                   s_emb, h_in_dev, mtp.mtp_norm_e_w, mtp.mtp_norm_h_w, s_mtp_cat, D, cfg.norm_eps);

        // 2. x = s_mtp_cat @ mtp_linear^T -> s_mtp_res [M, D] (single residual stream!)
        run_linear(mtp.mtp_linear, s_mtp_cat, s_mtp_res, M, 2 * D, D, 0, false);

        // 3. Pre-attention RMSNorm -> s_x
        rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_mtp_res, mtp.attn_norm_w, s_x, s_mtp_res, D, cfg.norm_eps, 0);

        // 4. Optional shortcut pre-norm on pre-attention residual -> s_sc_x
        if (cfg.mtp_shortcut_moe) {
            rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                       s_mtp_res, mtp.sc_pre_norm_w, s_sc_x, s_mtp_res, D, cfg.norm_eps, 0);
        }

        // 5. DSA Sparse MQA (BF16 KV cache!) -> s_mixer_out
        run_dsa(mtp.dsa, s_x, s_mixer_out, M, start_pos, cfg.mtp_dsa_fp8_kv_cache, cfg.mtp_dsa_topk);

        // 6. residual += attn_out; normed_ffn = RMSNorm(residual, ffn_norm) -> s_x
        rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_mixer_out, mtp.ffn_norm_w, s_x, s_mtp_res, D, cfg.norm_eps, 1);

        // 7. Shortcut Latent MXFP4 MoE
        void* routed_in = cfg.mtp_shortcut_moe ? s_sc_x : s_x;
        run_moe(mtp.moe, routed_in, s_x, s_ffn_out, s_shared_out, M, /*layer_tag=*/9999);

        // 8. ffn_total = routed + shared (already summed + AllReduced in --tp 2!); h_out = RMSNorm(residual + ffn_total, mtp_norm) -> s_mtp_x
        if (tp_size() == 1) {
            const int64_t tot = (int64_t)M * D;
            rt->launch(k_add_bf16, (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1,
                       s_ffn_out, s_shared_out, s_ffn_out, tot);
        }
        rt->launch(k_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_ffn_out, mtp.mtp_norm_w, s_mtp_x, s_mtp_res, D, cfg.norm_eps, 1);
    }

    int run_lm_head_and_argmax(void* h_dev, int M_rows, std::vector<float>* logits, bool all_logits) {
        const int V_full = cfg.vocab_size;
        const int V_loc = lm_head.N;
        const int v_off = vocab_off();
        const int D = cfg.dim;
        const int nrows = all_logits ? M_rows : 1;
        void* h_src = all_logits ? h_dev : (static_cast<uint8_t*>(h_dev) + (size_t)(M_rows - 1) * (size_t)D * 2);
        run_linear(lm_head, h_src, s_logits, nrows, D, V_loc, 0, true, -1, "lm_head");

        int tok = -1;
        last_argmax_v = -std::numeric_limits<float>::infinity();
        if (logits != nullptr) {
            if (tp_size() == 1) {
                logits->resize((size_t)nrows * (size_t)V_full);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(logits->data(), s_logits, logits->size() * sizeof(float));
                    rt->sync();
                }
                const float* last_row = logits->data() + (size_t)(nrows - 1) * (size_t)V_full;
                float bv = -std::numeric_limits<float>::infinity();
                int bi = 0;
                for (int i = 0; i < V_full; ++i) {
                    if (last_row[i] > bv) { bv = last_row[i]; bi = i; }
                }
                last_argmax_v = bv;
                tok = bi;
            } else {
                // Caller pre-resized logits to nrows * V_full; each TP rank copies its vocab shard in parallel!
                if (nrows == 1) {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(logits->data() + (size_t)v_off, s_logits, (size_t)V_loc * sizeof(float));
                    rt->sync();
                } else {
                    std::vector<float> tmp((size_t)nrows * (size_t)V_loc);
                    {
                        L0Runtime::DmaUnwindGuard guard(*rt);
                        rt->d2h(tmp.data(), s_logits, tmp.size() * sizeof(float));
                        rt->sync();
                    }
                    for (int r = 0; r < nrows; ++r) {
                        std::memcpy(logits->data() + (size_t)r * (size_t)V_full + (size_t)v_off,
                                    tmp.data() + (size_t)r * (size_t)V_loc,
                                    (size_t)V_loc * sizeof(float));
                    }
                }
                const float* last_shard = logits->data() + (size_t)(nrows - 1) * (size_t)V_full + (size_t)v_off;
                float bv = -std::numeric_limits<float>::infinity();
                int bi = 0;
                for (int i = 0; i < V_loc; ++i) {
                    if (last_shard[i] > bv) { bv = last_shard[i]; bi = i; }
                }
                last_argmax_v = bv;
                tok = bi + v_off;
            }
        } else {
            // Fast 2-stage GPU argmax on last row only
            void* last_logits = static_cast<uint8_t*>(s_logits) + (size_t)(nrows - 1) * (size_t)V_loc * sizeof(float);
            const int num_wg = 256;
            rt->launch(k_argmax_s1, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                       last_logits, s_argmax_v, s_argmax_i, V_loc, num_wg);
            if (tp_size() > 1) {
                rt->launch(k_argmax_s2_val, 1, 1, 1, 256, 1, 1,
                           s_argmax_v, s_argmax_i, s_argmax_tok, s_argmax_val, num_wg);
                float val = -std::numeric_limits<float>::infinity();
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(&tok, s_argmax_tok, sizeof(int));
                    rt->d2h(&val, s_argmax_val, sizeof(float));
                    rt->sync();
                }
                last_argmax_v = val;
                tok += v_off;
            } else {
                rt->launch(k_argmax_s2, 1, 1, 1, 256, 1, 1,
                           s_argmax_v, s_argmax_i, s_argmax_tok, num_wg);
                {
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(&tok, s_argmax_tok, sizeof(int));
                    rt->sync();
                }
            }
        }
        return tok;
    }

    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                      std::vector<float>* logits, bool all_logits, bool skip_logits,
                      const std::function<bool()>* abort_fn) {
        const int M = (int)tokens.size();
        if (M <= 0) throw std::runtime_error("NemoChonk: empty token batch");
        if (start_pos < 0 || start_pos + M > opt.max_seq_len) {
            throw std::runtime_error("NemoChonk: sequence length " + std::to_string(start_pos + M) +
                                     " exceeds max_seq_len " + std::to_string(opt.max_seq_len));
        }

        // Snapshot GDP/conv state before multi-token verify pass so rollback() can restore bit-exactly!
        const bool do_verify_snap = opt.rollback && M > 1 && M <= GdpWeights::kVerifySnapCap && start_pos > 0;
        if (do_verify_snap) {
            snapshot_verify_state();
            verify_len = M;
        } else {
            verify_len = 0;
        }
        ensure_scratch(M);

        const int D = cfg.dim;
        const size_t stream_bytes = (size_t)M * 3 * (size_t)D * sizeof(uint16_t);

        const auto ts_t0 = std::chrono::steady_clock::now();
        const bool ts_prefill = env_flag_on("XE_NC_TS_PREFILL");
        const bool do_ts = rt->ts_enabled_ && (ts_prefill ? (M <= 1024) : ((M <= 16) && (start_pos > 0)));
        if (do_ts) rt->ts_begin();

        // Stage input: first stage embeds tokens -> 3 wide residual streams; later stages receive streams
        if (bb == 0) {
            embed_tokens_to_dev(tokens, s_emb);
            const uint32_t tot = (uint32_t)(M * D);
            rt->launch(k_wide_init, (tot + 255) / 256, 1, 1, 256, 1, 1, s_emb, s_streams, M, D);
        } else {
            if (!io) throw std::runtime_error("NemoChonk: non-first stage requires NemoChonkStageState");
            if (io->via_p2p && link_inbox_dev && link_ready) {
                rt->ccs_wait(link_ready);
                rt->d2d(s_streams, link_inbox_dev, stream_bytes);
            } else if (io->streams_pinned != nullptr) {
                rt->h2d(s_streams, io->streams_pinned, stream_bytes);
            } else {
                L0Runtime::DmaUnwindGuard guard(*rt);
                rt->h2d(s_streams, io->streams.data(), stream_bytes);
                rt->sync();
            }
        }

        // Execute all blocks [bb, be)
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            if (abort_fn && (*abort_fn) && (*abort_fn)()) {
                rt->sync();
                return -1;
            }
            auto& b = blocks[bi];
            const auto& sp = b.spec;

            // 1. Read mixer input (+ shortcut MoE input in ONE fused kernel when ShortcutMoe!)
            if (sp.ffn == NemoChonkFfnKind::ShortcutMoe) {
                rt->launch(k_wide_read2_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_streams, b.attn_read_logit, b.attn_norm_w, s_x,
                           b.moe.sc_read_logit, b.moe.sc_pre_norm_w, s_sc_x, D, cfg.norm_eps);
            } else {
                rt->launch(k_wide_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_streams, b.attn_read_logit, b.attn_norm_w, s_x, D, cfg.norm_eps);
            }

            // 2. Mixer (GDP or DSA)
            if (sp.is_gdp) {
                auto& g = b.gdp;
                const int QKV = local_gdp_qkv();
                const int GO = local_gdp_out();
                const int Hv = local_gdp_hv();
                const int db_stride = Hv * 4;
                const int qkvg_stride = QKV + GO + db_stride;

                run_linear(g.wqkv_gate, s_x, s_gdp_qkvg, M, D, qkvg_stride, 0, false, sp.block_idx, "gdp_wqkvgdb");

                void* conv_snap_ptr = do_verify_snap ? g.conv_ring_snap : g.conv_ring;
                void* s_snap_ptr = do_verify_snap ? g.s_state_snap : g.s_state;
                rt->launch(k_gdp_conv_silu, (uint32_t)((QKV + 255) / 256), 1, 1, 256, 1, 1,
                           s_gdp_qkvg, g.qkv_conv_w, g.conv_ring, conv_snap_ptr, s_gdp_conv,
                           M, QKV, qkvg_stride, (start_pos > 0) ? 1 : 0, 1, do_verify_snap ? 1 : 0);

                rt->launch(k_gdp_recur_h3, (uint32_t)(Hv * 8), 1, 1, 32, 1, 1,
                           s_gdp_conv, s_gdp_qkvg, g.a_log, g.dt_bias,
                           g.s_state, s_snap_ptr, s_gdp_o, M, Hv, qkvg_stride, QKV + GO,
                           cfg.gdp_has_decay_lower_bound ? 1 : 0, cfg.gdp_decay_lower_bound, 1, do_verify_snap ? 1 : 0);

                rt->launch(k_gdp_gated_rmsnorm, (uint32_t)(M * Hv), 1, 1, 64, 1, 1,
                           s_gdp_o, s_gdp_qkvg, g.o_norm_w, s_gdp_o, Hv, qkvg_stride, QKV, cfg.norm_eps);

                run_linear(g.wo, s_gdp_o, s_mixer_out, M, GO, D, 0, false, sp.block_idx, "gdp_wo");
                if (tp_size() > 1) {
                    tp2_allreduce_bf16(M, D, s_mixer_out);
                }
            } else {
                run_dsa(b.dsa, s_x, s_mixer_out, M, start_pos, cfg.dsa_fp8_kv_cache, cfg.dsa_topk, sp.block_idx);
            }

            // 3. FFN (None, Dense, or ShortcutMoe) + Wide Residual Write/Read
            if (sp.ffn == NemoChonkFfnKind::None) {
                const uint32_t tot = (uint32_t)(M * D);
                rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out, s_mixer_out, b.attn_write_logit, b.attn_ret_logit,
                           M, D, cfg.wide_residual_max_forget, 0);
            } else if (sp.ffn == NemoChonkFfnKind::Dense) {
                // Fused mixer write + FFN read & RMSNorm -> s_x
                rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out, s_mixer_out,
                           b.attn_write_logit, b.attn_ret_logit,
                           b.dense_ffn.ffn_read_logit, b.dense_ffn.ffn_norm_w, s_x,
                           D, cfg.wide_residual_max_forget, cfg.norm_eps, 0);

                const int HD = local_hd();
                run_linear(b.dense_ffn.w1, s_x, s_dense_h, M, D, HD, 0, false, sp.block_idx, "dense_w1");
                const int64_t dtot = (int64_t)M * HD;
                rt->launch(k_clamped_relu2, (uint32_t)((dtot + 255) / 256), 1, 1, 256, 1, 1,
                           s_dense_h, s_dense_h, dtot, cfg.squared_relu_tanh_clamp_scale,
                           1.0f / cfg.squared_relu_tanh_clamp_scale);
                run_linear(b.dense_ffn.w2, s_dense_h, s_ffn_out, M, HD, D, 0, false, sp.block_idx, "dense_w2");
                if (tp_size() > 1) {
                    tp2_allreduce_bf16(M, D, s_ffn_out);
                }

                const uint32_t tot = (uint32_t)(M * D);
                rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                           s_streams, s_ffn_out, s_ffn_out,
                           b.dense_ffn.ffn_write_logit, b.dense_ffn.ffn_ret_logit,
                           M, D, cfg.wide_residual_max_forget, 0);
            } else {
                // ShortcutMoe: mixer writes to streams + reads post-mixer shared-expert input -> s_x
                rt->launch(k_wide_write_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                           s_streams, s_mixer_out, s_mixer_out,
                           b.attn_write_logit, b.attn_ret_logit,
                           b.moe.ffn_read_logit, b.moe.ffn_norm_w, s_x,
                           D, cfg.wide_residual_max_forget, cfg.norm_eps, 0);

                run_moe(b.moe, s_sc_x, s_x, s_ffn_out, s_shared_out, M, sp.block_idx);

                const uint32_t tot = (uint32_t)(M * D);
                rt->launch(k_wide_write, (tot + 255) / 256, 1, 1, 256, 1, 1,
                           s_streams, s_ffn_out, s_shared_out,
                           b.moe.ffn_write_logit, b.moe.ffn_ret_logit,
                           M, D, cfg.wide_residual_max_forget, (tp_size() > 1) ? 0 : 1);
            }
        }

        cur_pos = start_pos + M;

        // Intermediate pipeline stage hand-off
        if (be < cfg.num_blocks()) {
            if (!io) throw std::runtime_error("NemoChonk: non-last stage requires NemoChonkStageState");
            io->start_pos = start_pos;
            if (io->allow_p2p && next_stage && next_stage->link_inbox_ready(stream_bytes) && link_ready) {
                // Safe: stage 1 already completed waiting on the previous signal (and copying link_inbox_dev)
                // during the previous pipeline step (stage 1 always syncs on logits/argmax or skip_logits sync).
                rt->event_host_reset(link_ready);
                rt->d2d(next_stage->impl_->link_inbox_dev, s_streams, stream_bytes);
                rt->ccs_barrier_signal(link_ready);
                io->via_p2p = true;
            } else {
                io->via_p2p = false;
                if (io->streams_pinned != nullptr && io->streams_pinned_elems >= (size_t)M * 3 * (size_t)D) {
                    rt->d2h(io->streams_pinned, s_streams, stream_bytes);
                    rt->sync();
                } else {
                    io->streams.resize((size_t)M * 3 * (size_t)D);
                    L0Runtime::DmaUnwindGuard guard(*rt);
                    rt->d2h(io->streams.data(), s_streams, stream_bytes);
                    rt->sync();
                }
            }
            if (do_ts) {
                rt->sync();
                const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
                char tag[96];
                std::snprintf(tag, sizeof(tag), "nc_s0 M=%d pos=%d", M, start_pos);
                rt->ts_dump(tag, wms);
            }
            return -1;
        }

        // Last stage: final wide residual readout + RMSNorm -> s_x [M, D]
        rt->launch(k_wide_read_rmsnorm, (uint32_t)M, 1, 1, 256, 1, 1,
                   s_streams, final_read_logit, final_norm_w, s_x, D, cfg.norm_eps);

        // Save recent target post-norm hidden states for MTP (and keep MTP KV synced during prefill!)
        if (mtp.loaded) {
            const bool is_prefill_chunk = (M > 1) && (start_pos == 0 || mtp.synced_pos == start_pos - 1);
            if (is_prefill_chunk && tokens.size() == (size_t)M) {
                // Save last row s_x[M-1] into mtp_h_cur_dev before run_mtp_forward reuses s_x
                rt->d2d(mtp.mtp_h_cur_dev,
                        static_cast<const uint8_t*>(s_x) + (size_t)(M - 1) * (size_t)D * 2,
                        (size_t)D * 2);
                if (start_pos == 0) {
                    std::vector<int32_t> shifted(tokens.begin() + 1, tokens.end());
                    rt->d2d(s_streams, s_x, (size_t)(M - 1) * (size_t)D * 2);
                    run_mtp_forward(shifted, s_streams, 0);
                    mtp.synced_pos = M - 1;
                } else {
                    // Pair previous chunk's final h (at start_pos - 1) with tokens[0], then h[0..M-2] with tokens[1..M-1]
                    const int prev_idx = (start_pos - 1) - mtp.recent_h_start;
                    if (prev_idx >= 0 && prev_idx < mtp.recent_h_count) {
                        rt->d2d(s_streams,
                                static_cast<const uint8_t*>(mtp.recent_h_dev) + (size_t)prev_idx * (size_t)D * 2,
                                (size_t)D * 2);
                        rt->d2d(static_cast<uint8_t*>(s_streams) + (size_t)D * 2, s_x, (size_t)(M - 1) * (size_t)D * 2);
                        run_mtp_forward(tokens, s_streams, start_pos - 1);
                        mtp.synced_pos = start_pos + M - 1;
                    }
                }
                // Restore last row into s_x[M-1] for lm_head and into recent_h_dev[0]
                rt->d2d(static_cast<uint8_t*>(s_x) + (size_t)(M - 1) * (size_t)D * 2, mtp.mtp_h_cur_dev, (size_t)D * 2);
                rt->d2d(mtp.recent_h_dev, mtp.mtp_h_cur_dev, (size_t)D * 2);
                mtp.recent_h_start = start_pos + M - 1;
                mtp.recent_h_count = 1;
            } else {
                const int keep = std::min(M, MtpRuntime::kRecentHCap);
                const int src_row = M - keep;
                rt->d2d(mtp.recent_h_dev,
                        static_cast<const uint8_t*>(s_x) + (size_t)src_row * (size_t)D * 2,
                        (size_t)keep * (size_t)D * 2);
                mtp.recent_h_start = start_pos + src_row;
                mtp.recent_h_count = keep;
            }
        }

        if (skip_logits) {
            if (do_ts) {
                rt->sync();
                const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
                char tag[96];
                std::snprintf(tag, sizeof(tag), "nc_r%d M=%d pos=%d", opt.tp_size > 1 ? opt.tp_rank : (bb == 0 ? 0 : 1), M, start_pos);
                rt->ts_dump(tag, wms);
            }
            return -1;
        }
        if (opt.tp_size == 1 && opt.ep_size > 1 && opt.ep_rank != 0) {
            rt->sync();
            return -1;
        }
        int out_tok = run_lm_head_and_argmax(s_x, M, logits, all_logits);
        if (do_ts) {
            rt->sync();
            const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts_t0).count();
            char tag[96];
            std::snprintf(tag, sizeof(tag), "nc_r%d M=%d pos=%d", opt.tp_size > 1 ? opt.tp_rank : (bb == 0 ? 0 : 1), M, start_pos);
            rt->ts_dump(tag, wms);
        }
        return out_tok;
    }
    void init(const std::string& model_dir);
};

// ============================================================================================================
// NemoChonkModel Public Methods
// ============================================================================================================

NemoChonkValidateReport NemoChonkModel::validate(const std::string& model_dir) {
    NemoChonkConfig cfg = NemoChonkConfig::from_file(model_dir + "/params.json");
    SafetensorsStore st;
    st.open_dir(model_dir);
    std::vector<NemoChonkTensorInfo> infos;
    infos.reserve(st.num_tensors());
    for (const auto& kv : st.tensors()) {
        infos.push_back({kv.first, kv.second.dtype, kv.second.shape, (uint64_t)kv.second.nbytes});
    }
    NemoChonkValidateReport rep;
    rep.schema = nemochonk_validate_schema(cfg, infos);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "nemochonk dim=%d blocks=%d (gdp=%d dsa=%d moe=%d dense=%d) E=%d topk=%d text=%.2fGiB mtp=%.2fGiB",
                  cfg.dim, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                  cfg.num_moe_layers, cfg.num_dense_ffn_layers, cfg.num_experts,
                  cfg.num_experts_per_tok, rep.schema.text_bytes / 1073741824.0,
                  rep.schema.mtp_bytes / 1073741824.0);
    rep.summary = buf;
    return rep;
}

namespace {

void load_moe_experts_or_disk(L0Runtime& rt, SafetensorsStore& st, SafetensorsStore::H2DStream& stream,
                              const NemoChonkConfig& cfg, const NemoChonkOptions& opt,
                              const std::string& prefix, MoeLayerWeights& moe, bool resident,
                              uint64_t& weight_vram_bytes) {
    const int E = cfg.num_experts;
    const int I = cfg.expert_hidden_dim;
    const int L = cfg.expert_latent_dim;
    const size_t w1_b = (size_t)I * (size_t)(L / 2);
    const size_t w1s_b = (size_t)I * (size_t)(L / 32);
    const size_t w2_b = (size_t)L * (size_t)(I / 2);
    const size_t w2s_b = (size_t)L * (size_t)(I / 32);
    const int ep_sz = std::max(opt.ep_size, opt.tp_size);
    const int ep_rk = (opt.tp_size > 1) ? opt.tp_rank : opt.ep_rank;

    moe.resident = resident;
    moe.local_E = dsv41_ep_local_count(E, ep_rk, ep_sz);
    moe.slot_map_dev = rt.alloc_device((size_t)E * sizeof(int32_t));
    weight_vram_bytes += (size_t)E * sizeof(int32_t);

    if (resident) {
        moe.w1_u8 = rt.alloc_device((size_t)moe.local_E * w1_b);
        moe.w1_sc_u8 = rt.alloc_device((size_t)moe.local_E * w1s_b);
        moe.w2_u8 = rt.alloc_device((size_t)moe.local_E * w2_b);
        moe.w2_sc_u8 = rt.alloc_device((size_t)moe.local_E * w2s_b);
        weight_vram_bytes += (size_t)moe.local_E * (w1_b + w1s_b + w2_b + w2s_b);

        std::vector<int32_t> smap((size_t)E, -1);
        for (int e = 0; e < E; ++e) {
            if (!dsv41_ep_owns(e, ep_rk, ep_sz)) continue;
            const int le = e / ep_sz;
            smap[(size_t)e] = le;
            const std::string ep = prefix + "experts." + std::to_string(e) + ".";
            stream.upload(st, st.get(ep + "w1.weight"), static_cast<uint8_t*>(moe.w1_u8) + (size_t)le * w1_b);
            stream.upload(st, st.get(ep + "w1.weight_scale"), static_cast<uint8_t*>(moe.w1_sc_u8) + (size_t)le * w1s_b);
            stream.upload(st, st.get(ep + "w2.weight"), static_cast<uint8_t*>(moe.w2_u8) + (size_t)le * w2_b);
            stream.upload(st, st.get(ep + "w2.weight_scale"), static_cast<uint8_t*>(moe.w2_sc_u8) + (size_t)le * w2s_b);
        }
        L0Runtime::DmaUnwindGuard guard(rt);
        rt.h2d(moe.slot_map_dev, smap.data(), smap.size() * sizeof(int32_t));
        rt.sync();
    } else {
        moe.disk.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            const std::string ep = prefix + "experts." + std::to_string(e) + ".";
            const auto& tw1 = st.get(ep + "w1.weight");
            const auto& tw1s = st.get(ep + "w1.weight_scale");
            const auto& tw2 = st.get(ep + "w2.weight");
            const auto& tw2s = st.get(ep + "w2.weight_scale");
            moe.disk[(size_t)e] = {tw1.file_idx, tw1s.file_idx, tw2.file_idx, tw2s.file_idx,
                                   tw1.file_off, tw1s.file_off, tw2.file_off, tw2s.file_off};
        }
    }
}

} // namespace

void NemoChonkModel::Impl::init(const std::string& model_dir) {
    auto& d = *this;
    L0Runtime& rt = *d.rt;
    const auto& cfg = d.cfg;
    const auto& opt = d.opt;
    const int tp = d.tp_size();
    const int tr = d.tp_rank();
    if (tp > 1) {
        if (tp != 2 || (cfg.gdp_n_v_heads % tp) != 0 || (cfg.n_heads % tp) != 0 ||
            (cfg.hidden_dim % tp) != 0 || (cfg.expert_hidden_dim % tp) != 0 ||
            (cfg.expert_latent_dim % tp) != 0 || (cfg.vocab_size % tp) != 0) {
            throw std::runtime_error("NemoChonk: fail-closed --tp " + std::to_string(tp) +
                                     " requires tp==2 and even model dimensions");
        }
    }

    // 1. Load 0-spill Xe2 kernel packs (256-GRF for XMX GEMM/Attn, 128-GRF for decode/elementwise/GDP/DSA/MoE/TP2)
    d.mod256 = rt.load_module(opt.kernel_dir, "nemochonk_ops",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    d.mod128 = rt.load_module(opt.kernel_dir, "nemochonk_ops_decode128",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DNC_DECODE128_ONLY");

    d.k_wide_init = rt.get_kernel(d.mod128, "nc_wide_init_bf16");
    d.k_wide_read_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_read_rmsnorm_bf16");
    d.k_wide_read2_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_read2_rmsnorm_bf16");
    d.k_wide_write = rt.get_kernel(d.mod128, "nc_wide_write_bf16");
    d.k_wide_write_read_rmsnorm = rt.get_kernel(d.mod128, "nc_wide_write_read_rmsnorm_bf16");
    d.k_rmsnorm = rt.get_kernel(d.mod128, "nc_rmsnorm_bf16");
    d.k_layernorm = rt.get_kernel(d.mod128, "nc_layernorm_bf16");
    d.k_mtp_concat_rmsnorm = rt.get_kernel(d.mod128, "nc_mtp_concat_rmsnorm_bf16");
    d.k_bf16_xmx_gemm = rt.get_kernel(d.mod256, "nc_bf16_xmx_gemm");
    d.k_fp8_xmx_gemm = rt.get_kernel(d.mod256, "nc_fp8_xmx_gemm");
    d.k_fp8_dequant_bf16 = rt.get_kernel(d.mod256, "nc_fp8_dequant_bf16");
    d.k_moe_gather_bf16 = rt.get_kernel(d.mod256, "nc_moe_gather_bf16");
    d.k_bf16_gemv = rt.get_kernel(d.mod128, "nc_bf16_gemv_bf16");
    d.k_bf16_narrow_gemv_f32 = rt.get_kernel(d.mod128, "nc_bf16_narrow_gemv_f32");
    d.k_i8_row_gemv = rt.get_kernel(d.mod128, "nc_i8_row_gemv");
    d.k_fp8_gemv = rt.get_kernel(d.mod128, "nc_fp8_u8_gemv_bf16");
    d.k_clamped_relu2 = rt.get_kernel(d.mod128, "nc_clamped_relu2_bf16");
    d.k_gdp_conv_silu = rt.get_kernel(d.mod128, "nc_gdp_conv_silu_bf16");
    d.k_gdp_recur_h3 = rt.get_kernel(d.mod128, "nc_gdp_recur_h3_bf16");
    d.k_gdp_gated_rmsnorm = rt.get_kernel(d.mod128, "nc_gdp_gated_rmsnorm_bf16");
    d.k_router_topk = rt.get_kernel(d.mod128, "nc_router_sigmoid_topk_f32");
    d.k_moe_w1_relu2 = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w1_relu2_bf16");
    d.k_moe_w2 = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w2_bf16");
    d.k_moe_group_small_m = rt.get_kernel(d.mod128, "nc_moe_group_small_m");
    d.k_moe_w1_small_grouped = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w1_small_grouped");
    d.k_moe_w2_small_grouped = rt.get_kernel(d.mod128, "nc_mxfp4_moe_w2_small_grouped");
    d.k_moe_w1_grouped = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w1_grouped_bf16");
    d.k_moe_w2_grouped = rt.get_kernel(d.mod256, "nc_mxfp4_moe_w2_grouped_bf16");
    d.k_moe_reduce_rmsnorm = rt.get_kernel(d.mod128, "nc_moe_latent_reduce_rmsnorm_bf16");
    d.k_ep2_latent_sum_rmsnorm = rt.get_kernel(d.mod128, "nc_ep2_latent_sum_rmsnorm_bf16");
    d.k_dsa_kv_store_fp8 = rt.get_kernel(d.mod128, "nc_dsa_kv_store_fp8");
    d.k_dsa_kv_store_bf16 = rt.get_kernel(d.mod128, "nc_dsa_kv_store_bf16");
    d.k_dsa_idx_k_store_fp8 = rt.get_kernel(d.mod128, "nc_dsa_idx_k_store_fp8");
    d.k_dsa_idx_q_quant_fp8 = rt.get_kernel(d.mod128, "nc_dsa_idx_q_quant_fp8");
    d.k_dsa_idx_score_fp8 = rt.get_kernel(d.mod128, "nc_dsa_idx_score_fp8");
    d.k_dsa_topk_sorted = rt.get_kernel(d.mod128, "nc_dsa_topk_sorted");
    d.k_dsa_attn_fp8 = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_fp8_bf16");
    d.k_dsa_attn_fp8_xmx = rt.get_kernel(d.mod256, "nc_dsa_mqa_attn_fp8_xmx_prefill");
    d.k_dsa_attn_bf16 = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_bf16_bf16");
    d.k_dsa_attn_fp8_splitk = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_fp8_splitk");
    d.k_dsa_attn_bf16_splitk = rt.get_kernel(d.mod128, "nc_dsa_mqa_attn_bf16_splitk");
    d.k_dsa_splitk_reduce = rt.get_kernel(d.mod128, "nc_dsa_mqa_splitk_reduce");
    d.k_add_bf16 = rt.get_kernel(d.mod128, "nc_add_bf16");
    d.k_argmax_s1 = rt.get_kernel(d.mod128, "nc_argmax_f32_s1");
    d.k_argmax_s2 = rt.get_kernel(d.mod128, "nc_argmax_f32_s2");
    d.k_argmax_s2_val = rt.get_kernel(d.mod128, "nc_argmax_f32_s2_val");
    d.k_tp2_ar_bf16 = rt.get_kernel(d.mod128, "nc_tp2_ar_bf16");
    d.k_tp2_ar_latent_rmsnorm = rt.get_kernel(d.mod128, "nc_tp2_ar_latent_rmsnorm");
    d.k_tp2_barrier_peer = rt.get_kernel(d.mod128, "nc_tp2_barrier_peer");
    d.k_tp2_reduce_bf16 = rt.get_kernel(d.mod128, "nc_tp2_reduce_bf16");
    const ze_kernel_indirect_access_flags_t ind_flags =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    for (ze_kernel_handle_t pk : {d.k_tp2_ar_bf16, d.k_tp2_ar_latent_rmsnorm, d.k_tp2_barrier_peer}) {
        ze_check(zeKernelSetIndirectAccess(pk, ind_flags), "zeKernelSetIndirectAccess(nc_tp2)");
    }

    // 2. Open safetensors & validate schema fail-closed
    SafetensorsStore st;
    st.open_dir(model_dir);
    std::vector<NemoChonkTensorInfo> infos;
    infos.reserve(st.num_tensors());
    for (const auto& kv : st.tensors()) {
        infos.push_back({kv.first, kv.second.dtype, kv.second.shape, (uint64_t)kv.second.nbytes});
    }
    const NemoChonkSchemaReport rep = nemochonk_validate_schema(cfg, infos);
    SafetensorsStore::H2DStream stream(rt);

    // 3. Resolve FP8 dense mode (XE_NC_FP8_DENSE=0 forces BF16, =1 forces FP8 on qscale_weight layers, unset = auto)
    const char* fp8_env = std::getenv("XE_NC_FP8_DENSE");
    if (fp8_env && *fp8_env) {
        d.using_fp8_dense = (std::string(fp8_env) != "0" && std::string(fp8_env) != "off");
    } else {
        d.using_fp8_dense = opt.use_fp8_dense; // honor checkpoint qscale_weight FP8 layers by default (+10% speed, +1.1 GiB KV headroom)
    }

    const bool is_first = (d.bb == 0);
    const bool is_last = (d.be == cfg.num_blocks());
    const bool load_mtp = is_last && rep.has_mtp && !opt.mtp_disable;

    // 4. Keep tok_embeddings in host RAM (needed on first stage and last stage for MTP!)
    if (is_first || load_mtp) {
        const auto& emb_tv = st.get("tok_embeddings.weight");
        d.tok_emb_host.resize((size_t)cfg.vocab_size * (size_t)cfg.dim);
        stream.read_host(st, emb_tv, d.tok_emb_host.data());
    }

    // 5. Final norm + lm_head on last stage (vocab-sharded across both GPUs in --tp 2; rank 0 only in --ep 2!)
    // Default W8A16 per-row INT8 lm_head (0.75 GiB total / 0.375 GiB per GPU in --tp 2); set XE_NC_BF16_HEAD=1 for BF16.
    if (is_last) {
        d.final_read_logit = d.upload_tensor(st, stream, "wide_residual_readout.read_logit");
        d.final_norm_w = d.upload_tensor(st, stream, "norm.weight");
        if (tp > 1 || opt.ep_size == 1 || opt.ep_rank == 0) {
            const bool bf16_head = env_flag_on("XE_NC_BF16_HEAD");
            const int v0 = d.vocab_off();
            const int vc = d.local_vocab();
            d.lm_head = bf16_head ? d.upload_linear_sharded(st, stream, "output", /*allow_fp8=*/false, v0, vc, 0, cfg.dim)
                                  : d.upload_i8_row_linear_sharded(st, stream, "output", v0, vc);
        }
    }

    // 6. Upload non-routed block weights (sharded in --tp 2!) + allocate GDP states & DSA KV/indexer caches
    const int Hv_loc = d.local_gdp_hv();
    const int QKV_loc = d.local_gdp_qkv();
    const int GO_loc = d.local_gdp_out();
    const int H_loc = d.local_dsa_heads();
    const int HD_loc = d.local_hd();
    const int I_sh = d.local_shared_i();
    const int L_loc = d.local_lat_k();

    d.blocks.resize((size_t)(d.be - d.bb));
    int stage_moe_layers = 0;
    const bool fp8_large_dense = (cfg.dim >= 4096) && d.using_fp8_dense;
    for (int bi = d.bb; bi < d.be; ++bi) {
        const auto& sp = cfg.blocks[(size_t)bi];
        auto& b = d.blocks[(size_t)(bi - d.bb)];
        b.spec = sp;
        const std::string mp = "layers." + std::to_string(sp.mixer_sublayer) + ".";
        b.attn_read_logit = d.upload_tensor(st, stream, mp + "attention_connection.reader.read_logit");
        b.attn_write_logit = d.upload_tensor(st, stream, mp + "attention_connection.writer.write_logit");
        b.attn_ret_logit = d.upload_tensor(st, stream, mp + "attention_connection.writer.discount.retention_logit");
        b.attn_norm_w = d.upload_tensor(st, stream, mp + "attention_norm.weight");

        if (sp.is_gdp) {
            auto& g = b.gdp;
            g.gdp_idx = sp.gdp_idx;
            const int q_loc = Hv_loc * 128;
            const int k_loc = Hv_loc * 3 * 128;
            const int v_loc = Hv_loc * 3 * 64;
            g.wqkv_gate = d.upload_concat_linears_sharded(st, stream, {
                {mp + "attention.wq", tr * q_loc, q_loc},
                {mp + "attention.wk", tr * k_loc, k_loc},
                {mp + "attention.wv", tr * v_loc, v_loc},
                {mp + "attention.wo_gate", tr * GO_loc, GO_loc},
                {mp + "attention.w_decay", tr * Hv_loc, Hv_loc},
                {mp + "attention.w_beta", tr * Hv_loc * 3, Hv_loc * 3}}, fp8_large_dense);
            g.wo = d.upload_linear_sharded(st, stream, mp + "attention.wo", fp8_large_dense,
                                           0, cfg.dim, tr * GO_loc, GO_loc);

            // Concat conv1d weights [Q_loc, 4], [K_loc, 4], [V_loc, 4] -> [QKV_loc, 4]
            const size_t conv_bytes = (size_t)QKV_loc * 4 * 2;
            g.qkv_conv_w = rt.alloc_device(conv_bytes);
            if (tp == 1) {
                size_t off = 0;
                for (const char* cname : {"attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight"}) {
                    const auto& tv = st.get(mp + cname);
                    stream.upload(st, tv, static_cast<uint8_t*>(g.qkv_conv_w) + off);
                    off += tv.nbytes;
                }
            } else {
                const std::pair<const char*, int> cspecs[3] = {
                    {"attention.q_conv1d.weight", q_loc},
                    {"attention.k_conv1d.weight", k_loc},
                    {"attention.v_conv1d.weight", v_loc}};
                size_t off = 0;
                for (const auto& cs : cspecs) {
                    const auto& tv = st.get(mp + cs.first);
                    std::vector<uint8_t> full(tv.nbytes);
                    stream.read_host(st, tv, full.data());
                    const size_t slice_b = (size_t)cs.second * 4 * 2;
                    L0Runtime::DmaUnwindGuard guard(rt);
                    rt.h2d(static_cast<uint8_t*>(g.qkv_conv_w) + off, full.data() + (size_t)tr * slice_b, slice_b);
                    rt.sync();
                    off += slice_b;
                }
            }
            d.weight_vram_bytes += conv_bytes;
            g.a_log = d.upload_tensor_slice(st, stream, mp + "attention.decay.A_log",
                                            (size_t)tr * (size_t)Hv_loc * 2, (size_t)Hv_loc * 2);
            g.dt_bias = d.upload_tensor_slice(st, stream, mp + "attention.decay.dt_bias",
                                              (size_t)tr * (size_t)Hv_loc * 2, (size_t)Hv_loc * 2);
            g.o_norm_w = d.upload_tensor_slice(st, stream, mp + "attention.o_norm.weight",
                                               (size_t)tr * (size_t)GO_loc * 2, (size_t)GO_loc * 2);

            const size_t s_bytes = (size_t)Hv_loc * 64 * 128 * sizeof(float);
            const size_t c_bytes = 3ULL * (size_t)QKV_loc * sizeof(uint16_t);
            g.s_state = rt.alloc_device(s_bytes);
            g.conv_ring = rt.alloc_device(c_bytes);
            rt.memset_zero(g.s_state, s_bytes);
            rt.memset_zero(g.conv_ring, c_bytes);
            d.kv_vram_bytes += s_bytes + c_bytes;
            if (opt.rollback) {
                g.s_state_bak = rt.alloc_device(s_bytes);
                g.conv_ring_bak = rt.alloc_device(c_bytes);
                g.s_state_snap = rt.alloc_device((size_t)GdpWeights::kVerifySnapCap * s_bytes);
                g.conv_ring_snap = rt.alloc_device((size_t)GdpWeights::kVerifySnapCap * c_bytes);
                d.kv_vram_bytes += (1ULL + (size_t)GdpWeights::kVerifySnapCap) * (s_bytes + c_bytes);
            }
        } else {
            auto& a = b.dsa;
            a.dsa_idx = sp.dsa_idx;
            a.has_indexer = sp.has_indexer;
            const int q_loc = H_loc * cfg.head_dim;
            a.wqkv = d.upload_concat_linears_sharded(st, stream, {
                {mp + "attention.wq", tr * q_loc, q_loc},
                {mp + "attention.wk", 0, -1},
                {mp + "attention.wv", 0, -1}}, true);
            a.wo = d.upload_linear_sharded(st, stream, mp + "attention.wo", true,
                                           0, cfg.dim, tr * q_loc, q_loc);
            if (a.has_indexer) {
                a.idx_q_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.weight");
                a.idx_q_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.bias");
                a.idx_wq_b = d.upload_linear(st, stream, mp + "attention.indexer.wq_b", true);
                a.idx_wk_wproj = d.upload_concat_linears(st, stream,
                    {mp + "attention.indexer.wk", mp + "attention.indexer.weights_proj"}, false);
                a.idx_k_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.weight");
                a.idx_k_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.bias");
                const size_t ik_b = (size_t)opt.max_seq_len * 128;
                const size_t is_b = (size_t)opt.max_seq_len * sizeof(float);
                a.idx_k_fp8 = rt.alloc_device(ik_b);
                a.idx_k_sc = rt.alloc_device(is_b);
                d.kv_vram_bytes += ik_b + is_b;
            }
            const size_t kv_row_b = cfg.dsa_fp8_kv_cache ? 528ULL : 1024ULL;
            const size_t kv_b = (size_t)opt.max_seq_len * kv_row_b;
            a.kv_cache = rt.alloc_device(kv_b);
            d.kv_vram_bytes += kv_b;
        }

        if (sp.ffn == NemoChonkFfnKind::Dense) {
            const std::string fp = "layers." + std::to_string(sp.ffn_sublayer) + ".";
            b.dense_ffn.ffn_read_logit = d.upload_tensor(st, stream, fp + "ffn_connection.reader.read_logit");
            b.dense_ffn.ffn_write_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.write_logit");
            b.dense_ffn.ffn_ret_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.discount.retention_logit");
            b.dense_ffn.ffn_norm_w = d.upload_tensor(st, stream, fp + "ffn_norm.weight");
            b.dense_ffn.w1 = d.upload_linear_sharded(st, stream, fp + "ffn.ffn.w1", true,
                                                     tr * HD_loc, HD_loc, 0, cfg.dim);
            b.dense_ffn.w2 = d.upload_linear_sharded(st, stream, fp + "ffn.ffn.w2", true,
                                                     0, cfg.dim, tr * HD_loc, HD_loc);
        } else if (sp.ffn == NemoChonkFfnKind::ShortcutMoe) {
            ++stage_moe_layers;
            const std::string fp = "layers." + std::to_string(sp.ffn_sublayer) + ".";
            auto& m = b.moe;
            m.moe_idx = sp.moe_idx;
            m.ffn_sublayer = sp.ffn_sublayer;
            m.ffn_read_logit = d.upload_tensor(st, stream, fp + "ffn_connection.reader.read_logit");
            m.ffn_write_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.write_logit");
            m.ffn_ret_logit = d.upload_tensor(st, stream, fp + "ffn_connection.writer.discount.retention_logit");
            m.ffn_norm_w = d.upload_tensor(st, stream, fp + "ffn_norm.weight");
            m.sc_read_logit = d.upload_tensor(st, stream, fp + "shortcut_moe_reader.read_logit");
            m.sc_pre_norm_w = d.upload_tensor(st, stream, fp + "shortcut_moe_pre_norm.weight");
            m.gate = d.upload_linear(st, stream, fp + "gate", false);
            m.router_bias = d.upload_tensor(st, stream, fp + "router_biases");
            m.down_proj = d.upload_linear(st, stream, fp + "routed_expert_down_proj", fp8_large_dense);
            m.latent_norm_w = d.upload_tensor(st, stream, fp + "routed_expert_norm.weight");
            m.up_proj = d.upload_linear_sharded(st, stream, fp + "routed_expert_up_proj", fp8_large_dense,
                                                0, cfg.dim, tr * L_loc, L_loc);
            m.shared_w1 = d.upload_linear_sharded(st, stream, fp + "shared_experts.w1", true,
                                                  tr * I_sh, I_sh, 0, cfg.dim);
            m.shared_w2 = d.upload_linear_sharded(st, stream, fp + "shared_experts.w2", true,
                                                  0, cfg.dim, tr * I_sh, I_sh);
        }
    }

    // 7. Load MTP non-routed weights on last stage (sharded cleanly in --tp 2!)
    if (load_mtp) {
        d.mtp.loaded = true;
        d.mtp.mtp_linear = d.upload_linear(st, stream, "mtp_linear", true);
        d.mtp.mtp_norm_w = d.upload_tensor(st, stream, "mtp_norm.weight");
        d.mtp.mtp_norm_e_w = d.upload_tensor(st, stream, "mtp_norm_e.weight");
        d.mtp.mtp_norm_h_w = d.upload_tensor(st, stream, "mtp_norm_h.weight");
        const std::string mp = "mtp_layers.0.";
        d.mtp.attn_norm_w = d.upload_tensor(st, stream, mp + "attention_norm.weight");
        d.mtp.ffn_norm_w = d.upload_tensor(st, stream, mp + "ffn_norm.weight");
        if (cfg.mtp_shortcut_moe) d.mtp.sc_pre_norm_w = d.upload_tensor(st, stream, mp + "shortcut_moe_pre_norm.weight");
        d.mtp.dsa.has_indexer = true;
        const int q_loc = H_loc * cfg.head_dim;
        d.mtp.dsa.wqkv = d.upload_concat_linears_sharded(st, stream, {
            {mp + "attention.wq", tr * q_loc, q_loc},
            {mp + "attention.wk", 0, -1},
            {mp + "attention.wv", 0, -1}}, true);
        d.mtp.dsa.wo = d.upload_linear_sharded(st, stream, mp + "attention.wo", true,
                                               0, cfg.dim, tr * q_loc, q_loc);
        d.mtp.dsa.idx_q_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.weight");
        d.mtp.dsa.idx_q_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.q_input_norm.bias");
        d.mtp.dsa.idx_wq_b = d.upload_linear(st, stream, mp + "attention.indexer.wq_b", true);
        d.mtp.dsa.idx_wk_wproj = d.upload_concat_linears(st, stream,
            {mp + "attention.indexer.wk", mp + "attention.indexer.weights_proj"}, false);
        d.mtp.dsa.idx_k_ln_w = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.weight");
        d.mtp.dsa.idx_k_ln_b = d.upload_tensor(st, stream, mp + "attention.indexer.k_norm.bias");
        const size_t ik_b = (size_t)opt.max_seq_len * 128;
        const size_t is_b = (size_t)opt.max_seq_len * sizeof(float);
        d.mtp.dsa.idx_k_fp8 = rt.alloc_device(ik_b);
        d.mtp.dsa.idx_k_sc = rt.alloc_device(is_b);
        const size_t kv_row_b = cfg.mtp_dsa_fp8_kv_cache ? 528ULL : 1024ULL;
        const size_t kv_b = (size_t)opt.max_seq_len * kv_row_b;
        d.mtp.dsa.kv_cache = rt.alloc_device(kv_b);
        d.kv_vram_bytes += ik_b + is_b + kv_b;

        d.mtp.moe.gate = d.upload_linear(st, stream, mp + "gate", false);
        d.mtp.moe.router_bias = d.upload_tensor(st, stream, mp + "router_biases");
        d.mtp.moe.down_proj = d.upload_linear(st, stream, mp + "routed_expert_down_proj", false);
        d.mtp.moe.latent_norm_w = d.upload_tensor(st, stream, mp + "routed_expert_norm.weight");
        d.mtp.moe.up_proj = d.upload_linear_sharded(st, stream, mp + "routed_expert_up_proj", false,
                                                    0, cfg.dim, tr * L_loc, L_loc);
        d.mtp.moe.shared_w1 = d.upload_linear_sharded(st, stream, mp + "shared_experts.w1", true,
                                                      tr * I_sh, I_sh, 0, cfg.dim);
        d.mtp.moe.shared_w2 = d.upload_linear_sharded(st, stream, mp + "shared_experts.w2", true,
                                                      0, cfg.dim, tr * I_sh, I_sh);
        d.mtp.recent_h_dev = rt.alloc_device((size_t)MtpRuntime::kRecentHCap * (size_t)cfg.dim * 2);
        d.mtp.mtp_h_cur_dev = rt.alloc_device((size_t)cfg.dim * 2);
        ++stage_moe_layers;
    }

    // 8. Decide 100%-resident vs 3-tier VRAM->RAM->NVMe LRU cache for routed MXFP4 experts!
    const size_t I = (size_t)cfg.expert_hidden_dim;
    const size_t L = (size_t)cfg.expert_latent_dim;
    const size_t w1_b = I * (L / 2), w1s_b = I * (L / 32);
    const size_t w2_b = L * (I / 2), w2s_b = L * (I / 32);
    const size_t one_exp_b = w1_b + w1s_b + w2_b + w2s_b;
    const int ep_sz = d.eff_ep_size();
    const int ep_rk = d.eff_ep_rank();
    const int local_E = dsv41_ep_local_count(cfg.num_experts, ep_rk, ep_sz);
    const uint64_t all_experts_bytes = (uint64_t)stage_moe_layers * (uint64_t)local_E * (uint64_t)one_exp_b;
    // Account for L0Runtime's 1.00 GiB driver reserve PLUS M=4096 prefill scratch + slot maps!
    const uint64_t scratch_reserve = ((cfg.dim >= 4096) ? (3072ULL << 20) : (1664ULL << 20)) + opt.vram_reserve_bytes;
    const uint64_t used_now = rt.alloc_device_bytes_.load();
    const uint64_t avail_vram = (rt.total_vram_bytes_ > used_now + scratch_reserve)
                                    ? (rt.total_vram_bytes_ - used_now - scratch_reserve) : 0ULL;
    const bool all_resident = (opt.expert_vram_slots <= 0) && (avail_vram >= all_experts_bytes);

    if (!all_resident && stage_moe_layers > 0) {
        d.tier.active = true;
        d.tier.w1_bytes = w1_b;
        d.tier.w1s_bytes = w1s_b;
        d.tier.w2_bytes = w2_b;
        d.tier.w2s_bytes = w2s_b;
        d.tier.expert_bytes = one_exp_b;
        int slots = (opt.expert_vram_slots > 0) ? opt.expert_vram_slots
                                                : (int)((avail_vram > one_exp_b ? avail_vram - one_exp_b : avail_vram) / one_exp_b);
        slots = std::max(slots, cfg.num_experts_per_tok * 4);
        d.tier.num_slots = slots;
        d.tier.prob_slots = (slots >= 128) ? 64 : ((slots >= 64) ? 32 : 0);
        d.tier.main_slots = slots - d.tier.prob_slots;
        d.tier.stripe_cap = (d.tier.prob_slots >= 32) ? std::min(16, d.tier.prob_slots / 2) : 0;
        d.tier.w1_slab = rt.alloc_device((size_t)slots * w1_b);
        d.tier.w1s_slab = rt.alloc_device((size_t)slots * w1s_b);
        d.tier.w2_slab = rt.alloc_device((size_t)slots * w2_b);
        d.tier.w2s_slab = rt.alloc_device((size_t)slots * w2s_b);
        d.tier.d_demote_stage = rt.alloc_device(one_exp_b);
        d.tier.use_bcs = rt.init_copy_engine(4);
        d.tier.slot_owner.assign((size_t)slots, UINT64_MAX);
        d.weight_vram_bytes += (uint64_t)slots * one_exp_b + one_exp_b;

        if (d.tier.stripe_cap > 0) {
            const size_t st_b = (size_t)d.tier.stripe_cap * one_exp_b;
            d.tier.prefill_stage[0] = static_cast<uint8_t*>(rt.alloc_host(st_b, 4096));
            d.tier.prefill_stage[1] = static_cast<uint8_t*>(rt.alloc_host(st_b, 4096));
        }
        if (!opt.host_tier_disabled && opt.expert_host_bytes >= one_exp_b) {
            const uint64_t stage_res = (d.tier.stripe_cap > 0) ? (2ULL * (uint64_t)d.tier.stripe_cap * one_exp_b) : 0ULL;
            const uint64_t eff_host_b = (opt.expert_host_bytes > stage_res + one_exp_b)
                                            ? (opt.expert_host_bytes - stage_res) : opt.expert_host_bytes;
            d.tier.host_slots = (int)(eff_host_b / one_exp_b);
            d.tier.host_usable_slots = (d.tier.host_slots >= 4) ? (d.tier.host_slots - 1) : d.tier.host_slots;
            // Allocate in <= 1.5 GiB chunks (kHostChunkSlots = 128) per Battlemage large-MoE playbook!
            std::vector<std::pair<uint8_t*, size_t>> touch_ranges;
            if (d.tier.prefill_stage[0] && d.tier.stripe_cap > 0) {
                const size_t st_b = (size_t)d.tier.stripe_cap * one_exp_b;
                touch_ranges.push_back({d.tier.prefill_stage[0], st_b});
                touch_ranges.push_back({d.tier.prefill_stage[1], st_b});
            }
            for (int rem = d.tier.host_slots; rem > 0; rem -= ExpertTierPool::kHostChunkSlots) {
                const int cnt = std::min(rem, ExpertTierPool::kHostChunkSlots);
                const size_t cb = (size_t)cnt * one_exp_b;
                uint8_t* ptr = static_cast<uint8_t*>(rt.alloc_host(cb, 4096));
                d.tier.host_chunks.push_back(ptr);
                touch_ranges.push_back({ptr, cb});
            }
            // Parallel 8-thread first-touch of every 4 KiB page at startup -> eliminates ~45s Cold1 page-fault cliff!
            if (!touch_ranges.empty()) {
                const int n_thr = std::min<int>(8, (int)touch_ranges.size());
                std::atomic<size_t> next_r{0};
                std::vector<std::thread> workers;
                workers.reserve((size_t)n_thr);
                for (int t = 0; t < n_thr; ++t) {
                    workers.emplace_back([&]() {
                        while (true) {
                            const size_t idx = next_r.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= touch_ranges.size()) break;
                            volatile uint8_t* p = touch_ranges[idx].first;
                            const size_t n = touch_ranges[idx].second;
                            for (size_t off = 0; off < n; off += 4096) p[off] = 0;
                        }
                    });
                }
                for (auto& w : workers) w.join();
            }
            d.tier.free_host_slots.reserve((size_t)d.tier.host_slots);
            for (int hs = d.tier.host_slots - 1; hs >= 0; --hs) {
                d.tier.free_host_slots.push_back(hs);
            }
        }
        d.tier.shard_fds.resize(st.num_files(), -1);
        d.tier.shard_direct_fds.resize(st.num_files(), -1);
        for (uint32_t fi = 0; fi < st.num_files(); ++fi) {
            int fd = ::open(st.file_path(fi).c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("NemoChonk: failed to open shard for 3-tier reads: " + st.file_path(fi));
            d.tier.shard_fds[fi] = fd;
            int dfd = ::open(st.file_path(fi).c_str(), O_RDONLY | O_DIRECT);
            d.tier.shard_direct_fds[fi] = dfd; // -1 on tmpfs/FUSE -> falls back cleanly to buffered + DONTNEED
        }
        int io_threads = 8;
        if (const char* ev = std::getenv("XE_NC_IO_THREADS")) {
            int v = std::atoi(ev);
            if (v >= 1 && v <= 16) io_threads = v;
        }
        if (const char* ev = std::getenv("XE_NC_DEC_PROMOTE")) {
            d.tier.dec_promote_override = std::atoi(ev);
        }
        d.tier.io_pool = std::make_unique<ExpertTierPool::NvmeReadPool>(io_threads, w1_b, w1s_b, w2_b, w2s_b);
        d.moe_smap_pinned[0] = static_cast<int32_t*>(rt.alloc_host(1024 * sizeof(int32_t), 4096));
        d.moe_smap_pinned[1] = static_cast<int32_t*>(rt.alloc_host(1024 * sizeof(int32_t), 4096));
        d.s_moe_smap_w1 = rt.alloc_device(1024 * sizeof(int32_t));
    }

    for (auto& b : d.blocks) {
        if (b.spec.ffn != NemoChonkFfnKind::ShortcutMoe) continue;
        const std::string fp = "layers." + std::to_string(b.spec.ffn_sublayer) + ".";
        load_moe_experts_or_disk(rt, st, stream, cfg, opt, fp, b.moe, all_resident, d.weight_vram_bytes);
    }
    if (load_mtp) {
        load_moe_experts_or_disk(rt, st, stream, cfg, opt, "mtp_layers.0.", d.mtp.moe, all_resident, d.weight_vram_bytes);
    }

    // 9. EP-2 / TP-2 double-buffered zero-CPU-sync peer buffers
    if (ep_sz > 1 && opt.ep_peer != nullptr) {
        const size_t row_b = std::max((size_t)cfg.dim * sizeof(uint16_t),
                                      (size_t)cfg.expert_latent_dim * sizeof(float));
        d.tp_slot_bytes = (size_t)NemoChonkModel::Impl::kTpArMaxRows * row_b;
        d.tp_recv_dev = rt.alloc_device_peer(2 * d.tp_slot_bytes, 4096);
        d.tp_flags_dev = rt.alloc_device_peer(64, 64);
        d.tp_sync_dev = rt.alloc_device_peer(256, 64);
        d.tp_peer_bufs_dev = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
        d.tp_peer_flags_dev = rt.alloc_device_peer(2 * sizeof(uint64_t), 64);
        rt.memset_zero(d.tp_flags_dev, 64);
        rt.memset_zero(d.tp_sync_dev, 256);
        d.tp_epoch = 0;
        if (!opt.ep_peer->p2p) {
            d.tp_host_buf = rt.alloc_host(d.tp_slot_bytes, 4096);
        }
        opt.ep_peer->rank_recv[ep_rk] = d.tp_recv_dev;
        opt.ep_peer->rank_flags[ep_rk] = d.tp_flags_dev;
        opt.ep_peer->rank_host[ep_rk] = d.tp_host_buf;
    }

    // 10. Allocate baseline decode/verify scratch & pinned embed staging
    d.emb_pinned_host = rt.alloc_host((size_t)NemoChonkModel::kMaxVerify * (size_t)cfg.dim * sizeof(uint16_t));
    d.ensure_scratch(NemoChonkModel::kMaxVerify);
    st.drop_pages();
    rt.sync();
}

NemoChonkModel::NemoChonkModel(const std::string& model_dir, const NemoChonkOptions& opt)
    : owned_rt_(std::make_unique<L0Runtime>(opt.device)),
      cfg_(NemoChonkConfig::from_file(model_dir + "/params.json")),
      opt_(opt) {
    rt_ = owned_rt_.get();
    impl_ = std::make_unique<Impl>();
    impl_->rt = rt_;
    impl_->cfg = cfg_;
    impl_->opt = opt_;
    bb_ = std::max(0, opt_.block_begin);
    be_ = (opt_.block_end < 0) ? cfg_.num_blocks() : std::min(cfg_.num_blocks(), opt_.block_end);
    impl_->bb = bb_;
    impl_->be = be_;
    impl_->init(model_dir);
}

NemoChonkModel::NemoChonkModel(L0Runtime& rt, const std::string& model_dir, const NemoChonkOptions& opt)
    : rt_(&rt),
      cfg_(NemoChonkConfig::from_file(model_dir + "/params.json")),
      opt_(opt) {
    impl_ = std::make_unique<Impl>();
    impl_->rt = rt_;
    impl_->cfg = cfg_;
    impl_->opt = opt_;
    bb_ = std::max(0, opt_.block_begin);
    be_ = (opt_.block_end < 0) ? cfg_.num_blocks() : std::min(cfg_.num_blocks(), opt_.block_end);
    impl_->bb = bb_;
    impl_->be = be_;
    impl_->init(model_dir);
}

NemoChonkModel::~NemoChonkModel() = default;

int NemoChonkModel::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                            bool all_logits, bool skip_logits) {
    return impl_->forward_stage(tokens, start_pos, nullptr, logits, all_logits, skip_logits, nullptr);
}

int NemoChonkModel::forward_stage(const std::vector<int32_t>& tokens, int start_pos, NemoChonkStageState* io,
                                  std::vector<float>* logits, bool all_logits, bool skip_logits,
                                  const std::function<bool()>* abort_fn) {
    return impl_->forward_stage(tokens, start_pos, io, logits, all_logits, skip_logits, abort_fn);
}

NemoChonkModel::StagePrefixSnap NemoChonkModel::capture_prefix_snapshot() {
    auto& d = *impl_;
    rt_->sync();
    StagePrefixSnap snap;
    snap.bb = bb_;
    snap.be = be_;
    snap.has_mtp = d.mtp.loaded;
    snap.cur_pos = d.cur_pos;
    const size_t s_bytes = (size_t)d.local_gdp_hv() * 64 * 128 * sizeof(float);
    const size_t c_bytes = 3ULL * (size_t)d.local_gdp_qkv() * sizeof(uint16_t);
    size_t n_gdp = 0;
    for (const auto& b : d.blocks) {
        if (b.spec.is_gdp) ++n_gdp;
    }
    snap.gdp.resize(n_gdp);
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        size_t gi = 0;
        for (const auto& b : d.blocks) {
            if (!b.spec.is_gdp) continue;
            auto& gs = snap.gdp[gi++];
            gs.gdp_idx = b.spec.gdp_idx;
            gs.state.resize(s_bytes);
            gs.conv_ring.resize(c_bytes);
            rt_->d2h(gs.state.data(), b.gdp.s_state, s_bytes);
            rt_->d2h(gs.conv_ring.data(), b.gdp.conv_ring, c_bytes);
        }
        if (d.mtp.loaded && d.mtp.recent_h_count > 0) {
            const int last_idx = d.mtp.recent_h_count - 1;
            snap.mtp_last_h.resize((size_t)cfg_.dim * 2);
            snap.mtp_kv_len = d.mtp.synced_pos;
            rt_->d2h(snap.mtp_last_h.data(),
                     static_cast<const uint8_t*>(d.mtp.recent_h_dev) + (size_t)last_idx * (size_t)cfg_.dim * 2,
                     snap.mtp_last_h.size());
        }
        rt_->sync();
    }
    return snap;
}

void NemoChonkModel::restore_prefix_snapshot(const StagePrefixSnap& snap) {
    auto& d = *impl_;
    if (snap.bb != bb_ || snap.be != be_) {
        throw std::runtime_error("NemoChonk: prefix snapshot stage range mismatch");
    }
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        size_t gi = 0;
        for (auto& b : d.blocks) {
            if (!b.spec.is_gdp) continue;
            const auto& gs = snap.gdp.at(gi++);
            // Safe: `snap` is caller-owned and `rt_->sync()` below completes before returning.
            const uint8_t* sp = gs.state.data();
            const uint8_t* cp = gs.conv_ring.data();
            rt_->h2d(b.gdp.s_state, sp, gs.state.size()); // h2d-batch-synced
            rt_->h2d(b.gdp.conv_ring, cp, gs.conv_ring.size()); // h2d-batch-synced
        }
        if (d.mtp.loaded && !snap.mtp_last_h.empty()) {
            const uint8_t* mp = snap.mtp_last_h.data();
            rt_->h2d(d.mtp.recent_h_dev, mp, snap.mtp_last_h.size()); // h2d-batch-synced
            d.mtp.recent_h_start = std::max(0, snap.cur_pos - 1);
            d.mtp.recent_h_count = 1;
            d.mtp.synced_pos = snap.mtp_kv_len;
        }
        rt_->sync();
    }
    d.cur_pos = snap.cur_pos;
    d.bak_valid = false;
}

void NemoChonkModel::rollback(int keep_pos) {
    auto& d = *impl_;
    if (opt_.rollback && d.bak_valid && keep_pos >= d.bak_pos && keep_pos < d.bak_pos + d.verify_len) {
        d.restore_verify_state(keep_pos);
    }
    d.cur_pos = keep_pos;
    if (d.mtp.loaded && d.mtp.synced_pos > keep_pos) {
        d.mtp.synced_pos = keep_pos;
    }
}

void NemoChonkModel::reset() {
    impl_->reset_states();
}

bool NemoChonkModel::has_mtp() const {
    return impl_->mtp.loaded;
}

void NemoChonkModel::mtp_begin(int /*n_prompt*/) {
    if (!impl_->mtp.loaded) return;
    impl_->mtp.synced_pos = 0;
    impl_->mtp.recent_h_start = 0;
    impl_->mtp.recent_h_count = 0;
}

void NemoChonkModel::mtp_catchup(const std::vector<int32_t>& hist, int up_to_pos) {
    auto& d = *impl_;
    if (!d.mtp.loaded || up_to_pos <= d.mtp.synced_pos) return;
    // Catch up MTP KV slots [d.mtp.synced_pos .. up_to_pos - 1] using (hist[p+1], target_h[p])
    const int p0 = std::max(d.mtp.synced_pos, d.mtp.recent_h_start);
    const int p1 = std::min(up_to_pos, d.mtp.recent_h_start + d.mtp.recent_h_count);
    if (p1 <= p0) return;
    const int cnt = p1 - p0;
    std::vector<int32_t> toks((size_t)cnt);
    for (int i = 0; i < cnt; ++i) toks[(size_t)i] = hist.at((size_t)(p0 + i + 1));
    void* h_ptr = static_cast<uint8_t*>(d.mtp.recent_h_dev) +
                  (size_t)(p0 - d.mtp.recent_h_start) * (size_t)cfg_.dim * 2;
    d.run_mtp_forward(toks, h_ptr, p0);
    d.mtp.synced_pos = p1;
}

int NemoChonkModel::mtp_step(int32_t tok, bool from_target_h, int target_h_pos, int kv_pos, std::vector<float>* logits) {
    auto& d = *impl_;
    void* h_ptr = d.mtp.mtp_h_cur_dev;
    if (from_target_h) {
        const int idx = target_h_pos - d.mtp.recent_h_start;
        if (idx < 0 || idx >= d.mtp.recent_h_count) return -1;
        h_ptr = static_cast<uint8_t*>(d.mtp.recent_h_dev) + (size_t)idx * (size_t)cfg_.dim * 2;
    }
    d.run_mtp_forward({tok}, h_ptr, kv_pos);
    rt_->d2d(d.mtp.mtp_h_cur_dev, d.s_mtp_x, (size_t)cfg_.dim * 2);
    if (from_target_h) d.mtp.synced_pos = std::max(d.mtp.synced_pos, kv_pos + 1);
    if (opt_.tp_size == 1 && opt_.ep_size > 1 && opt_.ep_rank != 0) {
        rt_->sync();
        return -1;
    }
    return d.run_lm_head_and_argmax(d.s_mtp_x, 1, logits, false);
}

int NemoChonkModel::mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts) {
    auto& d = *impl_;
    if (!d.mtp.loaded || k <= 0 || pos <= 0) return 0;
    const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, opt_.max_seq_len - pos - 1));
    if (k_clamped <= 0) return 0;

    mtp_catchup(hist, pos - 1);
    int32_t cur_tok = hist.at((size_t)pos);
    int produced = 0;
    for (int step = 0; step < k_clamped; ++step) {
        int draft_tok = mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, nullptr);
        if (draft_tok < 0) break;
        out_drafts.push_back(draft_tok);
        cur_tok = draft_tok;
        ++produced;
    }
    d.mtp.proposed_total += (uint64_t)produced;
    d.mtp.calls_total += 1;
    return produced;
}

int NemoChonkModel::mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k,
                                        const MtpSampleFn& sample_fn,
                                        std::vector<int32_t>& out_drafts,
                                        std::vector<std::vector<int>>& out_q_ids,
                                        std::vector<std::vector<float>>& out_q_probs) {
    auto& d = *impl_;
    if (!d.mtp.loaded || k <= 0 || pos <= 0) return 0;
    const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, opt_.max_seq_len - pos - 1));
    if (k_clamped <= 0) return 0;

    mtp_catchup(hist, pos - 1);
    int32_t cur_tok = hist.at((size_t)pos);
    std::vector<float> logits;
    int produced = 0;
    for (int step = 0; step < k_clamped; ++step) {
        int rc = mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, &logits);
        if (rc < 0) break;
        std::vector<int> q_ids;
        std::vector<float> q_probs;
        int draft_tok = sample_fn(logits.data(), cfg_.vocab_size, q_ids, q_probs);
        out_drafts.push_back(draft_tok);
        out_q_ids.push_back(std::move(q_ids));
        out_q_probs.push_back(std::move(q_probs));
        cur_tok = draft_tok;
        ++produced;
    }
    d.mtp.proposed_total += (uint64_t)produced;
    d.mtp.calls_total += 1;
    return produced;
}

std::string NemoChonkModel::mtp_stats() const {
    if (!impl_->mtp.loaded) return "mtp=off";
    char buf[128];
    std::snprintf(buf, sizeof(buf), "mtp=depth%d calls=%llu proposed=%llu",
                  cfg_.mtp_depth, (unsigned long long)impl_->mtp.calls_total,
                  (unsigned long long)impl_->mtp.proposed_total);
    return buf;
}

void NemoChonkModel::link_producer(NemoChonkModel* next, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    impl_->next_stage = next;
    impl_->link_ready = ready;
    impl_->link_free = free_ev;
}

void NemoChonkModel::link_consumer(const L0Runtime* /*peer*/, ze_event_handle_t ready, ze_event_handle_t free_ev) {
    impl_->link_ready = ready;
    impl_->link_free = free_ev;
    const size_t inbox_bytes = (size_t)kMaxVerify * 3ULL * (size_t)cfg_.dim * sizeof(uint16_t);
    if (!impl_->link_inbox_dev) {
        impl_->link_inbox_dev = rt_->alloc_device_peer(inbox_bytes);
        impl_->link_inbox_bytes = inbox_bytes;
    }
}

void NemoChonkModel::link_reset() {
    if (impl_->link_ready) rt_->event_host_reset(impl_->link_ready);
}

bool NemoChonkModel::link_inbox_ready(size_t bytes) const {
    return impl_->link_inbox_dev != nullptr && bytes <= impl_->link_inbox_bytes;
}

void NemoChonkModel::link_ep_peers() {
    auto& d = *impl_;
    if (d.eff_ep_size() <= 1 || opt_.ep_peer == nullptr) return;
    if (!opt_.ep_peer->p2p) return;
    uint64_t bufs[2] = {
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_recv[0]),
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_recv[1])
    };
    uint64_t flags[2] = {
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_flags[0]),
        reinterpret_cast<uint64_t>(opt_.ep_peer->rank_flags[1])
    };
    {
        L0Runtime::DmaUnwindGuard guard(*rt_);
        rt_->h2d(d.tp_peer_bufs_dev, bufs, sizeof(bufs));
        rt_->h2d(d.tp_peer_flags_dev, flags, sizeof(flags));
        rt_->sync();
    }
    for (int r = 0; r < 2; ++r) {
        ze_check(zeContextMakeMemoryResident(rt_->context_, rt_->device_, opt_.ep_peer->rank_recv[r], 2 * d.tp_slot_bytes),
                 "zeContextMakeMemoryResident(nc_tp_recv)");
        ze_check(zeContextMakeMemoryResident(rt_->context_, rt_->device_, opt_.ep_peer->rank_flags[r], 64),
                 "zeContextMakeMemoryResident(nc_tp_flags)");
    }
}

float NemoChonkModel::last_argmax_val() const { return impl_->last_argmax_v; }
int NemoChonkModel::vocab_shard_offset() const { return impl_->vocab_off(); }

std::string NemoChonkModel::describe() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "gpu%d[%s] blocks=%d..%d %s dense=%s weights=%.2fGiB kv=%.2fGiB %s",
                  opt_.device, rt_->device_name_.c_str(), bb_, be_,
                  impl_->tier.active ? "3-tier-lru" : "100%-vram",
                  impl_->using_fp8_dense ? "fp8" : "bf16",
                  impl_->weight_vram_bytes / 1073741824.0,
                  impl_->kv_vram_bytes / 1073741824.0,
                  impl_->mtp.loaded ? "mtp=on" : "mtp=off");
    return buf;
}

std::string NemoChonkModel::tier_stats() const {
    if (!impl_->tier.active) return "resident=100%";
    const auto& t = impl_->tier;
    const uint64_t tot = t.hits_vram + t.hits_host + t.hits_disk;
    const double vp = tot ? (100.0 * (double)t.hits_vram / (double)tot) : 0.0;
    const double tp = tot ? (100.0 * (double)(t.hits_vram + t.hits_host) / (double)tot) : 0.0;
    const bool od = !t.shard_direct_fds.empty() && t.shard_direct_fds[0] >= 0;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "vram=%d(main=%d+prob=%d) host=%d hits(vram=%llu/%.1f%% host=%llu nvme=%llu tot_hit=%.1f%%) "
                  "demotes=%llu io_ms=%.1f bcs_ms=%.1f bcs=%s odirect=%s",
                  t.num_slots, t.main_slots, t.prob_slots, t.host_slots,
                  (unsigned long long)t.hits_vram, vp,
                  (unsigned long long)t.hits_host,
                  (unsigned long long)t.hits_disk, tp,
                  (unsigned long long)t.demotes_vram_to_ram,
                  t.io_wait_ms, t.bcs_sync_ms,
                  t.use_bcs ? "on" : "off", od ? "on" : "off");
    return buf;
}

// ============================================================================================================
// NemoChonkEpWorkers & NemoChonkPipeline
// ============================================================================================================

class NemoChonkEpWorkers {
public:
    explicit NemoChonkEpWorkers(Dsv41EpPeer* peer) : peer_(peer) {
        for (int r = 0; r < 2; ++r) {
            threads_[r] = std::thread([this, r] { loop(r); });
        }
    }
    ~NemoChonkEpWorkers() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (int r = 0; r < 2; ++r) {
            if (threads_[r].joinable()) threads_[r].join();
        }
    }
    void run(std::function<void()> j0, std::function<void()> j1) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_[0] = std::move(j0);
            jobs_[1] = std::move(j1);
            errs_[0] = nullptr;
            errs_[1] = nullptr;
            done_ = 0;
            ++gen_;
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return done_ == 2; });
        for (int r = 0; r < 2; ++r) {
            if (errs_[r]) std::rethrow_exception(errs_[r]);
        }
    }

private:
    void loop(int r) {
        uint64_t seen = 0;
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                fn = std::move(jobs_[r]);
            }
            try {
                if (fn) fn();
            } catch (...) {
                if (peer_) peer_->notify_failure();
                std::lock_guard<std::mutex> lk(mu_);
                errs_[r] = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (++done_ == 2) done_cv_.notify_one();
            }
        }
    }

    Dsv41EpPeer* peer_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::thread threads_[2];
    std::function<void()> jobs_[2];
    std::exception_ptr errs_[2];
    uint64_t gen_ = 0;
    int done_ = 0;
    bool stop_ = false;
};

NemoChonkPipeline::NemoChonkPipeline(const std::string& model_dir, const NemoChonkPipelineOptions& opt)
    : opt_(opt) {
    const NemoChonkConfig cfg = NemoChonkConfig::from_file(model_dir + "/params.json");
    std::vector<int> devs = opt_.devices;
    if (devs.empty()) {
        const int nd = (int)L0Runtime::probe_devices().size();
        for (int i = 0; i < nd; ++i) devs.push_back(i);
        if (devs.empty()) devs = {opt_.model.device};
    }

    if (opt_.tp > 1 || opt_.ep > 1) {
        const bool is_tp = (opt_.tp > 1);
        if ((is_tp && opt_.tp != 2) || (!is_tp && opt_.ep != 2) || devs.size() < 2) {
            throw std::runtime_error(std::string("NemoChonk ") + (is_tp ? "--tp 2" : "--ep 2") +
                                     " requires at least 2 Level Zero GPUs");
        }
        tp_mode_ = is_tp;
        ep_mode_ = !is_tp;
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[0]));
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[1], runtimes_[0]->context_));
        if (opt_.force_spirv) {
            runtimes_[0]->force_spirv_ = true;
            runtimes_[1]->force_spirv_ = true;
        }
        const bool no_p2p = env_flag_on("XE_TP_NO_P2P");
        ep_peer_.size = 2;
        ep_peer_.p2p = !no_p2p && L0Runtime::can_access_peer(*runtimes_[0], *runtimes_[1]) &&
                       L0Runtime::can_access_peer(*runtimes_[1], *runtimes_[0]);
        ep_workers_ = std::make_unique<NemoChonkEpWorkers>(&ep_peer_);

        for (int r = 0; r < 2; ++r) {
            NemoChonkOptions mo = opt_.model;
            mo.device = devs[(size_t)r];
            mo.block_begin = 0;
            mo.block_end = cfg.num_blocks();
            mo.ep_size = 2;
            mo.ep_rank = r;
            mo.tp_size = is_tp ? 2 : 1;
            mo.tp_rank = is_tp ? r : 0;
            mo.ep_peer = &ep_peer_;
            mo.host_tier_disabled = opt_.host_tier_disabled;
            if (opt_.host_budget_bytes > 0) mo.expert_host_bytes = opt_.host_budget_bytes / 2;
            stages_.push_back(std::make_unique<NemoChonkModel>(*runtimes_[(size_t)r], model_dir, mo));
        }
        stages_[0]->link_ep_peers();
        stages_[1]->link_ep_peers();
        return;
    }

    // Pipeline-parallel (--pp 1, --pp 2, or --pp auto)
    int n_stages = opt_.pp;
    if (n_stages <= 0) {
        // Auto: use 2 stages if >= 2 GPUs and model won't fit comfortably 100% resident on 1 GPU
        const uint64_t approx_experts = (uint64_t)cfg.num_moe_layers * (uint64_t)cfg.num_experts *
                                        (uint64_t)cfg.expert_hidden_dim * (uint64_t)cfg.expert_latent_dim;
        auto probed = L0Runtime::probe_devices();
        uint64_t g0_vram = (!probed.empty() && devs[0] < (int)probed.size()) ? probed[(size_t)devs[0]].vram_bytes : 0;
        n_stages = (devs.size() >= 2 && approx_experts > g0_vram * 3 / 4) ? 2 : 1;
    }
    n_stages = std::min(n_stages, (int)devs.size());
    if (n_stages < 1) n_stages = 1;

    // Create shared Level Zero context across pipeline stages so P2P hand-off works!
    for (int s = 0; s < n_stages; ++s) {
        ze_context_handle_t shared_ctx = (s == 0) ? nullptr : runtimes_[0]->context_;
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[(size_t)s], shared_ctx));
        if (opt_.force_spirv) runtimes_.back()->force_spirv_ = true;
    }

    // Balance blocks across stages by MoE layer count (+2 weight penalty on last stage for lm_head + MTP)
    std::vector<int> cuts(1, 0);
    if (n_stages == 1) {
        cuts.push_back(cfg.num_blocks());
    } else {
        int total_cost = 0;
        std::vector<int> blk_cost((size_t)cfg.num_blocks(), 1);
        for (int i = 0; i < cfg.num_blocks(); ++i) {
            if (cfg.blocks[(size_t)i].ffn == NemoChonkFfnKind::ShortcutMoe) blk_cost[(size_t)i] = 10;
            total_cost += blk_cost[(size_t)i];
        }
        const int tail_penalty = (cfg.has_mtp && !opt_.model.mtp_disable) ? 10 : 2;
        total_cost += tail_penalty;
        int acc = 0, next_stage = 1;
        for (int i = 0; i < cfg.num_blocks() && next_stage < n_stages; ++i) {
            acc += blk_cost[(size_t)i];
            if (acc >= (total_cost * next_stage) / n_stages) {
                cuts.push_back(i + 1);
                ++next_stage;
            }
        }
        while ((int)cuts.size() < n_stages) cuts.push_back(cfg.num_blocks());
        cuts.push_back(cfg.num_blocks());
    }

    for (int s = 0; s < n_stages; ++s) {
        NemoChonkOptions mo = opt_.model;
        mo.device = devs[(size_t)s];
        mo.block_begin = cuts[(size_t)s];
        mo.block_end = cuts[(size_t)(s + 1)];
        mo.host_tier_disabled = opt_.host_tier_disabled;
        if (opt_.host_budget_bytes > 0) mo.expert_host_bytes = opt_.host_budget_bytes / (uint64_t)n_stages;
        stages_.push_back(std::make_unique<NemoChonkModel>(*runtimes_[(size_t)s], model_dir, mo));
    }

    if (n_stages == 2) {
        peer_p2p_ = setup_link();
        pp_workers_ = std::make_unique<NemoChonkEpWorkers>(nullptr);
    }
}

NemoChonkPipeline::~NemoChonkPipeline() {
    if (env_flag_on("XE_NC_STATS")) {
        for (size_t s = 0; s < stages_.size(); ++s) {
            std::printf("[nc-tier] stage%zu: %s\n", s, stages_[s]->tier_stats().c_str());
        }
        std::fflush(stdout);
    }
    ep_workers_.reset();
    pp_workers_.reset();
    for (auto& r : runtimes_) if (r) r->sync();
    release_pinned();
    if (link_ready_ev_) zeEventDestroy(link_ready_ev_);
    if (link_free_ev_) zeEventDestroy(link_free_ev_);
    if (link_pool_) zeEventPoolDestroy(link_pool_);
    stages_.clear();
    // Destroy runtimes in REVERSE order: runtimes_[1] borrows runtimes_[0]->context_, so runtimes_[1] must free
    // its command lists / USM / modules BEFORE runtimes_[0] calls zeContextDestroy!
    while (!runtimes_.empty()) runtimes_.pop_back();
}

bool NemoChonkPipeline::setup_link() {
    if (stages_.size() != 2 || env_flag_on("XE_TP_NO_P2P")) return false;
    if (!L0Runtime::can_access_peer(*runtimes_[0], *runtimes_[1])) return false;
    if (!runtimes_[0]->create_host_event_pair(link_pool_, link_ready_ev_, link_free_ev_)) return false;
    // Mark link_free_ev_ initially signalled so stage 0 can push immediately
    ze_check(zeEventHostSignal(link_free_ev_), "zeEventHostSignal(link_free)");
    stages_[1]->link_consumer(runtimes_[0].get(), link_ready_ev_, link_free_ev_);
    stages_[0]->link_producer(stages_[1].get(), link_ready_ev_, link_free_ev_);
    return true;
}

void NemoChonkPipeline::ensure_decode_pinned(size_t elems) {
    if (decode_pinned_[0] && decode_pinned_[1] && decode_pinned_elems_ >= elems) return;
    release_pinned();
    decode_pinned_[0] = runtimes_[0]->alloc_host(elems * sizeof(uint16_t));
    decode_pinned_[1] = runtimes_[0]->alloc_host(elems * sizeof(uint16_t));
    decode_pinned_elems_ = elems;
}

void NemoChonkPipeline::release_pinned() {
    if (!runtimes_.empty()) {
        for (int i = 0; i < 2; ++i) {
            if (decode_pinned_[i]) {
                runtimes_[0]->free_host(decode_pinned_[i]);
                decode_pinned_[i] = nullptr;
            }
        }
    }
    decode_pinned_elems_ = 0;
}

void NemoChonkPipeline::ep_parallel(std::function<void()> rank0_job, std::function<void()> rank1_job) {
    ep_workers_->run(std::move(rank0_job), std::move(rank1_job));
}

int NemoChonkPipeline::forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits,
                               bool all_logits, bool skip_logits) {
    if (tp_mode_) {
        const int nrows = all_logits ? (int)tokens.size() : 1;
        if (logits != nullptr && !skip_logits) {
            logits->resize((size_t)nrows * (size_t)config().vocab_size);
        }
        int tok0 = -1, tok1 = -1;
        ep_parallel(
            [&] { tok0 = stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits); },
            [&] { tok1 = stages_[1]->forward(tokens, pos, logits, all_logits, skip_logits); });
        if (skip_logits) return -1;
        return (stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0;
    }
    if (ep_mode_) {
        int tok0 = -1;
        ep_parallel(
            [&] { tok0 = stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits); },
            [&] { (void)stages_[1]->forward(tokens, pos, nullptr, false, /*skip_logits=*/true); });
        return tok0;
    }
    if (stages_.size() == 1) {
        return stages_[0]->forward(tokens, pos, logits, all_logits, skip_logits);
    }
    const size_t elems = tokens.size() * 3ULL * (size_t)config().dim;
    ensure_decode_pinned(elems);
    NemoChonkStageState io;
    io.start_pos = pos;
    io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
    io.streams_pinned_elems = decode_pinned_elems_;
    int tok = -1;
    for (size_t s = 0; s < stages_.size(); ++s) {
        const bool last = (s + 1 == stages_.size());
        tok = stages_[s]->forward_stage(tokens, pos, &io, last ? logits : nullptr,
                                        last ? all_logits : false, last ? skip_logits : true, nullptr);
    }
    if (skip_logits && !runtimes_.empty()) runtimes_.back()->sync();
    return tok;
}

int NemoChonkPipeline::prefill(const std::vector<int32_t>& prompt, int chunk, std::vector<float>* logits,
                               bool capture_mtp, const std::function<bool()>& abort_fn) {
    reset();
    return prefill_from(prompt, 0, chunk, logits, capture_mtp, abort_fn, false);
}

int NemoChonkPipeline::prefill_from(const std::vector<int32_t>& prompt, int start_pos, int chunk,
                                    std::vector<float>* logits, bool capture_mtp,
                                    const std::function<bool()>& abort_fn, bool skip_output) {
    const int total = (int)prompt.size();
    if (start_pos >= total) return -1;
    if (capture_mtp && start_pos == 0) {
        for (auto& st : stages_) st->mtp_begin(total);
    }
    const bool is_3tier = !stages_.empty() && (stages_[0]->tier_stats() != "resident=100%");
    int env_chunk = 0;
    if (const char* ev = std::getenv("XE_NC_PREFILL_CHUNK")) {
        const int v = std::atoi(ev);
        if (v >= 256 && v <= 8192) env_chunk = v;
    }
    const int step = (env_chunk > 0) ? env_chunk
                                     : ((chunk > 0) ? std::min(chunk, 4096) : (is_3tier ? 4096 : (tp_mode_ ? 1024 : 512)));
    int tok = -1;

    // True 2-GPU chunk-pipelined prefill for PP=2: overlaps GPU 0 (chunk c) with GPU 1 (chunk c-1)
    // using double-buffered pinned host handoff -> ~1.9x faster prefill, 100% bit-exact chunk order!
    if (!ep_mode_ && !tp_mode_ && stages_.size() == 2 && pp_workers_ != nullptr && (total - start_pos) > step) {
        std::vector<std::pair<int, int>> chunks;
        for (int p = start_pos; p < total; p += step) {
            chunks.push_back({p, std::min(step, total - p)});
        }
        const int nc = (int)chunks.size();
        ensure_decode_pinned((size_t)step * 3ULL * (size_t)config().dim);
        NemoChonkStageState io[2];
        for (int b = 0; b < 2; ++b) {
            io[b].streams_pinned = static_cast<uint16_t*>(decode_pinned_[b]);
            io[b].streams_pinned_elems = decode_pinned_elems_;
            io[b].allow_p2p = false;
        }
        for (int wave = 0; wave <= nc; ++wave) {
            if (abort_fn && abort_fn()) return -1;
            const bool run0 = (wave < nc);
            const bool run1 = (wave > 0);
            std::vector<int32_t> slice0, slice1;
            int p0 = 0, p1 = 0;
            bool last1 = false;
            if (run0) {
                p0 = chunks[(size_t)wave].first;
                const int n0 = chunks[(size_t)wave].second;
                slice0.assign(prompt.begin() + p0, prompt.begin() + p0 + n0);
                io[wave & 1].start_pos = p0;
                io[wave & 1].via_p2p = false;
            }
            if (run1) {
                p1 = chunks[(size_t)(wave - 1)].first;
                const int n1 = chunks[(size_t)(wave - 1)].second;
                slice1.assign(prompt.begin() + p1, prompt.begin() + p1 + n1);
                last1 = (wave == nc);
            }
            const bool do_skip1 = skip_output || !last1;
            int tok1 = -1;
            pp_workers_->run(
                [&] {
                    if (run0) {
                        (void)stages_[0]->forward_stage(slice0, p0, &io[wave & 1], nullptr, false, true, &abort_fn);
                    }
                },
                [&] {
                    if (run1) {
                        tok1 = stages_[1]->forward_stage(slice1, p1, &io[(wave - 1) & 1],
                                                         do_skip1 ? nullptr : logits, false, do_skip1, &abort_fn);
                        if (do_skip1) runtimes_[1]->sync();
                    }
                });
            if (run1 && last1) tok = tok1;
        }
        return tok;
    }

    for (int p = start_pos; p < total; p += step) {
        if (abort_fn && abort_fn()) return -1;
        const int n = std::min(step, total - p);
        const bool is_last_chunk = (p + n >= total);
        std::vector<int32_t> slice(prompt.begin() + p, prompt.begin() + p + n);
        const bool do_skip = skip_output || !is_last_chunk;
        if (tp_mode_) {
            if (!do_skip && logits != nullptr) {
                logits->resize((size_t)config().vocab_size);
            }
            int tok0 = -1, tok1 = -1;
            ep_parallel(
                [&] { tok0 = stages_[0]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, &abort_fn); },
                [&] { tok1 = stages_[1]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, &abort_fn); });
            if (!do_skip) {
                tok = (stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0;
            }
        } else if (ep_mode_) {
            int tok0 = -1;
            ep_parallel(
                [&] { tok0 = stages_[0]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, &abort_fn); },
                [&] { (void)stages_[1]->forward_stage(slice, p, nullptr, nullptr, false, true, &abort_fn); });
            tok = tok0;
        } else if (stages_.size() == 1) {
            tok = stages_[0]->forward_stage(slice, p, nullptr, do_skip ? nullptr : logits, false, do_skip, &abort_fn);
        } else {
            const size_t elems = slice.size() * 3ULL * (size_t)config().dim;
            ensure_decode_pinned(elems);
            NemoChonkStageState io;
            io.start_pos = p;
            io.streams_pinned = static_cast<uint16_t*>(decode_pinned_[0]);
            io.streams_pinned_elems = decode_pinned_elems_;
            for (size_t s = 0; s < stages_.size(); ++s) {
                const bool last_stage = (s + 1 == stages_.size());
                tok = stages_[s]->forward_stage(slice, p, &io, (last_stage && !do_skip) ? logits : nullptr,
                                                false, !last_stage || do_skip, &abort_fn);
                if (abort_fn && abort_fn()) return -1;
            }
        }
    }
    return tok;
}

NemoChonkPipeline::PrefixSnap NemoChonkPipeline::capture_prefix_snapshot() {
    PrefixSnap ps;
    ps.has_mtp = has_mtp();
    ps.stages.reserve(stages_.size());
    for (auto& st : stages_) ps.stages.push_back(st->capture_prefix_snapshot());
    return ps;
}

void NemoChonkPipeline::restore_prefix_snapshot(const PrefixSnap& snap) {
    if (snap.stages.size() != stages_.size()) {
        throw std::runtime_error("NemoChonk: prefix snapshot stage count mismatch");
    }
    for (size_t s = 0; s < stages_.size(); ++s) {
        stages_[s]->restore_prefix_snapshot(snap.stages[s]);
    }
}

void NemoChonkPipeline::rollback(int keep_pos) {
    if (ep_mode_ || tp_mode_) {
        ep_parallel([&] { stages_[0]->rollback(keep_pos); }, [&] { stages_[1]->rollback(keep_pos); });
    } else {
        for (auto& st : stages_) st->rollback(keep_pos);
    }
}

void NemoChonkPipeline::reset() {
    if (ep_mode_ || tp_mode_) {
        ep_parallel([&] { stages_[0]->reset(); }, [&] { stages_[1]->reset(); });
    } else {
        for (auto& st : stages_) st->reset();
    }
}

const NemoChonkConfig& NemoChonkPipeline::config() const { return stages_.front()->config(); }
int NemoChonkPipeline::max_seq_len() const { return stages_.front()->max_seq_len(); }
bool NemoChonkPipeline::has_mtp() const { return (ep_mode_ || tp_mode_) ? stages_[0]->has_mtp() : stages_.back()->has_mtp(); }

int NemoChonkPipeline::mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts) {
    if (!has_mtp() || k <= 0 || pos <= 0) return 0;
    if (ep_mode_ || tp_mode_) {
        const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, max_seq_len() - pos - 1));
        if (k_clamped <= 0) return 0;
        ep_parallel([&] { stages_[0]->mtp_catchup(hist, pos - 1); },
                    [&] { stages_[1]->mtp_catchup(hist, pos - 1); });
        int32_t cur_tok = hist.at((size_t)pos);
        int produced = 0;
        for (int step = 0; step < k_clamped; ++step) {
            int tok0 = -1, tok1 = -1;
            ep_parallel(
                [&] { tok0 = stages_[0]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, nullptr); },
                [&] { tok1 = stages_[1]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, nullptr); });
            int draft_tok = tp_mode_
                ? ((stages_[1]->last_argmax_val() > stages_[0]->last_argmax_val()) ? tok1 : tok0)
                : tok0;
            if (draft_tok < 0) break;
            out_drafts.push_back(draft_tok);
            cur_tok = draft_tok;
            ++produced;
        }
        return produced;
    }
    return stages_.back()->mtp_propose(hist, pos, k, out_drafts);
}

int NemoChonkPipeline::mtp_propose_sampled(const std::vector<int32_t>& hist, int pos, int k,
                                           const NemoChonkModel::MtpSampleFn& sample_fn,
                                           std::vector<int32_t>& out_drafts,
                                           std::vector<std::vector<int>>& out_q_ids,
                                           std::vector<std::vector<float>>& out_q_probs) {
    if (!has_mtp() || k <= 0 || pos <= 0) return 0;
    if (ep_mode_ || tp_mode_) {
        const int k_clamped = std::min(k, std::min(kNemoChonkMtpMaxK, max_seq_len() - pos - 1));
        if (k_clamped <= 0) return 0;
        ep_parallel([&] { stages_[0]->mtp_catchup(hist, pos - 1); },
                    [&] { stages_[1]->mtp_catchup(hist, pos - 1); });
        int32_t cur_tok = hist.at((size_t)pos);
        std::vector<float> logits;
        if (tp_mode_) logits.resize((size_t)config().vocab_size);
        int produced = 0;
        for (int step = 0; step < k_clamped; ++step) {
            int rc0 = -1, rc1 = -1;
            ep_parallel(
                [&] { rc0 = stages_[0]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, &logits); },
                [&] { rc1 = stages_[1]->mtp_step(cur_tok, step == 0, pos - 1, pos - 1 + step, tp_mode_ ? &logits : nullptr); });
            if (rc0 < 0 || (tp_mode_ && rc1 < 0)) break;
            std::vector<int> q_ids;
            std::vector<float> q_probs;
            int draft_tok = sample_fn(logits.data(), config().vocab_size, q_ids, q_probs);
            out_drafts.push_back(draft_tok);
            out_q_ids.push_back(std::move(q_ids));
            out_q_probs.push_back(std::move(q_probs));
            cur_tok = draft_tok;
            ++produced;
        }
        return produced;
    }
    return stages_.back()->mtp_propose_sampled(hist, pos, k, sample_fn, out_drafts, out_q_ids, out_q_probs);
}

std::string NemoChonkPipeline::mtp_stats() const {
    return (ep_mode_ || tp_mode_) ? stages_[0]->mtp_stats() : stages_.back()->mtp_stats();
}

std::string NemoChonkPipeline::describe() const {
    std::ostringstream os;
    os << (tp_mode_ ? "tp=2" : (ep_mode_ ? "ep=2" : ("pp=" + std::to_string(stages_.size()))));
    if (ep_mode_ || tp_mode_) os << (ep_peer_.p2p ? "(p2p)" : "(host)");
    else if (stages_.size() > 1) os << (peer_p2p_ ? "(p2p)" : "(host)");
    for (size_t s = 0; s < stages_.size(); ++s) {
        os << " | " << stages_[s]->describe();
    }
    return os.str();
}

std::string NemoChonkPipeline::tier_stats() const {
    std::ostringstream os;
    for (size_t s = 0; s < stages_.size(); ++s) {
        if (s) os << " | ";
        os << "s" << s << ":" << stages_[s]->tier_stats();
    }
    return os.str();
}

} // namespace xe2
