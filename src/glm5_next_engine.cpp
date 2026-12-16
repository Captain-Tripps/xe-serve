// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "glm5_next_engine.hpp"

#include "exl3_dense_dec_sk.hpp"
#include "qwen4_exl3.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace xe2 {
namespace {

constexpr int kHc = 4;
constexpr uint64_t GiB = 1ULL << 30;

inline void need(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("Fail-closed glm5_next: " + msg);
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float f16_to_f32(uint16_t h) { return exl3_f16_to_f32(h); }

std::vector<uint16_t> tensor_as_bf16(const TensorView& tv) {
    int64_t n = 1;
    for (int64_t d : tv.shape) n *= d;
    std::vector<uint16_t> out((size_t)n);
    if (tv.dtype == "BF16") {
        need(tv.nbytes == out.size() * 2, "BF16 tensor byte mismatch");
        std::memcpy(out.data(), tv.data, tv.nbytes);
    } else if (tv.dtype == "F16") {
        need(tv.nbytes == out.size() * 2, "F16 tensor byte mismatch");
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(f16_to_f32(p[i]));
    } else if (tv.dtype == "F32") {
        need(tv.nbytes == out.size() * 4, "F32 tensor byte mismatch");
        const auto* p = reinterpret_cast<const float*>(tv.data);
        for (size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(p[i]);
    } else {
        throw std::runtime_error("Fail-closed glm5_next: cannot convert dtype " + tv.dtype + " to BF16");
    }
    return out;
}

std::vector<float> tensor_as_f32(const TensorView& tv) {
    int64_t n = 1;
    for (int64_t d : tv.shape) n *= d;
    std::vector<float> out((size_t)n);
    if (tv.dtype == "F32") {
        need(tv.nbytes == out.size() * 4, "F32 tensor byte mismatch");
        std::memcpy(out.data(), tv.data, tv.nbytes);
    } else if (tv.dtype == "BF16") {
        need(tv.nbytes == out.size() * 2, "BF16 tensor byte mismatch");
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < out.size(); ++i) {
            uint32_t u = (uint32_t)p[i] << 16;
            std::memcpy(&out[i], &u, 4);
        }
    } else if (tv.dtype == "F16") {
        need(tv.nbytes == out.size() * 2, "F16 tensor byte mismatch");
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < out.size(); ++i) out[i] = f16_to_f32(p[i]);
    } else {
        throw std::runtime_error("Fail-closed glm5_next: cannot convert dtype " + tv.dtype + " to F32");
    }
    return out;
}

struct G5Linear {
    enum class Kind { None, BF16, FP8, EXL3 } kind = Kind::None;
    int N = 0, K = 0;
    int bits2 = 0;
    void* w = nullptr;       // BF16 words or FP8 codes
    void* scales = nullptr;  // FP8 scale_inv F32
    void* pack = nullptr;    // EXL3 super-tile words
    void* suh = nullptr;
    void* svh = nullptr;
    uint64_t bytes = 0;

    bool valid() const { return kind != Kind::None; }
};

void free_linear(L0Runtime& rt, G5Linear& l) {
    auto df = [&](void*& p, uint64_t bytes) {
        if (p) rt.free_device(p, (size_t)bytes);
        p = nullptr;
    };
    if (l.kind == G5Linear::Kind::BF16) {
        df(l.w, (uint64_t)l.N * l.K * 2);
    } else if (l.kind == G5Linear::Kind::FP8) {
        const uint64_t nb = (uint64_t)((l.N + 127) / 128) * (uint64_t)((l.K + 127) / 128) * 4;
        df(l.w, (uint64_t)l.N * l.K);
        df(l.scales, nb);
    } else if (l.kind == G5Linear::Kind::EXL3) {
        df(l.pack, exl3_supertile_words(l.K, l.N, l.bits2) * 4);
        df(l.suh, (uint64_t)l.K * 2);
        df(l.svh, (uint64_t)l.N * 2);
    }
    l = G5Linear{};
}

struct Exl3Kernels {
    ze_module_handle_t mod = nullptr;
    ze_module_handle_t mod128 = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> dec{};
    ze_kernel_handle_t input_had128 = nullptr;
    Exl3DecSk sk;

    void load(L0Runtime& rt, const std::string& kernel_dir) {
        mod = rt.load_module(kernel_dir, "qwen4_exl3");
        mod128 = rt.load_module(kernel_dir, "qwen4_exl3_decode128");
        for (size_t i = 0; i < dec.size(); ++i) {
            dec[i] = rt.get_kernel(mod, "exl3_mul1_dense_dec_b" + std::to_string(kExl3AllBits2[i]));
        }
        input_had128 = rt.get_kernel(mod128, "exl3_input_had128_bf16");
        sk = exl3_dec_sk_load(rt, mod128);
    }
};

int64_t numel(const TensorView& tv) {
    int64_t n = 1;
    for (int64_t d : tv.shape) n *= d;
    return n;
}

G5Linear load_bf16_linear(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                          int N, int K, SafetensorsStore::H2DStream* stream = nullptr) {
    const TensorView& tv = st.get(base + ".weight");
    need(tv.shape.size() == 2 && tv.shape[0] == N && tv.shape[1] == K, "bad shape for " + base);
    need(numel(tv) == (int64_t)N * K, "element-count mismatch for " + base);
    G5Linear l;
    l.kind = G5Linear::Kind::BF16;
    l.N = N;
    l.K = K;
    l.bytes = (uint64_t)N * K * 2;
    l.w = rt.alloc_device((size_t)l.bytes, 64);
    if (tv.dtype == "BF16") {
        if (stream) stream->upload(st, tv, l.w);
        else rt.h2d(l.w, tv.data, (size_t)l.bytes);
    } else {
        auto host = tensor_as_bf16(tv);
        rt.h2d(l.w, host.data(), (size_t)l.bytes);
        rt.sync();
    }
    rt.sync();
    return l;
}

G5Linear load_fp8_linear(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                         int N, int K, SafetensorsStore::H2DStream* stream = nullptr) {
    const TensorView& tw = st.get(base + ".weight");
    const TensorView& ts = st.get(base + ".weight_scale_inv");
    need(tw.dtype == "F8_E4M3" && tw.shape.size() == 2 && tw.shape[0] == N && tw.shape[1] == K,
         "bad FP8 weight for " + base);
    need(ts.dtype == "F32" && ts.shape.size() == 2 && ts.shape[0] == (N + 127) / 128 && ts.shape[1] == (K + 127) / 128,
         "bad FP8 scale_inv for " + base);
    G5Linear l;
    l.kind = G5Linear::Kind::FP8;
    l.N = N;
    l.K = K;
    const uint64_t wb = (uint64_t)N * K;
    const uint64_t sb = (uint64_t)((N + 127) / 128) * (uint64_t)((K + 127) / 128) * 4;
    l.bytes = wb + sb;
    l.w = rt.alloc_device((size_t)wb, 64);
    l.scales = rt.alloc_device((size_t)sb, 64);
    if (stream) stream->upload(st, tw, l.w);
    else rt.h2d(l.w, tw.data, (size_t)wb);
    rt.h2d(l.scales, ts.data, (size_t)sb);
    rt.sync();
    return l;
}

G5Linear load_exl3_linear(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                          int N, int K, int num_threads = 1) {
    need(!st.has(base + ".mcg") && !st.has(base + ".3inst"),
         "Fail-closed glm5_next: unsupported EXL3 codebook at " + base + " (only mul1 is supported)");
    need(st.has(base + ".mul1"), "Fail-closed glm5_next: EXL3 tensor " + base + " is missing the .mul1 codebook marker");
    const TensorView& tt = st.get(base + ".trellis");
    const TensorView& tu = st.get(base + ".suh");
    const TensorView& tv = st.get(base + ".svh");
    need(tt.dtype == "I16" && tt.shape.size() == 3 && tt.shape[0] == K / 16 && tt.shape[1] == N / 16,
         "bad EXL3 trellis for " + base);
    need((tt.shape[2] % 8) == 0, "bad EXL3 trellis words for " + base);
    const int bits2 = (int)tt.shape[2] / 8;
    need(exl3_valid_bits2(bits2), "unsupported EXL3 bits2=" + std::to_string(bits2) + " at " + base);
    need(tu.dtype == "F16" && numel(tu) == K, "bad EXL3 suh at " + base);
    need(tv.dtype == "F16" && numel(tv) == N, "bad EXL3 svh at " + base);
    std::vector<uint32_t> pack;
    exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tt.data), K, N, bits2, pack, std::max(1, num_threads));
    G5Linear l;
    l.kind = G5Linear::Kind::EXL3;
    l.N = N;
    l.K = K;
    l.bits2 = bits2;
    l.bytes = (uint64_t)pack.size() * 4 + (uint64_t)(K + N) * 2;
    l.pack = rt.alloc_device((uint64_t)pack.size() * 4, 64);
    l.suh = rt.alloc_device((uint64_t)K * 2, 64);
    l.svh = rt.alloc_device((uint64_t)N * 2, 64);
    rt.h2d(l.pack, pack.data(), (uint64_t)pack.size() * 4);
    rt.h2d(l.suh, tu.data, (uint64_t)K * 2);
    rt.h2d(l.svh, tv.data, (uint64_t)N * 2);
    rt.sync();
    return l;
}

G5Linear load_linear(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                     int N, int K, bool exl3, SafetensorsStore::H2DStream* stream = nullptr,
                     int num_threads = 1) {
    if (exl3) return load_exl3_linear(rt, st, base, N, K, num_threads);
    const TensorView& tw = st.get(base + ".weight");
    if (tw.dtype == "F8_E4M3") return load_fp8_linear(rt, st, base, N, K, stream);
    return load_bf16_linear(rt, st, base, N, K, stream);
}

// The indexer APE-compression gate is one of the rare GLM tensors stored without a ".weight" suffix in
// both the official FP8 checkpoint and the EXL3 export (verified against the live indexes).
G5Linear load_bf16_linear_bare(L0Runtime& rt, const SafetensorsStore& st, const std::string& name,
                               int N, int K, SafetensorsStore::H2DStream* stream = nullptr) {
    const TensorView& tv = st.get(name);
    need(tv.shape.size() == 2 && tv.shape[0] == N && tv.shape[1] == K, "bad shape for " + name);
    need(numel(tv) == (int64_t)N * K, "element-count mismatch for " + name);
    G5Linear l;
    l.kind = G5Linear::Kind::BF16;
    l.N = N;
    l.K = K;
    l.bytes = (uint64_t)N * K * 2;
    l.w = rt.alloc_device((size_t)l.bytes, 64);
    if (tv.dtype == "BF16") {
        if (stream) stream->upload(st, tv, l.w);
        else rt.h2d(l.w, tv.data, (size_t)l.bytes);
    } else {
        auto host = tensor_as_bf16(tv);
        rt.h2d(l.w, host.data(), (size_t)l.bytes);
        rt.sync();
    }
    rt.sync();
    return l;
}

// The FP8 reference checkpoint splits KDA q/k/v and their depthwise convs. The recurrent kernel consumes
// one q|k|v stream, so these matrices are concatenated once at load time (rows remain in exactly that order).
G5Linear load_split_kda_qkv(L0Runtime& rt, const SafetensorsStore& st, const std::string& base,
                            int qkv, int H, SafetensorsStore::H2DStream& stream) {
    G5Linear l;
    l.kind = G5Linear::Kind::BF16;
    l.N = 3 * qkv;
    l.K = H;
    l.bytes = (uint64_t)l.N * l.K * 2;
    l.w = rt.alloc_device((size_t)l.bytes, 64);
    // Concatenation is row-contiguous; stream the three large matrices into adjacent device row ranges.
    for (int i = 0; i < 3; ++i) {
        const char* names[3] = {"q_proj", "k_proj", "v_proj"};
        const TensorView& tv = st.get(base + "." + names[i] + ".weight");
        need(tv.dtype == "BF16" && tv.shape.size() == 2 && tv.shape[0] == qkv && tv.shape[1] == H,
             "bad split KDA projection " + base + "." + names[i]);
        stream.upload(st, tv, (uint8_t*)l.w + (size_t)i * qkv * H * 2);
    }
    rt.sync();
    return l;
}

void* upload_bf16_tensor(L0Runtime& rt, const TensorView& tv, uint64_t* bytes_out = nullptr) {
    auto h = tensor_as_bf16(tv);
    const uint64_t bytes = (uint64_t)h.size() * 2;
    void* p = rt.alloc_device((size_t)bytes, 64);
    rt.h2d(p, h.data(), (size_t)bytes);
    rt.sync();
    if (bytes_out) *bytes_out = bytes;
    return p;
}

void* upload_f32_tensor(L0Runtime& rt, const TensorView& tv, uint64_t* bytes_out = nullptr) {
    auto h = tensor_as_f32(tv);
    const uint64_t bytes = (uint64_t)h.size() * 4;
    void* p = rt.alloc_device((size_t)bytes, 64);
    rt.h2d(p, h.data(), (size_t)bytes);
    rt.sync();
    if (bytes_out) *bytes_out = bytes;
    return p;
}

} // namespace

struct Glm5NextModel::Impl {
    L0Runtime& rt;
    const Glm5NextConfig& cfg;
    const Glm5NextOptions& opt;
    int lb = 0, le = 0;
    bool exl3 = false;
    SafetensorsStore st;
    ze_module_handle_t mod_glm = nullptr;
    ze_module_handle_t mod_glm128 = nullptr;
    ze_module_handle_t mod_ds = nullptr;
    ze_module_handle_t mod_ds128 = nullptr;
    Exl3Kernels exk;

    struct HcW {
        void* fn = nullptr;
        void* base = nullptr;
        void* scale = nullptr;
    };
    struct KdaW {
        G5Linear qkv, f_a, f_b, g_a, g_b, b, o;
        void* conv = nullptr;
        void* dt_bias = nullptr;
        void* a_log = nullptr;
        void* o_norm = nullptr;
    };
    struct SparseW {
        G5Linear q_a, q_b, kv_a, o;
        void* q_norm = nullptr;
        void* kv_norm = nullptr;
        void* kv_b = nullptr;
        G5Linear ix_wq, ix_wk, ix_weights, ix_gate;
        void* ix_knorm_w = nullptr;
        void* ix_knorm_b = nullptr;
        void* ix_ape = nullptr;
        void* sink = nullptr;
    };
    struct MlpW {
        G5Linear gate, up, down;
        G5Linear shared_gate, shared_up, shared_down;
        void* router_w = nullptr;
        void* router_bias = nullptr;
    };
    struct LayerW {
        void* input_norm = nullptr;
        void* post_norm = nullptr;
        HcW attn_hc, ffn_hc;
        KdaW kda;
        SparseW sparse;
        MlpW mlp;
    };
    std::vector<LayerW> layers;

    // Persistent sequence state (batch 1).
    struct KdaState {
        void* state = nullptr;      // [heads,128,128] F32
        void* conv_ring = nullptr;  // [16,3*qkv] BF16
        std::vector<float> state_snap;
        std::vector<uint16_t> conv_snap;
    };
    struct SparseState {
        void* kv = nullptr;          // [max_seq,512] BF16 latent rows
        void* ix_keys = nullptr;     // [max_seq/4,128] BF16 compressed rows
        int compressed_rows = 0;
        // Device-resident compression pipeline: rows 0..tail_len-1 of the staging buffers hold the pending
        // incomplete group across chunk boundaries, so compression never leaves the device and never syncs.
        void* stage_k = nullptr;     // [4+kMaxPrefill,128] BF16 staged keys (tail rows then chunk rows)
        void* stage_g = nullptr;     // [4+kMaxPrefill,128] F32 staged gates
        int tail_len = 0;
        int snap_compressed_rows = 0;
        int snap_tail_len = 0;
    };
    std::vector<KdaState> kda_state;
    std::vector<SparseState> sparse_state;
    int snapshot_pos = -1;

    // Fixed scratch for M <= kMaxVerify.
    void* ids = nullptr;
    void* positions = nullptr;
    std::vector<int32_t> pos_host_;
    void* x_hc = nullptr;
    void* x_hc2 = nullptr;
    void* x1 = nullptr;
    void* x2 = nullptr;
    void* x3 = nullptr;
    void* x4 = nullptr;
    void* hc_pre = nullptr;
    void* hc_post = nullptr;
    void* hc_comb = nullptr;
    void* big1 = nullptr;
    void* big2 = nullptr;
    void* big3 = nullptr;
    void* route_logits = nullptr;
    void* route_ids = nullptr;
    void* route_w = nullptr;
    void* moe_acc = nullptr;
    void* topk_groups = nullptr;
    void* topk_phys = nullptr;
    void* ix_score = nullptr;
    void* gate_f32 = nullptr;
    void* exl3_a = nullptr;
    size_t exl3_a_elems = 0;
    void* sink_neg = nullptr;
    void* logits_dev = nullptr;
    size_t ix_score_elems = 0;

    // Embedding / final head.
    void* embed = nullptr;
    void* final_norm = nullptr;
    G5Linear lm_head;

    // Correctness-first global expert cache. Key = layer * E + expert. Host entries keep raw FP8 bytes or
    // packed EXL3 super-tiles; cold misses stream from the safetensors shard (H2DStream uses O_DIRECT where
    // the filesystem accepts it), warm hits upload from the host tier, hot entries are device-resident.
    struct HostLin {
        G5Linear::Kind kind = G5Linear::Kind::None;
        int bits2 = 0;
        std::vector<uint8_t> w;
        std::vector<uint8_t> scales;
        std::vector<uint32_t> pack;
        std::vector<uint16_t> suh, svh;
    };
    struct HostExpert {
        HostLin g, u, d;
        uint64_t bytes = 0;
        uint64_t tick = 0;
    };
    struct DevExpert {
        G5Linear g, u, d;
        uint64_t bytes = 0;
        uint64_t tick = 0;
    };
    std::unordered_map<uint64_t, HostExpert> host_experts;
    std::unordered_map<uint64_t, DevExpert> dev_experts;
    uint64_t host_bytes = 0;
    uint64_t dev_expert_bytes = 0;
    uint64_t expert_tick = 0;
    uint64_t stat_host_hits = 0, stat_cold_reads = 0, stat_evictions = 0;

    explicit Impl(L0Runtime& r, const Glm5NextConfig& c, const Glm5NextOptions& o, int layer_begin, int layer_end)
        : rt(r), cfg(c), opt(o), lb(layer_begin), le(layer_end) {}

    ze_kernel_handle_t KG(const char* name) const { return rt.get_kernel(mod_glm, name); }
    ze_kernel_handle_t KD(const char* name) const { return rt.get_kernel(mod_ds, name); }

    static uint64_t expert_key(int layer, int e, int E) { return (uint64_t)layer * (uint64_t)E + (uint64_t)e; }

    void launch_linear(const G5Linear& l, const void* x, void* y, int M, bool out_f32 = false) {
        need(M >= 1 && M <= kMaxPrefill, "internal linear row count outside 1..64");
        if (l.kind == G5Linear::Kind::BF16) {
            rt.launch(KD("dsv41_bf16_linear_xmx"), (uint32_t)((l.N + 31) / 32), (uint32_t)((M + 31) / 32), 1u,
                      128u, 1u, 1u, x, l.w, y, M, l.N, l.K, l.K, out_f32 ? 1 : 0);
        } else if (l.kind == G5Linear::Kind::FP8) {
            need(!out_f32, "FP8 linear helper currently outputs BF16");
            rt.launch(KG("glm5_fp8w128_linear_bf16"), (uint32_t)l.N * 16u, (uint32_t)M, 1u,
                      16u, 1u, 1u, x, l.w, l.scales, y, M, l.N, l.K, 0);
        } else if (l.kind == G5Linear::Kind::EXL3) {
            const int slot = exl3_bits2_index(l.bits2);
            need(slot >= 0, "missing EXL3 decode kernel bits2=" + std::to_string(l.bits2));
            // The mul1 decode kernels process at most 16 rows per launch but are bit-exact per output row
            // (reduction order over K is fixed and row-independent), so wider prefill batches iterate row
            // tiles of 16. Queue ordering makes reuse of the rotation scratch safe across tiles.
            for (int r0 = 0; r0 < M; r0 += 16) {
                const int rows = std::min(16, M - r0);
                const void* xr = (const uint8_t*)x + (size_t)r0 * l.K * 2;
                void* yr = out_f32 ? (void*)((float*)y + (size_t)r0 * l.N)
                                   : (void*)((uint16_t*)y + (size_t)r0 * l.N);
                rt.launch(exk.input_had128, (uint32_t)(l.K / 128), (uint32_t)rows, 1u, 16u, 1u, 1u,
                          const_cast<void*>(xr), l.suh, exl3_a, rows, l.K);
                exl3_dense_dec_launch(rt, exk.sk, exk.dec[(size_t)slot], l.bits2, exl3_a, l.pack, l.svh, yr,
                                      rows, l.N, l.K, 1, out_f32);
            }
        } else {
            throw std::runtime_error("Fail-closed glm5_next: launching an unloaded linear");
        }
    }

    void launch_router(const void* x, void* logits_f32, int M, const LayerW& lw) {
        // The router matrix is tiny and always stored BF16/F16; the generic BF16 XMX kernel can emit F32.
        const int E = cfg.routed_experts;
        rt.launch(KD("dsv41_bf16_linear_xmx"), (uint32_t)((E + 31) / 32), (uint32_t)((M + 31) / 32), 1u,
                  128u, 1u, 1u, x, lw.mlp.router_w, logits_f32, M, E, cfg.hidden, cfg.hidden, 1);
        rt.launch(KG("glm5_router_topk_sigmoid"), (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                  logits_f32, lw.mlp.router_bias, route_ids, route_w, M, E, cfg.experts_per_token,
                  cfg.routed_scaling_factor, 1);
    }

    void upload_host_linear(HostLin& hl, G5Linear& out, int N, int K) {
        out.N = N;
        out.K = K;
        out.kind = hl.kind;
        out.bits2 = hl.bits2;
        if (hl.kind == G5Linear::Kind::FP8) {
            out.bytes = (uint64_t)hl.w.size() + hl.scales.size();
            out.w = rt.alloc_device(hl.w.size(), 64);
            out.scales = rt.alloc_device(hl.scales.size(), 64);
            rt.h2d(out.w, hl.w.data(), hl.w.size());
            rt.sync();
            rt.h2d(out.scales, hl.scales.data(), hl.scales.size());
            rt.sync();
        } else if (hl.kind == G5Linear::Kind::EXL3) {
            out.bytes = (uint64_t)hl.pack.size() * 4 + (hl.suh.size() + hl.svh.size()) * 2;
            out.pack = rt.alloc_device((uint64_t)hl.pack.size() * 4, 64);
            out.suh = rt.alloc_device(hl.suh.size() * 2, 64);
            out.svh = rt.alloc_device(hl.svh.size() * 2, 64);
            rt.h2d(out.pack, hl.pack.data(), (uint64_t)hl.pack.size() * 4);
            rt.sync();
            rt.h2d(out.suh, hl.suh.data(), hl.suh.size() * 2);
            rt.sync();
            rt.h2d(out.svh, hl.svh.data(), hl.svh.size() * 2);
            rt.sync();
        } else {
            throw std::runtime_error("Fail-closed glm5_next: unsupported host expert linear kind");
        }
    }

    HostLin read_host_linear(const std::string& base, int N, int K) {
        HostLin hl;
        SafetensorsStore::H2DStream stream(rt);
        if (exl3) {
            const TensorView& tt = st.get(base + ".trellis");
            const TensorView& tu = st.get(base + ".suh");
            const TensorView& tv = st.get(base + ".svh");
            need(tt.dtype == "I16" && tt.shape.size() == 3 && tt.shape[0] == K / 16 && tt.shape[1] == N / 16,
                 "bad expert EXL3 trellis " + base);
            hl.kind = G5Linear::Kind::EXL3;
            hl.bits2 = (int)tt.shape[2] / 8;
            std::vector<uint16_t> trellis_host(tt.nbytes / 2);
            stream.read_host(st, tt, trellis_host.data());
            exl3_pack_supertile(trellis_host.data(), K, N, hl.bits2, hl.pack,
                                std::max(1, opt.io_threads));
            hl.suh.resize((size_t)K);
            hl.svh.resize((size_t)N);
            stream.read_host(st, tu, hl.suh.data());
            stream.read_host(st, tv, hl.svh.data());
        } else {
            const TensorView& tw = st.get(base + ".weight");
            const TensorView& ts = st.get(base + ".weight_scale_inv");
            need(tw.dtype == "F8_E4M3" && ts.dtype == "F32", "routed FP8 experts require e4m3 + scale_inv");
            hl.kind = G5Linear::Kind::FP8;
            hl.w.resize(tw.nbytes);
            hl.scales.resize(ts.nbytes);
            // Cold expert misses use the same bounded O_DIRECT shard streaming as resident weight loads
            // (buffered POSIX_FADV_DONTNEED fallback); warm hits reuse this host copy without touching disk.
            stream.read_host(st, tw, hl.w.data());
            stream.read_host(st, ts, hl.scales.data());
        }
        return hl;
    }

    uint64_t host_lin_bytes(const HostLin& l) const {
        return (uint64_t)l.w.size() + l.scales.size() + (uint64_t)l.pack.size() * 4 +
               (l.suh.size() + l.svh.size()) * 2;
    }

    void evict_host_experts(uint64_t need_bytes) {
        const uint64_t cap = opt.host_tier_disabled ? 0 : opt.expert_host_bytes;
        while (!host_experts.empty() && host_bytes + need_bytes > cap) {
            auto victim = host_experts.begin();
            for (auto it = host_experts.begin(); it != host_experts.end(); ++it) {
                if (it->second.tick < victim->second.tick) victim = it;
            }
            host_bytes -= victim->second.bytes;
            host_experts.erase(victim);
            ++stat_evictions;
        }
    }

    void evict_dev_experts(uint64_t need_bytes, int slots) {
        const uint64_t slot_bytes = need_bytes;
        const int cap_slots = std::max(1, slots);
        const uint64_t cap = (uint64_t)cap_slots * slot_bytes;
        if (dev_experts.empty() ||
            ((int)dev_experts.size() < cap_slots && dev_expert_bytes + need_bytes <= cap)) {
            return;
        }
        // Device memory must never be freed while in-flight kernels can still read it. zeMemFree is a host-side
        // operation with no implicit ordering against the compute queue, so the queue is drained once here
        // before any victim pages are released (the free itself is immediate, not queue-ordered).
        rt.sync();
        while (!dev_experts.empty() &&
               ((int)dev_experts.size() >= cap_slots || dev_expert_bytes + need_bytes > cap)) {
            auto victim = dev_experts.begin();
            for (auto it = dev_experts.begin(); it != dev_experts.end(); ++it) {
                if (it->second.tick < victim->second.tick) victim = it;
            }
            free_linear(rt, victim->second.g);
            free_linear(rt, victim->second.u);
            free_linear(rt, victim->second.d);
            dev_expert_bytes -= victim->second.bytes;
            dev_experts.erase(victim);
            ++stat_evictions;
        }
    }

    DevExpert& ensure_expert(int layer, int e) {
        const uint64_t key = expert_key(layer, e, cfg.routed_experts);
        auto dit = dev_experts.find(key);
        if (dit != dev_experts.end()) {
            dit->second.tick = ++expert_tick;
            return dit->second;
        }
        auto hit = host_experts.find(key);
        bool transient_host_copy = false;
        if (hit == host_experts.end()) {
            HostExpert he;
            const std::string ep = "model.language_model.layers." + std::to_string(layer) +
                                   ".mlp.experts." + std::to_string(e) + ".";
            he.g = read_host_linear(ep + "gate_proj", cfg.moe_intermediate, cfg.hidden);
            he.u = read_host_linear(ep + "up_proj", cfg.moe_intermediate, cfg.hidden);
            he.d = read_host_linear(ep + "down_proj", cfg.hidden, cfg.moe_intermediate);
            he.bytes = host_lin_bytes(he.g) + host_lin_bytes(he.u) + host_lin_bytes(he.d);
            he.tick = ++expert_tick;
            evict_host_experts(he.bytes);
            if (!opt.host_tier_disabled && he.bytes <= opt.expert_host_bytes) {
                host_bytes += he.bytes;
                hit = host_experts.emplace(key, std::move(he)).first;
            } else {
                // Use the just-read copy for this upload without charging or retaining the warm tier.
                hit = host_experts.emplace(key, std::move(he)).first;
                transient_host_copy = true;
            }
            ++stat_cold_reads;
        } else {
            hit->second.tick = ++expert_tick;
            ++stat_host_hits;
        }

        DevExpert de;
        const int I = cfg.moe_intermediate, H = cfg.hidden;
        upload_host_linear(hit->second.g, de.g, I, H);
        upload_host_linear(hit->second.u, de.u, I, H);
        upload_host_linear(hit->second.d, de.d, H, I);
        de.bytes = de.g.bytes + de.u.bytes + de.d.bytes;
        de.tick = ++expert_tick;
        evict_dev_experts(de.bytes, opt.expert_vram_slots);
        dev_expert_bytes += de.bytes;
        auto out = dev_experts.emplace(key, std::move(de)).first;
        rt.sync();
        if (transient_host_copy) host_experts.erase(key);
        return out->second;
    }

    void* load_norm(const std::string& name) {
        return upload_bf16_tensor(rt, st.get(name));
    }

    HcW load_hc(const std::string& lp, const char* tag) {
        HcW h;
        const std::string p = lp + "hc_" + tag + "_";
        h.fn = upload_f32_tensor(rt, st.get(p + "fn"));
        h.base = upload_f32_tensor(rt, st.get(p + "base"));
        h.scale = upload_f32_tensor(rt, st.get(p + "scale"));
        return h;
    }

    void load_kda(LayerW& lw, const std::string& lp, SafetensorsStore::H2DStream& stream) {
        const std::string p = lp + "self_attn";
        const int qd = cfg.linear_qkv_dim();
        if (exl3) {
            lw.kda.qkv = load_exl3_linear(rt, st, p + ".qkv_proj", 3 * qd, cfg.hidden, opt.io_threads);
            lw.kda.conv = upload_bf16_tensor(rt, st.get(p + ".conv1d.weight"));
        } else {
            lw.kda.qkv = load_split_kda_qkv(rt, st, p, qd, cfg.hidden, stream);
            // Concatenate q|k|v depthwise conv rows to the same fused layout.
            std::vector<uint16_t> all;
            for (const char* x : {"q", "k", "v"}) {
                auto one = tensor_as_bf16(st.get(p + "." + x + "_conv1d.weight"));
                all.insert(all.end(), one.begin(), one.end());
            }
            lw.kda.conv = rt.alloc_device(all.size() * 2, 64);
            rt.h2d(lw.kda.conv, all.data(), all.size() * 2);
            rt.sync();
        }
        lw.kda.f_a = load_linear(rt, st, p + ".f_a_proj", cfg.linear_head_dim, cfg.hidden, false, &stream);
        lw.kda.f_b = load_linear(rt, st, p + ".f_b_proj", qd, cfg.linear_head_dim, false, &stream);
        lw.kda.g_a = load_linear(rt, st, p + ".g_a_proj", cfg.linear_head_dim, cfg.hidden, false, &stream);
        lw.kda.g_b = load_linear(rt, st, p + ".g_b_proj", qd, cfg.linear_head_dim, false, &stream);
        lw.kda.b = load_linear(rt, st, p + ".b_proj", cfg.linear_num_heads, cfg.hidden, false, &stream);
        lw.kda.o = load_linear(rt, st, p + ".o_proj", cfg.hidden, qd, exl3, &stream, opt.io_threads);
        lw.kda.dt_bias = upload_f32_tensor(rt, st.get(p + ".dt_bias"));
        lw.kda.a_log = upload_f32_tensor(rt, st.get(p + ".A_log"));
        lw.kda.o_norm = upload_bf16_tensor(rt, st.get(p + ".o_norm.weight"));
    }

    void load_sparse(LayerW& lw, const std::string& lp, SafetensorsStore::H2DStream& stream) {
        const std::string p = lp + "self_attn";
        const int Hh = cfg.attention_heads;
        lw.sparse.q_a = load_linear(rt, st, p + ".q_a_proj", cfg.q_lora_rank, cfg.hidden, exl3, &stream, opt.io_threads);
        lw.sparse.q_b = load_linear(rt, st, p + ".q_b_proj", Hh * cfg.qk_head_dim, cfg.q_lora_rank, exl3, &stream, opt.io_threads);
        lw.sparse.kv_a = load_linear(rt, st, p + ".kv_a_proj_with_mqa", cfg.kv_lora_rank + cfg.qk_rope_head_dim,
                                     cfg.hidden, exl3, &stream, opt.io_threads);
        lw.sparse.o = load_linear(rt, st, p + ".o_proj", cfg.hidden, Hh * cfg.v_head_dim, exl3, &stream, opt.io_threads);
        lw.sparse.q_norm = upload_bf16_tensor(rt, st.get(p + ".q_a_layernorm.weight"));
        lw.sparse.kv_norm = upload_bf16_tensor(rt, st.get(p + ".kv_a_layernorm.weight"));
        lw.sparse.kv_b = upload_bf16_tensor(rt, st.get(p + ".kv_b_proj.weight"));

        const std::string ip = p + ".indexer.";
        const int iw = cfg.index_heads * cfg.index_head_dim;
        lw.sparse.ix_wq = load_linear(rt, st, ip + "wq_b", iw, cfg.q_lora_rank, exl3, &stream, opt.io_threads);
        lw.sparse.ix_wk = load_linear(rt, st, ip + "wk", cfg.index_head_dim, cfg.hidden, false, &stream);
        lw.sparse.ix_weights = load_linear(rt, st, ip + "weights_proj", cfg.index_heads, cfg.hidden, false, &stream);
        lw.sparse.ix_gate = load_bf16_linear_bare(rt, st, ip + "index_kpool_compress_gate", cfg.index_head_dim,
                                                  cfg.hidden, &stream);
        lw.sparse.ix_knorm_w = upload_bf16_tensor(rt, st.get(ip + "k_norm.weight"));
        lw.sparse.ix_knorm_b = upload_bf16_tensor(rt, st.get(ip + "k_norm.bias"));
        lw.sparse.ix_ape = upload_f32_tensor(rt, st.get(ip + "index_kpool_compress_ape"));
    }

    void load_mlp(LayerW& lw, const std::string& lp, bool sparse, SafetensorsStore::H2DStream& stream) {
        const std::string p = lp + "mlp.";
        if (!sparse) {
            lw.mlp.gate = load_linear(rt, st, p + "gate_proj", cfg.dense_intermediate, cfg.hidden, exl3, &stream, opt.io_threads);
            lw.mlp.up = load_linear(rt, st, p + "up_proj", cfg.dense_intermediate, cfg.hidden, exl3, &stream, opt.io_threads);
            lw.mlp.down = load_linear(rt, st, p + "down_proj", cfg.hidden, cfg.dense_intermediate, exl3, &stream, opt.io_threads);
            return;
        }
        lw.mlp.shared_gate = load_linear(rt, st, p + "shared_experts.gate_proj", cfg.moe_intermediate, cfg.hidden,
                                         exl3, &stream, opt.io_threads);
        lw.mlp.shared_up = load_linear(rt, st, p + "shared_experts.up_proj", cfg.moe_intermediate, cfg.hidden,
                                       exl3, &stream, opt.io_threads);
        lw.mlp.shared_down = load_linear(rt, st, p + "shared_experts.down_proj", cfg.hidden, cfg.moe_intermediate,
                                         exl3, &stream, opt.io_threads);
        lw.mlp.router_w = upload_bf16_tensor(rt, st.get(p + "gate.weight"));
        lw.mlp.router_bias = upload_f32_tensor(rt, st.get(p + "gate.e_score_correction_bias"));
    }

    void alloc_scratch() {
        const int M = kMaxPrefill;
        const int H = cfg.hidden;
        const int qd = cfg.linear_qkv_dim();
        ids = rt.alloc_device(M * sizeof(int), 64);
        positions = rt.alloc_device(M * sizeof(int), 64);
        x_hc = rt.alloc_device((size_t)M * kHc * H * 2, 64);
        x_hc2 = rt.alloc_device((size_t)M * kHc * H * 2, 64);
        x1 = rt.alloc_device((size_t)M * H * 2, 64);
        x2 = rt.alloc_device((size_t)M * H * 2, 64);
        x3 = rt.alloc_device((size_t)M * H * 2, 64);
        x4 = rt.alloc_device((size_t)M * H * 2, 64);
        hc_pre = rt.alloc_device((size_t)M * kHc * 4, 64);
        hc_post = rt.alloc_device((size_t)M * kHc * 4, 64);
        hc_comb = rt.alloc_device((size_t)M * kHc * kHc * 4, 64);
        const size_t max_rows = (size_t)M * std::max({3 * qd, Hh() * 512, cfg.dense_intermediate,
                                                      cfg.moe_intermediate, cfg.index_heads * cfg.index_head_dim,
                                                      cfg.attention_heads * cfg.qk_head_dim});
        big1 = rt.alloc_device(max_rows * 2, 64);
        big2 = rt.alloc_device(max_rows * 2, 64);
        big3 = rt.alloc_device(max_rows * 2, 64);
        route_logits = rt.alloc_device((size_t)M * cfg.routed_experts * 4, 64);
        route_ids = rt.alloc_device((size_t)M * cfg.experts_per_token * 4, 64);
        route_w = rt.alloc_device((size_t)M * cfg.experts_per_token * 4, 64);
        moe_acc = rt.alloc_device((size_t)M * H * 4, 64);
        const int kg = cfg.index_topk / cfg.index_kpool;
        topk_groups = rt.alloc_device((size_t)M * kg * 4, 64);
        topk_phys = rt.alloc_device((size_t)M * (kg * cfg.index_kpool + cfg.index_kpool - 1) * 4, 64);
        ix_score_elems = (size_t)M * ((size_t)opt.max_seq_len / cfg.index_kpool + 2);
        ix_score = rt.alloc_device(ix_score_elems * 4, 64);
        gate_f32 = rt.alloc_device((size_t)M * cfg.index_head_dim * 4, 64);
        sink_neg = rt.alloc_device((size_t)cfg.attention_heads * 4, 64);
        std::vector<float> neg((size_t)cfg.attention_heads, -std::numeric_limits<float>::infinity());
        rt.h2d(sink_neg, neg.data(), neg.size() * 4);
        rt.sync();
        const int max_exl3_k = std::max({cfg.hidden, cfg.dense_intermediate, cfg.moe_intermediate,
                                         cfg.q_lora_rank, cfg.kv_lora_rank, cfg.linear_qkv_dim()});
        exl3_a_elems = (size_t)M * (size_t)max_exl3_k;
        exl3_a = rt.alloc_device(exl3_a_elems * 2, 64);
        logits_dev = rt.alloc_device((size_t)M * cfg.vocab * 4, 64);
    }

    int Hh() const { return cfg.attention_heads; }

    void alloc_state() {
        const int qd = cfg.linear_qkv_dim();
        kda_state.resize((size_t)cfg.layers);
        sparse_state.resize((size_t)cfg.layers);
        for (int l = lb; l < le; ++l) {
            if (cfg.is_linear_attention(l)) {
                auto& s = kda_state[(size_t)l];
                s.state = rt.alloc_device((size_t)cfg.linear_num_heads * 128 * 128 * 4, 64);
                s.conv_ring = rt.alloc_device((size_t)16 * 3 * qd * 2, 64);
                rt.memset_zero(s.state, (size_t)cfg.linear_num_heads * 128 * 128 * 4);
                rt.memset_zero(s.conv_ring, (size_t)16 * 3 * qd * 2);
            } else {
                auto& s = sparse_state[(size_t)l];
                s.kv = rt.alloc_device((size_t)opt.max_seq_len * cfg.kv_lora_rank * 2, 64);
                s.ix_keys = rt.alloc_device(((size_t)opt.max_seq_len / cfg.index_kpool + 2) * cfg.index_head_dim * 2, 64);
                s.stage_k = rt.alloc_device((size_t)(cfg.index_kpool + kMaxPrefill) * cfg.index_head_dim * 2, 64);
                s.stage_g = rt.alloc_device((size_t)(cfg.index_kpool + kMaxPrefill) * cfg.index_head_dim * 4, 64);
                rt.memset_zero(s.kv, (size_t)opt.max_seq_len * cfg.kv_lora_rank * 2);
                rt.memset_zero(s.ix_keys, ((size_t)opt.max_seq_len / cfg.index_kpool + 2) * cfg.index_head_dim * 2);
            }
        }
    }

    void load_all(const std::string& model_dir) {
        st.open_dir(model_dir);
        exl3 = cfg.quant == Glm5QuantKind::Exl3Mul1;
        mod_glm = rt.load_module(opt.kernel_dir, "glm5_next_ops");
        mod_glm128 = rt.load_module(opt.kernel_dir, "glm5_next_ops_decode128");
        mod_ds = rt.load_module(opt.kernel_dir, "deepseek_v41_ops");
        mod_ds128 = rt.load_module(opt.kernel_dir, "deepseek_v41_ops_decode128");
        if (exl3) exk.load(rt, opt.kernel_dir);
        alloc_scratch();
        alloc_state();

        SafetensorsStore::H2DStream stream(rt);
        const std::string root = "model.language_model.";
        const TensorView& emb = st.get(root + "embed_tokens.weight");
        need(emb.dtype == "BF16", "embed_tokens must be BF16");
        embed = rt.alloc_device(emb.nbytes, 64);
        stream.upload(st, emb, embed);
        final_norm = upload_bf16_tensor(rt, st.get(root + "norm.weight"));
        if (exl3) lm_head = load_exl3_linear(rt, st, "lm_head", cfg.vocab, cfg.hidden, opt.io_threads);
        else lm_head = load_bf16_linear(rt, st, "lm_head", cfg.vocab, cfg.hidden, &stream);

        layers.resize((size_t)cfg.layers);
        for (int l = lb; l < le; ++l) {
            LayerW& lw = layers[(size_t)l];
            const std::string lp = root + "layers." + std::to_string(l) + ".";
            lw.input_norm = upload_bf16_tensor(rt, st.get(lp + "input_layernorm.weight"));
            lw.post_norm = upload_bf16_tensor(rt, st.get(lp + "post_attention_layernorm.weight"));
            lw.attn_hc = load_hc(lp, "attn");
            lw.ffn_hc = load_hc(lp, "ffn");
            if (cfg.is_linear_attention(l)) load_kda(lw, lp, stream);
            else load_sparse(lw, lp, stream);
            load_mlp(lw, lp, cfg.is_sparse_mlp(l), stream);
        }
        rt.sync();
    }

    void hc_mix(const HcW& w, const void* x, int M) {
        rt.launch(KD("dsv41_hc_mix_sinkhorn_x4"), (uint32_t)((M + 3) / 4), 1u, 1u, 256u, 1u, 1u,
                  x, w.fn, w.scale, w.base, hc_pre, hc_post, hc_comb,
                  kHc * cfg.hidden, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, M);
    }

    void hc_collapse(void* out, int M) {
        rt.launch(KD("dsv41_hc_pre"), (uint32_t)cfg.hidden, (uint32_t)M, 1u, 256u, 1u, 1u,
                  x_hc, hc_pre, out, cfg.hidden);
    }

    void hc_expand(const void* y, const void* residual, void* out, int M) {
        rt.launch(KD("dsv41_hc_post"), (uint32_t)cfg.hidden, (uint32_t)M, 1u, 256u, 1u, 1u,
                  y, residual, hc_post, hc_comb, out, cfg.hidden);
    }

    void rmsnorm(const void* x, const void* w, void* y, int rows, int N) {
        rt.launch(KD("dsv41_rmsnorm_bf16"), (uint32_t)rows, 1u, 1u, 128u, 1u, 1u,
                  x, w, y, N, N, N, cfg.rms_norm_eps);
    }

    void swiglu(const void* g, const void* u, void* out, int rows, int I, const void* rw = nullptr, bool weighted = false) {
        rt.launch(KD("dsv41_swiglu"), (uint32_t)((I + 15) / 16), (uint32_t)rows, 1u, 16u, 1u, 1u,
                  g, u, rw, out, I, cfg.swiglu_limit, weighted ? 1 : 0);
    }

    void dense_mlp(const LayerW& lw, const void* x, void* out, int M) {
        const int I = cfg.dense_intermediate;
        launch_linear(lw.mlp.gate, x, big1, M);
        launch_linear(lw.mlp.up, x, big2, M);
        swiglu(big1, big2, big3, M, I);
        launch_linear(lw.mlp.down, big3, out, M);
    }

    void shared_mlp(const LayerW& lw, const void* x, void* out, int M) {
        const int I = cfg.moe_intermediate;
        launch_linear(lw.mlp.shared_gate, x, big1, M);
        launch_linear(lw.mlp.shared_up, x, big2, M);
        swiglu(big1, big2, big3, M, I);
        launch_linear(lw.mlp.shared_down, big3, out, M);
    }

    void expert_forward(const DevExpert& ep, const void* x, void* out, int M) {
        const int I = cfg.moe_intermediate;
        launch_linear(ep.g, x, big1, M);
        launch_linear(ep.u, x, big2, M);
        swiglu(big1, big2, big3, M, I);
        launch_linear(ep.d, big3, out, M);
    }

    void sparse_mlp(int layer, const LayerW& lw, const void* x, void* out, int M) {
        launch_router(x, route_logits, M, lw);
        std::vector<int> ids_h((size_t)M * cfg.experts_per_token);
        rt.d2h(ids_h.data(), route_ids, ids_h.size() * 4);
        rt.sync();
        rt.memset_zero(moe_acc, (size_t)M * cfg.hidden * 4);

        // Shared expert first. big1..3 are reused per expert below, so keep the shared result in x4.
        shared_mlp(lw, x, x4, M);

        std::unordered_set<int> unique;
        for (int v : ids_h) unique.insert(v);
        need(!unique.empty(), "router selected no experts");
        for (int e : unique) {
            need(e >= 0 && e < cfg.routed_experts, "router id outside expert range");
            DevExpert& ep = ensure_expert(layer, e);
            expert_forward(ep, x, big1, M);
            rt.launch(KG("glm5_moe_acc_expert_bf16"), (uint32_t)cfg.hidden, (uint32_t)M, 1u, 256u, 1u, 1u,
                      moe_acc, big1, route_ids, route_w, e, cfg.experts_per_token, cfg.hidden);
        }
        rt.launch(KG("glm5_moe_finish_shared_bf16"), (uint32_t)((M * cfg.hidden + 255) / 256), 1u, 1u,
                  256u, 1u, 1u, moe_acc, x4, out, M * cfg.hidden);
    }

    void kda_forward(int layer, const LayerW& lw, const void* x, void* out, int M, int pos) {
        const int qd = cfg.linear_qkv_dim();
        const int C = 3 * qd;
        auto& stt = kda_state[(size_t)layer];
        launch_linear(lw.kda.qkv, x, big1, M);   // raw fused q|k|v [M,C]
        // positions for this pass were uploaded once in forward_impl (identical across layers).
        // big2 receives both the convolved stream and then the low-rank forget stream. raw_save is big3.
        rt.launch(KG("glm5_kda_conv_silu_bf16"), (uint32_t)((C + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  big1, stt.conv_ring, lw.kda.conv, big2, big3, positions, C, C);
        rt.launch(KG("glm5_kda_conv_commit_bf16"), (uint32_t)((C + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                  big3, stt.conv_ring, C, M, pos);

        // qkv_conv must survive while f/g projections reuse other big buffers. Copy it to x4-sized scratch;
        // x4 is [M,H] only and too small, so use big1 (the raw input is no longer needed after conv).
        rt.d2d(big1, big2, (size_t)M * C * 2);

        launch_linear(lw.kda.f_a, x, big2, M);
        launch_linear(lw.kda.f_b, big2, big3, M);  // a_in [M,qd]
        // x2/x3 are [M,H]; b is tiny but the linear output stride is exact and independent.
        launch_linear(lw.kda.b, x, x2, M);
        rt.launch(KG("glm5_kda_step_f32"), (uint32_t)cfg.linear_num_heads, 16u, 1u, 128u, 1u, 1u,
                  big1, big3, x2, lw.kda.a_log, lw.kda.dt_bias, stt.state, big2,
                  M, cfg.linear_num_heads, cfg.linear_lower_bound, 1, 1);

        launch_linear(lw.kda.g_a, x, x2, M);
        launch_linear(lw.kda.g_b, x2, big3, M);    // gate [M,qd]
        rt.launch(KG("glm5_kda_norm_gate_bf16"), (uint32_t)cfg.linear_num_heads, (uint32_t)M, 1u, 16u, 1u, 1u,
                  big2, big3, lw.kda.o_norm, big1, cfg.linear_num_heads, cfg.rms_norm_eps);
        launch_linear(lw.kda.o, big1, out, M);
    }

    static float bf16_to_float(uint16_t v) {
        uint32_t u = (uint32_t)v << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    // Device-side compression: stage the pending tail rows plus the whole chunk contiguously, compress all
    // complete groups in one launch straight into ix_keys, and rotate the incomplete remainder back to the
    // staging head. Group counts are pure host arithmetic on positions, so the pipeline never synchronizes.
    void update_indexer_keys_impl(int layer, const LayerW& lw, const void* keys_bf16, const void* gates_f32, int M) {
        auto& stt = sparse_state[(size_t)layer];
        const int D = cfg.index_head_dim;
        const int kp = cfg.index_kpool;
        need(kp == 4, "index compression kernel assumes index_kpool=4");
        // Append this chunk after the resident tail rows.
        rt.d2d((uint8_t*)stt.stage_k + (size_t)stt.tail_len * D * 2, keys_bf16, (size_t)M * D * 2);
        rt.d2d((uint8_t*)stt.stage_g + (size_t)stt.tail_len * D * 4, gates_f32, (size_t)M * D * 4);
        const int total = stt.tail_len + M;
        const int groups = total / kp;
        if (groups > 0) {
            rt.launch(KG("glm5_index_compress4_bf16"), (uint32_t)((groups * D + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                      stt.stage_k, stt.stage_g, lw.sparse.ix_ape,
                      (uint8_t*)stt.ix_keys + (size_t)stt.compressed_rows * D * 2, groups);
            stt.compressed_rows += groups;
        }
        const int rem = total - groups * kp;
        if (rem > 0) {
            // Rotate the incomplete tail to the staging head (ranges never overlap: rem < kp <= consumed headroom).
            const int off = groups * kp;
            if (rem != total) {
                rt.d2d(stt.stage_k, (uint8_t*)stt.stage_k + (size_t)off * D * 2, (size_t)rem * D * 2);
                rt.d2d(stt.stage_g, (uint8_t*)stt.stage_g + (size_t)off * D * 4, (size_t)rem * D * 4);
            }
        }
        stt.tail_len = rem;
    }

    void prepare_indexer_tail_state() {
        // Tails live entirely on device; there is no host state to prepare.
    }

    void sparse_forward(int layer, const LayerW& lw, const void* x, void* out, int M, int pos) {
        const int Hh = cfg.attention_heads;
        const int Dlat = cfg.kv_lora_rank;
        auto& stt = sparse_state[(size_t)layer];

        launch_linear(lw.sparse.q_a, x, x2, M);
        rmsnorm(x2, lw.sparse.q_norm, x3, M, cfg.q_lora_rank);
        launch_linear(lw.sparse.q_b, x3, big1, M);       // q_nope [M,H*256]
        launch_linear(lw.sparse.ix_wq, x3, big2, M);     // indexer q [M,32*128]

        launch_linear(lw.sparse.kv_a, x, x2, M);
        rmsnorm(x2, lw.sparse.kv_norm, x3, M, Dlat);
        rt.d2d((uint8_t*)stt.kv + (size_t)pos * Dlat * 2, x3, (size_t)M * Dlat * 2);

        // Indexer keys and compression gates are projections of the same normalized attention input.
        launch_linear(lw.sparse.ix_wk, x, x2, M);
        rt.launch(KG("glm5_layernorm_bf16"), (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                  x2, lw.sparse.ix_knorm_w, lw.sparse.ix_knorm_b, x4, cfg.index_head_dim, 1e-6f);
        launch_linear(lw.sparse.ix_gate, x, gate_f32, M, true);
        update_indexer_keys_impl(layer, lw, x4, gate_f32, M);

        launch_linear(lw.sparse.ix_weights, x, x2, M);
        const int Tc = stt.compressed_rows;
        const int kg = cfg.index_topk / cfg.index_kpool;
        const float wscale = (float)(std::pow((double)cfg.index_head_dim, -0.5) * std::pow((double)cfg.index_heads, -0.5));
        const int causal = pos + 1;
        // score rows use stride Tc. Tc can be zero early in a sequence; topk then emits all -1 except the tail.
        if (Tc > 0) {
            need((size_t)M * Tc <= ix_score_elems, "indexer score scratch overflow");
            rt.launch(KD("dsv41_indexer_score"), (uint32_t)((Tc + 15) / 16), (uint32_t)M, 1u, 32u, 1u, 1u,
                      big2, stt.ix_keys, x2, ix_score, Tc, Tc, causal, cfg.index_kpool, Tc, wscale);
            rt.launch(KD("dsv41_topk_sorted"), (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                      ix_score, ix_score, topk_groups, Tc, Tc, kg, kg, 0, 0, Tc, 1, causal, cfg.index_kpool);
        } else {
            std::vector<int> none((size_t)M * kg, -1);
            rt.h2d(topk_groups, none.data(), none.size() * 4);
            rt.sync();
        }
        rt.launch(KG("glm5_index_expand4_bf16"), (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                  topk_groups, topk_phys, M, kg, pos);

        // MLA algebraic latent attention. qback turns per-head 256-dim q_nope into a 512-dim latent-space
        // query using the k half of kv_b; the sparse kernel then treats latent rows as both K and V exactly.
        rt.launch(KG("glm5_mla_qback_bf16"), 512u, (uint32_t)Hh, (uint32_t)M, 1u, 1u, 1u,
                  big1, lw.sparse.kv_b, big3, Hh);
        const int nc = kg * cfg.index_kpool + cfg.index_kpool - 1;
        const float scale = 1.0f / std::sqrt((float)cfg.qk_head_dim);
        rt.launch(rt.get_kernel(mod_ds128, "dsv41_sparse_attn"), (uint32_t)((Hh + 15) / 16), (uint32_t)M, 1u,
                  256u, 1u, 1u, big3, stt.kv, stt.kv, sink_neg, topk_phys, topk_phys,
                  big1, Hh, opt.max_seq_len, 0, nc, scale);
        rt.launch(KG("glm5_mla_vproj_bf16"), 256u, (uint32_t)Hh, (uint32_t)M, 1u, 1u, 1u,
                  big1, lw.sparse.kv_b, big2, Hh);
        launch_linear(lw.sparse.o, big2, out, M);
    }

    void layer_forward(int layer, const LayerW& lw, int M, int pos) {
        hc_mix(lw.attn_hc, x_hc, M);
        hc_collapse(x1, M);
        rmsnorm(x1, lw.input_norm, x2, M, cfg.hidden);
        if (cfg.is_linear_attention(layer)) kda_forward(layer, lw, x2, x3, M, pos);
        else sparse_forward(layer, lw, x2, x3, M, pos);
        hc_expand(x3, x_hc, x_hc2, M);
        rt.d2d(x_hc, x_hc2, (size_t)M * kHc * cfg.hidden * 2);

        hc_mix(lw.ffn_hc, x_hc, M);
        hc_collapse(x1, M);
        rmsnorm(x1, lw.post_norm, x2, M, cfg.hidden);
        if (cfg.is_sparse_mlp(layer)) sparse_mlp(layer, lw, x2, x3, M);
        else dense_mlp(lw, x2, x3, M);
        hc_expand(x3, x_hc, x_hc2, M);
        rt.d2d(x_hc, x_hc2, (size_t)M * kHc * cfg.hidden * 2);
    }

    int finish_logits(int M, std::vector<float>* logits, bool all_logits) {
        rt.launch(KG("glm5_hc_mean_bf16"), (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  x_hc, x1, cfg.hidden, kHc);
        rmsnorm(x1, final_norm, x2, M, cfg.hidden);
        launch_linear(lm_head, x2, logits_dev, M, true);
        const size_t want_rows = all_logits ? (size_t)M : 1;
        const size_t row0 = all_logits ? 0 : (size_t)M - 1;
        std::vector<float> host(want_rows * (size_t)cfg.vocab);
        rt.d2h(host.data(), (float*)logits_dev + row0 * (size_t)cfg.vocab, host.size() * 4);
        rt.sync();
        if (logits) {
            logits->resize(host.size());
            std::memcpy(logits->data(), host.data(), host.size() * 4);
        }
        const float* last = host.data() + (want_rows - 1) * (size_t)cfg.vocab;
        int best = 0;
        float bv = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < cfg.vocab; ++i) {
            if (last[i] > bv) { bv = last[i]; best = i; }
        }
        return best;
    }

    int forward_impl(const std::vector<int32_t>& tokens, int start_pos, Glm5StageState* io,
                     std::vector<float>* logits, bool all_logits) {
        const int M = (int)tokens.size();
        need(M >= 1 && M <= kMaxPrefill, "glm5_next forward rows must be 1..64 in this slice");
        need(start_pos >= 0 && start_pos + M <= opt.max_seq_len, "forward outside max_seq");
        if (lb == 0) {
            rt.h2d(ids, tokens.data(), tokens.size() * 4);
            rt.sync();
            rt.launch(KD("dsv41_embed_expand"), (uint32_t)cfg.hidden, (uint32_t)M, 1u, 256u, 1u, 1u,
                      ids, embed, x_hc, cfg.hidden);
        } else {
            need(io && io->h.size() == (size_t)M * kHc * cfg.hidden, "pipeline stage input has wrong hidden size");
            rt.h2d(x_hc, io->h.data(), io->h.size() * 2);
            rt.sync();
        }
        pos_host_.resize((size_t)M);
        std::iota(pos_host_.begin(), pos_host_.end(), start_pos);
        rt.h2d(positions, pos_host_.data(), pos_host_.size() * 4);
        rt.sync();
        for (int l = lb; l < le; ++l) layer_forward(l, layers[(size_t)l], M, start_pos);
        if (le != cfg.layers) {
            need(io, "non-final pipeline stage needs an output state");
            io->start_pos = start_pos;
            io->h.resize((size_t)M * kHc * cfg.hidden);
            rt.d2h(io->h.data(), x_hc, io->h.size() * 2);
            rt.sync();
            return -1;
        }
        return finish_logits(M, logits, all_logits);
    }

    void reset_state() {
        const int qd = cfg.linear_qkv_dim();
        for (int l = lb; l < le; ++l) {
            if (cfg.is_linear_attention(l)) {
                auto& s = kda_state[(size_t)l];
                rt.memset_zero(s.state, (size_t)cfg.linear_num_heads * 128 * 128 * 4);
                rt.memset_zero(s.conv_ring, (size_t)16 * 3 * qd * 2);
            } else {
                auto& s = sparse_state[(size_t)l];
                s.compressed_rows = 0;
                s.tail_len = 0;
                s.snap_compressed_rows = 0;
                s.snap_tail_len = 0;
            }
        }
        rt.sync();
    }
};

// ------------------------------------------------------------------------------------------------------------
// Public model / pipeline wrappers
// ------------------------------------------------------------------------------------------------------------

Glm5NextModel::Glm5NextModel(const std::string& model_dir, const Glm5NextOptions& opt)
    : opt_(opt) {
    owned_rt_ = std::make_unique<L0Runtime>(opt.device);
    rt_ = owned_rt_.get();
    cfg_ = Glm5NextConfig::from_file(model_dir + "/config.json");
    cfg_.validate();
    lb_ = opt.layer_begin;
    le_ = opt.layer_end < 0 ? cfg_.layers : opt.layer_end;
    impl_ = std::make_unique<Impl>(*rt_, cfg_, opt_, lb_, le_);
    impl_->load_all(model_dir);
    impl_->prepare_indexer_tail_state();
    // State buffers (KDA recurrence, conv ring, indexer tails) must start zeroed: the pipeline constructor
    // is the only guaranteed initialization point, and tests/servers may never call reset() explicitly.
    impl_->reset_state();
}

Glm5NextModel::Glm5NextModel(L0Runtime& rt, const std::string& model_dir, const Glm5NextOptions& opt)
    : rt_(&rt), opt_(opt) {
    cfg_ = Glm5NextConfig::from_file(model_dir + "/config.json");
    cfg_.validate();
    lb_ = opt.layer_begin;
    le_ = opt.layer_end < 0 ? cfg_.layers : opt.layer_end;
    impl_ = std::make_unique<Impl>(*rt_, cfg_, opt_, lb_, le_);
    impl_->load_all(model_dir);
    impl_->prepare_indexer_tail_state();
    // State buffers (KDA recurrence, conv ring, indexer tails) must start zeroed: the pipeline constructor
    // is the only guaranteed initialization point, and tests/servers may never call reset() explicitly.
    impl_->reset_state();
}

Glm5NextModel::~Glm5NextModel() = default;

Glm5ValidateReport Glm5NextModel::validate(const std::string& model_dir) {
    Glm5ValidateReport out;
    const Glm5NextConfig cfg = Glm5NextConfig::from_file(model_dir + "/config.json");
    cfg.validate();
    SafetensorsStore st;
    st.open_dir(model_dir);
    std::vector<Glm5TensorInfo> infos;
    infos.reserve(st.num_tensors());
    for (const auto& kv : st.tensors()) {
        Glm5TensorInfo ti;
        ti.name = kv.first;
        ti.dtype = kv.second.dtype;
        ti.shape = kv.second.shape;
        ti.nbytes = kv.second.nbytes;
        infos.push_back(std::move(ti));
    }
    out.schema = glm5_validate_text_schema(cfg, infos);
    out.memory = glm5_estimate_bf16_memory(cfg);
    out.summary = "tensors=" + std::to_string(out.schema.required_tensors) +
                  " quantized_linears=" + std::to_string(out.schema.quantized_linears) +
                  " bf16_reference_bytes=" + std::to_string(out.memory.total_bytes);
    return out;
}

int Glm5NextModel::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                           bool all_logits) {
    return impl_->forward_impl(tokens, start_pos, nullptr, logits, all_logits);
}

int Glm5NextModel::forward_stage(const std::vector<int32_t>& tokens, int start_pos, Glm5StageState* io,
                                 std::vector<float>* logits, bool all_logits) {
    return impl_->forward_impl(tokens, start_pos, io, logits, all_logits);
}

void Glm5NextModel::rollback(int keep_pos) {
    (void)keep_pos;
    throw std::runtime_error(
        "Fail-closed glm5_next: speculative rollback is not enabled in this correctness slice; run serial decode");
}

void Glm5NextModel::reset() { impl_->reset_state(); }

std::string Glm5NextModel::describe() const {
    const Glm5MemoryEstimate mem = glm5_estimate_bf16_memory(cfg_);
    return "glm5_next layers=" + std::to_string(cfg_.layers) +
           " stage=[" + std::to_string(lb_) + "," + std::to_string(le_) + ")" +
           " H=" + std::to_string(cfg_.hidden) +
           " KDA:DSA=" + std::to_string(cfg_.kda_layers.size()) + ":" +
           std::to_string(cfg_.full_attention_layers.size()) +
           " E=" + std::to_string(cfg_.routed_experts) + "/" + std::to_string(cfg_.experts_per_token) +
           " quant=" + (cfg_.quant == Glm5QuantKind::Exl3Mul1 ? "exl3_mul1" : "fp8_e4m3") +
           " bf16_ref=" + std::to_string(mem.total_bytes / GiB) + " GiB";
}

std::string Glm5NextModel::tier_stats() const {
    return "experts device=" + std::to_string(impl_->dev_experts.size()) +
           " host=" + std::to_string(impl_->host_experts.size()) +
           " host_hits=" + std::to_string(impl_->stat_host_hits) +
           " cold_reads=" + std::to_string(impl_->stat_cold_reads) +
           " evictions=" + std::to_string(impl_->stat_evictions) +
           " device_bytes=" + std::to_string(impl_->dev_expert_bytes) +
           " host_bytes=" + std::to_string(impl_->host_bytes);
}

Glm5NextPipeline::Glm5NextPipeline(const std::string& model_dir, const Glm5NextPipelineOptions& opt)
    : opt_(opt) {
    int pp = opt.pp;
    if (pp == 0) pp = opt.devices.size() >= 2 ? 2 : 1;
    if (pp != 1 && pp != 2) throw std::runtime_error("glm5_next supports --pp 1, --pp 2, or --pp auto");
    std::vector<int> devs = opt.devices;
    if (devs.empty()) devs.push_back(opt.model.device);
    while ((int)devs.size() < pp) devs.push_back(devs.back());
    const Glm5NextConfig cfg = Glm5NextConfig::from_file(model_dir + "/config.json");
    cfg.validate();
    for (int stage = 0; stage < pp; ++stage) {
        runtimes_.push_back(std::make_unique<L0Runtime>(devs[(size_t)stage]));
        runtimes_.back()->force_spirv_ = opt.force_spirv;
        Glm5NextOptions mo = opt.model;
        mo.device = devs[(size_t)stage];
        if (opt.host_budget_bytes > 0) mo.expert_host_bytes = opt.host_budget_bytes / (uint64_t)pp;
        mo.host_tier_disabled = opt.host_tier_disabled || opt.model.host_tier_disabled;
        mo.layer_begin = stage == 0 ? 0 : (cfg.layers + 1) / 2;
        mo.layer_end = stage + 1 == pp ? cfg.layers : (cfg.layers + 1) / 2;
        if (pp == 1) { mo.layer_begin = 0; mo.layer_end = cfg.layers; }
        stages_.push_back(std::make_unique<Glm5NextModel>(*runtimes_.back(), model_dir, mo));
    }
}

const Glm5NextConfig& Glm5NextPipeline::config() const { return stages_.front()->config(); }
int Glm5NextPipeline::max_seq_len() const { return stages_.front()->max_seq_len(); }

int Glm5NextPipeline::forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits,
                              bool all_logits) {
    Glm5StageState io;
    int tok = -1;
    for (size_t i = 0; i < stages_.size(); ++i) {
        tok = stages_[i]->forward_stage(tokens, pos, &io, logits, all_logits);
    }
    return tok;
}

int Glm5NextPipeline::prefill(const std::vector<int32_t>& prompt, int chunk, std::vector<float>* logits,
                              bool, const std::function<bool()>& abort_fn) {
    if (prompt.empty()) throw std::runtime_error("glm5_next: empty prompt");
    int pos = 0;
    int tok = -1;
    const int step = std::max(1, std::min(chunk, Glm5NextModel::kMaxPrefill));
    while (pos < (int)prompt.size()) {
        if (abort_fn && abort_fn()) return -1;
        const int n = std::min(step, (int)prompt.size() - pos);
        std::vector<int32_t> part(prompt.begin() + pos, prompt.begin() + pos + n);
        const bool last = pos + n == (int)prompt.size();
        tok = forward(part, pos, last ? logits : nullptr, false);
        pos += n;
    }
    return tok;
}

void Glm5NextPipeline::rollback(int keep_pos) {
    for (auto& s : stages_) s->rollback(keep_pos);
}

void Glm5NextPipeline::reset() {
    for (auto& s : stages_) s->reset();
}

std::string Glm5NextPipeline::describe() const {
    std::string out = stages_.front()->describe() + " pp=" + std::to_string(num_stages());
    for (size_t i = 0; i < stages_.size(); ++i) {
        out += " | s" + std::to_string(i) + "=[" + std::to_string(stages_[i]->layer_begin()) + "," +
               std::to_string(stages_[i]->layer_end()) + ")";
    }
    return out;
}

std::string Glm5NextPipeline::tier_stats() const {
    std::string out;
    for (size_t i = 0; i < stages_.size(); ++i) {
        if (i) out += " | ";
        out += "s" + std::to_string(i) + ":" + stages_[i]->tier_stats();
    }
    return out;
}

} // namespace xe2
