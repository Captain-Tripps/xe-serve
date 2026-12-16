// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "glm5_next_engine.hpp"

#include "dsv41_repack.hpp"
#include "exl3_dense_dec_sk.hpp"
#include "qwen4_exl3.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <numeric>
#include <thread>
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

[[maybe_unused]] void free_linear(L0Runtime& rt, G5Linear& l) {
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
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> pre_f16{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> pre_i8{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> lmhead_dec{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> moe_dec_slab{};
    ze_kernel_handle_t input_had128 = nullptr;
    ze_kernel_handle_t in_i8 = nullptr;
    ze_kernel_handle_t moe_rot_slab = nullptr;
    Exl3DecSk sk;

    void load(L0Runtime& rt, const std::string& kernel_dir) {
        mod = rt.load_module(kernel_dir, "qwen4_exl3");
        mod128 = rt.load_module(kernel_dir, "qwen4_exl3_decode128");
        for (size_t i = 0; i < dec.size(); ++i) {
            const std::string suf = std::to_string(kExl3AllBits2[i]);
            dec[i] = rt.try_get_kernel(mod128, "exl3_mul1_dense_dec_b" + suf);
            if (!dec[i]) dec[i] = rt.get_kernel(mod, "exl3_mul1_dense_dec_b" + suf);
            pre_f16[i] = rt.try_get_kernel(mod, "exl3_mul1_dense_pre_f16_b" + suf);
            pre_i8[i] = rt.try_get_kernel(mod, "exl3_mul1_dense_pre_i8_b" + suf);
            lmhead_dec[i] = rt.try_get_kernel(mod128, "exl3_mul1_lmhead_dec_b" + suf);
            if (!lmhead_dec[i]) lmhead_dec[i] = rt.try_get_kernel(mod, "exl3_mul1_lmhead_dec_b" + suf);
            moe_dec_slab[i] = rt.try_get_kernel(mod128, "exl3_mul1_moe_dec_slab_b" + suf);
        }
        input_had128 = rt.get_kernel(mod128, "exl3_input_had128_bf16");
        in_i8 = rt.try_get_kernel(mod128, "exl3_input_had128_actq_g128");
        moe_rot_slab = rt.try_get_kernel(mod128, "exl3_moe_input_had128_slab_bf16");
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
    void* exl3_xi8 = nullptr;
    void* exl3_sx = nullptr;
    void* exl3_xhat = nullptr;
    size_t exl3_a_elems = 0;
    void* sink_neg = nullptr;
    void* logits_dev = nullptr;
    size_t ix_score_elems = 0;

    // Embedding / final head.
    void* embed = nullptr;
    void* final_norm = nullptr;
    G5Linear lm_head;

    // Pre-allocated fixed VRAM expert slab + zero-copy pinned/imported Host RAM slab + BCS copy engine.
    // Mirrors DeepSeek-V4.1's 3-tier architecture:
    //   1) Exclusive VRAM slab + zero-copy Host RAM slab (alloc_imported_host -> zero CPU memcpy on host hits/demotions).
    //   2) GPU-side cold EXL3 repack (dsv41_exl3_repack_expert) -> eliminates CPU exl3_pack_supertile bottleneck.
    //   3) Async BCS overlap: Hit-first Wave 0 on CCS runs in parallel with Wave 1 RAM-hit h2d_bcs, and evicted
    //      victims copy_bcs to d_demote_stage then drain d2h_bcs in the background while CCS continues.
    struct HostSlot {
        uint64_t key = UINT64_MAX;
        uint64_t tick = 0;
        bool occupied = false;
        G5Linear::Kind kind = G5Linear::Kind::None;
        int g_bits2 = 0, u_bits2 = 0, d_bits2 = 0;
    };
    struct DevExpert {
        G5Linear g, u, d;
        uint64_t bytes = 0;
        uint64_t tick = 0;
    };
    struct SlabSlot {
        uint64_t key = UINT64_MAX;
        uint64_t tick = 0;
        uint64_t last_use_epoch = 0;
        bool occupied = false;
        DevExpert dev;
    };
    struct RawColdMeta {
        G5Linear::Kind kind = G5Linear::Kind::None;
        int g_bits2 = 0, u_bits2 = 0, d_bits2 = 0;
        Dsv41Repack3 rp{};
    };
    std::unique_ptr<SafetensorsStore::H2DStream> io_stream_;
    std::unordered_map<uint64_t, int> host_slot_map;
    std::vector<HostSlot> host_slots;
    static constexpr int kHostChunkSlots = 256;
    std::vector<uint8_t*> host_chunks;
    uint64_t host_slab_bytes = 0;
    int host_cap_slots = 0;
    int host_free_cursor = 0;
    int host_clock_hand = 0;
    uint8_t* host_slot_ptr(int s) const {
        return host_chunks[(size_t)(s / kHostChunkSlots)] + (uint64_t)(s % kHostChunkSlots) * slab_slot_stride;
    }

    std::unordered_map<uint64_t, int> dev_slot_map;
    std::vector<SlabSlot> slab_slots;
    void* expert_slab = nullptr;
    uint64_t expert_slab_bytes = 0;
    void* d_demote_stage = nullptr;
    uint64_t d_demote_stage_bytes = 0;
    void* d_raw_stage = nullptr;
    uint64_t d_raw_stage_bytes = 0;
    uint8_t* h_raw_stage = nullptr;
    uint64_t h_raw_stage_bytes = 0;
    bool h_raw_stage_imported = false;
    int stage_cap_slots = 0;
    bool use_bcs = false;
    bool bcs_demote_live = false;
    bool gpu_repack_ok = false;

    // Batched slab MoE scratch (covers M <= kMaxPrefill=512, P <= 4096).
    static constexpr int kMaxBatchedP = 4096;
    static constexpr int kStreamBankSlots = 8;
    int stream_slots = 0; // Tail streaming slots [slab_cap_slots .. slab_cap_slots + stream_slots) for zero-D2H prefill!
    void* moe_a_g = nullptr;
    void* moe_a_u = nullptr;
    void* moe_gp = nullptr;
    void* moe_up = nullptr;
    void* moe_a_d = nullptr;
    void* moe_yp = nullptr;
    void* moe_tok = nullptr;
    void* moe_pw = nullptr;
    void* moe_ord = nullptr;
    void* moe_pslot = nullptr;
    void* moe_grp = nullptr;
    int32_t* h_moe_tok = nullptr;
    float* h_moe_pw = nullptr;
    int32_t* h_moe_ord = nullptr;
    int32_t* h_moe_slot = nullptr;
    int32_t* h_moe_grp = nullptr;
    void* h_moe_meta = nullptr;

    uint64_t slab_slot_stride = 0;
    uint64_t slab_off_g_w = 0, slab_off_g_aux = 0, slab_off_g_svh = 0;
    uint64_t slab_off_u_w = 0, slab_off_u_aux = 0, slab_off_u_svh = 0;
    uint64_t slab_off_d_w = 0, slab_off_d_aux = 0, slab_off_d_svh = 0;
    uint64_t slab_max_gu_w = 0, slab_max_d_w = 0;
    uint64_t slab_max_gu_aux = 0, slab_max_d_aux = 0;
    int slab_cap_slots = 0;
    int slab_free_cursor = 0;
    int slab_clock_hand = 0;
    uint64_t gpu_dispatch_epoch = 1;
    uint64_t gpu_synced_epoch = 0;
    uint64_t host_bytes = 0;
    uint64_t dev_expert_bytes = 0;
    uint64_t expert_tick = 0;
    uint64_t stat_vram_hits = 0, stat_host_hits = 0, stat_cold_reads = 0, stat_evictions = 0;
    double stat_cold_ms = 0.0, stat_h2d_ms = 0.0;
    bool log_stats = false;

    explicit Impl(L0Runtime& r, const Glm5NextConfig& c, const Glm5NextOptions& o, int layer_begin, int layer_end)
        : rt(r), cfg(c), opt(o), lb(layer_begin), le(layer_end) {
        const char* env_s = std::getenv("XE_GLM5_STATS");
        log_stats = env_s && env_s[0] == '1';
    }

    ~Impl() {
        if (log_stats && (stat_vram_hits || stat_host_hits || stat_cold_reads)) {
            const uint64_t total = stat_vram_hits + stat_host_hits + stat_cold_reads;
            std::fprintf(stderr,
                         "[glm5_next] stage=[%d,%d) expert stats: total=%llu vram_hits=%llu (%.1f%%) "
                         "host_hits=%llu (%.1f%%) cold_reads=%llu (%.1f%%) evictions=%llu | "
                         "cold_io=%.1f ms h2d_sync=%.1f ms | bcs=%s gpu_repack=%s\n",
                         lb, le, (unsigned long long)total,
                         (unsigned long long)stat_vram_hits, total ? 100.0 * stat_vram_hits / total : 0.0,
                         (unsigned long long)stat_host_hits, total ? 100.0 * stat_host_hits / total : 0.0,
                         (unsigned long long)stat_cold_reads, total ? 100.0 * stat_cold_reads / total : 0.0,
                         (unsigned long long)stat_evictions, stat_cold_ms, stat_h2d_ms,
                         use_bcs ? "on" : "off", gpu_repack_ok ? "on" : "off");
        }
        if (use_bcs) rt.sync_bcs();
        rt.sync();
        if (h_moe_meta) { rt.free_host(h_moe_meta); h_moe_meta = nullptr; }
        if (h_raw_stage) {
            if (h_raw_stage_imported) rt.free_imported_host(h_raw_stage, (size_t)h_raw_stage_bytes);
            else rt.free_host(h_raw_stage);
            h_raw_stage = nullptr;
        }
        for (uint8_t* hc : host_chunks) {
            if (hc) rt.free_host(hc);
        }
        host_chunks.clear();
        if (d_raw_stage) { rt.free_device(d_raw_stage, (size_t)d_raw_stage_bytes); d_raw_stage = nullptr; }
        if (d_demote_stage) { rt.free_device(d_demote_stage, (size_t)d_demote_stage_bytes); d_demote_stage = nullptr; }
        if (expert_slab) { rt.free_device(expert_slab, (size_t)expert_slab_bytes); expert_slab = nullptr; }
    }

    ze_kernel_handle_t KG(const char* name) const { return rt.get_kernel(mod_glm, name); }
    ze_kernel_handle_t KG128(const char* name) const { return mod_glm128 ? rt.get_kernel(mod_glm128, name) : rt.get_kernel(mod_glm, name); }
    ze_kernel_handle_t KD(const char* name) const { return rt.get_kernel(mod_ds, name); }
    ze_kernel_handle_t KD128(const char* name) const { return mod_ds128 ? rt.get_kernel(mod_ds128, name) : rt.get_kernel(mod_ds, name); }

    static uint64_t expert_key(int layer, int e, int E) { return (uint64_t)layer * (uint64_t)E + (uint64_t)e; }
    static uint64_t align256(uint64_t x) { return (x + 255ULL) & ~255ULL; }

    void launch_linear(const G5Linear& l, const void* x, void* y, int M, bool out_f32 = false) {
        need(M >= 1 && M <= kMaxPrefill, "internal linear row count outside 1.." + std::to_string(kMaxPrefill));
        if (l.kind == G5Linear::Kind::BF16) {
            if (M >= 8 && (l.K % 16 == 0)) {
                rt.launch(KD("dsv41_bf16_linear_xmx"), (uint32_t)((l.N + 31) / 32), (uint32_t)((M + 31) / 32), 1u,
                          128u, 1u, 1u, x, l.w, y, M, l.N, l.K, l.K, out_f32 ? 1 : 0);
            } else {
                rt.launch(KD128("dsv41_bf16_linear_r4"), (uint32_t)((l.N + 15) / 16), (uint32_t)((M + 7) / 8), 1u,
                          64u, 1u, 1u, x, l.w, y, M, l.N, l.K, l.K, out_f32 ? 1 : 0);
            }
        } else if (l.kind == G5Linear::Kind::FP8) {
            need(!out_f32, "FP8 linear helper currently outputs BF16");
            rt.launch(M <= 16 ? KG128("glm5_fp8w128_linear_bf16") : KG("glm5_fp8w128_linear_bf16"),
                      (uint32_t)l.N * 16u, (uint32_t)M, 1u, 16u, 1u, 1u, x, l.w, l.scales, y, M, l.N, l.K, 0);
        } else if (l.kind == G5Linear::Kind::EXL3) {
            const int slot = exl3_bits2_index(l.bits2);
            need(slot >= 0, "missing EXL3 decode kernel bits2=" + std::to_string(l.bits2));
            need((size_t)M * (size_t)l.K <= exl3_a_elems, "EXL3 activation scratch overflow K=" + std::to_string(l.K));
            if (!out_f32 && M >= 32 && exk.in_i8 != nullptr && exk.pre_i8[(size_t)slot] != nullptr && exl3_xi8 != nullptr) {
                rt.launch(exk.in_i8, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                          const_cast<void*>(x), l.suh, exl3_xi8, exl3_sx, exl3_xhat, M, l.K);
                rt.launch(exk.pre_i8[(size_t)slot], (uint32_t)((l.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u,
                          128u, 1u, 1u, exl3_xi8, exl3_sx, exl3_xhat, l.pack, l.svh, y, M, l.N, l.K, 1);
                return;
            }
            if (!out_f32 && M >= 16 && exk.pre_f16[(size_t)slot] != nullptr) {
                rt.launch(exk.input_had128, (uint32_t)(l.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                          const_cast<void*>(x), l.suh, exl3_a, M, l.K);
                rt.launch(exk.pre_f16[(size_t)slot], (uint32_t)((l.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u,
                          128u, 1u, 1u, exl3_a, l.pack, l.svh, y, M, l.N, l.K, 1);
                return;
            }
            for (int r0 = 0; r0 < M; r0 += 16) {
                const int rows = std::min(16, M - r0);
                const void* xr = (const uint8_t*)x + (size_t)r0 * l.K * 2;
                void* yr = out_f32 ? (void*)((float*)y + (size_t)r0 * l.N)
                                   : (void*)((uint16_t*)y + (size_t)r0 * l.N);
                rt.launch(exk.input_had128, (uint32_t)(l.K / 128), (uint32_t)rows, 1u, 16u, 1u, 1u,
                          const_cast<void*>(xr), l.suh, exl3_a, rows, l.K);
                if (out_f32) {
                    if (exk.lmhead_dec[(size_t)slot] != nullptr) {
                        exl3_dense_dec_launch(rt, exk.sk, exk.lmhead_dec[(size_t)slot], l.bits2, exl3_a, l.pack, l.svh,
                                              yr, rows, l.N, l.K, 1, true);
                    } else {
                        const size_t tmp_bytes = (size_t)rows * (size_t)l.N * 2;
                        void* tmp = rt.alloc_device(tmp_bytes, 64);
                        exl3_dense_dec_launch(rt, exk.sk, exk.dec[(size_t)slot], l.bits2, exl3_a, l.pack, l.svh,
                                              tmp, rows, l.N, l.K, 1, false);
                        const int tot = rows * l.N;
                        rt.launch(KD("dsv41_bf16_to_f32"), (uint32_t)((tot + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                                  tmp, yr, tot);
                        rt.sync();
                        rt.free_device(tmp, tmp_bytes);
                    }
                } else {
                    exl3_dense_dec_launch(rt, exk.sk, exk.dec[(size_t)slot], l.bits2, exl3_a, l.pack, l.svh, yr,
                                          rows, l.N, l.K, 1, false);
                }
            }
        } else {
            throw std::runtime_error("Fail-closed glm5_next: launching an unloaded linear");
        }
    }

    void launch_router(const void* x, void* logits_f32, int M, const LayerW& lw) {
        const int E = cfg.routed_experts;
        if (M >= 8 && (cfg.hidden % 16 == 0)) {
            rt.launch(KD("dsv41_bf16_linear_xmx"), (uint32_t)((E + 31) / 32), (uint32_t)((M + 31) / 32), 1u,
                      128u, 1u, 1u, x, lw.mlp.router_w, logits_f32, M, E, cfg.hidden, cfg.hidden, 1);
        } else {
            rt.launch(KD128("dsv41_bf16_linear_r4"), (uint32_t)((E + 15) / 16), (uint32_t)((M + 7) / 8), 1u,
                      64u, 1u, 1u, x, lw.mlp.router_w, logits_f32, M, E, cfg.hidden, cfg.hidden, 1);
        }
        rt.launch(M <= 16 ? KG128("glm5_router_topk_sigmoid") : KG("glm5_router_topk_sigmoid"),
                  (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                  logits_f32, lw.mlp.router_bias, route_ids, route_w, M, E, cfg.experts_per_token,
                  cfg.routed_scaling_factor, 1);
    }

    void init_expert_slab() {
        int sparse_layers = 0;
        uint64_t max_gu_w = 0, max_d_w = 0;
        uint64_t max_gu_aux = 0, max_d_aux = 0;
        const int H = cfg.hidden, I = cfg.moe_intermediate;
        for (int l = lb; l < le; ++l) {
            if (!cfg.is_sparse_mlp(l)) continue;
            ++sparse_layers;
            const std::string ep = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.0.";
            if (exl3) {
                auto scan = [&](const std::string& p, int N, int K, uint64_t& mw) {
                    const TensorView& tt = st.get(p + ".trellis");
                    const int bits2 = (int)tt.shape[2] / 8;
                    mw = std::max<uint64_t>(mw, (uint64_t)exl3_supertile_words(K, N, bits2) * 4ULL);
                };
                scan(ep + "gate_proj", I, H, max_gu_w);
                scan(ep + "up_proj", I, H, max_gu_w);
                scan(ep + "down_proj", H, I, max_d_w);
                max_gu_aux = std::max<uint64_t>(max_gu_aux, (uint64_t)H * 2ULL);
                max_d_aux = std::max<uint64_t>(max_d_aux, (uint64_t)I * 2ULL);
            } else {
                const TensorView& gw = st.get(ep + "gate_proj.weight");
                const TensorView& gs = st.get(ep + "gate_proj.weight_scale_inv");
                const TensorView& dw = st.get(ep + "down_proj.weight");
                const TensorView& ds = st.get(ep + "down_proj.weight_scale_inv");
                max_gu_w = std::max(max_gu_w, (uint64_t)gw.nbytes);
                max_gu_aux = std::max(max_gu_aux, (uint64_t)gs.nbytes);
                max_d_w = std::max(max_d_w, (uint64_t)dw.nbytes);
                max_d_aux = std::max(max_d_aux, (uint64_t)ds.nbytes);
            }
        }
        if (sparse_layers == 0) return;

        slab_max_gu_w = max_gu_w;
        slab_max_d_w = max_d_w;
        slab_max_gu_aux = max_gu_aux;
        slab_max_d_aux = max_d_aux;

        uint64_t off = 0;
        const uint64_t gu_svh = exl3 ? align256((uint64_t)I * 2ULL) : 0;
        const uint64_t d_svh = exl3 ? align256((uint64_t)H * 2ULL) : 0;
        slab_off_g_w = off;   off += align256(max_gu_w);
        slab_off_g_aux = off; off += align256(max_gu_aux);
        slab_off_g_svh = off; off += gu_svh;
        slab_off_u_w = off;   off += align256(max_gu_w);
        slab_off_u_aux = off; off += align256(max_gu_aux);
        slab_off_u_svh = off; off += gu_svh;
        slab_off_d_w = off;   off += align256(max_d_w);
        slab_off_d_aux = off; off += align256(max_d_aux);
        slab_off_d_svh = off; off += d_svh;
        slab_slot_stride = align256(off);

        use_bcs = rt.init_copy_engine(6);
        gpu_repack_ok = exl3 && (H % 128 == 0) && (I % 128 == 0) &&
                        (rt.try_get_kernel(mod_ds, "dsv41_exl3_repack_expert") != nullptr);

        const int total_stage_experts = sparse_layers * cfg.routed_experts;
        stage_cap_slots = std::max(1, std::min(8, total_stage_experts));

        // Pre-allocate small VRAM staging buffers before auto-sizing the main expert slab.
        if (gpu_repack_ok) {
            d_raw_stage_bytes = (uint64_t)stage_cap_slots * slab_slot_stride;
            d_raw_stage = rt.alloc_device((size_t)d_raw_stage_bytes, 4096);
        }
        if (use_bcs && !opt.host_tier_disabled && opt.expert_host_bytes >= slab_slot_stride) {
            d_demote_stage_bytes = (uint64_t)stage_cap_slots * slab_slot_stride;
            d_demote_stage = rt.alloc_device((size_t)d_demote_stage_bytes, 4096);
        }

        int slots = opt.expert_vram_slots;
        if (slots <= 0) {
            const uint64_t reserve = opt.vram_reserve_bytes > 0 ? opt.vram_reserve_bytes : (2ULL << 30);
            const uint64_t used = rt.alloc_device_bytes_.load();
            const uint64_t avail = rt.total_vram_bytes_ > used + reserve ? (rt.total_vram_bytes_ - used - reserve) : 0;
            slots = (int)std::min<uint64_t>((uint64_t)total_stage_experts,
                                            std::max<uint64_t>(16ULL, avail / slab_slot_stride));
        }
        slots = std::max(1, std::min(slots, total_stage_experts));
        // Reserve 16 tail streaming slots (2x8 double-buffered) inside expert_slab when offloaded,
        // enabling zero-D2H, non-thrashing prefill streaming from host_chunks over BCS!
        stream_slots = (exl3 && use_bcs && !opt.host_tier_disabled && slots < total_stage_experts && slots > 32)
                           ? (2 * kStreamBankSlots)
                           : 0;
        if (stream_slots > 0) slots -= stream_slots;
        slab_cap_slots = slots;
        const int total_alloc_slots = slots + stream_slots;
        expert_slab_bytes = (uint64_t)total_alloc_slots * slab_slot_stride;
        expert_slab = rt.alloc_device((size_t)expert_slab_bytes, 4096);
        slab_slots.resize((size_t)total_alloc_slots);
        uint8_t* base = static_cast<uint8_t*>(expert_slab);
        for (int s = 0; s < total_alloc_slots; ++s) {
            uint8_t* sb = base + (uint64_t)s * slab_slot_stride;
            DevExpert& de = slab_slots[(size_t)s].dev;
            if (exl3) {
                de.g.kind = de.u.kind = de.d.kind = G5Linear::Kind::EXL3;
                de.g.N = I; de.g.K = H; de.g.pack = sb + slab_off_g_w; de.g.suh = sb + slab_off_g_aux; de.g.svh = sb + slab_off_g_svh;
                de.u.N = I; de.u.K = H; de.u.pack = sb + slab_off_u_w; de.u.suh = sb + slab_off_u_aux; de.u.svh = sb + slab_off_u_svh;
                de.d.N = H; de.d.K = I; de.d.pack = sb + slab_off_d_w; de.d.suh = sb + slab_off_d_aux; de.d.svh = sb + slab_off_d_svh;
            } else {
                de.g.kind = de.u.kind = de.d.kind = G5Linear::Kind::FP8;
                de.g.N = I; de.g.K = H; de.g.w = sb + slab_off_g_w; de.g.scales = sb + slab_off_g_aux;
                de.u.N = I; de.u.K = H; de.u.w = sb + slab_off_u_w; de.u.scales = sb + slab_off_u_aux;
                de.d.N = H; de.d.K = I; de.d.w = sb + slab_off_d_w; de.d.scales = sb + slab_off_d_aux;
            }
        }
        dev_slot_map.reserve((size_t)slots * 2);

        h_raw_stage_bytes = (uint64_t)stage_cap_slots * slab_slot_stride;
        h_raw_stage = static_cast<uint8_t*>(rt.alloc_imported_host((size_t)h_raw_stage_bytes));
        h_raw_stage_imported = (h_raw_stage != nullptr);
        if (!h_raw_stage) h_raw_stage = static_cast<uint8_t*>(rt.alloc_host((size_t)h_raw_stage_bytes, 4096));

        // Zero-copy chunked pinned Host RAM expert tier (256-slot <=2 GiB chunks via alloc_host, matching DeepSeek-V4.1!).
        if (!opt.host_tier_disabled && opt.expert_host_bytes >= slab_slot_stride && slots < total_stage_experts) {
            const int need_host = total_stage_experts - slots;
            host_cap_slots = (int)std::min<uint64_t>((uint64_t)need_host, opt.expert_host_bytes / slab_slot_stride);
            if (host_cap_slots > 0) {
                host_slab_bytes = (uint64_t)host_cap_slots * slab_slot_stride;
                for (int done = 0; done < host_cap_slots; done += kHostChunkSlots) {
                    const int n = std::min(kHostChunkSlots, host_cap_slots - done);
                    host_chunks.push_back(static_cast<uint8_t*>(rt.alloc_host((size_t)n * (size_t)slab_slot_stride, 4096)));
                }
                host_slots.resize((size_t)host_cap_slots);
                host_slot_map.reserve((size_t)host_cap_slots * 2);
            }
        }
        std::fprintf(stderr,
                     "[glm5_next] stage=[%d,%d) VRAM slab: %d/%d slots (%.2f GiB, %.2f MiB/slot) | "
                     "host_slab: %d slots (%.2f GiB, %zu pinned chunks) | bcs=%s gpu_repack=%s\n",
                     lb, le, slots, total_stage_experts, (double)expert_slab_bytes / (double)GiB,
                     (double)slab_slot_stride / (1024.0 * 1024.0),
                     host_cap_slots, (double)host_slab_bytes / (double)GiB, host_chunks.size(),
                     use_bcs ? "on" : "off", gpu_repack_ok ? "on" : "off");
    }

    // Thread-safe cold expert read straight into a staging slot (raw trellis for GPU repack, or CPU-packed fallback).
    RawColdMeta read_cold_expert_into(int layer, int e, uint8_t* dst, bool raw_for_gpu_repack, int pack_threads) const {
        RawColdMeta meta;
        meta.kind = exl3 ? G5Linear::Kind::EXL3 : G5Linear::Kind::FP8;
        const std::string ep = "model.language_model.layers." + std::to_string(layer) +
                               ".mlp.experts." + std::to_string(e) + ".";
        auto read_one = [&](const std::string& base, int pj, int N, int K,
                            uint64_t off_w, uint64_t off_aux, uint64_t off_svh,
                            uint64_t max_w, uint64_t max_aux) -> int {
            if (exl3) {
                const TensorView& tt = st.get(base + ".trellis");
                const TensorView& tu = st.get(base + ".suh");
                const TensorView& tv = st.get(base + ".svh");
                need(tt.dtype == "I16" && tt.shape.size() == 3 && tt.shape[0] == K / 16 && tt.shape[1] == N / 16,
                     "bad expert EXL3 trellis " + base);
                const int bits2 = (int)tt.shape[2] / 8;
                need(tt.nbytes <= max_w && tu.nbytes <= max_aux && tv.nbytes == (size_t)N * 2,
                     "expert EXL3 tensor exceeds slab slot bounds: " + base);
                if (raw_for_gpu_repack) {
                    st.read_tensor(tt, dst + off_w);
                } else {
                    std::vector<uint16_t> trellis_host(tt.nbytes / 2);
                    st.read_tensor(tt, trellis_host.data());
                    std::vector<uint32_t> pack;
                    exl3_pack_supertile(trellis_host.data(), K, N, bits2, pack, std::max(1, pack_threads));
                    std::memcpy(dst + off_w, pack.data(), pack.size() * 4);
                }
                st.read_tensor(tu, dst + off_aux);
                st.read_tensor(tv, dst + off_svh);
                meta.rp.raw_off[pj * 3 + 0] = off_w;   meta.rp.dst_off[pj * 3 + 0] = off_w;
                meta.rp.raw_off[pj * 3 + 1] = off_aux; meta.rp.dst_off[pj * 3 + 1] = off_aux;
                meta.rp.raw_off[pj * 3 + 2] = off_svh; meta.rp.dst_off[pj * 3 + 2] = off_svh;
                meta.rp.k[pj] = K; meta.rp.n[pj] = N; meta.rp.bits2[pj] = bits2;
                return bits2;
            } else {
                const TensorView& tw = st.get(base + ".weight");
                const TensorView& ts = st.get(base + ".weight_scale_inv");
                need(tw.dtype == "F8_E4M3" && ts.dtype == "F32", "routed FP8 experts require e4m3 + scale_inv");
                need(tw.nbytes <= max_w && ts.nbytes <= max_aux,
                     "expert FP8 tensor exceeds slab slot bounds: " + base);
                st.read_tensor(tw, dst + off_w);
                st.read_tensor(ts, dst + off_aux);
                return 0;
            }
        };
        meta.g_bits2 = read_one(ep + "gate_proj", 0, cfg.moe_intermediate, cfg.hidden,
                                slab_off_g_w, slab_off_g_aux, slab_off_g_svh, slab_max_gu_w, slab_max_gu_aux);
        meta.u_bits2 = read_one(ep + "up_proj", 1, cfg.moe_intermediate, cfg.hidden,
                                slab_off_u_w, slab_off_u_aux, slab_off_u_svh, slab_max_gu_w, slab_max_gu_aux);
        meta.d_bits2 = read_one(ep + "down_proj", 2, cfg.hidden, cfg.moe_intermediate,
                                slab_off_d_w, slab_off_d_aux, slab_off_d_svh, slab_max_d_w, slab_max_d_aux);
        return meta;
    }

    int alloc_host_slot(const std::unordered_set<int>& busy_host_slots) {
        if (host_free_cursor < host_cap_slots) {
            return host_free_cursor++;
        }
        const int n = host_cap_slots;
        const int probe = std::min(n, 64);
        int best = -1;
        uint64_t best_tick = UINT64_MAX;
        for (int p = 0; p < probe; ++p) {
            const int s = (host_clock_hand + p) % n;
            if (busy_host_slots.count(s)) continue;
            const HostSlot& hs = host_slots[(size_t)s];
            if (!hs.occupied) { best = s; break; }
            if (hs.tick < best_tick) { best_tick = hs.tick; best = s; }
        }
        if (best < 0) {
            for (int s = 0; s < n; ++s) {
                if (busy_host_slots.count(s)) continue;
                const HostSlot& hs = host_slots[(size_t)s];
                if (!hs.occupied) { best = s; break; }
                if (hs.tick < best_tick) { best_tick = hs.tick; best = s; }
            }
        }
        if (best < 0) best = host_clock_hand % n;
        host_clock_hand = (best + 1) % n;
        HostSlot& vs = host_slots[(size_t)best];
        if (vs.occupied) {
            host_slot_map.erase(vs.key);
            host_bytes -= slab_slot_stride;
            vs.occupied = false;
            ++stat_evictions;
        }
        return best;
    }

    struct DemoteVictim {
        int slot = -1;
        uint64_t key = UINT64_MAX;
        G5Linear::Kind kind = G5Linear::Kind::None;
        int g_bits2 = 0, u_bits2 = 0, d_bits2 = 0;
    };

    int alloc_slab_slot(const std::unordered_set<uint64_t>& pinned_keys, bool& need_drain_before_write,
                        std::vector<DemoteVictim>& demote_list) {
        if (slab_free_cursor < slab_cap_slots) {
            return slab_free_cursor++;
        }
        const int n = slab_cap_slots;
        const int probe = std::min(n, 64);
        int best = -1;
        uint64_t best_tick = UINT64_MAX;
        for (int p = 0; p < probe; ++p) {
            const int s = (slab_clock_hand + p) % n;
            const SlabSlot& sl = slab_slots[(size_t)s];
            if (pinned_keys.count(sl.key)) continue;
            if (sl.tick < best_tick) { best_tick = sl.tick; best = s; }
        }
        if (best < 0) {
            for (int s = 0; s < n; ++s) {
                const SlabSlot& sl = slab_slots[(size_t)s];
                if (pinned_keys.count(sl.key)) continue;
                if (sl.tick < best_tick) { best_tick = sl.tick; best = s; }
            }
        }
        if (best < 0) best = slab_clock_hand % n;
        slab_clock_hand = (best + 1) % n;
        SlabSlot& vs = slab_slots[(size_t)best];
        if (vs.occupied) {
            if (vs.last_use_epoch > gpu_synced_epoch) need_drain_before_write = true;
            if (host_cap_slots > 0 && host_slot_map.find(vs.key) == host_slot_map.end()) {
                demote_list.push_back({best, vs.key, vs.dev.g.kind, vs.dev.g.bits2, vs.dev.u.bits2, vs.dev.d.bits2});
            }
            dev_slot_map.erase(vs.key);
            dev_expert_bytes -= vs.dev.bytes;
            vs.occupied = false;
            ++stat_evictions;
        }
        return best;
    }

    void finish_bcs_demote() {
        if (bcs_demote_live) {
            rt.sync_bcs();
            bcs_demote_live = false;
        }
    }

    // Queue victim demotions from VRAM -> host_slab (via d_demote_stage on BCS when available, else synchronous d2h).
    // Returns true if background d2h_bcs transfers were left in flight (`bcs_demote_live = true`).
    void demote_victims(const std::vector<DemoteVictim>& demote_list, const std::unordered_set<int>& busy_host_slots,
                        bool defer_bcs_d2h, std::vector<std::pair<int, int>>& out_deferred_d2h) {
        if (demote_list.empty() || host_cap_slots == 0) return;
        finish_bcs_demote();
        uint8_t* dev_base = static_cast<uint8_t*>(expert_slab);
        const bool can_stage = use_bcs && d_demote_stage != nullptr && (int)demote_list.size() <= stage_cap_slots;
        if (can_stage) {
            uint8_t* stg_base = static_cast<uint8_t*>(d_demote_stage);
            for (size_t di = 0; di < demote_list.size(); ++di) {
                rt.copy_bcs(stg_base + (uint64_t)di * slab_slot_stride,
                            dev_base + (uint64_t)demote_list[di].slot * slab_slot_stride,
                            (size_t)slab_slot_stride, nullptr);
            }
            for (size_t di = 0; di < demote_list.size(); ++di) {
                const DemoteVictim& dv = demote_list[di];
                const int hs = alloc_host_slot(busy_host_slots);
                HostSlot& h = host_slots[(size_t)hs];
                h.key = dv.key; h.tick = ++expert_tick; h.occupied = true;
                h.kind = dv.kind; h.g_bits2 = dv.g_bits2; h.u_bits2 = dv.u_bits2; h.d_bits2 = dv.d_bits2;
                host_slot_map[dv.key] = hs;
                host_bytes += slab_slot_stride;
                if (defer_bcs_d2h) {
                    out_deferred_d2h.push_back({(int)di, hs});
                } else {
                    rt.d2h_bcs(host_slot_ptr(hs),
                               stg_base + (uint64_t)di * slab_slot_stride,
                               (size_t)slab_slot_stride, nullptr);
                    bcs_demote_live = true;
                }
            }
            return;
        }
        // Fallback when demote_list > stage_cap_slots or BCS unavailable: direct zero-copy D2H into host_slab.
        for (const DemoteVictim& dv : demote_list) {
            const int hs = alloc_host_slot(busy_host_slots);
            HostSlot& h = host_slots[(size_t)hs];
            h.key = dv.key; h.tick = ++expert_tick; h.occupied = true;
            h.kind = dv.kind; h.g_bits2 = dv.g_bits2; h.u_bits2 = dv.u_bits2; h.d_bits2 = dv.d_bits2;
            host_slot_map[dv.key] = hs;
            host_bytes += slab_slot_stride;
            rt.d2h(host_slot_ptr(hs),
                   dev_base + (uint64_t)dv.slot * slab_slot_stride,
                   (size_t)slab_slot_stride);
        }
        rt.sync();
        gpu_synced_epoch = gpu_dispatch_epoch;
    }

    // Batch-prepare all experts in `batch` (size <= slab_cap_slots):
    // Exclusive VRAM slab + zero-copy Host RAM slab + GPU dsv41_exl3_repack_expert + BCS async overlap.
    void prepare_expert_batch(int layer, const std::vector<int>& batch, std::vector<int>& out_slots,
                              const std::unordered_set<uint64_t>* extra_pinned = nullptr) {
        out_slots.assign(batch.size(), -1);
        std::unordered_set<uint64_t> pinned;
        pinned.reserve(batch.size() * 2 + (extra_pinned ? extra_pinned->size() : 0));
        if (extra_pinned) pinned.insert(extra_pinned->begin(), extra_pinned->end());
        std::vector<size_t> miss_idx;
        for (size_t i = 0; i < batch.size(); ++i) {
            const uint64_t key = expert_key(layer, batch[i], cfg.routed_experts);
            pinned.insert(key);
            auto dit = dev_slot_map.find(key);
            if (dit != dev_slot_map.end()) {
                const int s = dit->second;
                slab_slots[(size_t)s].tick = ++expert_tick;
                slab_slots[(size_t)s].last_use_epoch = gpu_dispatch_epoch;
                out_slots[i] = s;
                ++stat_vram_hits;
            } else {
                miss_idx.push_back(i);
            }
        }
        if (miss_idx.empty()) return;

        // Classify misses into Host-RAM hits (zero-copy!) and Cold NVMe reads.
        struct HostHitInfo { size_t mi; int hslot; G5Linear::Kind kind; int g_b2, u_b2, d_b2; };
        std::vector<HostHitInfo> ram_hits;
        std::vector<size_t> cold_pos;
        std::unordered_set<int> busy_host_slots;
        for (size_t mi = 0; mi < miss_idx.size(); ++mi) {
            const int e = batch[miss_idx[mi]];
            const uint64_t key = expert_key(layer, e, cfg.routed_experts);
            auto hit = host_slot_map.find(key);
            if (hit != host_slot_map.end()) {
                const int hs = hit->second;
                const HostSlot& h = host_slots[(size_t)hs];
                ram_hits.push_back({mi, hs, h.kind, h.g_bits2, h.u_bits2, h.d_bits2});
                busy_host_slots.insert(hs);
                host_slot_map.erase(hit);
                host_slots[(size_t)hs].occupied = false;
                host_bytes -= slab_slot_stride;
                ++stat_host_hits;
            } else {
                cold_pos.push_back(mi);
            }
        }

        std::vector<int> miss_slots(miss_idx.size(), -1);
        std::vector<DemoteVictim> demote_list;
        bool need_drain = false;
        for (size_t mi = 0; mi < miss_idx.size(); ++mi) {
            miss_slots[mi] = alloc_slab_slot(pinned, need_drain, demote_list);
        }
        if (need_drain) {
            rt.sync();
            gpu_synced_epoch = gpu_dispatch_epoch;
        }

        uint8_t* dev_base = static_cast<uint8_t*>(expert_slab);
        const auto th0 = std::chrono::steady_clock::now();
        std::vector<std::pair<int, int>> deferred_d2h;
        demote_victims(demote_list, busy_host_slots, /*defer_bcs_d2h=*/true, deferred_d2h);

        // 1) Zero-copy RAM hits -> VRAM directly from host_slab (no CPU memcpy!).
        if (!ram_hits.empty()) {
            finish_bcs_demote();
            for (const auto& rh : ram_hits) {
                const int e = batch[miss_idx[rh.mi]];
                const uint64_t key = expert_key(layer, e, cfg.routed_experts);
                const int s = miss_slots[rh.mi];
                const uint8_t* hsrc = host_slot_ptr(rh.hslot);
                if (use_bcs) rt.h2d_bcs(dev_base + (uint64_t)s * slab_slot_stride, hsrc, (size_t)slab_slot_stride, nullptr);
                else rt.h2d(dev_base + (uint64_t)s * slab_slot_stride, hsrc, (size_t)slab_slot_stride);
                SlabSlot& sl = slab_slots[(size_t)s];
                sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = rh.kind;
                sl.dev.g.bits2 = rh.g_b2; sl.dev.u.bits2 = rh.u_b2; sl.dev.d.bits2 = rh.d_b2;
                sl.dev.bytes = slab_slot_stride;
                sl.key = key; sl.tick = ++expert_tick; sl.last_use_epoch = gpu_dispatch_epoch; sl.occupied = true;
                dev_slot_map[key] = s;
                dev_expert_bytes += sl.dev.bytes;
                out_slots[miss_idx[rh.mi]] = s;
            }
            if (use_bcs) rt.sync_bcs();
            else { rt.sync(); gpu_synced_epoch = gpu_dispatch_epoch; }
        }

        // Queue deferred background d2h_bcs for evicted victims now that VRAM slots are copied to d_demote_stage.
        if (!deferred_d2h.empty()) {
            uint8_t* stg_base = static_cast<uint8_t*>(d_demote_stage);
            for (const auto& [di, hs] : deferred_d2h) {
                rt.d2h_bcs(host_slot_ptr(hs),
                           stg_base + (uint64_t)di * slab_slot_stride,
                           (size_t)slab_slot_stride, nullptr);
            }
            bcs_demote_live = true;
        }
        const auto th1 = std::chrono::steady_clock::now();
        stat_h2d_ms += std::chrono::duration<double, std::milli>(th1 - th0).count();

        // 2) Cold NVMe reads -> GPU dsv41_exl3_repack_expert (or CPU fallback for FP8 / tiny tests).
        if (!cold_pos.empty()) {
            const auto tc0 = std::chrono::steady_clock::now();
            const size_t chunk_cap = (size_t)std::max(1, stage_cap_slots);
            ze_kernel_handle_t k_repack = gpu_repack_ok ? KD("dsv41_exl3_repack_expert") : nullptr;
            for (size_t c0 = 0; c0 < cold_pos.size(); c0 += chunk_cap) {
                const size_t c1 = std::min(cold_pos.size(), c0 + chunk_cap);
                const size_t cn = c1 - c0;
                std::vector<RawColdMeta> metas(cn);
                if (cn == 1) {
                    const int e = batch[miss_idx[cold_pos[c0]]];
                    metas[0] = read_cold_expert_into(layer, e, h_raw_stage, gpu_repack_ok, std::max(1, opt.io_threads));
                } else {
                    const size_t n_thr = std::min<size_t>(cn, (size_t)std::max(1, std::min(8, opt.io_threads * 2)));
                    std::atomic<size_t> next{0};
                    std::mutex err_mu;
                    std::exception_ptr first_err;
                    std::vector<std::thread> workers;
                    workers.reserve(n_thr);
                    for (size_t t = 0; t < n_thr; ++t) {
                        workers.emplace_back([&]() {
                            for (;;) {
                                const size_t local = next.fetch_add(1, std::memory_order_relaxed);
                                if (local >= cn) break;
                                try {
                                    const int e = batch[miss_idx[cold_pos[c0 + local]]];
                                    metas[local] = read_cold_expert_into(
                                        layer, e, h_raw_stage + (uint64_t)local * slab_slot_stride, gpu_repack_ok, 1);
                                } catch (...) {
                                    std::lock_guard<std::mutex> lk(err_mu);
                                    if (!first_err) first_err = std::current_exception();
                                    break;
                                }
                            }
                        });
                    }
                    for (auto& w : workers) w.join();
                    if (first_err) std::rethrow_exception(first_err);
                }

                if (gpu_repack_ok) {
                    uint8_t* raw_dev = static_cast<uint8_t*>(d_raw_stage);
                    if (use_bcs) {
                        rt.h2d_bcs(raw_dev, h_raw_stage, (size_t)((uint64_t)cn * slab_slot_stride), nullptr);
                        rt.sync_bcs();
                    } else {
                        rt.h2d(raw_dev, h_raw_stage, (size_t)((uint64_t)cn * slab_slot_stride));
                    }
                    for (size_t local = 0; local < cn; ++local) {
                        const size_t mi = cold_pos[c0 + local];
                        const int s = miss_slots[mi];
                        const uint32_t ng = dsv41_repack_groups(metas[local].rp);
                        rt.launch(k_repack, ng, 1u, 1u, 256u, 1u, 1u,
                                  raw_dev + (uint64_t)local * slab_slot_stride,
                                  dev_base + (uint64_t)s * slab_slot_stride,
                                  metas[local].rp);
                    }
                    if (!use_bcs) { rt.sync(); gpu_synced_epoch = gpu_dispatch_epoch; }
                } else {
                    for (size_t local = 0; local < cn; ++local) {
                        const size_t mi = cold_pos[c0 + local];
                        const int s = miss_slots[mi];
                        rt.h2d(dev_base + (uint64_t)s * slab_slot_stride,
                               h_raw_stage + (uint64_t)local * slab_slot_stride, (size_t)slab_slot_stride);
                    }
                    rt.sync();
                    gpu_synced_epoch = gpu_dispatch_epoch;
                }

                for (size_t local = 0; local < cn; ++local) {
                    const size_t mi = cold_pos[c0 + local];
                    const int e = batch[miss_idx[mi]];
                    const uint64_t key = expert_key(layer, e, cfg.routed_experts);
                    const int s = miss_slots[mi];
                    SlabSlot& sl = slab_slots[(size_t)s];
                    sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = metas[local].kind;
                    sl.dev.g.bits2 = metas[local].g_bits2;
                    sl.dev.u.bits2 = metas[local].u_bits2;
                    sl.dev.d.bits2 = metas[local].d_bits2;
                    sl.dev.bytes = slab_slot_stride;
                    sl.key = key; sl.tick = ++expert_tick; sl.last_use_epoch = gpu_dispatch_epoch; sl.occupied = true;
                    dev_slot_map[key] = s;
                    dev_expert_bytes += sl.dev.bytes;
                    out_slots[miss_idx[mi]] = s;
                }
            }
            const auto tc1 = std::chrono::steady_clock::now();
            stat_cold_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            stat_cold_reads += cold_pos.size();
        }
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
        static constexpr int kIxTileRows = 64;
        ix_score_elems = (size_t)kIxTileRows * ((size_t)opt.max_seq_len / cfg.index_kpool + 2);
        ix_score = rt.alloc_device(ix_score_elems * 4, 64);
        gate_f32 = rt.alloc_device((size_t)M * cfg.index_head_dim * 4, 64);
        sink_neg = rt.alloc_device((size_t)cfg.attention_heads * 4, 64);
        std::vector<float> neg((size_t)cfg.attention_heads, -std::numeric_limits<float>::infinity());
        rt.h2d(sink_neg, neg.data(), neg.size() * 4);
        rt.sync();
        const int max_exl3_k = std::max({cfg.hidden, cfg.dense_intermediate, cfg.moe_intermediate,
                                         cfg.q_lora_rank, cfg.kv_lora_rank, cfg.linear_qkv_dim(),
                                         cfg.attention_heads * cfg.v_head_dim,
                                         cfg.attention_heads * cfg.qk_head_dim});
        exl3_a_elems = (size_t)M * (size_t)max_exl3_k;
        exl3_a = rt.alloc_device(exl3_a_elems * 2, 64);
        if (exl3 && (max_exl3_k % 128 == 0)) {
            const size_t n_blk = (size_t)(max_exl3_k / 128);
            exl3_xi8  = rt.alloc_device((size_t)M * (size_t)max_exl3_k, 64);
            exl3_sx   = rt.alloc_device((size_t)M * n_blk * 4, 64);
            exl3_xhat = rt.alloc_device((size_t)M * n_blk * 4, 64);
        }
        if (exl3 && (cfg.hidden % 128 == 0) && (cfg.moe_intermediate % 128 == 0)) {
            const size_t P = (size_t)kMaxBatchedP;
            const size_t I = (size_t)cfg.moe_intermediate;
            moe_a_g   = rt.alloc_device(P * (size_t)H * 2, 64);
            moe_a_u   = rt.alloc_device(P * (size_t)H * 2, 64);
            moe_gp    = rt.alloc_device(P * I * 2, 64);
            moe_up    = rt.alloc_device(P * I * 2, 64);
            moe_a_d   = rt.alloc_device(P * I * 2, 64);
            moe_yp    = rt.alloc_device(P * (size_t)H * 2, 64);
            moe_tok   = rt.alloc_device(P * 4, 64);
            moe_pw    = rt.alloc_device(P * 4, 64);
            moe_ord   = rt.alloc_device(P * 4, 64);
            moe_pslot = rt.alloc_device(P * 4, 64);
            moe_grp   = rt.alloc_device(P * 3 * 4, 64);
            h_moe_meta = rt.alloc_host(P * 7 * 4, 64);
            auto* hm = static_cast<int32_t*>(h_moe_meta);
            h_moe_tok  = hm;
            h_moe_pw   = reinterpret_cast<float*>(hm + P);
            h_moe_ord  = hm + 2 * P;
            h_moe_slot = hm + 3 * P;
            h_moe_grp  = hm + 4 * P;
        }
        if (le == cfg.layers) logits_dev = rt.alloc_device((size_t)kMaxVerify * cfg.vocab * 4, 64);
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

        io_stream_ = std::make_unique<SafetensorsStore::H2DStream>(rt);
        SafetensorsStore::H2DStream& stream = *io_stream_;
        const std::string root = "model.language_model.";
        if (lb == 0) {
            const TensorView& emb = st.get(root + "embed_tokens.weight");
            need(emb.dtype == "BF16", "embed_tokens must be BF16");
            embed = rt.alloc_device(emb.nbytes, 64);
            stream.upload(st, emb, embed);
        }
        if (le == cfg.layers) {
            final_norm = upload_bf16_tensor(rt, st.get(root + "norm.weight"));
            if (exl3) lm_head = load_exl3_linear(rt, st, "lm_head", cfg.vocab, cfg.hidden, opt.io_threads);
            else lm_head = load_bf16_linear(rt, st, "lm_head", cfg.vocab, cfg.hidden, &stream);
        }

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
        init_expert_slab();
    }

    void hc_mix(const HcW& w, const void* x, int M) {
        rt.launch(M <= 16 ? KD128("dsv41_hc_mix_sinkhorn_x4") : KD("dsv41_hc_mix_sinkhorn_x4"),
                  (uint32_t)((M + 3) / 4), 1u, 1u, 256u, 1u, 1u,
                  x, w.fn, w.scale, w.base, hc_pre, hc_post, hc_comb,
                  kHc * cfg.hidden, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters, M);
    }

    void hc_collapse(void* out, int M) {
        rt.launch(M <= 16 ? KD128("dsv41_hc_pre") : KD("dsv41_hc_pre"),
                  (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  x_hc, hc_pre, out, cfg.hidden);
    }

    void hc_expand(const void* y, const void* residual, void* out, int M) {
        rt.launch(M <= 16 ? KD128("dsv41_hc_post") : KD("dsv41_hc_post"),
                  (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  y, residual, hc_post, hc_comb, out, cfg.hidden);
    }

    void rmsnorm(const void* x, const void* w, void* y, int rows, int N) {
        rt.launch(rows <= 16 ? KD128("dsv41_rmsnorm_bf16") : KD("dsv41_rmsnorm_bf16"),
                  (uint32_t)rows, 1u, 1u, 128u, 1u, 1u,
                  x, w, y, N, N, N, cfg.rms_norm_eps);
    }

    void swiglu(const void* g, const void* u, void* out, int rows, int I, const void* rw = nullptr, bool weighted = false) {
        rt.launch(rows <= 16 ? KD128("dsv41_swiglu") : KD("dsv41_swiglu"),
                  (uint32_t)((I + 15) / 16), (uint32_t)rows, 1u, 16u, 1u, 1u,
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

    void launch_batched_exl3_moe_wave(const void* x, int pa, int np, int w0, int ng,
                                      int b2_g, int b2_u, int b2_d) {
        const int H = cfg.hidden, I = cfg.moe_intermediate;
        const uint64_t sb = slab_slot_stride;
        auto get_dec = [&](int bits2) -> ze_kernel_handle_t {
            const int idx = exl3_bits2_index(bits2);
            ze_kernel_handle_t k = (idx >= 0) ? exk.moe_dec_slab[(size_t)idx] : nullptr;
            need(k != nullptr, "missing exl3_mul1_moe_dec_slab kernel for bits2=" + std::to_string(bits2));
            return k;
        };
        void* d_slot_w = (uint8_t*)moe_pslot + (size_t)pa * 4;
        void* d_grp_w  = (uint8_t*)moe_grp + (size_t)w0 * 3 * 4;
        rt.h2d(d_slot_w, h_moe_slot + pa, (size_t)np * 4);
        rt.h2d(d_grp_w, h_moe_grp + (size_t)w0 * 3, (size_t)ng * 3 * 4);
        void* a_g_w = (uint8_t*)moe_a_g + (size_t)pa * (size_t)H * 2;
        void* a_u_w = (uint8_t*)moe_a_u + (size_t)pa * (size_t)H * 2;
        rt.launch(exk.moe_rot_slab, (uint32_t)(H / 128), (uint32_t)np, 2u, 16u, 1u, 1u,
                  x, (uint8_t*)moe_tok + (size_t)pa * 4, d_slot_w, expert_slab, a_g_w, a_u_w,
                  sb, slab_off_g_aux, slab_off_u_aux, np, H);
        if (b2_g == b2_u) {
            rt.launch(get_dec(b2_g), (uint32_t)((I + 127) / 128), (uint32_t)ng, 2u, 512u, 1u, 1u,
                      moe_a_g, moe_a_u, expert_slab, d_grp_w, moe_gp, moe_up,
                      sb, slab_off_g_w, slab_off_g_svh, slab_off_u_w, slab_off_u_svh, I, H, 1);
        } else {
            rt.launch(get_dec(b2_g), (uint32_t)((I + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                      moe_a_g, moe_a_g, expert_slab, d_grp_w, moe_gp, moe_gp,
                      sb, slab_off_g_w, slab_off_g_svh, slab_off_g_w, slab_off_g_svh, I, H, 1);
            rt.launch(get_dec(b2_u), (uint32_t)((I + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                      moe_a_u, moe_a_u, expert_slab, d_grp_w, moe_up, moe_up,
                      sb, slab_off_u_w, slab_off_u_svh, slab_off_u_w, slab_off_u_svh, I, H, 1);
        }
        void* a_d_w = (uint8_t*)moe_a_d + (size_t)pa * (size_t)I * 2;
        rt.launch(KD128("dsv41_moe_swiglu_rot_slab"), (uint32_t)(I / 128), (uint32_t)np, 1u, 16u, 1u, 1u,
                  (uint8_t*)moe_gp + (size_t)pa * (size_t)I * 2, (uint8_t*)moe_up + (size_t)pa * (size_t)I * 2,
                  (uint8_t*)moe_pw + (size_t)pa * 4, d_slot_w, expert_slab, a_d_w,
                  sb, slab_off_d_aux, np, I, cfg.swiglu_limit, 1);
        rt.launch(get_dec(b2_d), (uint32_t)((H + 127) / 128), (uint32_t)ng, 1u, 512u, 1u, 1u,
                  moe_a_d, moe_a_d, expert_slab, d_grp_w, moe_yp, moe_yp,
                  sb, slab_off_d_w, slab_off_d_svh, slab_off_d_w, slab_off_d_svh, H, I, 1);
    }

    void sparse_mlp(int layer, const LayerW& lw, const void* x, void* out, int M) {
        launch_router(x, route_logits, M, lw);
        const int topk = cfg.experts_per_token;
        const int P = M * topk;
        std::vector<int> ids_h((size_t)P);
        std::vector<float> w_h((size_t)P);
        rt.d2h(ids_h.data(), route_ids, ids_h.size() * 4);
        rt.d2h(w_h.data(), route_w, w_h.size() * 4);
        rt.sync();
        gpu_synced_epoch = gpu_dispatch_epoch;

        // Shared expert runs on GPU while CPU plans waves & prepares any missed routed experts below.
        shared_mlp(lw, x, x4, M);

        // DeepSeek-parity fast path (EXL3, M <= kMaxPrefill): 5-launch batched slab MoE + hit-first/miss-second wave overlap!
        // Any expert group with > 16 rows in a prefill chunk is split into <= 16-row sub-groups for EXL3_DENSE_DEC_BODY.
        const bool can_batched = exl3 && P <= kMaxBatchedP && moe_a_g != nullptr &&
                                 exk.moe_rot_slab != nullptr && slab_cap_slots >= topk;
        if (can_batched) {
            struct PairRef { int e, tok, slot_k; float w; };
            std::vector<PairRef> pairs;
            pairs.reserve((size_t)P);
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < topk; ++k) {
                    const int v = ids_h[(size_t)m * (size_t)topk + (size_t)k];
                    need(v >= 0 && v < cfg.routed_experts, "router id outside expert range");
                    pairs.push_back({v, m, k, w_h[(size_t)m * (size_t)topk + (size_t)k]});
                }
            }
            // Partition unique experts into:
            //   1) hit_e: VRAM-resident (Wave 0 -> runs immediately on CCS!)
            //   2) stream_ram_e (on prefill M >= 32 when stream_slots >= 16): already clean in host_chunks ->
            //      streams through 2x8 double-buffered tail slots over BCS with ZERO D2H and ZERO VRAM thrashing!
            //   3) miss_e: cold NVMe misses (or decode RAM misses that promote into the persistent VRAM slab).
            std::vector<int> hit_e, stream_ram_e, miss_e;
            std::unordered_map<int, std::vector<PairRef>> by_e;
            by_e.reserve((size_t)P * 2);
            for (const auto& pr : pairs) by_e[pr.e].push_back(pr);
            std::vector<int> uniq;
            uniq.reserve(by_e.size());
            for (const auto& kv : by_e) uniq.push_back(kv.first);
            std::sort(uniq.begin(), uniq.end());
            const bool use_prefill_stream = (M >= 32) && (stream_slots >= 2 * kStreamBankSlots) && use_bcs;
            for (int e : uniq) {
                const uint64_t key = expert_key(layer, e, cfg.routed_experts);
                if (dev_slot_map.find(key) != dev_slot_map.end()) hit_e.push_back(e);
                else if (use_prefill_stream && host_slot_map.find(key) != host_slot_map.end()) stream_ram_e.push_back(e);
                else miss_e.push_back(e);
            }

            if ((int)(hit_e.size() + miss_e.size()) <= slab_cap_slots) {
                std::vector<int> ordered;
                ordered.reserve(uniq.size());
                ordered.insert(ordered.end(), hit_e.begin(), hit_e.end());
                ordered.insert(ordered.end(), stream_ram_e.begin(), stream_ram_e.end());
                ordered.insert(ordered.end(), miss_e.begin(), miss_e.end());

                std::vector<int> first(ordered.size() + 1, 0);
                // Map (tok, expert_id) -> pair index for deterministic ascending-expert combine order.
                std::vector<std::vector<std::pair<int, int>>> tok_pairs((size_t)M);
                int p_cur = 0;
                for (size_t ei = 0; ei < ordered.size(); ++ei) {
                    first[ei] = p_cur;
                    const int e = ordered[ei];
                    for (const auto& pr : by_e[e]) {
                        h_moe_tok[p_cur] = pr.tok;
                        h_moe_pw[p_cur] = pr.w;
                        tok_pairs[(size_t)pr.tok].push_back({e, p_cur});
                        ++p_cur;
                    }
                }
                first[ordered.size()] = p_cur;
                for (int m = 0; m < M; ++m) {
                    auto& tp = tok_pairs[(size_t)m];
                    std::sort(tp.begin(), tp.end());
                    for (int k = 0; k < topk; ++k) h_moe_ord[m * topk + k] = tp[(size_t)k].second;
                }
                rt.h2d(moe_tok, h_moe_tok, (size_t)P * 4);
                rt.h2d(moe_pw, h_moe_pw, (size_t)P * 4);
                rt.h2d(moe_ord, h_moe_ord, (size_t)P * 4);

                ++gpu_dispatch_epoch;
                std::unordered_set<uint64_t> hit_keys;
                hit_keys.reserve(hit_e.size() * 2);
                int grp_cursor = 0;
                auto run_wave_slots = [&](size_t w0, size_t w1, const std::vector<int>& wslots) {
                    if (w0 == w1) return;
                    const int n_exp = (int)(w1 - w0);
                    const int pa = first[w0], np = first[w1] - pa;
                    const int g0 = grp_cursor;
                    bool uniform = true;
                    const DevExpert& d0 = slab_slots[(size_t)wslots[0]].dev;
                    const int bg = d0.g.bits2, bu = d0.u.bits2, bd = d0.d.bits2;
                    for (int i = 0; i < n_exp; ++i) {
                        const int s = wslots[(size_t)i];
                        const DevExpert& de = slab_slots[(size_t)s].dev;
                        if (de.g.bits2 != bg || de.u.bits2 != bu || de.d.bits2 != bd) uniform = false;
                        const int a = first[w0 + (size_t)i], b = first[w0 + (size_t)i + 1];
                        for (int p = a; p < b; ++p) h_moe_slot[p] = s;
                        for (int sub = a; sub < b; sub += 16) {
                            h_moe_grp[grp_cursor * 3 + 0] = s;
                            h_moe_grp[grp_cursor * 3 + 1] = sub;
                            h_moe_grp[grp_cursor * 3 + 2] = std::min(16, b - sub);
                            ++grp_cursor;
                        }
                    }
                    const int ng = grp_cursor - g0;
                    if (uniform && exl3_bits2_index(bg) >= 0 && exk.moe_dec_slab[(size_t)exl3_bits2_index(bg)] != nullptr) {
                        launch_batched_exl3_moe_wave(x, pa, np, g0, ng, bg, bu, bd);
                    } else {
                        int gi = g0;
                        for (int i = 0; i < n_exp; ++i) {
                            const int a = first[w0 + (size_t)i], b = first[w0 + (size_t)i + 1];
                            const int sg = (b - a + 15) / 16;
                            const DevExpert& de = slab_slots[(size_t)wslots[(size_t)i]].dev;
                            launch_batched_exl3_moe_wave(x, a, b - a, gi, sg, de.g.bits2, de.u.bits2, de.d.bits2);
                            gi += sg;
                        }
                    }
                };

                // Kick off streaming wave 0 H2D on BCS BEFORE Wave 0 computes on CCS -> overlaps PCIe with VRAM hits!
                uint8_t* dev_base = static_cast<uint8_t*>(expert_slab);
                const size_t n_stream = stream_ram_e.size();
                const size_t n_swaves = (n_stream + (size_t)kStreamBankSlots - 1) / (size_t)kStreamBankSlots;
                auto queue_stream_h2d = [&](size_t sw) {
                    const int bank = (int)(sw & 1);
                    const size_t s0 = sw * (size_t)kStreamBankSlots;
                    const size_t s1 = std::min(n_stream, s0 + (size_t)kStreamBankSlots);
                    for (size_t i = s0; i < s1; ++i) {
                        const int e = stream_ram_e[i];
                        const uint64_t key = expert_key(layer, e, cfg.routed_experts);
                        const int hs = host_slot_map.at(key);
                        const HostSlot& h = host_slots[(size_t)hs];
                        const int vs = slab_cap_slots + bank * kStreamBankSlots + (int)(i - s0);
                        SlabSlot& sl = slab_slots[(size_t)vs];
                        sl.dev.g.kind = sl.dev.u.kind = sl.dev.d.kind = h.kind;
                        sl.dev.g.bits2 = h.g_bits2; sl.dev.u.bits2 = h.u_bits2; sl.dev.d.bits2 = h.d_bits2;
                        rt.h2d_bcs(dev_base + (uint64_t)vs * slab_slot_stride, host_slot_ptr(hs),
                                   (size_t)slab_slot_stride, nullptr);
                        ++stat_host_hits;
                    }
                };
                if (n_swaves > 0) {
                    finish_bcs_demote();
                    queue_stream_h2d(0);
                }

                // Wave 0: VRAM hits launch IMMEDIATELY on CCS (in parallel with streaming wave 0 H2D!).
                if (!hit_e.empty()) {
                    std::vector<int> hit_slots(hit_e.size(), -1);
                    for (size_t i = 0; i < hit_e.size(); ++i) {
                        const uint64_t key = expert_key(layer, hit_e[i], cfg.routed_experts);
                        hit_keys.insert(key);
                        const int s = dev_slot_map.at(key);
                        slab_slots[(size_t)s].tick = ++expert_tick;
                        slab_slots[(size_t)s].last_use_epoch = gpu_dispatch_epoch;
                        hit_slots[i] = s;
                        ++stat_vram_hits;
                    }
                    run_wave_slots(0, hit_e.size(), hit_slots);
                }

                // Double-buffered zero-D2H prefill streaming waves from host_chunks -> 2x8 tail slots!
                if (n_swaves > 0) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    ze_event_handle_t ev_ccs[2] = {rt.copy_event(2), rt.copy_event(3)};
                    bool ev_armed[2] = {false, false};
                    for (size_t sw = 0; sw < n_swaves; ++sw) {
                        const int bank = (int)(sw & 1);
                        const size_t s0 = sw * (size_t)kStreamBankSlots;
                        const size_t s1 = std::min(n_stream, s0 + (size_t)kStreamBankSlots);
                        rt.sync_bcs();
                        std::vector<int> sslots(s1 - s0);
                        for (size_t i = s0; i < s1; ++i) {
                            sslots[i - s0] = slab_cap_slots + bank * kStreamBankSlots + (int)(i - s0);
                        }
                        run_wave_slots(hit_e.size() + s0, hit_e.size() + s1, sslots);
                        rt.ccs_barrier_signal(ev_ccs[bank]);
                        ev_armed[bank] = true;
                        if (sw + 1 < n_swaves) {
                            const int nbank = (int)((sw + 1) & 1);
                            if (ev_armed[nbank]) {
                                rt.event_host_sync(ev_ccs[nbank]);
                                rt.event_host_reset(ev_ccs[nbank]);
                                ev_armed[nbank] = false;
                            }
                            queue_stream_h2d(sw + 1);
                        }
                    }
                    for (int b = 0; b < 2; ++b) {
                        if (ev_armed[b]) {
                            rt.event_host_sync(ev_ccs[b]);
                            rt.event_host_reset(ev_ccs[b]);
                        }
                    }
                    gpu_synced_epoch = gpu_dispatch_epoch;
                    const auto ts1 = std::chrono::steady_clock::now();
                    stat_h2d_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                }

                // Remaining cold/decode misses promote through persistent VRAM+RAM slab as usual.
                if (!miss_e.empty()) {
                    std::vector<int> miss_slots;
                    prepare_expert_batch(layer, miss_e, miss_slots, &hit_keys);
                    run_wave_slots(hit_e.size() + n_stream, ordered.size(), miss_slots);
                }

                rt.launch(KD128("dsv41_moe_combine"), (uint32_t)(cfg.hidden / 16), (uint32_t)M, 1u, 16u, 1u, 1u,
                          moe_yp, moe_ord, x4, out, cfg.hidden, topk);
                return;
            }
        }

        // General path (FP8, prefill M > 16, or tiny slab_cap_slots).
        rt.memset_zero(moe_acc, (size_t)M * cfg.hidden * 4);
        std::vector<int> unique;
        unique.reserve(ids_h.size());
        std::vector<std::vector<int>> rows_by_expert;
        if (M > 1) rows_by_expert.resize((size_t)cfg.routed_experts);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < topk; ++k) {
                const int v = ids_h[(size_t)m * (size_t)topk + (size_t)k];
                need(v >= 0 && v < cfg.routed_experts, "router id outside expert range");
                unique.push_back(v);
                if (M > 1) {
                    auto& rv = rows_by_expert[(size_t)v];
                    if (rv.empty() || rv.back() != m) rv.push_back(m);
                }
            }
        }
        std::sort(unique.begin(), unique.end());
        unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
        need(!unique.empty(), "router selected no experts");

        const size_t row_bytes = (size_t)cfg.hidden * 2;
        const size_t max_batch = (size_t)std::max(1, slab_cap_slots);
        std::vector<int> batch, slots;
        for (size_t i0 = 0; i0 < unique.size(); i0 += max_batch) {
            const size_t i1 = std::min(unique.size(), i0 + max_batch);
            batch.assign(unique.begin() + (ptrdiff_t)i0, unique.begin() + (ptrdiff_t)i1);
            ++gpu_dispatch_epoch;
            prepare_expert_batch(layer, batch, slots);
            for (size_t bi = 0; bi < batch.size(); ++bi) {
                const int e = batch[bi];
                const DevExpert& ep = slab_slots[(size_t)slots[bi]].dev;
                if (M == 1) {
                    expert_forward(ep, x, big1, 1);
                } else {
                    const auto& rv = rows_by_expert[(size_t)e];
                    const int ke = (int)rv.size();
                    if (ke == M) {
                        expert_forward(ep, x, big1, M);
                    } else if (ke == 1) {
                        const size_t off = (size_t)rv[0] * row_bytes;
                        expert_forward(ep, (const uint8_t*)x + off, x3, 1);
                        rt.d2d((uint8_t*)big1 + off, x3, row_bytes);
                    } else {
                        for (int j = 0; j < ke; ++j) {
                            rt.d2d((uint8_t*)x1 + (size_t)j * row_bytes,
                                   (const uint8_t*)x + (size_t)rv[(size_t)j] * row_bytes, row_bytes);
                        }
                        expert_forward(ep, x1, x3, ke);
                        for (int j = 0; j < ke; ++j) {
                            rt.d2d((uint8_t*)big1 + (size_t)rv[(size_t)j] * row_bytes,
                                   (const uint8_t*)x3 + (size_t)j * row_bytes, row_bytes);
                        }
                    }
                }
                rt.launch(KG("glm5_moe_acc_expert_bf16"), (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                          moe_acc, big1, route_ids, route_w, e, topk, cfg.hidden);
            }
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
        rt.launch(M <= 16 ? KG128("glm5_kda_conv_silu_bf16") : KG("glm5_kda_conv_silu_bf16"),
                  (uint32_t)((C + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  big1, stt.conv_ring, lw.kda.conv, big2, big3, positions, C, C);
        rt.launch(M <= 16 ? KG128("glm5_kda_conv_commit_bf16") : KG("glm5_kda_conv_commit_bf16"),
                  (uint32_t)((C + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                  big3, stt.conv_ring, C, M, pos);

        // qkv_conv must survive while f/g projections reuse other big buffers. Copy it to x4-sized scratch;
        // x4 is [M,H] only and too small, so use big1 (the raw input is no longer needed after conv).
        rt.d2d(big1, big2, (size_t)M * C * 2);

        launch_linear(lw.kda.f_a, x, big2, M);
        launch_linear(lw.kda.f_b, big2, big3, M);  // a_in [M,qd]
        // x2/x3 are [M,H]; b is tiny but the linear output stride is exact and independent.
        launch_linear(lw.kda.b, x, x2, M);
        rt.launch(M <= 16 ? KG128("glm5_kda_step_f32") : KG("glm5_kda_step_f32"),
                  (uint32_t)cfg.linear_num_heads, 16u, 1u, 128u, 1u, 1u,
                  big1, big3, x2, lw.kda.a_log, lw.kda.dt_bias, stt.state, big2,
                  M, cfg.linear_num_heads, cfg.linear_lower_bound, 1, 1);

        launch_linear(lw.kda.g_a, x, x2, M);
        launch_linear(lw.kda.g_b, x2, big3, M);    // gate [M,qd]
        rt.launch(M <= 16 ? KG128("glm5_kda_norm_gate_bf16") : KG("glm5_kda_norm_gate_bf16"),
                  (uint32_t)cfg.linear_num_heads, (uint32_t)M, 1u, 16u, 1u, 1u,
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
        // score rows use stride Tc, tiled in 64-row strips so ix_score stays compact even at 1M context.
        if (Tc > 0) {
            const int iw = cfg.index_heads * cfg.index_head_dim;
            for (int r0 = 0; r0 < M; r0 += 64) {
                const int rows = std::min(64, M - r0);
                need((size_t)rows * (size_t)Tc <= ix_score_elems, "indexer score scratch overflow");
                const int c_row = causal + r0;
                rt.launch(KD("dsv41_indexer_score"), (uint32_t)((Tc + 15) / 16), (uint32_t)rows, 1u, 32u, 1u, 1u,
                          (const uint8_t*)big2 + (size_t)r0 * (size_t)iw * 2, stt.ix_keys,
                          (const uint8_t*)x2 + (size_t)r0 * (size_t)cfg.index_heads * 2,
                          ix_score, Tc, Tc, c_row, cfg.index_kpool, Tc, wscale);
                rt.launch(KD("dsv41_topk_sorted"), (uint32_t)rows, 1u, 1u, 256u, 1u, 1u,
                          ix_score, ix_score, (uint8_t*)topk_groups + (size_t)r0 * (size_t)kg * 4,
                          Tc, Tc, kg, kg, 0, 0, Tc, 1, c_row, cfg.index_kpool);
            }
        } else {
            std::vector<int> none((size_t)M * kg, -1);
            rt.h2d(topk_groups, none.data(), none.size() * 4);
            rt.sync();
        }
        rt.launch(KG("glm5_index_expand4_bf16"), (uint32_t)M, 1u, 1u, 256u, 1u, 1u,
                  topk_groups, topk_phys, M, kg, pos);

        // MLA algebraic latent attention. qback turns per-head 256-dim q_nope into a 512-dim latent-space
        // query using the k half of kv_b; the sparse kernel then treats latent rows as both K and V exactly.
        rt.launch(M <= 16 ? KG128("glm5_mla_qback_bf16") : KG("glm5_mla_qback_bf16"),
                  2u, (uint32_t)Hh, (uint32_t)M, 256u, 1u, 1u,
                  big1, lw.sparse.kv_b, big3, Hh);
        const int nc = kg * cfg.index_kpool + cfg.index_kpool - 1;
        const float scale = 1.0f / std::sqrt((float)cfg.qk_head_dim);
        rt.launch(rt.get_kernel(mod_ds128, "dsv41_sparse_attn"), (uint32_t)((Hh + 15) / 16), (uint32_t)M, 1u,
                  256u, 1u, 1u, big3, stt.kv, stt.kv, sink_neg, topk_phys, topk_phys,
                  big1, Hh, opt.max_seq_len, 0, nc, scale);
        rt.launch(M <= 16 ? KG128("glm5_mla_vproj_bf16") : KG("glm5_mla_vproj_bf16"),
                  1u, (uint32_t)Hh, (uint32_t)M, 256u, 1u, 1u,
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
        if (!all_logits) {
            // Prefill/decode only needs the final row's logits — skip running lm_head on the other M-1 rows!
            const uint8_t* x_hc_last = static_cast<const uint8_t*>(x_hc) + (size_t)(M - 1) * kHc * (size_t)cfg.hidden * 2;
            rt.launch(KG128("glm5_hc_mean_bf16"), (uint32_t)((cfg.hidden + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                      x_hc_last, x1, cfg.hidden, kHc);
            rmsnorm(x1, final_norm, x2, 1, cfg.hidden);
            launch_linear(lm_head, x2, logits_dev, 1, true);
            std::vector<float> host((size_t)cfg.vocab);
            rt.d2h(host.data(), logits_dev, host.size() * 4);
            rt.sync();
            if (logits) *logits = host;
            int best = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < cfg.vocab; ++i) {
                if (host[(size_t)i] > bv) { bv = host[(size_t)i]; best = i; }
            }
            return best;
        }
        need(M <= kMaxVerify, "all_logits requires M <= kMaxVerify");
        rt.launch(KG("glm5_hc_mean_bf16"), (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
                  x_hc, x1, cfg.hidden, kHc);
        rmsnorm(x1, final_norm, x2, M, cfg.hidden);
        launch_linear(lm_head, x2, logits_dev, M, true);
        std::vector<float> host((size_t)M * (size_t)cfg.vocab);
        rt.d2h(host.data(), logits_dev, host.size() * 4);
        rt.sync();
        if (logits) {
            logits->resize(host.size());
            std::memcpy(logits->data(), host.data(), host.size() * 4);
        }
        const float* last = host.data() + ((size_t)M - 1) * (size_t)cfg.vocab;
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
        need(M >= 1 && M <= kMaxPrefill, "glm5_next forward rows must be 1.." + std::to_string(kMaxPrefill));
        need(start_pos >= 0 && start_pos + M <= opt.max_seq_len, "forward outside max_seq");
        if (lb == 0) {
            rt.h2d(ids, tokens.data(), tokens.size() * 4);
            rt.sync();
            rt.launch(KD("dsv41_embed_expand"), (uint32_t)((cfg.hidden + 255) / 256), (uint32_t)M, 1u, 256u, 1u, 1u,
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
    return "experts device=" + std::to_string(impl_->dev_slot_map.size()) +
           "/" + std::to_string(impl_->slab_cap_slots) +
           " host=" + std::to_string(impl_->host_slot_map.size()) +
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
    reset();
    int pos = 0;
    int tok = -1;
    const int step = (chunk <= 0) ? Glm5NextModel::kMaxPrefill : std::min(chunk, Glm5NextModel::kMaxPrefill);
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
