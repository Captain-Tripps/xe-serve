// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1-Flash text engine (model_type deepseek_v41 / deepseek_v41_text).
//
// A port of the official inference/model.py forward pass onto kernels/deepseek_v41_ops.cl:
//   embed -> 4 mHC copies -> 40 x [Engram?] [mHC pre -> CSA2 attention -> mHC post] [mHC pre -> MoE -> mHC post]
//   -> mHC collapse -> RMSNorm -> fp32 head.
// Same semantics as the reference, including its limits: a prompt is prefilled in ONE call from position 0, and
// every later call is a decode step of one token. Batch 1. Vision and the DSpark draft head are not ported.
//
// Weights: the released schema (FP8 e4m3 dense + 32x32 ue8m0 scales, MXFP4 experts packed in I8 with ue8m0 per 32,
// FP8 Engram rows), plus the `engram.*` hash metadata tensors. Two opt-in compressed forms are accepted: XeBit3
// (xebit3_g16_v1) routed experts and LM4 Engram tables. docs/DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md is the contract
// for every tensor and file. Anything else fails closed. DeepseekV41Model::validate() runs every check without a GPU.
//
// Routed experts live in a VRAM slot pool (global LRU over layer * E + expert). When the pool cannot hold every
// expert, misses come from a pinned host tier (LRU of whole experts) and then from the checkpoint (pread, O_DIRECT
// where possible). A layer whose routed experts exceed the pool runs in waves of at most `slots` experts.
#include "deepseek_v41_engram.hpp"
#include "l0_runtime.hpp"
#include "qwen4_exl3.hpp"
#include "qwen4_moe_tiers.hpp"
#include "safetensors.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct DeepseekV41Config {
    int vocab = 0, H = 0, inter = 0, n_layers = 0, n_heads = 0, head_dim = 0, rope_dim = 0;
    int q_lora = 0, o_lora = 0, o_groups = 0;
    float swiglu_limit = 0.0f, norm_eps = 0.0f;
    double rope_theta = 0, compress_rope_theta = 0, rope_factor = 1;
    int orig_seq = 0, beta_fast = 0, beta_slow = 0;
    int E = 0, top_k = 0;
    bool norm_topk = true;
    float route_scale = 1.0f;
    int window = 0;
    std::vector<int> compress_ratios, kv_src, idx_src;
    int idx_heads = 0, idx_dim = 0, idx_topk = 0, cand_src = -1, cand_blocks = 0, cand_bs = 0;
    int hc = 0, sinkhorn = 0;
    float hc_eps = 0.0f;
    std::vector<int> engram_layers;
    std::vector<int64_t> engram_rows;
    int engram_max_ngram = 0, engram_heads = 0, engram_dim = 0;
    int eos = 1, bos = 0;
    // routed experts: "fp4" (native MXFP4), "xebit3_g16_v1", or "exl3_mul1" (native zero-conversion EXL3 mul1)
    std::string expert_dtype = "fp4";
    bool is_exl3 = false;
    uint64_t had_seed = 0;
    std::vector<std::pair<int, std::string>> had_sign_sha;   // (K, sha256 hex)

    static DeepseekV41Config from_file(const std::string& config_json);
    bool is_kv_src(int l) const;
    bool is_idx_src(int l) const;
    int engram_index(int l) const;
};

struct DeepseekV41Options {
    std::string kernel_dir = "kernels";
    int device = 0;                       // used only when the model creates its own runtime
    int max_seq_len = 4096;
    int expert_vram_slots = -1;           // -1 = every routed expert resident if it fits, else auto from free VRAM
    int expert_host_slots = -1;           // host tier size in experts; -1 = auto (0 when every expert is resident)
    std::vector<std::string> engram_dirs; // extra directories searched for Engram tables (FP8 safetensors, LM4 .bin)
    DsEngramFormat engram_format = DsEngramFormat::Auto;   // Auto: the only format found per layer
    size_t engram_cache_rows = 1u << 20;
    int io_threads = 8;
    uint64_t vram_reserve_bytes = 2ull << 30;   // VRAM left free when sizing the expert pool automatically
    bool capture_taps = false;            // tests: per-layer residual taps + layer 0-2 sub-block taps (adds syncs)
    int layer_begin = 0, layer_end = -1;  // pipeline stage: layers [begin, end); -1 = num_hidden_layers
    uint64_t expert_host_bytes = 0;       // host tier budget when expert_host_slots == -1 (0 = 2x VRAM slots, >= 64)
};

// What crosses a pipeline stage boundary (host copies): the residual stream and pre-mix of the last finished layer,
// plus the shared attention state of the newest compressed-KV / index-key / top-k / candidate sources.
struct DsStageState {
    int start_pos = 0;
    std::vector<uint16_t> h;      // [S, hc * H] bf16
    std::vector<float> pm;        // [S, hc] fp32
    int cmp_owner = -1, cmp_ratio = 0, cmp_from = 0, cmp_to = 0;
    std::vector<uint16_t> cmp_kv; // rows [cmp_from, cmp_to) x head_dim
    int idx_owner = -1, idx_ratio = 0, idx_from = 0, idx_to = 0;
    std::vector<uint16_t> idx_k;  // rows [idx_from, idx_to) x index_head_dim
    int nc = 0;
    std::vector<int32_t> topk;    // [S, nc]
    int keep_tc = 0;
    std::vector<uint8_t> keep;    // [S, keep_tc]
};

class DeepseekV41Model {
public:
    DeepseekV41Model(const std::string& model_dir, const DeepseekV41Options& opt);    // owns a runtime on opt.device
    DeepseekV41Model(L0Runtime& rt, const std::string& model_dir, const DeepseekV41Options& opt);
    // Every fail-closed check of the loader (config, tensor names / dtypes / shapes, expert format, Hadamard sign
    // hashes, Engram hash metadata, Engram tables incl. LM4 headers and a decode of the first and last row), with no
    // GPU and no device allocation. Returns a report; throws std::runtime_error on the first violation.
    static std::string validate(const std::string& model_dir, const DeepseekV41Options& opt);
    ~DeepseekV41Model();
    DeepseekV41Model(const DeepseekV41Model&) = delete;
    DeepseekV41Model& operator=(const DeepseekV41Model&) = delete;

    // start_pos == 0: prefill the whole prompt. start_pos > 0: exactly one token. logits: fp32 [vocab] of the last
    // position (optional). Returns the greedy token.
    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits);
    // One pipeline stage of the same call. The first stage embeds the tokens; a later stage reads io (written by the
    // previous stage). A stage that is not the last writes io and returns -1; the last one returns the greedy token.
    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, DsStageState* io, std::vector<float>* logits);
    int layer_begin() const { return lb_; }
    int layer_end() const { return le_; }
    void reset();

    const DeepseekV41Config& config() const { return cfg_; }
    int max_seq_len() const { return opt_.max_seq_len; }
    std::vector<float> layer_tap(int layer) const { return taps_.at((size_t)layer); }
    // Prefill sub-block taps of layers 0-2 (capture_taps): "layer<l>.attn.in_last" / "attn.out_last" / "ffn.in_last" /
    // "ffn.out_last" (last row, fp32) and "layer<l>.gate.idx_last" (router ids as floats).
    const std::unordered_map<std::string, std::vector<float>>& debug_taps() const { return dbg_; }
    // Runs layer l's MoE alone on bf16 rows [n, H]; returns bf16 rows widened to fp32 (op-level parity tests).
    std::vector<float> debug_moe(int l, const std::vector<uint16_t>& rows);
    // Runs layer l's attention alone as a prefill of bf16 rows [n, H] (overwrites that layer's caches; call reset()
    // before reusing the model). Taps "dbg.attn.<proj>.{in,out}_last" for wq_a, q_norm, wq_b, wkv, kv_norm, wo_b.
    std::vector<float> debug_attention(int l, const std::vector<uint16_t>& rows);
    // Fetches and decodes table rows of engram layer li (FP8 or LM4) on the GPU; bf16 [n, 256] widened to fp32.
    std::vector<float> debug_engram_rows(int li, const std::vector<int64_t>& rows);
    std::string describe() const;
    std::string tier_stats() const;

private:
    struct Fp8Lin { void* w = nullptr; void* s = nullptr; int N = 0, K = 0; };
    struct Exl3Lin { void* w_pack = nullptr; void* suh = nullptr; void* svh = nullptr; int N = 0, K = 0, bits2 = 0; };
    struct DsLin {
        enum class Kind { None, Fp8, Exl3, Bf16 } kind = Kind::None;
        Fp8Lin fp8;
        Exl3Lin exl3;
        void* bf16 = nullptr;
        int N = 0, K = 0;
    };
    struct Exl3ExpertMeta {
        std::array<int, 3> bits2{};     // w1, w3, w2
        std::array<size_t, 9> off{};    // (w_pack, suh, svh) x (w1, w3, w2)
        size_t total_bytes = 0;
    };
    struct Layer {
        int ratio = 0;
        bool kv_src = false, idx_src = false, owns_k = false, cand_src = false, uses_cand = false;
        int engram = -1;
        void* attn_norm = nullptr; void* ffn_norm = nullptr;
        void* hc_attn_fn = nullptr; void* hc_attn_scale = nullptr; void* hc_attn_base = nullptr;
        void* hc_ffn_fn = nullptr; void* hc_ffn_scale = nullptr; void* hc_ffn_base = nullptr;
        DsLin wq_a, wq_b, wkv, wo_a, wo_b;
        std::vector<Exl3Lin> wo_a_slices;   // EXL3 checkpoints store wo_a as o_groups slices
        void* q_norm = nullptr; void* kv_norm = nullptr; void* sink = nullptr;
        // compressor
        DsLin c_wkv, c_wgate; void* c_norm = nullptr;
        // indexer
        DsLin i_wq_b; void* i_wproj = nullptr; void* i_wk = nullptr; void* i_knorm = nullptr;
        // moe
        void* gate_w = nullptr; void* gate_b = nullptr;
        DsLin sw1, sw2, sw3;
        // engram
        DsLin e_wkv; void* e_wqk = nullptr;
        // caches
        void* win_kv = nullptr;          // [window, 512] bf16 ring
        void* cmp_kv = nullptr;          // kv source: [max_seq / ratio, 512] bf16
        void* idx_k = nullptr;           // index-key owner: [max_seq / ratio, 128] bf16
        void* c_state_kv = nullptr;      // ratio > 1: [ratio, 512] fp32
        void* c_state_sc = nullptr;
        // expert checkpoint tensors, part order of ExpertLayout (nullptr = optional part absent)
        std::vector<std::vector<const TensorView*>> experts;
        std::vector<Exl3ExpertMeta> exl3_meta;
    };

    struct SharedAttn {   // newest source of each shared attention input (layers run in order)
        void* cmp_kv = nullptr; int cmp_owner = -1, cmp_ratio = 0;
        void* idx_k = nullptr;  int idx_owner = -1, idx_ratio = 0;
        void* topk = nullptr;   int nc = 0;
        void* keep = nullptr;   int keep_tc = 0;
    };
    SharedAttn sh_;
    // keys are owner layer * 2 + kind (0 = compressed KV, 1 = index keys)
    std::unordered_map<int, int> exported_;     // cache rows already sent to the next stage
    std::unordered_map<int, void*> mirror_;     // local copy of a cache owned by a layer of an earlier stage
    int lb_ = 0, le_ = 0;
    void export_shared(DsStageState& io, int S);
    void import_shared(const DsStageState& io, int S);

    struct DryRun {};
    DeepseekV41Model(DryRun, const std::string& model_dir, const DeepseekV41Options& opt);   // validate()
    bool dry_ = false;
    std::string report_;
    std::unique_ptr<L0Runtime> own_rt_;
    L0Runtime* rt_ = nullptr;
    DeepseekV41Options opt_;
    DeepseekV41Config cfg_;
    SafetensorsStore st_;
    std::vector<std::unique_ptr<SafetensorsStore>> extra_st_;
    ze_module_handle_t mod_ = nullptr;
    ze_module_handle_t mod_exl3_ = nullptr;
    ze_module_handle_t mod_exl3_128_ = nullptr;
    ze_kernel_handle_t k_exl3_in_f16_ = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_dec_{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_pre_f16_{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_lmhead_dec_{};
    std::unordered_map<std::string, ze_kernel_handle_t> k_;
    std::vector<Layer> L_;
    void* embed_ = nullptr; void* head_ = nullptr; Exl3Lin head_exl3_; void* final_norm_ = nullptr;
    void* rope_main_ = nullptr; void* rope_cmp_ = nullptr;   // cos/sin tables [max_seq, rd/2, 2]

    // experts
    // Expert slot layout. MXFP4 parts: w1.weight w1.scale w3.weight w3.scale w2.weight w2.scale.
    // XeBit3 parts: (q_pack u_pack d_row bias_corr) for w1, w3, w2 (bias_corr optional, all or none).
    // EXL3 mul1 parts: (trellis suh svh) for w1, w3, w2 (repacked to w_pack in host/VRAM slots).
    bool x3_ = false, x3_bc_ = false, exl3_ = false;
    std::vector<std::string> part_names_;
    std::vector<size_t> part_off_;
    size_t slot_bytes_ = 0;
    void* signs_H_ = nullptr; void* signs_I_ = nullptr;   // XeBit3 Hadamard signs (int8) for K = H and K = inter
    int vram_slots_ = 0;
    void* slab_ = nullptr;
    std::unique_ptr<MoeHostTier> vram_idx_, host_idx_;
    std::vector<uint8_t*> host_chunks_;
    int host_slots_ = 0;
    std::unique_ptr<MoePreadPool> pool_;
    std::vector<int> shard_fd_buf_, shard_fd_dir_;
    uint64_t epoch_ = 0;
    struct TierCounters {
        uint64_t vram_hit = 0, host_hit = 0, ckpt_read = 0, ckpt_bytes = 0, waves = 0;
        double nvme_ms = 0.0, repack_ms = 0.0, h2d_ms = 0.0;
    } tc_;

    // engram
    DsEngramHash ehash_;
    std::unique_ptr<DsEngramStore> estore_;

    // per-call state
    std::unordered_map<std::string, std::pair<void*, size_t>> scratch_;
    std::vector<std::vector<float>> taps_;
    std::unordered_map<std::string, std::vector<float>> dbg_;
    void* engram_rows(int li, const std::vector<int64_t>& rows);
    void dbg_row(const std::string& key, const void* x, int row, int n);
    bool dbg_attn_ = false;
    int pos_ = 0;   // next position

    void init(const std::string& model_dir);
    void finish_report();
    std::string model_dir_;
    std::vector<void*> e_cent_;   // per engram layer: 16 fp32 LM4 centroids on the device (nullptr for FP8)
    void load_weights();
    void load_expert(Layer& y, int l, int e);
    std::vector<std::pair<void*, size_t>> dev_owned_;
    void* dev_alloc(size_t bytes, size_t align);
    void* dalloc(size_t bytes);                       // device allocation helpers that are no-ops in validate()
    void dzero(void* p, size_t bytes);
    void dh2d(void* d, const void* h, size_t bytes);
    void dsync();
    void setup_experts();
    void build_rope_tables();
    ze_kernel_handle_t K(const char* name);
    void* buf(const std::string& name, size_t bytes);
    void* upload(const TensorView& tv);
    void* upload_tensor(const std::string& name, const std::string& dtype, std::vector<int64_t> shape);
    void* upload_tensor_bf16_or_f16(const std::string& name, std::vector<int64_t> shape);
    void* upload_tensor_f32_or_f16(const std::string& name, std::vector<int64_t> shape);
    Fp8Lin fp8(const std::string& prefix, int N, int K);
    Exl3Lin load_exl3(const std::string& prefix, int N, int K);
    DsLin load_dense_lin(const std::string& prefix, int N, int K, bool allow_bf16_or_f16 = false);
    void load_exl3_kernels();

    // ops
    void act_quant(void* x, void* q, void* s, int M, int K);
    void act_qdq(void* x, int M, int K);
    void fp8_linear(const void* xq, const void* xs, const Fp8Lin& w, void* y, int M, int x_stride, int group_n, int y_stride);
    void fp8_linear_bf16in(const void* x, const Fp8Lin& w, void* y, int M);   // act_quant + fp8_linear
    void exl3_linear_raw(const void* x, void* w_pack, void* suh, void* svh, void* y, int M, int N, int K, int bits2, bool out_f32 = false);
    void ds_linear_bf16in(const void* x, const DsLin& w, void* y, int M, bool out_f32 = false);
    void bf16_linear(const void* x, const void* w, void* y, int M, int N, int K, bool out_f32);
    void rmsnorm(const void* x, const void* w, void* y, int rows, int N);
    void rope(void* x, const void* table, int n_rows, int row_stride, int rows_per_tok, int pos0, int pos_step, bool inverse);

    void attention(int l, const void* x, void* out, int S, int start_pos, void* idx_win, int nw);
    void moe(int l, const void* x, void* out, int S);
    void engram(int li, void* h, int S, const std::vector<int64_t>& rows);
    void ensure_resident(int l, const std::vector<int>& experts, std::vector<int>& slots);
};


// ---------------------------------------------------------------------------------------------------------------
// Pipeline parallelism over any number of GPUs (--pp N | auto, --devices). No card count or VRAM size is assumed:
// every device's usable VRAM is read from its runtime (total, or --vram-cap, minus vram_reserve_bytes), and the
// layers are cut into contiguous stages weighted by that capacity. Embed weights count against stage 0 and final
// norm + head against the last stage. Each stage then sizes its own routed-expert pool: every expert resident when
// the stage fits, else a VRAM LRU pool with a pinned host tier (shared out of the host budget) and checkpoint reads.

struct DsPipelinePlanInput {
    std::vector<uint64_t> layer_bytes;   // per layer, all weights incl. routed experts, plus its caches
    std::vector<uint64_t> layer_dense;   // per layer, everything except routed experts, plus its caches
    std::vector<uint64_t> device_cap;    // usable VRAM per candidate device, in device order
    uint64_t first_extra = 0;            // embed (stage 0)
    uint64_t last_extra = 0;             // final norm + head (last stage)
};
struct DsPipelinePlan {
    int stages = 0;
    std::vector<int> begin, end;         // layer range of each stage
    std::vector<uint64_t> need, cap;     // bytes for full residency vs usable bytes, per stage
    std::vector<bool> resident;          // stage holds every routed expert in VRAM
};
// pp > 0: exactly pp stages on the first pp devices. pp == 0 (auto): the fewest leading devices whose combined
// capacity holds everything resident, else every device. Throws when a stage cannot hold its dense weights.
DsPipelinePlan ds_plan_pipeline(const DsPipelinePlanInput& in, int pp);

struct DeepseekV41PipelineOptions {
    std::vector<int> devices;            // candidate device indices (empty = every visible device)
    int pp = 1;                          // stages; 0 = auto
    bool force_spirv = false;
    uint64_t host_budget_bytes = 0;      // pinned host RAM for all expert host tiers; 0 = auto from MemAvailable
    DeepseekV41Options model;            // per-stage options (layer range and host bytes are set per stage)
};

class DeepseekV41Pipeline {
public:
    DeepseekV41Pipeline(const std::string& model_dir, const DeepseekV41PipelineOptions& opt);
    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits);
    void reset();
    const DeepseekV41Config& config() const { return stages_.front()->config(); }
    int max_seq_len() const { return stages_.front()->max_seq_len(); }
    int num_stages() const { return (int)stages_.size(); }
    DeepseekV41Model& stage(int i) { return *stages_.at((size_t)i); }
    const DsPipelinePlan& plan() const { return plan_; }
    std::string describe() const;
    std::string tier_stats() const;

private:
    std::vector<std::unique_ptr<L0Runtime>> rts_;
    std::vector<std::unique_ptr<DeepseekV41Model>> stages_;
    std::vector<int> stage_dev_;
    DsPipelinePlan plan_;
    DsStageState io_;
};

uint64_t ds_host_mem_available_bytes();   // /proc/meminfo MemAvailable

} // namespace xe2
