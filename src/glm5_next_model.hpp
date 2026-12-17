// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GLM-5.3-Flash text configuration and fail-closed checkpoint contract
// (model_type glm5_next / glm5_next_text).
//
// This header is deliberately free of Level-Zero types so the checkpoint contract is
// testable in the CPU-only suites. The execution engine consumes this validated
// geometry; malformed or unsupported variants must fail here, before any weight byte
// is interpreted.

#include "dsv41_ep.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class Glm5QuantKind { None, Fp8Block128, Exl3Mul1 };

struct Glm5NextConfig {
    int vocab = 0;
    int hidden = 0;
    int dense_intermediate = 0;
    int moe_intermediate = 0;
    int layers = 0;
    int attention_heads = 0;
    int key_value_heads = 0;
    int q_lora_rank = 0;
    int kv_lora_rank = 0;
    int qk_head_dim = 0;
    int qk_nope_head_dim = 0;
    int qk_rope_head_dim = 0;
    int v_head_dim = 0;
    bool mla_use_nope = false;

    // Per-layer schedules. `layer_types` uses the released checkpoint spelling
    // (`deepseek_sparse_attention`); HF normalizes the same kind to
    // `indexed_attention` internally.
    std::vector<std::string> layer_types;
    std::vector<std::string> mlp_layer_types;
    std::vector<std::string> indexer_types;
    std::vector<int> kda_layers;
    std::vector<int> full_attention_layers;

    // Kimi-delta linear attention (KDA).
    int linear_num_heads = 0;
    int linear_head_dim = 0;
    int linear_conv_kernel = 0;
    float linear_lower_bound = 0.0f;

    // DeepSeek sparse attention lightning indexer.
    int index_heads = 0;
    int index_head_dim = 0;
    int index_topk = 0;
    int index_kpool = 0;
    bool index_kpool_compress = false;
    bool index_kpool_always_select_tail = false;
    bool index_share_for_mtp_iteration = false;
    bool indexer_rope_interleave = false;

    // MoE router.
    int first_k_dense_replace = 0;
    int shared_experts = 0;
    int routed_experts = 0;
    int experts_per_token = 0;
    int n_group = 0;
    int topk_group = 0;
    bool norm_topk_prob = false;
    float routed_scaling_factor = 0.0f;
    float swiglu_limit = 0.0f;
    std::string scoring_func;
    std::string topk_method;
    std::string hidden_act;

    // Manifold-constrained Hyper-Connections.
    bool mhc = false;
    int hc_mult = 0;
    int hc_sinkhorn_iters = 0;
    float hc_eps = 0.0f;

    float rms_norm_eps = 0.0f;
    int max_position_embeddings = 0;
    int num_nextn_predict_layers = 0;
    std::vector<int> eos_token_ids;

    Glm5QuantKind quant = Glm5QuantKind::None;
    std::string quant_method;
    std::string exl3_codebook;
    double exl3_avg_bits = 0.0;
    int exl3_head_bits = 0;
    std::string fp8_fmt;
    int fp8_block_m = 0;
    int fp8_block_n = 0;

    static Glm5NextConfig from_file(const std::string& config_json);
    static Glm5NextConfig from_json_text(const std::string& json_text);

    bool is_linear_attention(int layer) const;
    bool is_sparse_attention(int layer) const;
    bool is_dense_mlp(int layer) const;
    bool is_sparse_mlp(int layer) const;
    bool is_full_indexer(int layer) const;
    bool has_mtp() const { return num_nextn_predict_layers > 0; }
    int linear_qkv_dim() const { return linear_num_heads * linear_head_dim; }
    void validate() const;
};

struct Glm5TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t nbytes = 0;
};

struct Glm5SchemaReport {
    size_t required_tensors = 0;
    size_t quantized_linears = 0;
    size_t bf16_linears = 0;
    uint64_t required_bytes = 0;
    bool has_mtp_weights = false;
    bool fused_kda_layout = false;
};

// Validates every required text-model tensor name, shape and storage dtype without
// touching tensor payload bytes. Extra tensors (notably model.visual.* in the
// multimodal checkpoint) are ignored by this text contract. Any missing or
// malformed required tensor throws.
Glm5SchemaReport glm5_validate_text_schema(const Glm5NextConfig& cfg, const std::vector<Glm5TensorInfo>& tensors);

// Validates an optional official NextN (layer `cfg.layers`) sidecar for a checkpoint whose config and tensors
// stripped the draft block (num_nextn_predict_layers == 0, as in the community EXL3 repacks; zai-org/GLM-5.3-Flash
// ships it as FP8 + BF16). `tensors` may be the whole official checkpoint or an extract of layer N: tensors
// outside layer N are ignored, every layer-N tensor the draft block needs must be present with the exact dtype
// and shape. Fails closed when the config already carries MTP weights (two sources would be ambiguous) or when
// the sidecar has no layer-N tensors.
Glm5SchemaReport glm5_validate_mtp_sidecar(const Glm5NextConfig& cfg, const std::vector<Glm5TensorInfo>& tensors);

struct Glm5MemoryEstimate {
    uint64_t embedding_bytes = 0;
    uint64_t dense_attention_bytes = 0;
    uint64_t sparse_attention_bytes = 0;
    uint64_t dense_mlp_bytes = 0;
    uint64_t shared_expert_bytes = 0;
    uint64_t routed_expert_bytes = 0;
    uint64_t router_bytes = 0;
    uint64_t hyper_connection_bytes = 0;
    uint64_t norm_bytes = 0;
    uint64_t indexer_bytes = 0;
    uint64_t lm_head_bytes = 0;
    uint64_t total_bytes = 0;
};

// First-order BF16 parameter footprint derived from the validated geometry. This is
// an architecture estimator for fit planning, not a substitute for the checkpoint
// census: quantized checkpoints override individual linear storage costs.
Glm5MemoryEstimate glm5_estimate_bf16_memory(const Glm5NextConfig& cfg);

// Pure expert parallelism (--ep 2, GLM-5.3-Flash): routed experts are interleaved by expert id
// (`expert_id % ep_size == ep_rank`), so each of the two ranks owns exactly half of the 288 experts per sparse MoE
// layer (144) while embeddings, KDA/MLA attention, the dense MLP prefix, shared experts, mHC and norms stay
// replicated. The expert host-tier budget splits evenly across ranks with zero duplication.
inline int glm5_ep_local_experts(int routed_experts, int rank, int ep_size) {
    return dsv41_ep_local_count(routed_experts, rank, ep_size);
}
inline int glm5_ep_stage_experts(int sparse_layers, int routed_experts, int rank, int ep_size) {
    if (sparse_layers < 0) throw std::runtime_error("Fail-closed: glm5_next sparse layer count must be non-negative");
    return sparse_layers * dsv41_ep_local_count(routed_experts, rank, ep_size);
}
inline uint64_t glm5_ep_host_budget_per_rank(uint64_t total_host_bytes, int ep_size) {
    if (ep_size < 1) throw std::runtime_error("Fail-closed: glm5_next ep_size must be >= 1");
    return total_host_bytes / (uint64_t)ep_size;
}
// EP2 host RAM balance: rank 0 holds lm_head (+ layer-N NextN MTP when enabled), leaving fewer VRAM
// expert slots than rank 1. Skewing host RAM toward rank 0 equalizes VRAM+RAM coverage across ranks
// while keeping the sum exact.
inline uint64_t glm5_ep2_host_budget_for_rank(uint64_t total_host_bytes, int rank, bool rank0_has_mtp) {
    if (rank != 0 && rank != 1) throw std::runtime_error("Fail-closed: glm5_next EP2 rank must be 0 or 1");
    const uint64_t r0 = (total_host_bytes * (rank0_has_mtp ? 535ull : 512ull)) / 1000ull;
    return rank == 0 ? r0 : (total_host_bytes - r0);
}
// --ep wins over XE_GLM5_EP (GLM-5.3's own alias), which wins over XE_DSV41_EP; only 1 and 2 are accepted.
inline int glm5_ep_parse_flag(const std::string& flag, const char* glm5_env, const char* dsv41_env) {
    if (!flag.empty()) return dsv41_ep_parse_value(flag, "--ep");
    if (glm5_env && *glm5_env) return dsv41_ep_parse_value(std::string(glm5_env), "XE_GLM5_EP");
    if (dsv41_env && *dsv41_env) return dsv41_ep_parse_value(std::string(dsv41_env), "XE_DSV41_EP");
    return 1;
}

// CPU reference oracle used by the GPU-free suites. The functions mirror the rounding-independent
// fp32 math of the Xe2 kernels; every input/output vector is fp32 and row-major.

// Layer-N NextN draft block, CPU references (fp32; the Xe2 path rounds to BF16 between stages).
// Input stage for position p: out[H] = eh_proj[H,2H] @ concat(rmsnorm(emb) * enorm_w, rmsnorm(h) * hnorm_w), where
// emb is the embedding of the token that FOLLOWS position p and h the backbone's collapsed pre-norm hidden state of p.
// rmsnorm(x) = x * rsqrt(mean(x^2) + eps); the weight multiplies afterwards, exactly as the dsv41 rmsnorm kernel.
void glm5_mtp_input_reference(const float* emb, const float* h, const float* enorm_w, const float* hnorm_w,
                              const float* eh_proj, int H, float eps, float* out);
// Head: logits[V] = lm_head[V,H] @ (rmsnorm(x) * head_norm_w) -- shared_head.norm, then the backbone's lm_head.
void glm5_mtp_head_reference(const float* x, const float* head_norm_w, const float* lm_head, int H, int V, float eps,
                             float* logits);

// One KDA recurrence step for one head. q/k/v/gate have head_dim elements; state is
// [head_dim(value) rows, head_dim(key) cols]. beta uses sigmoid(b_raw), q/k are L2-normalized,
// q is additionally scaled by 1/sqrt(head_dim), and the HF negative log-decay becomes exp(lower_bound*sigmoid(exp(A_log)*g)) (g must already include dt_bias).
void glm5_kda_step_reference(const float* q, const float* k, const float* v, const float* g,
                             float b_raw, float A_log, float lower_bound, int head_dim,
                             float* state, float* out);

// mHC pre/post/comb calculation for one token. x is [hc*H], fn [(2+hc)*hc,hc*H],
// base [(2+hc)*hc], scale [3]. pre/post [hc], comb [hc,hc] (row-major, as written by the GPU kernel).
void glm5_hc_mix_reference(const float* x, const float* fn, const float* base, const float* scale,
                           int H, int hc, int sinkhorn_iters, float norm_eps, float hc_eps,
                           float* pre, float* post, float* comb);

// sigmoid/noaux_tc router selection. Returns ids in descending biased-score order and normalized weights.
void glm5_router_topk_reference(const float* logits, const float* bias, int E, int topk,
                                float route_scale, int* ids, float* weights);

// Compress one complete 4-token indexer group. keys/gates are [4,index_dim], ape [4,index_dim].
void glm5_index_compress4_reference(const float* keys, const float* gates, const float* ape,
                                    int index_dim, float* out_key);

// Expand compressed-group selections into physical token ids and append the unfinished tail.
// pos is the absolute query position; out has kg*group+group-1 entries.
void glm5_index_expand_reference(const int* groups, int kg, int group, int pos, int* out);

} // namespace xe2
