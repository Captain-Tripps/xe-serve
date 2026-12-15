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

#include <cstdint>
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

} // namespace xe2
