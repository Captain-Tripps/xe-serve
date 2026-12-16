// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GLM-5.3-Flash native Xe2 execution engine. The public contract intentionally follows
// DeepseekV41Model/Pipeline so serve/CLI routing can treat glm5_next as another batch-1
// hybrid-MoE pipeline family.

#include "glm5_mtp_seq.hpp"
#include "glm5_next_model.hpp"
#include "l0_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace xe2 {

struct Glm5NextOptions {
    std::string kernel_dir = "kernels";
    int device = 0;
    int max_seq_len = 4096;
    int expert_vram_slots = 0;         // 0 = auto-size fixed VRAM slab to fill free VRAM; >0 = explicit slot cap
    uint64_t expert_host_bytes = 16ULL << 30; // warm host tier; 0 disables it
    bool host_tier_disabled = false;
    int io_threads = 4;
    int layer_begin = 0;
    int layer_end = -1;                 // half-open stage range; -1 = num_hidden_layers
    uint64_t vram_reserve_bytes = 0;
    // Optional official NextN draft-block sidecar for checkpoints that stripped layer N (empty = none). The
    // sidecar is validated fail-closed at load and, on the last pipeline stage, loaded as the layer-45 drafter
    // (FP8 e4m3 [128,128] + BF16). A checkpoint whose config keeps layer N (num_nextn_predict_layers = 1) loads its
    // own block with no sidecar.
    std::string mtp_weights_dir;
    // Allocate the verify snapshots rollback() needs. Speculative verify (SoloSpec, layer-45 MTP) turns this on;
    // XE_GLM5_SOLOSPEC=1 still forces it.
    bool rollback = false;
    // --no-mtp: skip loading the draft block even when the checkpoint bundles layer N or a sidecar is given.
    bool mtp_disable = false;
    // Layer-45 drafter budget (last stage only). The block follows the last `mtp_context` prompt positions, keeps a
    // small VRAM cache of its 288 routed experts and the rest in pinned host RAM (0 = host room for all of them).
    int mtp_context = kGlm5MtpDefaultContext;
    int mtp_vram_mb = 1536;
    uint64_t mtp_host_bytes = 0;
    bool verbose = false;
};

struct Glm5StageState {
    int start_pos = 0;
    std::vector<uint16_t> h;            // [S,hc*H] BF16 stream state (fallback when no pinned buffer is supplied)
    uint16_t* h_pinned = nullptr;       // optional pinned host staging buffer owned by the caller
    size_t h_pinned_elems = 0;
};

struct Glm5ValidateReport {
    Glm5SchemaReport schema;
    Glm5MemoryEstimate memory;
    std::string summary;
};

class Glm5NextModel {
public:
    static constexpr int kMaxVerify = 16;
    // Prefill forward passes may use wider row batches than the decode/verify path: larger M amortizes
    // weight-streaming reads across the memory-bound GEMMs (the dominant prefill cost). All row-parallel
    // kernels tile arbitrarily in M; the KDA recurrence iterates rows serially in order inside the kernel,
    // so results are chunk-size independent by construction.
    static constexpr int kMaxPrefill = 8192;

    Glm5NextModel(const std::string& model_dir, const Glm5NextOptions& opt);
    Glm5NextModel(L0Runtime& rt, const std::string& model_dir, const Glm5NextOptions& opt);
    ~Glm5NextModel();
    Glm5NextModel(const Glm5NextModel&) = delete;
    Glm5NextModel& operator=(const Glm5NextModel&) = delete;

    // Validates config + complete tensor schema without constructing a GPU runtime.
    static Glm5ValidateReport validate(const std::string& model_dir);
    // Reads the safetensors headers of `sidecar_dir` and validates its layer-N NextN tensors against `cfg`.
    static Glm5SchemaReport validate_mtp_sidecar(const Glm5NextConfig& cfg, const std::string& sidecar_dir);

    // Batch-1 forward. start_pos == 0 is prefill; otherwise one decode row or a verify block.
    // logits is [vocab] or [S*vocab] when all_logits. Returns the greedy token of the last row.
    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                bool all_logits = false);
    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, Glm5StageState* io,
                      std::vector<float>* logits, bool all_logits = false);
    void rollback(int keep_pos);
    void reset();
    // Layer-45 drafter (last stage only; every call is a no-op / false elsewhere).
    bool has_mtp() const;
    // A new sequence of n_prompt tokens is about to prefill: start capturing the backbone hidden states.
    void mtp_begin(int n_prompt);
    // hist = committed tokens 0..pos inclusive (the pending token is hist[pos]; the target's next forward runs at
    // `pos`). Appends up to k greedy drafts for positions pos + 1 .. pos + k to out_drafts.
    int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts);
    std::string mtp_stats() const;
    void prepare_prefill_rows(int rows);
    // Prefill scratch planning: whether `rows` fits in free VRAM plus a temporary loan of the
    // expert slab tail, and releasing that loan (shrinking back to decode scratch) after prefill.
    bool can_prepare_prefill_rows(int rows) const;
    void end_prefill_loan();

    const Glm5NextConfig& config() const { return cfg_; }
    int max_seq_len() const { return opt_.max_seq_len; }
    int layer_begin() const { return lb_; }
    int layer_end() const { return le_; }
    bool is_last_stage() const { return le_ == cfg_.layers; }
    std::string describe() const;
    std::string tier_stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    L0Runtime* rt_ = nullptr;
    std::unique_ptr<L0Runtime> owned_rt_;
    Glm5NextConfig cfg_;
    Glm5NextOptions opt_;
    int lb_ = 0, le_ = 0;
};

struct Glm5NextPipelineOptions {
    int pp = 1;                         // 1, 2, or 0=auto
    std::vector<int> devices;
    bool force_spirv = false;
    uint64_t host_budget_bytes = 0;
    bool host_tier_disabled = false;
    Glm5NextOptions model;
};

class Glm5NextPipeline {
public:
    explicit Glm5NextPipeline(const std::string& model_dir, const Glm5NextPipelineOptions& opt);
    ~Glm5NextPipeline();
    Glm5NextPipeline(const Glm5NextPipeline&) = delete;
    Glm5NextPipeline& operator=(const Glm5NextPipeline&) = delete;

    int prefill(const std::vector<int32_t>& prompt, int chunk, std::vector<float>* logits = nullptr,
                bool capture_mtp = false, const std::function<bool()>& abort_fn = {});
    int forward(const std::vector<int32_t>& tokens, int pos, std::vector<float>* logits = nullptr,
                bool all_logits = false);
    void rollback(int keep_pos);
    void reset();
    const Glm5NextConfig& config() const;
    int max_seq_len() const;
    int num_stages() const { return (int)stages_.size(); }
    bool has_mtp() const;
    // Greedy layer-45 drafts for the positions after hist.back() (see Glm5NextModel::mtp_propose). Needs a prefill
    // with capture_mtp = true on this sequence. Returns the number of drafts appended to out_drafts (0..k).
    int mtp_propose(const std::vector<int32_t>& hist, int pos, int k, std::vector<int32_t>& out_drafts);
    std::string mtp_stats() const;
    std::string describe() const;
    std::string tier_stats() const;

private:
    void ensure_decode_pinned(size_t elems);
    void ensure_prefill_pinned(size_t slots, size_t elems);
    void release_pinned();
    std::vector<std::unique_ptr<L0Runtime>> runtimes_;
    std::vector<std::unique_ptr<Glm5NextModel>> stages_;
    Glm5NextPipelineOptions opt_;
    std::vector<void*> pinned_ring_;
    size_t pinned_ring_elems_ = 0;
    void* decode_pinned_ = nullptr;
    size_t decode_pinned_elems_ = 0;
};

} // namespace xe2
