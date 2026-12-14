// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "deepseek_v41_model.hpp"
#include "cpu_cache_info.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <stdexcept>
#include <unistd.h>

namespace xe2 {

namespace fs = std::filesystem;

// ------------------------------------------------------------------------------------------------------------
// config
// ------------------------------------------------------------------------------------------------------------
static std::vector<int> int_list(const JsonVal& v) {
    std::vector<int> o;
    for (const auto& e : v.arr) o.push_back((int)e.as_int());
    return o;
}

DeepseekV41Config DeepseekV41Config::from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const JsonVal root = JsonParser::parse(txt);
    const std::string mt = root.has("model_type") ? root.at("model_type").as_str() : "";
    if (mt != "deepseek_v41" && mt != "deepseek_v41_text") throw std::runtime_error("Fail-closed: not a deepseek_v41 config (model_type=" + mt + ")");
    const JsonVal& t = root.has("text_config") ? root.at("text_config") : root;
    if (t.has("model_type") && t.at("model_type").as_str() != "deepseek_v41_text" && t.at("model_type").as_str() != "deepseek_v41")
        throw std::runtime_error("Fail-closed: text_config.model_type must be deepseek_v41_text");
    // quantization: native FP8 32x32 ue8m0 (+ FP4 or XeBit3 experts) OR native EXL3 (mul1 codebook only).
    if (!root.has("quantization_config")) throw std::runtime_error("Fail-closed: deepseek_v41 needs quantization_config (EXL3 mul1 or FP8 32x32 ue8m0)");
    const JsonVal& q = root.at("quantization_config");
    const std::string qm = q.has("quant_method") ? q.at("quant_method").as_str() : "";
    DeepseekV41Config c;
    if (qm == "exl3") {
        const std::string cb = q.has("codebook") ? q.at("codebook").as_str() : "";
        if (!cb.empty() && cb != "mul1") {
            throw std::runtime_error("Fail-closed: unsupported deepseek_v41 EXL3 codebook '" + cb + "' (only 'mul1' 0x83DCD12D is supported)");
        }
        c.is_exl3 = true;
        c.expert_dtype = "exl3_mul1";
    } else {
        const auto& wbs = q.at("weight_block_size").arr;
        const std::string edt = q.has("expert_dtype") ? q.at("expert_dtype").as_str() : "";
        if (qm != "fp8" || wbs.size() != 2 || wbs[0].as_int() != 32 || wbs[1].as_int() != 32 ||
            q.at("scale_fmt").as_str() != "ue8m0" || (edt != "fp4" && edt != "xebit3_g16_v1") ||
            (q.has("activation_scheme") && q.at("activation_scheme").as_str() != "dynamic"))
            throw std::runtime_error("Fail-closed: unsupported deepseek_v41 quantization_config (need exl3 mul1 or fp8 [32,32] ue8m0 dynamic + fp4/xebit3_g16_v1)");
        c.expert_dtype = edt;
        if (edt == "xebit3_g16_v1") {
            if (!q.has("had_seed") || !q.has("hadamard_sign_sha256"))
                throw std::runtime_error("Fail-closed: expert_dtype xebit3_g16_v1 needs quantization_config.had_seed and hadamard_sign_sha256");
            c.had_seed = (uint64_t)q.at("had_seed").as_int();
            for (const auto& kv : q.at("hadamard_sign_sha256").obj) c.had_sign_sha.push_back({std::stoi(kv.first), kv.second.as_str()});
        }
    }
    c.vocab = (int)t.at("vocab_size").as_int();
    c.H = (int)t.at("hidden_size").as_int();
    c.inter = (int)t.at("moe_intermediate_size").as_int();
    c.n_layers = (int)t.at("num_hidden_layers").as_int();
    c.n_heads = (int)t.at("num_attention_heads").as_int();
    c.head_dim = (int)t.at("head_dim").as_int();
    c.rope_dim = (int)t.at("qk_rope_head_dim").as_int();
    c.q_lora = (int)t.at("q_lora_rank").as_int();
    c.o_lora = (int)t.at("o_lora_rank").as_int();
    c.o_groups = (int)t.at("o_groups").as_int();
    c.swiglu_limit = (float)t.at("swiglu_limit").as_double();
    c.norm_eps = (float)t.at("rms_norm_eps").as_double();
    c.rope_theta = t.at("rope_theta").as_double();
    c.compress_rope_theta = t.at("compress_rope_theta").as_double();
    const JsonVal& rs = t.at("rope_scaling");
    if (rs.at("rope_type").as_str() != "yarn") throw std::runtime_error("Fail-closed: rope_scaling.rope_type must be yarn");
    c.rope_factor = rs.at("factor").as_double();
    c.orig_seq = (int)rs.at("original_max_position_embeddings").as_int();
    c.beta_fast = (int)rs.at("beta_fast").as_int();
    c.beta_slow = (int)rs.at("beta_slow").as_int();
    c.E = (int)t.at("n_routed_experts").as_int();
    c.top_k = (int)t.at("num_experts_per_tok").as_int();
    c.norm_topk = t.at("norm_topk_prob").as_bool(true);
    c.route_scale = (float)t.at("routed_scaling_factor").as_double();
    c.window = (int)t.at("sliding_window").as_int();
    c.compress_ratios = int_list(t.at("compress_ratios"));
    c.kv_src = int_list(t.at("kv_source_layer_ids"));
    c.idx_src = int_list(t.at("index_source_layer_ids"));
    c.idx_heads = (int)t.at("index_n_heads").as_int();
    c.idx_dim = (int)t.at("index_head_dim").as_int();
    c.idx_topk = (int)t.at("index_topk").as_int();
    c.cand_src = t.has("candidate_source_layer_id") ? (int)t.at("candidate_source_layer_id").as_int() : -1;
    c.cand_blocks = t.has("candidate_topk_blocks") ? (int)t.at("candidate_topk_blocks").as_int() : 0;
    c.cand_bs = t.has("candidate_block_size") ? (int)t.at("candidate_block_size").as_int() : 0;
    c.hc = (int)t.at("hc_mult").as_int();
    c.sinkhorn = (int)t.at("hc_sinkhorn_iters").as_int();
    c.hc_eps = (float)t.at("hc_eps").as_double();
    if (t.has("engram_layer_ids")) {
        c.engram_layers = int_list(t.at("engram_layer_ids"));
        for (const auto& e : t.at("engram_num_embeddings").arr) c.engram_rows.push_back(e.as_int());
        c.engram_max_ngram = (int)t.at("engram_max_ngram_size").as_int();
        c.engram_heads = (int)t.at("engram_n_heads").as_int();
        c.engram_dim = (int)t.at("engram_head_dim").as_int();
    }
    if (t.has("eos_token_id")) c.eos = (int)t.at("eos_token_id").as_int();
    else if (root.has("eos_token_id")) c.eos = (int)root.at("eos_token_id").as_int();
    const std::string sf = t.at("scoring_func").as_str();
    const std::string tm = t.has("topk_method") ? t.at("topk_method").as_str() : "noaux_tc";

    // geometry the kernels are written for: fail closed on anything else
    auto need = [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error("Fail-closed: deepseek_v41 " + what); };
    need(sf == "sqrtsoftplus" && tm == "noaux_tc", "router must be sqrtsoftplus / noaux_tc");
    need(t.at("n_shared_experts").as_int() == 1, "needs exactly one shared expert");
    need(c.head_dim == 512 && c.rope_dim == 64, "attention kernels need head_dim 512, qk_rope_head_dim 64");
    need(t.at("num_key_value_heads").as_int() == 1, "attention is MQA (num_key_value_heads 1)");
    need(c.n_heads % 4 == 0 && c.n_heads * c.head_dim % (c.o_groups * 32) == 0, "n_heads / o_groups geometry");
    need(c.idx_heads == 32 && c.idx_dim == 128, "indexer kernels need 32 heads x 128");
    need(c.hc == 4 && c.sinkhorn >= 1, "mHC kernels need hc_mult 4");
    need(c.H % 256 == 0 && c.inter % 32 == 0 && c.q_lora % 32 == 0 && c.o_lora % 32 == 0, "hidden / lora sizes must be multiples of 32 (H of 256)");
    need(c.E >= c.top_k && c.E <= 512 && c.top_k >= 1 && c.top_k <= 16, "router supports E <= 512, top_k <= 16");
    need((int)c.compress_ratios.size() >= c.n_layers, "compress_ratios shorter than num_hidden_layers");
    need(c.window >= 1, "sliding_window");
    for (int l = 0; l < c.n_layers; ++l) need(c.compress_ratios[(size_t)l] >= 0 && c.compress_ratios[(size_t)l] <= 8, "compress ratio out of range");
    // every compressing layer must find an earlier (or own) kv source of the same ratio
    for (int l = 0; l < c.n_layers; ++l) {
        const int r = c.compress_ratios[(size_t)l];
        if (r == 0) continue;
        int src = -1, isrc = -1;
        for (int s : c.kv_src) if (s <= l && c.compress_ratios[(size_t)s] == r) src = std::max(src, s);
        for (int s : c.idx_src) if (s <= l) isrc = std::max(isrc, s);
        need(src >= 0, "layer " + std::to_string(l) + " compresses without a kv source of its ratio");
        need(isrc >= 0 && c.compress_ratios[(size_t)isrc] == r, "layer " + std::to_string(l) + " has no index source of its ratio");
    }
    for (int s : c.idx_src) need(s < c.n_layers && c.compress_ratios[(size_t)s] > 0, "index source without compression");
    for (int s : c.kv_src) need(s < c.n_layers && c.compress_ratios[(size_t)s] > 0, "kv source without compression");
    if (c.cand_src >= 0) need(c.cand_blocks > 0 && c.cand_bs > 0 && std::count(c.idx_src.begin(), c.idx_src.end(), c.cand_src), "candidate source must be an index source");
    if (c.is_exl3) {
        need(c.H % 128 == 0 && c.inter % 128 == 0 && c.q_lora % 128 == 0 && c.o_lora % 128 == 0 &&
             c.head_dim % 128 == 0 && (c.n_heads * c.head_dim / c.o_groups) % 128 == 0 && c.vocab % 128 == 0,
             "EXL3 mul1 requires 128-aligned projection dimensions");
    }
    if (c.expert_dtype == "xebit3_g16_v1") {
        need(c.H % 128 == 0 && c.inter % 128 == 0, "XeBit3 experts need hidden_size and moe_intermediate_size multiples of 128");
        for (int K : {c.H, c.inter}) {
            bool found = false;
            for (const auto& [k, sha] : c.had_sign_sha) found = found || (k == K && is_valid_sha256_hex(sha));
            need(found, "quantization_config.hadamard_sign_sha256 needs a SHA-256 for K=" + std::to_string(K));
        }
    }
    if (!c.engram_layers.empty()) {
        need(c.engram_layers.size() == c.engram_rows.size(), "engram_num_embeddings size");
        need(c.engram_dim == 256 && c.engram_heads * (c.engram_max_ngram - 1) * c.engram_dim % 32 == 0, "engram head_dim must be 256");
        need((size_t)c.engram_heads * (c.engram_max_ngram - 1) <= 64, "engram columns");
    }
    return c;
}

bool DeepseekV41Config::is_kv_src(int l) const { return std::count(kv_src.begin(), kv_src.end(), l) > 0; }
bool DeepseekV41Config::is_idx_src(int l) const { return std::count(idx_src.begin(), idx_src.end(), l) > 0; }
int DeepseekV41Config::engram_index(int l) const {
    for (size_t i = 0; i < engram_layers.size(); ++i) if (engram_layers[i] == l) return (int)i;
    return -1;
}

// ------------------------------------------------------------------------------------------------------------
// construction
// ------------------------------------------------------------------------------------------------------------
DeepseekV41Model::DeepseekV41Model(const std::string& model_dir, const DeepseekV41Options& opt)
    : own_rt_(std::make_unique<L0Runtime>(opt.device)), rt_(own_rt_.get()), opt_(opt) { init(model_dir); }

DeepseekV41Model::DeepseekV41Model(L0Runtime& rt, const std::string& model_dir, const DeepseekV41Options& opt)
    : rt_(&rt), opt_(opt) { init(model_dir); }

DeepseekV41Model::DeepseekV41Model(DryRun, const std::string& model_dir, const DeepseekV41Options& opt)
    : dry_(true), opt_(opt) { init(model_dir); }

std::string DeepseekV41Model::validate(const std::string& model_dir, const DeepseekV41Options& opt) {
    DeepseekV41Model m(DryRun{}, model_dir, opt);
    return m.report_;
}

DeepseekV41Model::~DeepseekV41Model() {
    pool_.reset();
    if (rt_) {
        try {
            rt_->sync();
            for (auto& kv : scratch_) rt_->free_device(kv.second.first, kv.second.second);
            for (auto& d : dev_owned_) rt_->free_device(d.first, d.second);
            for (uint8_t* h : host_chunks_) rt_->free_host(h);
        } catch (...) {}
    }
    for (int fd : shard_fd_buf_) ::close(fd);
    for (int fd : shard_fd_dir_) if (fd >= 0) ::close(fd);
}

ze_kernel_handle_t DeepseekV41Model::K(const char* name) {
    auto it = k_.find(name);
    if (it != k_.end()) return it->second;
    ze_kernel_handle_t k = rt_->get_kernel(mod_, name);
    k_[name] = k;
    return k;
}

void* DeepseekV41Model::buf(const std::string& name, size_t bytes) {
    bytes = std::max<size_t>(bytes, 64);
    auto it = scratch_.find(name);
    if (it != scratch_.end() && it->second.second >= bytes) return it->second.first;
    if (it != scratch_.end()) { rt_->sync(); rt_->free_device(it->second.first, it->second.second); }
    void* p = rt_->alloc_device(bytes, 256);   // scratch: freed on regrow and in the destructor
    scratch_[name] = {p, bytes};
    return p;
}

static void h2d_chunked(L0Runtime& rt, void* dst_dev, const void* src_host, size_t nbytes) {
    constexpr size_t kChunk = 16ULL << 20;
    const auto* src = static_cast<const uint8_t*>(src_host);
    auto* dst = static_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < nbytes) {
        const size_t n = std::min(kChunk, nbytes - off);
        rt.h2d(dst + off, src + off, n);
        off += n;
    }
    rt.sync();
}

void* DeepseekV41Model::upload(const TensorView& tv) {
    if (dry_) return nullptr;
    void* p = dev_alloc(std::max<size_t>(tv.nbytes, 64), 256);
    if (tv.nbytes >= SafetensorsStore::H2DStream::kMinStreamBytes) {
        st_.h2d_from_tensor(*rt_, tv, p);
    } else {
        rt_->h2d(p, tv.data, tv.nbytes);
    }
    return p;
}

void* DeepseekV41Model::upload_tensor(const std::string& name, const std::string& dtype, std::vector<int64_t> shape) {
    if (!st_.has(name)) throw std::runtime_error("Fail-closed: missing tensor " + name);
    const auto& tv = st_.get(name);
    if (tv.dtype != dtype || tv.shape != shape) {
        std::string s;
        for (auto d : tv.shape) s += std::to_string(d) + ",";
        throw std::runtime_error("Fail-closed: tensor " + name + " is " + tv.dtype + " [" + s + "], expected " + dtype);
    }
    return upload(tv);
}

void* DeepseekV41Model::upload_tensor_bf16_or_f16(const std::string& name, std::vector<int64_t> shape) {
    if (!st_.has(name)) throw std::runtime_error("Fail-closed: missing tensor " + name);
    const auto& tv = st_.get(name);
    if (tv.shape != shape) {
        throw std::runtime_error("Fail-closed: tensor " + name + " has wrong shape (got dtype " + tv.dtype + ")");
    }
    if (tv.dtype == "BF16") return upload(tv);
    if (tv.dtype != "F16") {
        throw std::runtime_error("Fail-closed: tensor " + name + " must be BF16 or F16 (got " + tv.dtype + ")");
    }
    if (dry_) return nullptr;
    const size_t n = tv.nbytes / 2;
    std::vector<uint16_t> bf16(n);
    const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) bf16[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(src[i]));
    void* p = dev_alloc(std::max<size_t>(n * 2, 64), 256);
    h2d_chunked(*rt_, p, bf16.data(), n * 2);
    return p;
}

void* DeepseekV41Model::upload_tensor_f32_or_f16(const std::string& name, std::vector<int64_t> shape) {
    if (!st_.has(name)) throw std::runtime_error("Fail-closed: missing tensor " + name);
    const auto& tv = st_.get(name);
    if (tv.shape != shape) {
        throw std::runtime_error("Fail-closed: tensor " + name + " has wrong shape (got dtype " + tv.dtype + ")");
    }
    if (tv.dtype == "F32") return upload(tv);
    if (tv.dtype != "F16") {
        throw std::runtime_error("Fail-closed: tensor " + name + " must be F32 or F16 (got " + tv.dtype + ")");
    }
    if (dry_) return nullptr;
    const size_t n = tv.nbytes / 2;
    std::vector<float> f32(n);
    const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) f32[i] = exl3_f16_to_f32(src[i]);
    void* p = dev_alloc(std::max<size_t>(n * 4, 64), 256);
    rt_->h2d(p, f32.data(), n * 4);
    rt_->sync();
    return p;
}

DeepseekV41Model::Fp8Lin DeepseekV41Model::fp8(const std::string& prefix, int N, int Kd) {
    Fp8Lin l;
    l.N = N;
    l.K = Kd;
    l.w = upload_tensor(prefix + ".weight", "F8_E4M3", {N, Kd});
    l.s = upload_tensor(prefix + ".scale", "F8_E8M0", {(N + 31) / 32, (Kd + 31) / 32});
    return l;
}

static int dsv41_check_exl3_trellis(const SafetensorsStore& st, const std::string& prefix, int N, int Kd,
                                    const TensorView** out_tr = nullptr, const TensorView** out_suh = nullptr,
                                    const TensorView** out_svh = nullptr) {
    if (st.has(prefix + ".mcg") || st.has(prefix + ".3inst")) {
        throw std::runtime_error("Fail-closed: unsupported EXL3 codebook at " + prefix + " (only mul1 0x83DCD12D is supported)");
    }
    if (!st.has(prefix + ".mul1")) {
        throw std::runtime_error("Fail-closed: EXL3 tensor " + prefix + " is missing .mul1 codebook marker");
    }
    if (!st.has(prefix + ".trellis") || !st.has(prefix + ".suh") || !st.has(prefix + ".svh")) {
        throw std::runtime_error("Fail-closed: incomplete EXL3 tensor set at " + prefix);
    }
    const auto& tr = st.get(prefix + ".trellis");
    const auto& suh = st.get(prefix + ".suh");
    const auto& svh = st.get(prefix + ".svh");
    if ((tr.dtype != "I16" && tr.dtype != "U16") || tr.shape.size() != 3 ||
        tr.shape[0] != Kd / 16 || tr.shape[1] != N / 16 || tr.shape[2] <= 0 || (tr.shape[2] % 8) != 0) {
        throw std::runtime_error("Fail-closed: EXL3 trellis " + prefix + ".trellis has invalid dtype/shape");
    }
    const int bits2 = (int)(tr.shape[2] / 8);
    if (!exl3_valid_bits2(bits2)) {
        throw std::runtime_error("Fail-closed: unsupported EXL3 bitrate bits2=" + std::to_string(bits2) + " at " + prefix);
    }
    if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{Kd}) {
        throw std::runtime_error("Fail-closed: EXL3 " + prefix + ".suh must be F16 [" + std::to_string(Kd) + "]");
    }
    if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{N}) {
        throw std::runtime_error("Fail-closed: EXL3 " + prefix + ".svh must be F16 [" + std::to_string(N) + "]");
    }
    if (out_tr) *out_tr = &tr;
    if (out_suh) *out_suh = &suh;
    if (out_svh) *out_svh = &svh;
    return bits2;
}

DeepseekV41Model::Exl3Lin DeepseekV41Model::load_exl3(const std::string& prefix, int N, int Kd) {
    const TensorView *tr = nullptr, *suh = nullptr, *svh = nullptr;
    const int bits2 = dsv41_check_exl3_trellis(st_, prefix, N, Kd, &tr, &suh, &svh);
    Exl3Lin l;
    l.N = N;
    l.K = Kd;
    l.bits2 = bits2;
    if (dry_) return l;
    std::vector<uint32_t> w_pack;
    exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tr->data), Kd, N, bits2, w_pack);
    l.w_pack = dev_alloc(std::max<size_t>(w_pack.size() * sizeof(uint32_t), 64), 256);
    h2d_chunked(*rt_, l.w_pack, w_pack.data(), w_pack.size() * sizeof(uint32_t));
    l.suh = upload(*suh);
    l.svh = upload(*svh);
    rt_->sync();
    return l;
}

DeepseekV41Model::DsLin DeepseekV41Model::load_dense_lin(const std::string& prefix, int N, int Kd, bool allow_bf16_or_f16) {
    DsLin d;
    d.N = N;
    d.K = Kd;
    if (cfg_.is_exl3) {
        if (st_.has(prefix + ".trellis")) {
            d.kind = DsLin::Kind::Exl3;
            d.exl3 = load_exl3(prefix, N, Kd);
            return d;
        }
        if (allow_bf16_or_f16 && st_.has(prefix + ".weight")) {
            d.kind = DsLin::Kind::Bf16;
            d.bf16 = upload_tensor_bf16_or_f16(prefix + ".weight", {N, Kd});
            return d;
        }
        throw std::runtime_error("Fail-closed: missing EXL3 projection " + prefix);
    }
    if (allow_bf16_or_f16 && st_.has(prefix + ".weight") && !st_.has(prefix + ".scale")) {
        d.kind = DsLin::Kind::Bf16;
        d.bf16 = upload_tensor_bf16_or_f16(prefix + ".weight", {N, Kd});
        return d;
    }
    d.kind = DsLin::Kind::Fp8;
    d.fp8 = fp8(prefix, N, Kd);
    return d;
}

void DeepseekV41Model::load_exl3_kernels() {
    mod_exl3_ = rt_->load_module(opt_.kernel_dir, "qwen4_exl3",
                                 "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_exl3_128_ = rt_->load_module(opt_.kernel_dir, "qwen4_exl3_decode128",
                                     "-cl-std=CL3.0 -cl-mad-enable");
    auto assert_zero_spill = [](ze_kernel_handle_t k, const char* name) -> ze_kernel_handle_t {
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (zeKernelGetProperties(k, &kp) == ZE_RESULT_SUCCESS && kp.spillMemSize > 0) {
            throw std::runtime_error("Fail-closed: EXL3 kernel '" + std::string(name) +
                                     "' spilled " + std::to_string(kp.spillMemSize) + " B");
        }
        return k;
    };
    k_exl3_in_f16_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_input_had128_bf16"), "exl3_input_had128_bf16");
    k_exl3_dense_dec_[0] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b4"),  "exl3_mul1_dense_dec_b4");
    k_exl3_dense_dec_[1] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b5"),  "exl3_mul1_dense_dec_b5");
    k_exl3_dense_dec_[2] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b6"),  "exl3_mul1_dense_dec_b6");
    k_exl3_dense_dec_[3] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b7"),  "exl3_mul1_dense_dec_b7");
    k_exl3_dense_dec_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b8"),  "exl3_mul1_dense_dec_b8");
    k_exl3_dense_dec_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b10"), "exl3_mul1_dense_dec_b10");
    k_exl3_dense_dec_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b12"), "exl3_mul1_dense_dec_b12");
    k_exl3_dense_dec_[7] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b14"), "exl3_mul1_dense_dec_b14");
    k_exl3_dense_dec_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b16"), "exl3_mul1_dense_dec_b16");

    k_exl3_dense_pre_f16_[0] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b4"),  "exl3_mul1_dense_pre_f16_b4");
    k_exl3_dense_pre_f16_[1] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b5"),  "exl3_mul1_dense_pre_f16_b5");
    k_exl3_dense_pre_f16_[2] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b6"),  "exl3_mul1_dense_pre_f16_b6");
    k_exl3_dense_pre_f16_[3] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b7"),  "exl3_mul1_dense_pre_f16_b7");
    k_exl3_dense_pre_f16_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b8"),  "exl3_mul1_dense_pre_f16_b8");
    k_exl3_dense_pre_f16_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b10"), "exl3_mul1_dense_pre_f16_b10");
    k_exl3_dense_pre_f16_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b12"), "exl3_mul1_dense_pre_f16_b12");
    k_exl3_dense_pre_f16_[7] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b14"), "exl3_mul1_dense_pre_f16_b14");
    k_exl3_dense_pre_f16_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b16"), "exl3_mul1_dense_pre_f16_b16");

    k_exl3_lmhead_dec_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b8"),  "exl3_mul1_lmhead_dec_b8");
    k_exl3_lmhead_dec_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b10"), "exl3_mul1_lmhead_dec_b10");
    k_exl3_lmhead_dec_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b12"), "exl3_mul1_lmhead_dec_b12");
    k_exl3_lmhead_dec_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b16"), "exl3_mul1_lmhead_dec_b16");
}

void DeepseekV41Model::init(const std::string& model_dir) {
    cfg_ = DeepseekV41Config::from_file(model_dir + "/config.json");
    if (opt_.max_seq_len < 16) throw std::runtime_error("deepseek_v41: max_seq_len too small");
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const int r = cfg_.compress_ratios[(size_t)l];
        if (r > 0 && opt_.max_seq_len % r != 0) throw std::runtime_error("deepseek_v41: max_seq_len must be a multiple of every compress ratio");
    }
    lb_ = opt_.layer_begin;
    le_ = opt_.layer_end < 0 ? cfg_.n_layers : opt_.layer_end;
    if (lb_ < 0 || le_ > cfg_.n_layers || lb_ >= le_) throw std::runtime_error("deepseek_v41: bad stage layer range");
    st_.open_dir(model_dir);
    // every tensor must belong to a known family (formats are checked when each one is loaded)
    static const std::regex known(R"(^(layers\.\d+\..+|embed\.weight|head\.(weight|suh|svh|mul1|trellis)|norm\.weight|engram\..+|mtp\..+|vision\..+|aligner\..+|image_(start|end|newline))$)");
    for (const auto& kv : st_.tensors())
        if (!std::regex_match(kv.first, known)) throw std::runtime_error("Fail-closed: unknown tensor in deepseek_v41 checkpoint: " + kv.first);
    for (const auto& d : opt_.engram_dirs) {
        for (const auto& e : fs::directory_iterator(d)) {
            if (e.path().extension() != ".safetensors") continue;
            auto s = std::make_unique<SafetensorsStore>();
            s->open_file(e.path().string());
            extra_st_.push_back(std::move(s));
        }
    }
    if (fs::exists(model_dir + "/ngram_embedding.safetensors") && !st_.has("layers.1.engram.embed.weight")) {
        auto s = std::make_unique<SafetensorsStore>();
        s->open_file(model_dir + "/ngram_embedding.safetensors");
        extra_st_.insert(extra_st_.begin(), std::move(s));
    }
    if (fs::exists(model_dir + "/engram_meta.safetensors") && !st_.has("engram.token_map")) {
        auto s = std::make_unique<SafetensorsStore>();
        s->open_file(model_dir + "/engram_meta.safetensors");
        extra_st_.insert(extra_st_.begin(), std::move(s));
    }
    model_dir_ = model_dir;
    if (!dry_) {
        mod_ = rt_->load_module(opt_.kernel_dir, "deepseek_v41_ops");
        if (cfg_.is_exl3) load_exl3_kernels();
    }
    load_weights();
    if (dry_) { finish_report(); return; }
    build_rope_tables();
    setup_experts();
    taps_.assign((size_t)cfg_.n_layers, {});
    rt_->sync();
}

// validate(): summary of what was checked, plus a CPU decode of the first and last row of every Engram table
void DeepseekV41Model::finish_report() {
    const auto& c = cfg_;
    char b[512];
    size_t n_tensors = st_.num_tensors();
    for (const auto& e : extra_st_) n_tensors += e->num_tensors();
    std::snprintf(b, sizeof(b), "deepseek_v41 checkpoint OK: %d layers, H=%d, %d experts x %d layers (%s%s), %zu tensors checked\n",
                  c.n_layers, c.H, c.E, c.n_layers,
                  exl3_ ? "exl3_mul1" : (x3_ ? "xebit3_g16_v1" : "MXFP4"),
                  x3_ ? (x3_bc_ ? " + bias_corr" : ", no bias_corr") : "",
                  n_tensors);
    report_ = b;
    for (const auto& n : part_names_) report_ += "  expert part: " + n + "\n";
    if (x3_) for (const auto& [k, sha] : c.had_sign_sha) report_ += "  hadamard signs K=" + std::to_string(k) + " sha256 " + sha + " (verified)\n";
    if (estore_) {
        for (size_t li = 0; li < c.engram_layers.size(); ++li) {
            const auto& t = estore_->table((int)li);
            const int64_t probe[2] = {0, t.rows - 1};
            std::vector<uint8_t> codes(2 * (size_t)t.payload), sc(2 * DsEngramStore::kScaleBytes);
            estore_->fetch((int)li, probe, 2, codes.data(), sc.data());
            double amax = 0;
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 256; ++i) {
                    const uint8_t sb = sc[(size_t)r * 8 + i / 32];
                    const float scale = sb == 0 ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, (int)sb - 127);
                    float v;
                    if (t.fmt == DsEngramFormat::Lm4) {
                        const uint8_t byte = codes[(size_t)r * 128 + i / 2];
                        v = t.centroids[(i & 1) ? byte >> 4 : byte & 15] * scale;
                    } else {
                        const uint8_t q = codes[(size_t)r * 256 + i];
                        const int e = (q >> 3) & 15, m = q & 7;
                        v = (e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7)) * ((q & 0x80) ? -1.0f : 1.0f) * scale;
                        if ((q & 0x7F) == 0x7F) v = NAN;
                    }
                    if (!std::isfinite(v)) throw std::runtime_error("Fail-closed: Engram layer " + std::to_string(t.layer) + " row " + std::to_string(probe[r]) + " decodes to a non-finite value");
                    amax = std::max(amax, (double)std::fabs(v));
                }
            std::snprintf(b, sizeof(b), "  engram layer %d: %s, %lld rows, %s, rows 0 and %lld decode finite (max |v| %.4g)\n", t.layer,
                          t.fmt == DsEngramFormat::Lm4 ? "LM4" : "FP8", (long long)t.rows, t.where.c_str(), (long long)(t.rows - 1), amax);
            report_ += b;
        }
        report_ += "  engram hash metadata: token_map, multipliers, primes, offsets, pad_id (shapes and bucket ranges verified)\n";
    }
}

void* DeepseekV41Model::dalloc(size_t bytes) { return dry_ ? nullptr : dev_alloc(bytes, 64); }

// Every device / host allocation of the model is owned by it and returned in the destructor, so a runtime can host
// several models over its life (pipeline stages, tests).
void* DeepseekV41Model::dev_alloc(size_t bytes, size_t align) {
    void* p = rt_->alloc_device(bytes, align);
    dev_owned_.push_back({p, bytes});
    return p;
}
void DeepseekV41Model::dzero(void* p, size_t bytes) { if (!dry_) rt_->memset_zero(p, bytes); }
void DeepseekV41Model::dh2d(void* d, const void* h, size_t bytes) { if (!dry_) rt_->h2d(d, h, bytes); }
void DeepseekV41Model::dsync() { if (!dry_) rt_->sync(); }

// One routed expert: every part checked against the declared expert_dtype; the other format's names must be absent.
void DeepseekV41Model::load_expert(Layer& y, int l, int e) {
    const auto& c = cfg_;
    const std::string ep = "layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + ".";
    const char* proj[3] = {"w1", "w3", "w2"};
    auto need_absent = [&](const std::string& n) {
        if (st_.has(n)) throw std::runtime_error("Fail-closed: " + n + " present but expert_dtype is " + c.expert_dtype);
    };
    auto check = [&](const std::string& n, const char* dtype, std::vector<int64_t> shape, const char* alt = nullptr) -> const TensorView* {
        if (!st_.has(n)) throw std::runtime_error("Fail-closed: missing expert tensor " + n);
        const auto& tv = st_.get(n);
        if ((tv.dtype != dtype && !(alt && tv.dtype == alt)) || tv.shape != shape) {
            std::string sh;
            for (auto d : shape) sh += std::to_string(d) + ",";
            throw std::runtime_error("Fail-closed: expert tensor " + n + " must be " + dtype + " [" + sh + "] (got " + tv.dtype + ")");
        }
        return &tv;
    };
    std::vector<const TensorView*> parts;
    Exl3ExpertMeta em{};
    size_t em_off = 0;
    for (int pj = 0; pj < 3; ++pj) {
        const int64_t N = pj == 2 ? c.H : c.inter, Kd = pj == 2 ? c.inter : c.H;
        const std::string pp = ep + proj[pj];
        if (exl3_) {
            const TensorView *tr = nullptr, *suh = nullptr, *svh = nullptr;
            const int bits2 = dsv41_check_exl3_trellis(st_, pp, (int)N, (int)Kd, &tr, &suh, &svh);
            em.bits2[(size_t)pj] = bits2;
            const TensorView* tvs[3] = {tr, suh, svh};
            for (int q = 0; q < 3; ++q) {
                em.off[(size_t)(pj * 3 + q)] = em_off;
                em_off = (em_off + tvs[q]->nbytes + 255) / 256 * 256;
                parts.push_back(tvs[q]);
            }
        } else if (!x3_) {
            for (const char* sfx : {".q_pack", ".u_pack", ".d_row", ".bias_corr"}) need_absent(pp + sfx);
            parts.push_back(check(pp + ".weight", "I8", {N, Kd / 2}));
            parts.push_back(check(pp + ".scale", "F8_E8M0", {N, Kd / 32}));
        } else {
            for (const char* sfx : {".weight", ".scale"}) need_absent(pp + sfx);
            parts.push_back(check(pp + ".q_pack", "I32", {3 * Kd / 32, N}));
            parts.push_back(check(pp + ".u_pack", "I16", {Kd / 64, N}, "U16"));
            parts.push_back(check(pp + ".d_row", "F32", {N}));
            const bool bc = st_.has(pp + ".bias_corr");
            if (bc != x3_bc_) throw std::runtime_error("Fail-closed: bias_corr must be present for every XeBit3 expert projection or for none (" + pp + ")");
            parts.push_back(bc ? check(pp + ".bias_corr", "F32", {N}) : nullptr);
        }
    }
    em.total_bytes = em_off;
    y.experts[(size_t)e] = std::move(parts);
    if (exl3_) y.exl3_meta[(size_t)e] = em;
}

void DeepseekV41Model::load_weights() {
    const auto& c = cfg_;
    const int H = c.H;
    exl3_ = c.is_exl3;
    x3_ = !exl3_ && c.expert_dtype == "xebit3_g16_v1";
    x3_bc_ = x3_ && st_.has("layers.0.ffn.experts.0.w1.bias_corr");
    part_names_.clear();
    for (const char* pj : {"w1", "w3", "w2"}) {
        if (exl3_) {
            for (const char* sfx : {".trellis", ".suh", ".svh"}) part_names_.push_back(std::string(pj) + sfx);
        } else if (!x3_) {
            part_names_.push_back(std::string(pj) + ".weight");
            part_names_.push_back(std::string(pj) + ".scale");
        } else {
            for (const char* sfx : {".q_pack", ".u_pack", ".d_row", ".bias_corr"}) part_names_.push_back(std::string(pj) + sfx);
        }
    }
    if (x3_) {
        for (int K : {c.H, c.inter}) {
            std::string sha;
            for (const auto& [k, h] : c.had_sign_sha) if (k == K) sha = h;
            const auto sg = make_hadamard_signs(K, c.had_seed, sha, true);   // throws on a hash mismatch
            void* d = dalloc(sg.size());
            dh2d(d, sg.data(), sg.size());
            dsync();
            (K == c.H ? signs_H_ : signs_I_) = d;
        }
    }
    // a pipeline stage loads only its own layers; embed on the first stage, final norm + head on the last
    const bool first = lb_ == 0, last_stage = le_ == c.n_layers;
    if (first || dry_) embed_ = upload_tensor_bf16_or_f16("embed.weight", {c.vocab, H});
    if (last_stage || dry_) {
        if (exl3_ && st_.has("head.trellis")) head_exl3_ = load_exl3("head", c.vocab, H);
        else head_ = upload_tensor_bf16_or_f16("head.weight", {c.vocab, H});
        final_norm_ = upload_tensor_bf16_or_f16("norm.weight", {H});
    }
    L_.resize((size_t)c.n_layers);
    const int mix = (2 + c.hc) * c.hc;
    for (int l = lb_; l < le_; ++l) {
        Layer& y = L_[(size_t)l];
        const std::string p = "layers." + std::to_string(l) + ".";
        y.ratio = c.compress_ratios[(size_t)l];
        y.kv_src = c.is_kv_src(l);
        y.idx_src = c.is_idx_src(l);
        y.owns_k = y.idx_src && y.kv_src;
        y.cand_src = l == c.cand_src;
        y.uses_cand = y.idx_src && c.cand_src >= 0 && c.cand_src < l;
        y.engram = c.engram_index(l);
        y.attn_norm = upload_tensor_bf16_or_f16(p + "attn_norm.weight", {H});
        y.ffn_norm = upload_tensor_bf16_or_f16(p + "ffn_norm.weight", {H});
        y.hc_attn_fn = upload_tensor_f32_or_f16(p + "hc_attn_fn", {mix, c.hc * H});
        y.hc_attn_scale = upload_tensor_f32_or_f16(p + "hc_attn_scale", {3});
        y.hc_attn_base = upload_tensor_f32_or_f16(p + "hc_attn_base", {mix});
        y.hc_ffn_fn = upload_tensor_f32_or_f16(p + "hc_ffn_fn", {mix, c.hc * H});
        y.hc_ffn_scale = upload_tensor_f32_or_f16(p + "hc_ffn_scale", {3});
        y.hc_ffn_base = upload_tensor_f32_or_f16(p + "hc_ffn_base", {mix});
        y.wq_a = load_dense_lin(p + "attn.wq_a", c.q_lora, H);
        y.q_norm = upload_tensor_bf16_or_f16(p + "attn.q_norm.weight", {c.q_lora});
        y.wq_b = load_dense_lin(p + "attn.wq_b", c.n_heads * c.head_dim, c.q_lora);
        y.wkv = load_dense_lin(p + "attn.wkv", c.head_dim, H);
        y.kv_norm = upload_tensor_bf16_or_f16(p + "attn.kv_norm.weight", {c.head_dim});
        if (exl3_ && st_.has(p + "attn.wo_a.slice.0.trellis")) {
            const int g_in = c.n_heads * c.head_dim / c.o_groups;
            y.wo_a_slices.resize((size_t)c.o_groups);
            for (int g = 0; g < c.o_groups; ++g) {
                y.wo_a_slices[(size_t)g] = load_exl3(p + "attn.wo_a.slice." + std::to_string(g), c.o_lora, g_in);
            }
        } else {
            y.wo_a = load_dense_lin(p + "attn.wo_a", c.o_groups * c.o_lora, c.n_heads * c.head_dim / c.o_groups);
        }
        y.wo_b = load_dense_lin(p + "attn.wo_b", H, c.o_groups * c.o_lora);
        y.sink = upload_tensor_f32_or_f16(p + "attn.attn_sink", {c.n_heads});
        if (y.kv_src) {
            y.c_wkv = load_dense_lin(p + "attn.compressor.wkv", c.head_dim, H, /*allow_bf16_or_f16=*/true);
            if (y.ratio > 1) y.c_wgate = load_dense_lin(p + "attn.compressor.wgate", c.head_dim, H, /*allow_bf16_or_f16=*/true);
            y.c_norm = upload_tensor_bf16_or_f16(p + "attn.compressor.norm.weight", {c.head_dim});
            const size_t rows = (size_t)opt_.max_seq_len / (size_t)y.ratio;
            y.cmp_kv = dalloc(rows * c.head_dim * 2);
            dzero(y.cmp_kv, rows * c.head_dim * 2);
            if (y.ratio > 1) {
                y.c_state_kv = dalloc((size_t)y.ratio * c.head_dim * 4);
                y.c_state_sc = dalloc((size_t)y.ratio * c.head_dim * 4);
            }
        }
        if (y.idx_src) {
            y.i_wq_b = load_dense_lin(p + "attn.indexer.wq_b", c.idx_heads * c.idx_dim, c.q_lora);
            y.i_wproj = upload_tensor_bf16_or_f16(p + "attn.indexer.weights_proj.weight", {c.idx_heads, H});
            if (y.owns_k) {
                y.i_wk = upload_tensor_bf16_or_f16(p + "attn.indexer.wk.weight", {c.idx_dim, c.head_dim});
                y.i_knorm = upload_tensor_bf16_or_f16(p + "attn.indexer.k_norm.weight", {c.idx_dim});
                const size_t rows = (size_t)opt_.max_seq_len / (size_t)y.ratio;
                y.idx_k = dalloc(rows * c.idx_dim * 2);
                dzero(y.idx_k, rows * c.idx_dim * 2);
            }
        } else if (st_.has(p + "attn.indexer.wq_b.weight") || st_.has(p + "attn.indexer.wq_b.trellis")) {
            throw std::runtime_error("Fail-closed: layer " + std::to_string(l) + " has indexer weights but is not an index source");
        }
        y.win_kv = dalloc((size_t)c.window * c.head_dim * 2);
        dzero(y.win_kv, (size_t)c.window * c.head_dim * 2);
        y.gate_w = upload_tensor_bf16_or_f16(p + "ffn.gate.weight", {c.E, H});
        y.gate_b = upload_tensor_f32_or_f16(p + "ffn.gate.bias", {c.E});
        y.sw1 = load_dense_lin(p + "ffn.shared_experts.w1", c.inter, H);
        y.sw2 = load_dense_lin(p + "ffn.shared_experts.w2", H, c.inter);
        y.sw3 = load_dense_lin(p + "ffn.shared_experts.w3", c.inter, H);
        y.experts.resize((size_t)c.E);
        if (exl3_) y.exl3_meta.resize((size_t)c.E);
        for (int e = 0; e < c.E; ++e) load_expert(y, l, e);
        if (y.engram >= 0) {
            const int ncol = c.engram_heads * (c.engram_max_ngram - 1);
            y.e_wkv = load_dense_lin(p + "engram.wkv", H * (c.hc + 1), ncol * c.engram_dim, /*allow_bf16_or_f16=*/true);
            // w = q_weight.float() * k_weight.float() (exact: a bf16 x bf16 product fits fp32)
            const auto& qw = st_.get(p + "engram.q_weight");
            const auto& kw = st_.get(p + "engram.k_weight");
            if (qw.dtype != "BF16" || kw.dtype != "BF16" || qw.shape != std::vector<int64_t>{c.hc, H} || kw.shape != qw.shape)
                throw std::runtime_error("Fail-closed: engram q_weight / k_weight must be BF16 [hc, H]");
            std::vector<float> wqk((size_t)c.hc * H);
            for (size_t i = 0; i < wqk.size(); ++i) {
                uint16_t a, b;
                std::memcpy(&a, qw.data + 2 * i, 2);
                std::memcpy(&b, kw.data + 2 * i, 2);
                const uint32_t ua = (uint32_t)a << 16, ub = (uint32_t)b << 16;
                float fa, fb;
                std::memcpy(&fa, &ua, 4);
                std::memcpy(&fb, &ub, 4);
                wqk[i] = fa * fb;
            }
            y.e_wqk = dalloc(wqk.size() * 4);
            dh2d(y.e_wqk, wqk.data(), wqk.size() * 4);
            dsync();
        }
    }
    bool own_engram = dry_;
    for (int L : c.engram_layers) own_engram |= L >= lb_ && L < le_;
    if (!c.engram_layers.empty() && own_engram) {
        std::vector<const SafetensorsStore*> stores{&st_};
        for (auto& s : extra_st_) stores.push_back(s.get());
        auto find = [&](const std::string& n) -> const TensorView& {
            for (const auto* s : stores) if (s->has(n)) return s->get(n);
            throw std::runtime_error("Fail-closed: Engram hash metadata " + n + " missing (generate it with tools/dsv41_engram_meta.py)");
        };
        const int nL = (int)c.engram_layers.size(), ng = c.engram_max_ngram, nh = c.engram_heads;
        auto take = [&](const std::string& n, const std::string& dt, const std::vector<int64_t>& shp, auto& out) {
            const auto& tv = find(n);
            if (tv.dtype != dt || tv.shape != shp) throw std::runtime_error("Fail-closed: " + n + " has the wrong dtype or shape");
            out.resize(tv.nbytes / sizeof(out[0]));
            std::memcpy(out.data(), tv.data, tv.nbytes);
        };
        ehash_.n_layers = nL;
        ehash_.max_ngram = ng;
        ehash_.n_heads = nh;
        take("engram.token_map", "I32", {c.vocab}, ehash_.token_map);
        take("engram.hash_multipliers", "I64", {nL, ng}, ehash_.multipliers);
        take("engram.hash_primes", "I64", {nL, ng - 1, nh}, ehash_.primes);
        take("engram.hash_offsets", "I64", {nL, (ng - 1) * nh}, ehash_.offsets);
        std::vector<int32_t> pad;
        take("engram.pad_id", "I32", {1}, pad);
        ehash_.pad_id = pad[0];
        for (int32_t v : ehash_.token_map)
            if (v < 0) throw std::runtime_error("Fail-closed: engram.token_map has a negative compressed id");
        if (ehash_.pad_id < 0) throw std::runtime_error("Fail-closed: engram.pad_id is negative");
        // every bucket range must fit the table (offsets + prime <= rows)
        for (int li = 0; li < nL; ++li)
            for (int col = 0; col < (ng - 1) * nh; ++col) {
                const int64_t off = ehash_.offsets[(size_t)li * (ng - 1) * nh + col], pr = ehash_.primes[(size_t)li * (ng - 1) * nh + col];
                if (pr <= 0 || off < 0) throw std::runtime_error("Fail-closed: Engram hash primes must be positive and offsets non-negative");
                const int64_t end = off + pr;
                if (end > c.engram_rows[(size_t)li]) throw std::runtime_error("Fail-closed: Engram hash range exceeds engram_num_embeddings");
            }
        std::vector<std::string> dirs{model_dir_};
        for (const auto& d : opt_.engram_dirs) dirs.push_back(d);
        estore_ = std::make_unique<DsEngramStore>(stores, dirs, c.engram_layers, c.engram_rows, opt_.engram_format,
                                                  opt_.engram_cache_rows, opt_.io_threads);
        e_cent_.assign(c.engram_layers.size(), nullptr);
        for (size_t li = 0; li < c.engram_layers.size(); ++li) {
            const auto& t = estore_->table((int)li);
            if (t.fmt != DsEngramFormat::Lm4) continue;
            e_cent_[li] = dalloc(16 * sizeof(float));
            dh2d(e_cent_[li], t.centroids, 16 * sizeof(float));
            dsync();
        }
    }
    dsync();
}

// Rotary tables, replicating precompute_freqs_cis in fp32 (powf, fp32 angle, cosf / sinf).
void DeepseekV41Model::build_rope_tables() {
    const int rd = cfg_.rope_dim, half = rd / 2, S = opt_.max_seq_len;
    auto build = [&](double base, int orig) {
        std::vector<float> freqs((size_t)half);
        for (int i = 0; i < half; ++i) freqs[(size_t)i] = 1.0f / std::pow((float)base, (float)(2 * i) / (float)rd);
        if (orig > 0) {
            auto corrected = [&](double rot) { return rd * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
            const int low = std::max((int)std::floor(corrected(cfg_.beta_fast)), 0);
            const int high = std::min((int)std::ceil(corrected(cfg_.beta_slow)), rd - 1);
            const float denom = (float)std::max((double)(high - low), 1e-3);
            for (int i = 0; i < half; ++i) {
                float ramp = ((float)i - (float)low) / denom;
                ramp = std::min(1.0f, std::max(0.0f, ramp));
                const float smooth = 1.0f - ramp;
                const float f = freqs[(size_t)i];
                freqs[(size_t)i] = f / (float)cfg_.rope_factor * (1.0f - smooth) + f * smooth;
            }
        }
        std::vector<float> t((size_t)S * half * 2);
        for (int p = 0; p < S; ++p)
            for (int i = 0; i < half; ++i) {
                const float a = (float)p * freqs[(size_t)i];
                // float cosf / sinf, as torch.polar computes them on the CPU (bit-identical to the reference
                // tables on glibc; a correctly rounded double cos differs in ~0.4% of entries by 1 ulp)
                t[((size_t)p * half + i) * 2] = std::cos(a);
                t[((size_t)p * half + i) * 2 + 1] = std::sin(a);
            }
        void* d = dev_alloc(t.size() * 4, 256);
        rt_->h2d(d, t.data(), t.size() * 4);
        rt_->sync();
        return d;
    };
    rope_main_ = build(cfg_.rope_theta, 0);
    rope_cmp_ = build(cfg_.compress_rope_theta, cfg_.orig_seq);
}

// ------------------------------------------------------------------------------------------------------------
// experts: slab layout, residency and tiers
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::setup_experts() {
    const auto& c = cfg_;
    part_off_.clear();
    size_t max_bytes = 0;
    if (exl3_) {
        for (int l = lb_; l < le_; ++l) {
            for (int e = 0; e < c.E; ++e) {
                max_bytes = std::max(max_bytes, L_[(size_t)l].exl3_meta[(size_t)e].total_bytes);
            }
        }
    } else {
        size_t off = 0;
        for (const TensorView* tv : L_[(size_t)lb_].experts[0]) {
            part_off_.push_back(off);
            if (tv) off = (off + tv->nbytes + 255) / 256 * 256;
        }
        max_bytes = off;
    }
    slot_bytes_ = moe_align_up(max_bytes);
    const int total = (le_ - lb_) * c.E;   // expert keys are local to the stage: (l - lb_) * E + e
    int slots = opt_.expert_vram_slots;
    if (slots < 0) {
        const uint64_t reserve = opt_.vram_reserve_bytes;
        const uint64_t used = rt_->alloc_device_bytes_;
        const uint64_t cap = rt_->total_vram_bytes_ > used + reserve ? rt_->total_vram_bytes_ - used - reserve : 0;
        slots = (int)std::min<uint64_t>((uint64_t)total, cap / slot_bytes_);
    }
    slots = std::min(slots, total);
    if (slots < 1) throw std::runtime_error("deepseek_v41: no VRAM left for routed experts");
    vram_slots_ = slots;
    slab_ = dev_alloc((size_t)slots * slot_bytes_, 4096);
    if (slots == total) {
        std::vector<uint32_t> pack_tmp;
        for (int l = lb_; l < le_; ++l) {
            for (int e = 0; e < c.E; ++e) {
                uint8_t* base = (uint8_t*)slab_ + (size_t)((l - lb_) * c.E + e) * slot_bytes_;
                const auto& parts = L_[(size_t)l].experts[(size_t)e];
                if (exl3_) {
                    const auto& em = L_[(size_t)l].exl3_meta[(size_t)e];
                    for (int pj = 0; pj < 3; ++pj) {
                        const int N = pj == 2 ? c.H : c.inter, Kd = pj == 2 ? c.inter : c.H;
                        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(parts[(size_t)(pj * 3)]->data),
                                            Kd, N, em.bits2[(size_t)pj], pack_tmp, 1);
                        rt_->h2d(base + em.off[(size_t)(pj * 3)], pack_tmp.data(), pack_tmp.size() * sizeof(uint32_t));
                        rt_->h2d(base + em.off[(size_t)(pj * 3 + 1)], parts[(size_t)(pj * 3 + 1)]->data, parts[(size_t)(pj * 3 + 1)]->nbytes);
                        rt_->h2d(base + em.off[(size_t)(pj * 3 + 2)], parts[(size_t)(pj * 3 + 2)]->data, parts[(size_t)(pj * 3 + 2)]->nbytes);
                        rt_->sync();
                    }
                } else {
                    for (size_t i = 0; i < parts.size(); ++i)
                        if (parts[i]) rt_->h2d(base + part_off_[i], parts[i]->data, parts[i]->nbytes);
                }
            }
            rt_->sync();
        }
        return;
    }
    vram_idx_ = std::make_unique<MoeHostTier>(total, slots);
    int hs = opt_.expert_host_slots;
    if (hs < 0 && opt_.expert_host_bytes > 0) hs = (int)std::min<uint64_t>((uint64_t)total, opt_.expert_host_bytes / slot_bytes_);
    if (hs < 0) hs = std::min(total, std::max(2 * slots, 64));
    hs = std::max(hs, std::min(slots, std::min(total, std::max(c.top_k, 16))));   // wave_max = min(vram_slots, host_slots) bounds each wave
    host_slots_ = std::min(hs, total);
    host_idx_ = std::make_unique<MoeHostTier>(total, host_slots_);
    for (int done = 0; done < host_slots_; done += 256) {
        const int n = std::min(256, host_slots_ - done);
        host_chunks_.push_back((uint8_t*)rt_->alloc_host((size_t)n * slot_bytes_, 4096));
    }
    for (size_t i = 0; i < st_.num_files(); ++i) {
        const int fb = ::open(st_.file_path((uint32_t)i).c_str(), O_RDONLY);
        if (fb < 0) throw std::runtime_error("deepseek_v41: cannot open shard " + st_.file_path((uint32_t)i));
        shard_fd_buf_.push_back(fb);
        shard_fd_dir_.push_back(::open(st_.file_path((uint32_t)i).c_str(), O_RDONLY | O_DIRECT));
    }
    pool_ = std::make_unique<MoePreadPool>(std::max(1, opt_.io_threads));
}

void DeepseekV41Model::ensure_resident(int l, const std::vector<int>& experts, std::vector<int>& slots) {
    const auto& c = cfg_;
    slots.assign(experts.size(), -1);
    if (!vram_idx_) {
        for (size_t i = 0; i < experts.size(); ++i) slots[i] = (l - lb_) * c.E + experts[i];
        tc_.vram_hit += experts.size();
        return;
    }
    ++epoch_;
    std::vector<size_t> miss;
    for (size_t i = 0; i < experts.size(); ++i) {
        const int key = (l - lb_) * c.E + experts[i];
        const int s = vram_idx_->lookup(key);
        if (s >= 0) { vram_idx_->touch(s); vram_idx_->pin(s, epoch_); slots[i] = s; ++tc_.vram_hit; }
        else miss.push_back(i);
    }
    if (miss.empty()) return;
    // Non-EXL3 reads directly into host_chunks_; drain earlier GPU h2d reads first.
    // EXL3 stages all cold NVMe reads into fresh raw_bufs so O_DIRECT I/O overlaps with
    // the GPU executing shared_expert, and drains right before writing into host_chunks_.
    if (!exl3_) rt_->sync();
    std::vector<MoePreadPool::Job> jobs;
    struct CopyItem { int vs; int hs; size_t bytes; };
    std::vector<CopyItem> copies;
    struct RepackItem { int expert; int hs; int pj; size_t raw_idx; size_t skew; };
    struct StageCopy { int hs; size_t poff; size_t raw_idx; size_t skew; size_t bytes; };
    std::vector<RepackItem> repacks;
    std::vector<StageCopy> stage_copies;
    std::vector<std::vector<uint8_t>> raw_bufs;
    for (size_t i : miss) {
        const int key = (l - lb_) * c.E + experts[i];
        const int vs = vram_idx_->take_victim(epoch_);
        if (vs < 0) throw std::runtime_error("Fail-closed: every VRAM expert slot is pinned by this wave");
        vram_idx_->assign(vs, key);
        vram_idx_->pin(vs, epoch_);
        slots[i] = vs;
        int hs = host_idx_->lookup(key);
        if (hs >= 0) {
            host_idx_->touch(hs);
            host_idx_->pin(hs, epoch_);
            ++tc_.host_hit;
        } else {
            const int keep_dup = std::max(16, host_slots_ / 4);
            hs = host_idx_->take_victim_exclusive(epoch_, keep_dup, [&](int k) { return vram_idx_->lookup(k) >= 0; });
            if (hs < 0) throw std::runtime_error("Fail-closed: every host expert slot is pinned by this wave");
            host_idx_->assign(hs, key);
            host_idx_->pin(hs, epoch_);
            uint8_t* hbase = host_chunks_[(size_t)hs / 256] + (size_t)(hs % 256) * slot_bytes_;
            const auto& parts = L_[(size_t)l].experts[(size_t)experts[i]];
            for (size_t t = 0; t < parts.size(); ++t) {
                const TensorView* tv = parts[t];
                if (!tv) continue;
                const bool is_exl3_trellis = exl3_ && (t % 3 == 0);
                const int fdd = shard_fd_dir_[tv->file_idx];
                const uint64_t a = tv->file_off & ~(uint64_t)(kMoeIoAlign - 1);
                const size_t skew = (fdd >= 0) ? (size_t)(tv->file_off - a) : 0;
                uint8_t* dst = nullptr;
                if (exl3_) {
                    const size_t ridx = raw_bufs.size();
                    raw_bufs.emplace_back(tv->nbytes + skew);
                    dst = raw_bufs.back().data();
                    if (is_exl3_trellis) {
                        repacks.push_back({experts[i], hs, (int)(t / 3), ridx, skew});
                    } else {
                        const size_t poff = L_[(size_t)l].exl3_meta[(size_t)experts[i]].off[t];
                        stage_copies.push_back({hs, poff, ridx, skew, tv->nbytes});
                    }
                } else {
                    dst = hbase + part_off_[t];
                }
                MoePreadPool::Job j;
                if (fdd >= 0) {
                    j.fd = fdd;
                    j.fd_buf = shard_fd_buf_[tv->file_idx];
                    j.direct = true;
                    j.off = a;
                    j.skew = skew;
                    j.len = moe_align_up(skew + tv->nbytes);
                    j.dst = nullptr;
                    j.copy_to = exl3_ ? dst : (dst - skew);
                    j.need = tv->nbytes;
                } else {
                    j.fd = shard_fd_buf_[tv->file_idx];
                    j.off = tv->file_off;
                    j.len = tv->nbytes;
                    j.dst = dst;
                    j.need = tv->nbytes;
                }
                jobs.push_back(j);
                tc_.ckpt_bytes += tv->nbytes;
            }
            ++tc_.ckpt_read;
        }
        const size_t copy_bytes = exl3_
            ? std::min(slot_bytes_, moe_align_up(L_[(size_t)l].exl3_meta[(size_t)experts[i]].total_bytes))
            : slot_bytes_;
        copies.push_back({vs, hs, copy_bytes});
    }
    if (!jobs.empty()) {
        const auto t_io0 = std::chrono::steady_clock::now();
        pool_->run(jobs);
        tc_.nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_io0).count();
    }
    if (exl3_) {
        // Drain any earlier GPU reads from host_chunks_ before writing newly unpacked experts into host_chunks_.
        if (!repacks.empty() || !stage_copies.empty()) rt_->sync();
        for (const auto& sc : stage_copies) {
            uint8_t* hbase = host_chunks_[(size_t)sc.hs / 256] + (size_t)(sc.hs % 256) * slot_bytes_;
            std::memcpy(hbase + sc.poff, raw_bufs[sc.raw_idx].data() + sc.skew, sc.bytes);
        }
    }
    if (!repacks.empty()) {
        const auto t_rp0 = std::chrono::steady_clock::now();
        // Cap parallel EXL3 super-tile repack concurrency to fit active (raw + packed) working sets inside L3 / 3D V-Cache.
        const int l3_cap = cpu_cache_info().recommended_exl3_repack_threads(slot_bytes_, std::max(1, opt_.io_threads));
        const int hw = std::max(1, std::min((int)repacks.size(), l3_cap));
        auto run_range = [&](size_t b0, size_t b1) {
            for (size_t r = b0; r < b1; ++r) {
                const auto& it = repacks[r];
                const auto& em = L_[(size_t)l].exl3_meta[(size_t)it.expert];
                const int N = it.pj == 2 ? c.H : c.inter, Kd = it.pj == 2 ? c.inter : c.H;
                uint8_t* hbase = host_chunks_[(size_t)it.hs / 256] + (size_t)(it.hs % 256) * slot_bytes_;
                exl3_pack_supertile_into(reinterpret_cast<const uint16_t*>(raw_bufs[it.raw_idx].data() + it.skew),
                                         Kd, N, em.bits2[(size_t)it.pj],
                                         reinterpret_cast<uint32_t*>(hbase + em.off[(size_t)(it.pj * 3)]), 1);
            }
        };
        if (hw <= 1 || repacks.size() <= 1) {
            run_range(0, repacks.size());
        } else {
            std::vector<std::thread> ths;
            ths.reserve((size_t)(hw - 1));
            const size_t chunk = (repacks.size() + (size_t)hw - 1) / (size_t)hw;
            for (int t = 1; t < hw; ++t) {
                const size_t b0 = std::min(repacks.size(), (size_t)t * chunk);
                const size_t b1 = std::min(repacks.size(), b0 + chunk);
                if (b0 < b1) ths.emplace_back(run_range, b0, b1);
            }
            run_range(0, std::min(repacks.size(), chunk));
            for (auto& th : ths) th.join();
        }
        tc_.repack_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rp0).count();
    }
    if (!copies.empty()) {
        const auto t_h2d0 = std::chrono::steady_clock::now();
        for (const auto& cp : copies) {
            const uint8_t* hbase = host_chunks_[(size_t)cp.hs / 256] + (size_t)(cp.hs % 256) * slot_bytes_;
            rt_->h2d((uint8_t*)slab_ + (size_t)cp.vs * slot_bytes_, hbase, cp.bytes);
        }
        tc_.h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();
    }
}

// ------------------------------------------------------------------------------------------------------------
// op wrappers
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::act_quant(void* x, void* q, void* s, int M, int Kd) {
    const int nb = M * Kd / 32;
    rt_->launch(K("dsv41_act_quant_fp8"), (uint32_t)nb, 1, 1, 16, 1, 1, x, q, s, Kd, nb, 0);
}
void DeepseekV41Model::act_qdq(void* x, int M, int Kd) {
    const int nb = M * Kd / 32;
    void* none = nullptr;
    rt_->launch(K("dsv41_act_quant_fp8"), (uint32_t)nb, 1, 1, 16, 1, 1, x, none, none, Kd, nb, 1);
}
void DeepseekV41Model::fp8_linear(const void* xq, const void* xs, const Fp8Lin& w, void* y, int M, int x_stride, int group_n, int y_stride) {
    rt_->launch(K("dsv41_fp8_linear"), (uint32_t)w.N, (uint32_t)((M + 7) / 8), 1, 16, 1, 1, xq, xs, w.w, w.s, y, M, w.N, w.K, x_stride, group_n, y_stride);
}
void DeepseekV41Model::fp8_linear_bf16in(const void* x, const Fp8Lin& w, void* y, int M) {
    void* q = buf("lin_q", (size_t)M * w.K);
    void* s = buf("lin_s", (size_t)M * w.K / 32);
    act_quant(const_cast<void*>(x), q, s, M, w.K);
    fp8_linear(q, s, w, y, M, w.K, 0, w.N);
}
void DeepseekV41Model::exl3_linear_raw(const void* x, void* w_pack, void* suh, void* svh, void* y,
                                       int M, int N, int Kd, int bits2, bool out_f32) {
    const int slot = exl3_bits2_index(bits2);
    if (slot < 0) throw std::runtime_error("Fail-closed: exl3_linear_raw invalid bits2=" + std::to_string(bits2));
    void* a_f16 = buf("exl3_a_f16", (size_t)M * (size_t)Kd * 2);
    rt_->launch(k_exl3_in_f16_, (uint32_t)(Kd / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                const_cast<void*>(x), suh, a_f16, M, Kd);
    const int apply_h128 = 1;
    if (out_f32) {
        if (M <= 16 && k_exl3_lmhead_dec_[(size_t)slot] != nullptr) {
            rt_->launch(k_exl3_lmhead_dec_[(size_t)slot], (uint32_t)((N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                        a_f16, w_pack, svh, y, M, N, Kd, apply_h128);
            return;
        }
        void* tmp = buf("exl3_bf16_tmp", (size_t)M * (size_t)N * 2);
        if (M <= 16) {
            rt_->launch(k_exl3_dense_dec_[(size_t)slot], (uint32_t)((N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                        a_f16, w_pack, svh, tmp, M, N, Kd, apply_h128);
        } else {
            rt_->launch(k_exl3_dense_pre_f16_[(size_t)slot], (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                        a_f16, w_pack, svh, tmp, M, N, Kd, apply_h128);
        }
        const int tot = M * N;
        rt_->launch(K("dsv41_bf16_to_f32"), (uint32_t)((tot + 255) / 256), 1u, 1u, 256u, 1u, 1u, tmp, y, tot);
        return;
    }
    if (M <= 16) {
        rt_->launch(k_exl3_dense_dec_[(size_t)slot], (uint32_t)((N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                    a_f16, w_pack, svh, y, M, N, Kd, apply_h128);
    } else {
        rt_->launch(k_exl3_dense_pre_f16_[(size_t)slot], (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                    a_f16, w_pack, svh, y, M, N, Kd, apply_h128);
    }
}
void DeepseekV41Model::ds_linear_bf16in(const void* x, const DsLin& w, void* y, int M, bool out_f32) {
    if (w.kind == DsLin::Kind::Exl3) {
        exl3_linear_raw(x, w.exl3.w_pack, w.exl3.suh, w.exl3.svh, y, M, w.N, w.K, w.exl3.bits2, out_f32);
    } else if (w.kind == DsLin::Kind::Bf16) {
        bf16_linear(x, w.bf16, y, M, w.N, w.K, out_f32);
    } else if (w.kind == DsLin::Kind::Fp8) {
        if (out_f32) throw std::runtime_error("Fail-closed: FP8 linear does not support out_f32");
        fp8_linear_bf16in(x, w.fp8, y, M);
    } else {
        throw std::runtime_error("Fail-closed: uninitialized DsLin");
    }
}
void DeepseekV41Model::bf16_linear(const void* x, const void* w, void* y, int M, int N, int Kd, bool out_f32) {
    rt_->launch(K("dsv41_bf16_linear"), (uint32_t)N, (uint32_t)((M + 7) / 8), 1, 16, 1, 1, x, w, y, M, N, Kd, Kd, out_f32 ? 1 : 0);
}
void DeepseekV41Model::rmsnorm(const void* x, const void* w, void* y, int rows, int N) {
    rt_->launch(K("dsv41_rmsnorm_bf16"), (uint32_t)rows, 1, 1, 128, 1, 1, x, w, y, N, N, N, cfg_.norm_eps);
}
void DeepseekV41Model::rope(void* x, const void* table, int n_rows, int row_stride, int rows_per_tok, int pos0, int pos_step, bool inverse) {
    const int rd = cfg_.rope_dim;
    rt_->launch(K("dsv41_rope"), (uint32_t)((rd / 2 + 15) / 16), (uint32_t)n_rows, 1, 16, 1, 1, x, table, n_rows, row_stride,
               row_stride - rd, rd, rows_per_tok, pos0, pos_step, inverse ? 1 : 0);
}

// ------------------------------------------------------------------------------------------------------------
// attention (Attention.forward + Compressor + Indexer)
// ------------------------------------------------------------------------------------------------------------

void DeepseekV41Model::attention(int l, const void* x, void* out, int S, int start_pos, void* idx_win, int nw) {
    const auto& c = cfg_;
    Layer& y = L_[(size_t)l];
    const int H = c.H, nh = c.n_heads, hd = c.head_dim;
    const void* table = y.ratio ? rope_cmp_ : rope_main_;
    // x -> fp8 once for wq_a and wkv (skipped on EXL3 checkpoints)
    void* xq = nullptr;
    void* xs = nullptr;
    void* qa = buf("at_qa", (size_t)S * c.q_lora * 2);
    if (!exl3_) {
        xq = buf("at_xq", (size_t)S * H);
        xs = buf("at_xs", (size_t)S * H / 32);
        act_quant(const_cast<void*>(x), xq, xs, S, H);
        fp8_linear(xq, xs, y.wq_a.fp8, qa, S, H, 0, c.q_lora);
    } else {
        ds_linear_bf16in(x, y.wq_a, qa, S);
    }
    void* qr = buf("at_qr", (size_t)S * c.q_lora * 2);
    rmsnorm(qa, y.q_norm, qr, S, c.q_lora);
    if (dbg_attn_) { dbg_row("dbg.attn.wq_a.out_last", qa, S - 1, c.q_lora); dbg_row("dbg.attn.q_norm.out_last", qr, S - 1, c.q_lora); }
    void* qrq = nullptr;
    void* qrs = nullptr;
    void* q = buf("at_q", (size_t)S * nh * hd * 2);
    if (!exl3_) {
        qrq = buf("at_qrq", (size_t)S * c.q_lora);
        qrs = buf("at_qrs", (size_t)S * c.q_lora / 32);
        act_quant(qr, qrq, qrs, S, c.q_lora);
        fp8_linear(qrq, qrs, y.wq_b.fp8, q, S, c.q_lora, 0, nh * hd);
    } else {
        ds_linear_bf16in(qr, y.wq_b, q, S);
    }
    if (dbg_attn_) dbg_row("dbg.attn.wq_b.out_last", q, S - 1, nh * hd);
    rope(q, table, S * nh, hd, nh, start_pos, 1, false);
    // window KV
    void* kvr = buf("at_kvr", (size_t)S * hd * 2);
    if (!exl3_) fp8_linear(xq, xs, y.wkv.fp8, kvr, S, H, 0, hd);
    else ds_linear_bf16in(x, y.wkv, kvr, S);
    void* kv = buf("at_kv", (size_t)S * hd * 2);
    rmsnorm(kvr, y.kv_norm, kv, S, hd);
    if (dbg_attn_) { dbg_row("dbg.attn.wkv.out_last", kvr, S - 1, hd); dbg_row("dbg.attn.kv_norm.out_last", kv, S - 1, hd); }
    rope(kv, table, S, hd, 1, start_pos, 1, false);
    act_qdq(kv, S, hd);
    const int win = c.window;
    const void* kv_a;
    int n_a;
    if (start_pos == 0) {
        for (int p = std::max(0, S - win); p < S; ++p) {
            // contiguous runs: [first, ring end) and [0, ...)
            const int slot = p % win;
            int run = std::min(S - p, win - slot);
            rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2, (uint8_t*)kv + (size_t)p * hd * 2, (size_t)run * hd * 2);
            p += run - 1;
        }
        kv_a = kv;
        n_a = S;
    } else {
        rt_->d2d((uint8_t*)y.win_kv + (size_t)(start_pos % win) * hd * 2, kv, (size_t)hd * 2);
        kv_a = y.win_kv;
        n_a = win;
    }
    // compressed KV + sparse indices
    int nc = 0;
    void* idx_c = idx_win;
    if (y.ratio) {
        const int r = y.ratio;
        const int end = start_pos + S;
        const int clen = end / r;
        void* latent = nullptr;
        int n_new = 0, lat_pos0 = 0;
        if (y.kv_src) {
            if (r == 1) {
                void* raw = buf("cp_raw", (size_t)S * hd * 2);
                ds_linear_bf16in(x, y.c_wkv, raw, S, false);
                latent = buf("cp_lat", (size_t)S * hd * 2);
                rmsnorm(raw, y.c_norm, latent, S, hd);
                n_new = S;
                lat_pos0 = start_pos;
            } else if (start_pos == 0) {
                void* kvf = buf("cp_kvf", (size_t)S * hd * 4);
                void* scf = buf("cp_scf", (size_t)S * hd * 4);
                ds_linear_bf16in(x, y.c_wkv, kvf, S, true);
                ds_linear_bf16in(x, y.c_wgate, scf, S, true);
                const int G = S / r, rem = S % r;
                if (rem) {
                    rt_->d2d(y.c_state_kv, (uint8_t*)kvf + (size_t)G * r * hd * 4, (size_t)rem * hd * 4);
                    rt_->d2d(y.c_state_sc, (uint8_t*)scf + (size_t)G * r * hd * 4, (size_t)rem * hd * 4);
                }
                if (G) {
                    void* raw = buf("cp_raw", (size_t)G * hd * 2);
                    rt_->launch(K("dsv41_compress_pool"), (uint32_t)(hd / 16), (uint32_t)G, 1, 16, 1, 1, kvf, scf, raw, hd, r);
                    latent = buf("cp_lat", (size_t)G * hd * 2);
                    rmsnorm(raw, y.c_norm, latent, G, hd);
                    n_new = G;
                    lat_pos0 = 0;
                }
            } else {
                const int slot = start_pos % r;
                ds_linear_bf16in(x, y.c_wkv, (uint8_t*)y.c_state_kv + (size_t)slot * hd * 4, 1, true);
                ds_linear_bf16in(x, y.c_wgate, (uint8_t*)y.c_state_sc + (size_t)slot * hd * 4, 1, true);
                if ((start_pos + 1) % r == 0) {
                    void* raw = buf("cp_raw", (size_t)hd * 2);
                    rt_->launch(K("dsv41_compress_pool"), (uint32_t)(hd / 16), 1, 1, 16, 1, 1, y.c_state_kv, y.c_state_sc, raw, hd, r);
                    latent = buf("cp_lat", (size_t)hd * 2);
                    rmsnorm(raw, y.c_norm, latent, 1, hd);
                    n_new = 1;
                    lat_pos0 = start_pos + 1 - r;
                }
            }
            sh_.cmp_kv = y.cmp_kv;
            sh_.cmp_owner = l;
            sh_.cmp_ratio = r;
        }
        // indexer (reads the latent before RoPE)
        if (y.idx_src) {
            if (clen == 0) {
                sh_.nc = 0;
            } else {
                const int ih = c.idx_heads, id = c.idx_dim;
                if (y.owns_k && n_new) {
                    void* kraw = buf("ix_kraw", (size_t)n_new * id * 2);
                    bf16_linear(latent, y.i_wk, kraw, n_new, id, hd, false);
                    void* kk = buf("ix_k", (size_t)n_new * id * 2);
                    rmsnorm(kraw, y.i_knorm, kk, n_new, id);
                    rope(kk, table, n_new, id, 1, lat_pos0, r, false);
                    rt_->launch(K("dsv41_fp4_qdq"), (uint32_t)(n_new * id / 32), 1, 1, 16, 1, 1, kk, n_new * id / 32, 0);
                    rt_->d2d((uint8_t*)y.idx_k + (size_t)(start_pos / r) * id * 2, kk, (size_t)n_new * id * 2);
                }
                if (y.owns_k) { sh_.idx_k = y.idx_k; sh_.idx_owner = l; sh_.idx_ratio = r; }
                void* qi = buf("ix_q", (size_t)S * ih * id * 2);
                if (!exl3_) fp8_linear(qrq, qrs, y.i_wq_b.fp8, qi, S, c.q_lora, 0, ih * id);
                else ds_linear_bf16in(qr, y.i_wq_b, qi, S);
                rope(qi, table, S * ih, id, ih, start_pos, 1, false);
                rt_->launch(K("dsv41_fp4_qdq"), (uint32_t)(S * ih * id / 32), 1, 1, 16, 1, 1, qi, S * ih * id / 32, 0);
                void* wv = buf("ix_w", (size_t)S * ih * 2);
                bf16_linear(x, y.i_wproj, wv, S, ih, H, false);
                const int Tc = clen;
                void* score = buf("ix_score", (size_t)S * Tc * 4);
                const int causal = start_pos == 0 ? 1 : 0;
                const float wscale = (float)(std::pow((double)id, -0.5) * std::pow((double)ih, -0.5));
                rt_->launch(K("dsv41_indexer_score"), (uint32_t)((Tc + 15) / 16), (uint32_t)S, 1, 16, 1, 1,
                           qi, sh_.idx_k, wv, score, Tc, Tc, causal, r, Tc, wscale);
                if (y.cand_src) {
                    void* keep = buf("ix_keep", (size_t)S * Tc);
                    const int nb = (Tc + c.cand_bs - 1) / c.cand_bs;
                    void* bsc = buf("ix_bscore", (size_t)S * nb * 4);
                    rt_->launch(K("dsv41_candidate_blocks"), (uint32_t)S, 1, 1, 256, 1, 1, score, keep, bsc, Tc, Tc,
                               c.cand_bs, c.cand_blocks, causal, r, Tc);
                    sh_.keep = keep;
                    sh_.keep_tc = Tc;
                }
                const int k = std::min(c.idx_topk, Tc);
                void* topk = buf("ix_topk", (size_t)S * std::max(k, 1) * 4);
                void* keep = y.uses_cand ? sh_.keep : score;
                rt_->launch(K("dsv41_topk_sorted"), (uint32_t)S, 1, 1, 256, 1, 1, score, keep, topk, Tc, Tc, k, k,
                           y.uses_cand ? 1 : 0, n_a);
                sh_.topk = topk;
                sh_.nc = k;
            }
        }
        if (latent) {
            rope(latent, table, n_new, hd, 1, lat_pos0, r, false);
            rt_->launch(K("dsv41_fp4_qdq"), (uint32_t)(n_new * hd / 32), 1, 1, 16, 1, 1, latent, n_new * hd / 32, 1);
            rt_->d2d((uint8_t*)y.cmp_kv + (size_t)(start_pos / r) * hd * 2, latent, (size_t)n_new * hd * 2);
        }
        nc = sh_.nc;
        if (nc > 0) idx_c = sh_.topk;
    }
    void* o = buf("at_o", (size_t)S * nh * hd * 2);
    const void* kv_b = y.ratio ? sh_.cmp_kv : kv_a;
    const float scale = (float)std::pow((double)hd, -0.5);
    rt_->launch(K("dsv41_sparse_attn"), (uint32_t)(nh / 4), (uint32_t)S, 1, 64, 1, 1, q, kv_a, kv_b, y.sink, idx_win, idx_c, o,
               nh, n_a, nw, nc, scale);
    rope(o, table, S * nh, hd, nh, start_pos, 1, true);
    // grouped low-rank output: block-diagonal wo_a -> wo_b
    const int D = nh * hd;
    void* wa = buf("at_wa", (size_t)S * c.o_groups * c.o_lora * 2);
    if (!y.wo_a_slices.empty()) {
        const int g_in = D / c.o_groups;
        const int wa_stride = c.o_groups * c.o_lora;
        void* slice_in = S > 1 ? buf("at_o_slice", (size_t)S * (size_t)g_in * 2) : nullptr;
        void* slice_out = S > 1 ? buf("at_wa_slice", (size_t)S * (size_t)c.o_lora * 2) : nullptr;
        for (int g = 0; g < c.o_groups; ++g) {
            const auto& sl = y.wo_a_slices[(size_t)g];
            if (S == 1) {
                const void* src_g = (const uint8_t*)o + (size_t)g * (size_t)g_in * 2;
                void* dst_g = (uint8_t*)wa + (size_t)g * (size_t)c.o_lora * 2;
                exl3_linear_raw(src_g, sl.w_pack, sl.suh, sl.svh, dst_g, 1, c.o_lora, g_in, sl.bits2, false);
            } else {
                rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((g_in + 255) / 256), (uint32_t)S, 1u, 256u, 1u, 1u,
                            o, slice_in, S, D, g * g_in, g_in, 0, g_in);
                exl3_linear_raw(slice_in, sl.w_pack, sl.suh, sl.svh, slice_out, S, c.o_lora, g_in, sl.bits2, false);
                rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((c.o_lora + 255) / 256), (uint32_t)S, 1u, 256u, 1u, 1u,
                            slice_out, wa, S, c.o_lora, 0, wa_stride, g * c.o_lora, c.o_lora);
            }
        }
    } else {
        void* oq = buf("at_oq", (size_t)S * D);
        void* os = buf("at_os", (size_t)S * D / 32);
        act_quant(o, oq, os, S, D);
        fp8_linear(oq, os, y.wo_a.fp8, wa, S, D, c.o_lora, c.o_groups * c.o_lora);
    }
    ds_linear_bf16in(wa, y.wo_b, out, S);
    if (dbg_attn_) { dbg_row("dbg.attn.wo_b.in_last", wa, S - 1, c.o_groups * c.o_lora); dbg_row("dbg.attn.wo_b.out_last", out, S - 1, H); }
}

// ------------------------------------------------------------------------------------------------------------
// MoE (Gate + routed MXFP4 experts in slab slots + FP8 shared expert)
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::moe(int l, const void* x, void* out, int S) {
    const auto& c = cfg_;
    Layer& y = L_[(size_t)l];
    const int H = c.H, I = c.inter, k = c.top_k;
    void* d_idx = buf("moe_idx", (size_t)S * k * 4);
    void* d_w = buf("moe_w", (size_t)S * k * 4);
    rt_->launch(K("dsv41_router"), (uint32_t)S, 1, 1, 256, 1, 1, x, y.gate_w, y.gate_b, d_idx, d_w, H, c.E, k,
               c.norm_topk ? 1 : 0, c.route_scale);
    std::vector<int32_t> idx((size_t)S * k);
    std::vector<float> wt((size_t)S * k);
    rt_->sync();
    rt_->d2h(idx.data(), d_idx, idx.size() * 4);
    rt_->d2h(wt.data(), d_w, wt.size() * 4);
    rt_->sync();
    if (opt_.capture_taps && l < 3 && pos_ == 0) {
        auto& o = dbg_["layer" + std::to_string(l) + ".gate.idx_last"];
        o.assign(idx.end() - k, idx.end());
    }
    void* xq = nullptr;
    void* xs = nullptr;
    void* g = buf("moe_sg", (size_t)S * I * 2);
    void* u = buf("moe_su", (size_t)S * I * 2);
    if (!exl3_) {
        xq = buf("moe_xq", (size_t)S * H);
        xs = buf("moe_xs", (size_t)S * H / 32);
        act_quant(const_cast<void*>(x), xq, xs, S, H);
        fp8_linear(xq, xs, y.sw1.fp8, g, S, H, 0, I);
        fp8_linear(xq, xs, y.sw3.fp8, u, S, H, 0, I);
    } else {
        ds_linear_bf16in(x, y.sw1, g, S);
        ds_linear_bf16in(x, y.sw3, u, S);
    }
    void* hsh = buf("moe_sh", (size_t)S * I * 2);
    void* none = nullptr;
    rt_->launch(K("dsv41_swiglu"), (uint32_t)((I + 15) / 16), (uint32_t)S, 1, 16, 1, 1, g, u, none, hsh, I, c.swiglu_limit, 0);
    void* ys = buf("moe_ys", (size_t)S * H * 2);
    ds_linear_bf16in(hsh, y.sw2, ys, S);
    // routed pairs, grouped by expert (ascending), tokens ascending inside an expert
    const int P = S * k;
    std::vector<std::vector<int>> by_e((size_t)c.E);
    for (int t = 0; t < S; ++t)
        for (int j = 0; j < k; ++j) {
            const int e = idx[(size_t)t * k + j];
            if (e < 0 || e >= c.E) throw std::runtime_error("deepseek_v41: router produced an invalid expert id");
            by_e[(size_t)e].push_back(t * k + j);
        }
    std::vector<int> experts, first;
    std::vector<int32_t> tok_of_pair, pair_ids, order((size_t)P);
    std::vector<float> w_of_pair;
    std::vector<int> pair_of_flat((size_t)P);
    for (int e = 0; e < c.E; ++e) {
        if (by_e[(size_t)e].empty()) continue;
        experts.push_back(e);
        first.push_back((int)tok_of_pair.size());
        for (int f : by_e[(size_t)e]) {
            pair_of_flat[(size_t)f] = (int)tok_of_pair.size();
            tok_of_pair.push_back(f / k);
            w_of_pair.push_back(wt[(size_t)f]);
        }
    }
    first.push_back(P);
    for (int p = 0; p < P; ++p) pair_ids.push_back(p);
    for (int t = 0; t < S; ++t) {
        // combine order: the token's pairs by ascending expert id (MoE.forward loops experts in order)
        std::vector<std::pair<int, int>> ps;
        for (int j = 0; j < k; ++j) ps.push_back({idx[(size_t)t * k + j], pair_of_flat[(size_t)t * k + j]});
        std::sort(ps.begin(), ps.end());
        for (int j = 0; j < k; ++j) order[(size_t)t * k + j] = ps[(size_t)j].second;
    }
    void* d_tok = buf("moe_tok", (size_t)P * 4);
    void* d_pid = buf("moe_pid", (size_t)P * 4);
    void* d_pw = buf("moe_pw", (size_t)P * 4);
    void* d_ord = buf("moe_ord", (size_t)P * 4);
    rt_->h2d(d_tok, tok_of_pair.data(), (size_t)P * 4);
    rt_->h2d(d_pid, pair_ids.data(), (size_t)P * 4);
    rt_->h2d(d_pw, w_of_pair.data(), (size_t)P * 4);
    rt_->h2d(d_ord, order.data(), (size_t)P * 4);
    rt_->sync();
    void* gp = buf("moe_gp", (size_t)P * I * 2);
    void* up = buf("moe_up", (size_t)P * I * 2);
    void* hp = buf("moe_hp", (size_t)P * I * 2);
    void* hq = buf("moe_hq", (size_t)P * I);
    void* hsc = buf("moe_hs", (size_t)P * I / 32);
    void* yp = buf("moe_yp", (size_t)P * H * 2);
    // XeBit3: rotate the FP8-quant-dequantized activations once per call (rows = tokens)
    void* xr = nullptr;
    void* hr = nullptr;
    if (x3_) {
        void* xd = buf("moe_xd", (size_t)S * H * 2);
        rt_->d2d(xd, x, (size_t)S * H * 2);
        act_qdq(xd, S, H);
        xr = buf("moe_xr", (size_t)S * H * 4);
        rt_->launch(K("dsv41_hadamard128"), (uint32_t)(H / 128), (uint32_t)S, 1, 16, 1, 1, xd, signs_H_, xr, H, H);
        hr = buf("moe_hr", (size_t)P * I * 4);
    }
    auto off = [&](int part) { return (uint64_t)part_off_[(size_t)part]; };
    const int has_bc = x3_bc_ ? 1 : 0;
    const int wave_max = vram_idx_ ? std::min(vram_slots_, host_slots_) : (int)experts.size();
    std::vector<int32_t> tiles;
    std::vector<int> slots;
    for (size_t w0 = 0; w0 < experts.size(); w0 += (size_t)wave_max) {
        const size_t w1 = std::min(experts.size(), w0 + (size_t)wave_max);
        std::vector<int> wave(experts.begin() + (long)w0, experts.begin() + (long)w1);
        ensure_resident(l, wave, slots);
        ++tc_.waves;
        tiles.clear();
        for (size_t i = 0; i < wave.size(); ++i) {
            const int a = first[w0 + i], b = first[w0 + i + 1];
            for (int p = a; p < b; p += 8) { tiles.push_back(slots[i]); tiles.push_back(p); tiles.push_back(std::min(8, b - p)); }
        }
        const int nt = (int)tiles.size() / 3;
        void* d_tiles = buf("moe_tiles", tiles.size() * 4);
        rt_->h2d(d_tiles, tiles.data(), tiles.size() * 4);
        rt_->sync();
        const int pa = first[w0], pb = first[w1], np = pb - pa;
        const uint64_t sb = slot_bytes_;
        void* hpa = (uint8_t*)hp + (size_t)pa * I * 2;
        if (exl3_) {
            void* d_x_gather = S > 1 ? buf("moe_exl3_x", (size_t)P * (size_t)H * 2) : nullptr;
            for (size_t i = 0; i < wave.size(); ++i) {
                const int e = wave[i];
                const int a = first[w0 + i], b = first[w0 + i + 1], ne = b - a;
                const auto& em = y.exl3_meta[(size_t)e];
                uint8_t* base = (uint8_t*)slab_ + (size_t)slots[i] * slot_bytes_;
                const void* x_in = x;
                if (S > 1) {
                    rt_->launch(K("dsv41_gather_rows_bf16"), (uint32_t)((H + 255) / 256), (uint32_t)ne, 1u, 256u, 1u, 1u,
                                x, (uint8_t*)d_tok + (size_t)a * 4, d_x_gather, ne, H);
                    x_in = d_x_gather;
                }
                void* gp_e = (uint8_t*)gp + (size_t)a * (size_t)I * 2;
                void* up_e = (uint8_t*)up + (size_t)a * (size_t)I * 2;
                exl3_linear_raw(x_in, base + em.off[0], base + em.off[1], base + em.off[2], gp_e, ne, I, H, em.bits2[0], false);
                exl3_linear_raw(x_in, base + em.off[3], base + em.off[4], base + em.off[5], up_e, ne, I, H, em.bits2[1], false);
            }
            rt_->launch(K("dsv41_swiglu"), (uint32_t)((I + 15) / 16), (uint32_t)np, 1, 16, 1, 1,
                        (uint8_t*)gp + (size_t)pa * I * 2, (uint8_t*)up + (size_t)pa * I * 2,
                        (uint8_t*)d_pw + (size_t)pa * 4, hpa, I, c.swiglu_limit, 1);
            for (size_t i = 0; i < wave.size(); ++i) {
                const int e = wave[i];
                const int a = first[w0 + i], b = first[w0 + i + 1], ne = b - a;
                const auto& em = y.exl3_meta[(size_t)e];
                uint8_t* base = (uint8_t*)slab_ + (size_t)slots[i] * slot_bytes_;
                void* hp_e = (uint8_t*)hp + (size_t)a * (size_t)I * 2;
                void* yp_e = (uint8_t*)yp + (size_t)a * (size_t)H * 2;
                exl3_linear_raw(hp_e, base + em.off[6], base + em.off[7], base + em.off[8], yp_e, ne, H, I, em.bits2[2], false);
            }
            continue;
        }
        if (!x3_) {
            rt_->launch(K("dsv41_moe_fp4_linear"), (uint32_t)I, (uint32_t)nt, 1, 16, 1, 1, xq, xs, slab_, d_tiles, d_tok, gp, I, H, sb, off(0), off(1));
            rt_->launch(K("dsv41_moe_fp4_linear"), (uint32_t)I, (uint32_t)nt, 1, 16, 1, 1, xq, xs, slab_, d_tiles, d_tok, up, I, H, sb, off(2), off(3));
        } else {
            const uint32_t gx = (uint32_t)((I + 15) / 16);
            rt_->launch(K("dsv41_moe_x3_linear"), gx, (uint32_t)nt, 1, 16, 1, 1, xr, slab_, d_tiles, d_tok, gp, I, H, sb, off(0), off(1), off(2), off(3), has_bc);
            rt_->launch(K("dsv41_moe_x3_linear"), gx, (uint32_t)nt, 1, 16, 1, 1, xr, slab_, d_tiles, d_tok, up, I, H, sb, off(4), off(5), off(6), off(7), has_bc);
        }
        rt_->launch(K("dsv41_swiglu"), (uint32_t)((I + 15) / 16), (uint32_t)np, 1, 16, 1, 1, (uint8_t*)gp + (size_t)pa * I * 2,
                   (uint8_t*)up + (size_t)pa * I * 2, (uint8_t*)d_pw + (size_t)pa * 4, hpa, I, c.swiglu_limit, 1);
        if (!x3_) {
            act_quant(hpa, (uint8_t*)hq + (size_t)pa * I, (uint8_t*)hsc + (size_t)pa * I / 32, np, I);
            rt_->launch(K("dsv41_moe_fp4_linear"), (uint32_t)H, (uint32_t)nt, 1, 16, 1, 1, hq, hsc, slab_, d_tiles, d_pid, yp, H, I, sb, off(4), off(5));
        } else {
            act_qdq(hpa, np, I);
            rt_->launch(K("dsv41_hadamard128"), (uint32_t)(I / 128), (uint32_t)np, 1, 16, 1, 1, hpa, signs_I_, (uint8_t*)hr + (size_t)pa * I * 4, I, I);
            rt_->launch(K("dsv41_moe_x3_linear"), (uint32_t)((H + 15) / 16), (uint32_t)nt, 1, 16, 1, 1, hr, slab_, d_tiles, d_pid, yp, H, I, sb,
                        off(8), off(9), off(10), off(11), has_bc);
        }
    }
    rt_->launch(K("dsv41_moe_combine"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, yp, d_ord, ys, out, H, k);
}

// ------------------------------------------------------------------------------------------------------------
// Engram (Engram.forward): rows from the host store -> dequant -> FP8 wkv -> gate + injection into the 4 copies
// ------------------------------------------------------------------------------------------------------------
// Fetch Engram rows of engram layer li (FP8 or LM4) and decode them on the GPU to bf16 [rows.size(), 256].
void* DeepseekV41Model::engram_rows(int li, const std::vector<int64_t>& r) {
    const auto& tab = estore_->table(li);
    std::vector<uint8_t> codes(r.size() * (size_t)tab.payload), scales(r.size() * DsEngramStore::kScaleBytes);
    estore_->fetch(li, r.data(), r.size(), codes.data(), scales.data());
    void* dc = buf("eg_codes", codes.size());
    void* ds = buf("eg_scales", scales.size());
    rt_->h2d(dc, codes.data(), codes.size());
    rt_->h2d(ds, scales.data(), scales.size());
    rt_->sync();
    const int n = (int)(r.size() * 256);
    void* e_in = buf("eg_in", (size_t)n * 2);
    if (tab.fmt == DsEngramFormat::Lm4)
        rt_->launch(K("dsv41_engram_dequant_lm4"), (uint32_t)((n + 15) / 16), 1, 1, 16, 1, 1, dc, ds, e_cent_[(size_t)li], e_in, n);
    else
        rt_->launch(K("dsv41_engram_dequant"), (uint32_t)((n + 15) / 16), 1, 1, 16, 1, 1, dc, ds, e_in, n);
    return e_in;
}

std::vector<float> DeepseekV41Model::debug_engram_rows(int li, const std::vector<int64_t>& rows) {
    void* e = engram_rows(li, rows);
    dbg_row("dbg.engram", e, 0, (int)rows.size() * 256);
    return dbg_.at("dbg.engram");
}

void DeepseekV41Model::engram(int li, void* h, int S, const std::vector<int64_t>& rows) {
    const auto& c = cfg_;
    const int l = c.engram_layers[(size_t)li];
    Layer& y = L_[(size_t)l];
    const int nL = (int)c.engram_layers.size(), C = ehash_.cols();
    std::vector<int64_t> r((size_t)S * C);
    for (int t = 0; t < S; ++t)
        for (int j = 0; j < C; ++j) r[(size_t)t * C + j] = rows[((size_t)t * nL + li) * C + j];
    void* e_in = engram_rows(li, r);
    void* kv = buf("eg_kv", (size_t)S * y.e_wkv.N * 2);
    ds_linear_bf16in(e_in, y.e_wkv, kv, S);
    const float inv_sqrt_dim = (float)std::pow((double)c.H, -0.5);
    void* none = nullptr;
    rt_->launch(K("dsv41_engram_inject"), (uint32_t)c.hc, (uint32_t)S, 1, 256, 1, 1, h, kv, y.e_wqk, c.H, c.norm_eps, inv_sqrt_dim, 0, none);
}

// ------------------------------------------------------------------------------------------------------------
// forward
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::reset() {
    pos_ = 0;
    ehash_.history.clear();
    sh_ = SharedAttn{};
    exported_.clear();
}

int DeepseekV41Model::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits) {
    if (lb_ != 0 || le_ != cfg_.n_layers) throw std::runtime_error("deepseek_v41: forward() needs every layer; use a pipeline for stages");
    return forward_stage(tokens, start_pos, nullptr, logits);
}

// Shared attention state for the next stage. Persistent caches (compressed KV, index keys) go incrementally: only the
// rows not sent before for that owner layer. Per-call state (top-k indices, candidate mask) goes whole.
void DeepseekV41Model::export_shared(DsStageState& io, int S) {
    const int end = io.start_pos + S;
    // key = owner * 2 + kind: one layer can own both a compressed-KV cache (kind 0) and an index-key cache (kind 1)
    auto rows = [&](int owner, int kind, int ratio, void* dev, int width, int& from, int& to, std::vector<uint16_t>& out) {
        from = to = 0;
        out.clear();
        if (owner < 0) return;
        to = end / ratio;
        auto it = exported_.find(owner * 2 + kind);
        from = it == exported_.end() ? 0 : std::min(it->second, to);
        if (to > from) {
            out.resize((size_t)(to - from) * width);
            rt_->d2h(out.data(), (uint8_t*)dev + (size_t)from * width * 2, out.size() * 2);
        }
        exported_[owner * 2 + kind] = to;
    };
    io.cmp_owner = sh_.cmp_owner;
    io.cmp_ratio = sh_.cmp_ratio;
    rows(sh_.cmp_owner, 0, sh_.cmp_ratio, sh_.cmp_kv, cfg_.head_dim, io.cmp_from, io.cmp_to, io.cmp_kv);
    io.idx_owner = sh_.idx_owner;
    io.idx_ratio = sh_.idx_ratio;
    rows(sh_.idx_owner, 1, sh_.idx_ratio, sh_.idx_k, cfg_.idx_dim, io.idx_from, io.idx_to, io.idx_k);
    io.nc = sh_.nc;
    io.topk.resize((size_t)S * sh_.nc);
    if (sh_.nc > 0) rt_->d2h(io.topk.data(), sh_.topk, io.topk.size() * 4);
    io.keep_tc = sh_.keep ? sh_.keep_tc : 0;
    io.keep.resize((size_t)S * io.keep_tc);
    if (io.keep_tc > 0) rt_->d2h(io.keep.data(), sh_.keep, io.keep.size());
    rt_->sync();
}

void DeepseekV41Model::import_shared(const DsStageState& io, int S) {
    const auto& c = cfg_;
    auto mirror = [&](int owner, int kind, int ratio, int width) -> void* {
        auto& m = mirror_[owner * 2 + kind];
        if (!m) {
            const size_t bytes = (size_t)(opt_.max_seq_len / ratio) * width * 2;
            m = dev_alloc(bytes, 256);
        }
        return m;
    };
    sh_ = SharedAttn{};
    if (io.cmp_owner >= 0) {
        void* m = mirror(io.cmp_owner, 0, io.cmp_ratio, c.head_dim);
        if (io.cmp_to > io.cmp_from)
            rt_->h2d((uint8_t*)m + (size_t)io.cmp_from * c.head_dim * 2, io.cmp_kv.data(), io.cmp_kv.size() * 2);
        rt_->sync();   // io's host vectors are rewritten by the next export
        sh_.cmp_kv = m;
        sh_.cmp_owner = io.cmp_owner;
        sh_.cmp_ratio = io.cmp_ratio;
    }
    if (io.idx_owner >= 0) {
        void* m = mirror(io.idx_owner, 1, io.idx_ratio, c.idx_dim);
        if (io.idx_to > io.idx_from)
            rt_->h2d((uint8_t*)m + (size_t)io.idx_from * c.idx_dim * 2, io.idx_k.data(), io.idx_k.size() * 2);
        rt_->sync();
        sh_.idx_k = m;
        sh_.idx_owner = io.idx_owner;
        sh_.idx_ratio = io.idx_ratio;
    }
    sh_.nc = io.nc;
    if (io.nc > 0) {
        sh_.topk = buf("ix_topk", io.topk.size() * 4);
        rt_->h2d(sh_.topk, io.topk.data(), io.topk.size() * 4);
        rt_->sync();
    }
    if (io.keep_tc > 0) {
        sh_.keep = buf("ix_keep", io.keep.size());
        sh_.keep_tc = io.keep_tc;
        rt_->h2d(sh_.keep, io.keep.data(), io.keep.size());
        rt_->sync();
    }
    (void)S;
}

int DeepseekV41Model::forward_stage(const std::vector<int32_t>& tokens, int start_pos, DsStageState* io,
                                    std::vector<float>* logits) {
    const auto& c = cfg_;
    const int S = (int)tokens.size(), H = c.H, hcH = c.hc * H;
    const bool first = lb_ == 0, last_stage = le_ == c.n_layers;
    if ((!first || !last_stage) && !io) throw std::runtime_error("deepseek_v41: a pipeline stage needs a stage state");
    if (S < 1) throw std::runtime_error("deepseek_v41: empty forward");
    if (start_pos == 0) reset();
    else if (S != 1 || start_pos != pos_) throw std::runtime_error("deepseek_v41: after the prefill every call is one token at the next position");
    if (start_pos + S > opt_.max_seq_len) throw std::runtime_error("deepseek_v41: context exceeds max_seq_len");
    for (int t : tokens) if (t < 0 || t >= c.vocab) throw std::runtime_error("deepseek_v41: token id out of range");

    void* d_ids = buf("ids", (size_t)S * 4);
    void* pm = buf("pm_a", (size_t)S * c.hc * 4);
    void* pm_next = buf("pm_b", (size_t)S * c.hc * 4);
    void* h = buf("h_a", (size_t)S * hcH * 2);
    void* h2 = buf("h_b", (size_t)S * hcH * 2);
    if (first) {
        rt_->h2d(d_ids, tokens.data(), (size_t)S * 4);
        // identity pre-mix (one-hot on copy 0)
        std::vector<float> pm0((size_t)S * c.hc, 0.0f);
        for (int t = 0; t < S; ++t) pm0[(size_t)t * c.hc] = 1.0f;
        rt_->h2d(pm, pm0.data(), pm0.size() * 4);
        rt_->sync();
    } else {
        if (io->start_pos != start_pos || (int)io->h.size() != S * hcH || (int)io->pm.size() != S * c.hc)
            throw std::runtime_error("deepseek_v41: stage state does not match this call");
        rt_->h2d(h, io->h.data(), io->h.size() * 2);
        rt_->h2d(pm, io->pm.data(), io->pm.size() * 4);
        rt_->sync();
        import_shared(*io, S);
    }
    // window indices (get_window_topk_idxs)
    const int win = c.window;
    int nw;
    std::vector<int32_t> iw;
    if (start_pos == 0) {
        nw = std::min(S, win);
        iw.resize((size_t)S * nw);
        for (int t = 0; t < S; ++t)
            for (int j = 0; j < nw; ++j) {
                const int v = std::max(t - win + 1, 0) + j;
                iw[(size_t)t * nw + j] = v > t ? -1 : v;
            }
    } else {
        nw = win;
        const int oldest = start_pos % win + 1;
        for (int j = oldest; j < win; ++j) iw.push_back(j > start_pos ? -1 : j);
        for (int j = 0; j < oldest; ++j) iw.push_back(j > start_pos ? -1 : j);
    }
    void* d_iw = buf("idx_win", iw.size() * 4);
    rt_->h2d(d_iw, iw.data(), iw.size() * 4);
    rt_->sync();

    std::vector<int64_t> erows;
    if (estore_) ehash_.hash(tokens.data(), S, start_pos, erows);

    if (first) rt_->launch(K("dsv41_embed_expand"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, d_ids, embed_, h, H);
    void* pre_a = buf("pre_a", (size_t)S * 16), *post_a = buf("post_a", (size_t)S * 16), *comb_a = buf("comb_a", (size_t)S * 64);
    void* post_f = buf("post_f", (size_t)S * 16), *comb_f = buf("comb_f", (size_t)S * 64);
    void* xa = buf("x_a", (size_t)S * H * 2);
    void* xn = buf("x_n", (size_t)S * H * 2);
    void* sub = buf("x_sub", (size_t)S * H * 2);
    std::vector<uint16_t> tap((size_t)hcH);
    for (int l = lb_; l < le_; ++l) {
        Layer& y = L_[(size_t)l];
        const bool dbg_full = opt_.capture_taps && start_pos == 0 && l == 1;
        if (dbg_full && y.engram >= 0) dbg_row("layer1.engram.in_full", h, 0, S * hcH);
        if (y.engram >= 0) engram(y.engram, h, S, erows);
        if (dbg_full && y.engram >= 0) dbg_row("layer1.engram.out_full", h, 0, S * hcH);
        // attention sub-block
        rt_->launch(K("dsv41_hc_mix_sinkhorn"), (uint32_t)S, 1, 1, 256, 1, 1, h, y.hc_attn_fn, y.hc_attn_scale, y.hc_attn_base,
                   pre_a, post_a, comb_a, hcH, c.norm_eps, c.hc_eps, c.sinkhorn);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, h, pm, xa, H);
        rmsnorm(xa, y.attn_norm, xn, S, H);
        const bool dbg = opt_.capture_taps && start_pos == 0 && l < 3;
        const std::string lk = "layer" + std::to_string(l);
        if (dbg) { dbg_row(lk + ".attn.in_last", xn, S - 1, H); dbg_row(lk + ".attn.in_full", xn, 0, S * H); }
        attention(l, xn, sub, S, start_pos, d_iw, nw);
        if (dbg) dbg_row(lk + ".attn.out_last", sub, S - 1, H);
        if (dbg && l == 1) dbg_row(lk + ".attn.out_full", sub, 0, S * H);
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, sub, h, post_a, comb_a, h2, H);
        std::swap(h, h2);
        // FFN sub-block (its pre-mix is the one the attention sub-block computed; it produces the next layer's)
        rt_->launch(K("dsv41_hc_mix_sinkhorn"), (uint32_t)S, 1, 1, 256, 1, 1, h, y.hc_ffn_fn, y.hc_ffn_scale, y.hc_ffn_base,
                   pm_next, post_f, comb_f, hcH, c.norm_eps, c.hc_eps, c.sinkhorn);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, h, pre_a, xa, H);
        rmsnorm(xa, y.ffn_norm, xn, S, H);
        if (dbg) dbg_row(lk + ".ffn.in_last", xn, S - 1, H);
        if (dbg && l == 1) dbg_row(lk + ".ffn.in_full", xn, 0, S * H);
        moe(l, xn, sub, S);
        if (dbg) dbg_row(lk + ".ffn.out_last", sub, S - 1, H);
        if (dbg && l == 1) dbg_row(lk + ".ffn.out_full", sub, 0, S * H);
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, sub, h, post_f, comb_f, h2, H);
        std::swap(h, h2);
        std::swap(pm, pm_next);
        if (opt_.capture_taps && start_pos == 0 && l <= 1) dbg_row("layer" + std::to_string(l) + ".out_full", h, 0, S * hcH);
        if (opt_.capture_taps) {
            rt_->sync();
            rt_->d2h(tap.data(), (uint8_t*)h + (size_t)(S - 1) * hcH * 2, (size_t)hcH * 2);
            rt_->sync();
            auto& o = taps_[(size_t)l];
            o.resize((size_t)hcH);
            for (int i = 0; i < hcH; ++i) {
                const uint32_t u = (uint32_t)tap[(size_t)i] << 16;
                std::memcpy(&o[(size_t)i], &u, 4);
            }
        }
    }
    if (!last_stage) {
        io->start_pos = start_pos;
        io->h.resize((size_t)S * hcH);
        io->pm.resize((size_t)S * c.hc);
        rt_->sync();
        rt_->d2h(io->h.data(), h, io->h.size() * 2);
        rt_->d2h(io->pm.data(), pm, io->pm.size() * 4);
        export_shared(*io, S);
        pos_ = start_pos + S;
        return -1;
    }
    // collapse the last position, final norm, fp32 head
    void* last = buf("last", (size_t)H * 2);
    void* lastn = buf("lastn", (size_t)H * 2);
    rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), 1, 1, 16, 1, 1, (uint8_t*)h + (size_t)(S - 1) * hcH * 2,
               (uint8_t*)pm + (size_t)(S - 1) * c.hc * 4, last, H);
    rmsnorm(last, final_norm_, lastn, 1, H);
    void* lg = buf("logits", (size_t)c.vocab * 4);
    if (head_exl3_.w_pack != nullptr) {
        exl3_linear_raw(lastn, head_exl3_.w_pack, head_exl3_.suh, head_exl3_.svh, lg, 1, c.vocab, H, head_exl3_.bits2, true);
    } else {
        bf16_linear(lastn, head_, lg, 1, c.vocab, H, true);
    }
    void* d_tok = buf("argmax", 4);
    rt_->launch(K("dsv41_argmax"), 1, 1, 1, 256, 1, 1, lg, d_tok, c.vocab);
    int32_t tok = 0;
    rt_->sync();
    rt_->d2h(&tok, d_tok, 4);
    if (logits) {
        logits->resize((size_t)c.vocab);
        rt_->d2h(logits->data(), lg, (size_t)c.vocab * 4);
    }
    rt_->sync();
    pos_ = start_pos + S;
    return tok;
}

void DeepseekV41Model::dbg_row(const std::string& key, const void* x, int row, int n) {
    std::vector<uint16_t> b((size_t)n);
    rt_->sync();
    rt_->d2h(b.data(), (const uint8_t*)x + (size_t)row * n * 2, (size_t)n * 2);
    rt_->sync();
    auto& o = dbg_[key];
    o.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t)b[(size_t)i] << 16;
        std::memcpy(&o[(size_t)i], &u, 4);
    }
}

std::vector<float> DeepseekV41Model::debug_moe(int l, const std::vector<uint16_t>& rows) {
    const int H = cfg_.H, n = (int)(rows.size() / (size_t)H);
    void* in = buf("dbg_in", rows.size() * 2);
    void* out = buf("dbg_out", rows.size() * 2);
    rt_->h2d(in, rows.data(), rows.size() * 2);
    rt_->sync();
    const int saved = pos_;
    pos_ = -1;   // keep the prefill gate tap untouched
    moe(l, in, out, n);
    pos_ = saved;
    dbg_row("dbg.moe", out, 0, n * H);
    return dbg_.at("dbg.moe");
}

std::vector<float> DeepseekV41Model::debug_attention(int l, const std::vector<uint16_t>& rows) {
    const auto& c = cfg_;
    const int H = c.H, S = (int)(rows.size() / (size_t)H);
    reset();
    void* in = buf("dbg_in", rows.size() * 2);
    void* out = buf("dbg_out", rows.size() * 2);
    rt_->h2d(in, rows.data(), rows.size() * 2);
    rt_->sync();
    const int nw = std::min(S, c.window);
    std::vector<int32_t> iw((size_t)S * nw);
    for (int t = 0; t < S; ++t)
        for (int j = 0; j < nw; ++j) {
            const int v = std::max(t - c.window + 1, 0) + j;
            iw[(size_t)t * nw + j] = v > t ? -1 : v;
        }
    void* d_iw = buf("dbg_iw", iw.size() * 4);
    rt_->h2d(d_iw, iw.data(), iw.size() * 4);
    rt_->sync();
    dbg_attn_ = true;
    attention(l, in, out, S, 0, d_iw, nw);
    dbg_attn_ = false;
    dbg_row("dbg.attn", out, S - 1, H);
    return dbg_.at("dbg.attn");
}

std::string DeepseekV41Model::describe() const {
    const auto& c = cfg_;
    char b[512];
    std::snprintf(b, sizeof(b), "DeepSeek-V4.1 H=%d L=%d [%d,%d) heads=%dx%d E=%d top%d I=%d | experts: %d VRAM slots of %.2f MiB (%s), host tier %d slots | %s",
                  c.H, c.n_layers, lb_, le_, c.n_heads, c.head_dim, c.E, c.top_k, c.inter, vram_slots_, slot_bytes_ / 1048576.0,
                  vram_idx_ ? "LRU offload" : "all resident", host_slots_, estore_ ? estore_->describe().c_str() : "no engram");
    return b;
}

std::string DeepseekV41Model::tier_stats() const {
    char b[384];
    std::snprintf(b, sizeof(b), "vram_hit=%llu host_hit=%llu ckpt_read=%llu (%.1f MiB, nvme=%.1fms repack=%.1fms h2d=%.1fms) waves=%llu engram_rows hit=%llu (l3_hit=%llu) miss=%llu",
                  (unsigned long long)tc_.vram_hit, (unsigned long long)tc_.host_hit, (unsigned long long)tc_.ckpt_read,
                  tc_.ckpt_bytes / 1048576.0, tc_.nvme_ms, tc_.repack_ms, tc_.h2d_ms, (unsigned long long)tc_.waves,
                  (unsigned long long)(estore_ ? estore_->hits() : 0),
                  (unsigned long long)(estore_ ? estore_->l3_hits() : 0),
                  (unsigned long long)(estore_ ? estore_->misses() : 0));
    return b;
}

// ------------------------------------------------------------------------------------------------------------
// pipeline
// ------------------------------------------------------------------------------------------------------------
uint64_t ds_host_mem_available_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit)
        if (key == "MemAvailable:") return kb * 1024ull;
    throw std::runtime_error("deepseek_v41: cannot read MemAvailable from /proc/meminfo");
}

DsPipelinePlan ds_plan_pipeline(const DsPipelinePlanInput& in, int pp) {
    const int L = (int)in.layer_bytes.size(), D = (int)in.device_cap.size();
    if (L < 1 || (int)in.layer_dense.size() != L) throw std::runtime_error("deepseek_v41 pipeline: bad layer sizes");
    if (D < 1) throw std::runtime_error("deepseek_v41 pipeline: no device");
    if (pp < 0 || pp > D) throw std::runtime_error("deepseek_v41 pipeline: --pp " + std::to_string(pp) + " but " + std::to_string(D) + " device(s)");
    if (pp > L) throw std::runtime_error("deepseek_v41 pipeline: more stages than layers");
    auto build = [&](int N) {
        DsPipelinePlan p;
        p.stages = N;
        std::vector<double> eff((size_t)N);
        double eff_sum = 0;
        for (int k = 0; k < N; ++k) {
            double e = (double)in.device_cap[(size_t)k];
            if (k == 0) e -= (double)in.first_extra;
            if (k == N - 1) e -= (double)in.last_extra;
            eff[(size_t)k] = std::max(e, 1.0);
            eff_sum += eff[(size_t)k];
        }
        double total = 0;
        for (auto b : in.layer_bytes) total += (double)b;
        // cut where the cumulative layer bytes cross each stage's cumulative capacity share; >= 1 layer per stage
        int l = 0;
        double acc = 0, share = 0;
        for (int k = 0; k < N; ++k) {
            share += eff[(size_t)k] / eff_sum;
            const int b = l;
            const int max_end = L - (N - 1 - k);
            if (k == N - 1) l = L;
            else {
                do { acc += (double)in.layer_bytes[(size_t)l]; ++l; }
                while (l < max_end && acc + 0.5 * (double)in.layer_bytes[(size_t)l] <= share * total);
            }
            p.begin.push_back(b);
            p.end.push_back(l);
        }
        for (int k = 0; k < N; ++k) {
            uint64_t need = 0, dense = 0;
            for (int j = p.begin[(size_t)k]; j < p.end[(size_t)k]; ++j) { need += in.layer_bytes[(size_t)j]; dense += in.layer_dense[(size_t)j]; }
            uint64_t extra = (k == 0 ? in.first_extra : 0) + (k == N - 1 ? in.last_extra : 0);
            p.need.push_back(need + extra);
            p.cap.push_back(in.device_cap[(size_t)k]);
            p.resident.push_back(need + extra <= in.device_cap[(size_t)k]);
            if (dense + extra >= in.device_cap[(size_t)k])
                throw std::runtime_error("deepseek_v41 pipeline: stage " + std::to_string(k) + " (layers " + std::to_string(p.begin[(size_t)k]) +
                                         "-" + std::to_string(p.end[(size_t)k] - 1) + ") needs " + std::to_string((dense + extra) >> 20) +
                                         " MiB of dense weights and caches but its device has " +
                                         std::to_string(in.device_cap[(size_t)k] >> 20) + " MiB usable; add stages (--pp) or devices");
        }
        return p;
    };
    if (pp > 0) return build(pp);
    for (int N = 1; N <= std::min(D, L); ++N) {
        uint64_t cap = 0, all = in.first_extra + in.last_extra;
        for (int k = 0; k < N; ++k) cap += in.device_cap[(size_t)k];
        for (auto b : in.layer_bytes) all += b;
        if (all > cap) continue;
        try {
            DsPipelinePlan p = build(N);
            if (std::all_of(p.resident.begin(), p.resident.end(), [](bool r) { return r; })) return p;
        } catch (const std::exception&) {}
    }
    return build(std::min(D, L));
}

DeepseekV41Pipeline::DeepseekV41Pipeline(const std::string& model_dir, const DeepseekV41PipelineOptions& opt) {
    const DeepseekV41Config cfg = DeepseekV41Config::from_file(model_dir + "/config.json");
    std::vector<int> devs = opt.devices;
    if (devs.empty()) {
        const int nd = (int)L0Runtime::probe_devices().size();
        for (int d = 0; d < nd; ++d) devs.push_back(d);
    }
    if (devs.empty()) throw std::runtime_error("deepseek_v41 pipeline: no Level Zero GPU visible");
    for (int d : devs) {
        rts_.push_back(std::make_unique<L0Runtime>(d));
        rts_.back()->force_spirv_ = opt.force_spirv;
    }
    // per-layer bytes from the checkpoint headers (routed experts separately), plus the KV caches each layer allocates
    SafetensorsStore st;
    st.open_dir(model_dir);
    const int L = cfg.n_layers;
    DsPipelinePlanInput in;
    in.layer_bytes.assign((size_t)L, 0);
    in.layer_dense.assign((size_t)L, 0);
    static const std::regex lay(R"(^layers\.(\d+)\.(.*)$)");
    std::smatch m;
    uint64_t engram_rows_bytes = 0;
    for (const auto& kv : st.tensors()) {
        if (!std::regex_match(kv.first, m, lay)) continue;
        const int l = std::stoi(m[1].str());
        if (l >= L) continue;   // MTP layers are not loaded
        const std::string rest = m[2].str();
        if (rest.rfind("engram.embed.", 0) == 0) { engram_rows_bytes += kv.second.nbytes; continue; }   // stays on disk
        in.layer_bytes[(size_t)l] += kv.second.nbytes;
        if (rest.rfind("ffn.experts.", 0) != 0) in.layer_dense[(size_t)l] += kv.second.nbytes;
    }
    (void)engram_rows_bytes;
    const uint64_t T = (uint64_t)opt.model.max_seq_len;
    for (int l = 0; l < L; ++l) {
        const int r = cfg.compress_ratios[(size_t)l];
        uint64_t cache = (uint64_t)cfg.window * cfg.head_dim * 2;
        if (r > 0) cache += T / (uint64_t)r * (uint64_t)(cfg.head_dim + cfg.idx_dim) * 2 + (uint64_t)r * cfg.head_dim * 8;
        in.layer_bytes[(size_t)l] += cache;
        in.layer_dense[(size_t)l] += cache;
    }
    auto bytes_of = [&](const char* n) { return st.has(n) ? (uint64_t)st.get(n).nbytes : 0; };
    // scratch of the largest call (prefill of max_seq_len rows) is approximated by 64 MiB per 1k rows
    const uint64_t scratch = 64ull * 1048576 * std::max<uint64_t>(1, T / 1024);
    in.first_extra = bytes_of("embed.weight") + scratch;
    in.last_extra = bytes_of("head.weight") + bytes_of("head.trellis") + bytes_of("head.suh") + bytes_of("head.svh")
                  + bytes_of("norm.weight") + (uint64_t)cfg.vocab * 4;
    for (auto& rt : rts_) {
        const uint64_t tot = rt->total_vram_bytes_, res = opt.model.vram_reserve_bytes;
        in.device_cap.push_back(tot > res ? tot - res : 0);
    }
    plan_ = ds_plan_pipeline(in, opt.pp);
    rts_.resize((size_t)plan_.stages);   // devices beyond the plan are released

    // host budget for the expert host tiers, shared by the stages that offload, by their missing bytes
    uint64_t host = opt.host_budget_bytes;
    if (host == 0) {
        const uint64_t avail = ds_host_mem_available_bytes();
        const uint64_t reserve = std::max<uint64_t>(8ull << 30, avail / 10);
        host = avail > reserve ? (avail - reserve) / 2 : 0;   // half: the checkpoint page cache needs the rest
    }
    std::vector<uint64_t> missing((size_t)plan_.stages, 0);
    uint64_t missing_sum = 0;
    for (int k = 0; k < plan_.stages; ++k) {
        missing[(size_t)k] = plan_.need[(size_t)k] > plan_.cap[(size_t)k] ? plan_.need[(size_t)k] - plan_.cap[(size_t)k] : 0;
        missing_sum += missing[(size_t)k];
    }
    if (missing_sum == 0 && opt.model.expert_vram_slots >= 0) {   // a forced VRAM pool offloads stages that would fit
        for (int k = 0; k < plan_.stages; ++k) { missing[(size_t)k] = plan_.need[(size_t)k]; missing_sum += missing[(size_t)k]; }
    }
    for (int k = 0; k < plan_.stages; ++k) {
        DeepseekV41Options o = opt.model;
        o.layer_begin = plan_.begin[(size_t)k];
        o.layer_end = plan_.end[(size_t)k];
        o.device = devs[(size_t)k];
        if (missing_sum > 0 && missing[(size_t)k] > 0)
            o.expert_host_bytes = (uint64_t)((double)host * (double)missing[(size_t)k] / (double)missing_sum);
        stages_.push_back(std::make_unique<DeepseekV41Model>(*rts_[(size_t)k], model_dir, o));
        stage_dev_.push_back(devs[(size_t)k]);
    }
}

int DeepseekV41Pipeline::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits) {
    int tok = -1;
    for (size_t k = 0; k < stages_.size(); ++k)
        tok = stages_[k]->forward_stage(tokens, start_pos, stages_.size() > 1 ? &io_ : nullptr,
                                        k + 1 == stages_.size() ? logits : nullptr);
    return tok;
}

void DeepseekV41Pipeline::reset() {
    for (auto& s : stages_) s->reset();
}

std::string DeepseekV41Pipeline::describe() const {
    std::string s = "pipeline " + std::to_string(stages_.size()) + " stage(s) | cpu: " + cpu_cache_info().summary();
    for (size_t k = 0; k < stages_.size(); ++k) {
        char b[160];
        std::snprintf(b, sizeof(b), "\n  stage %zu: device %d, layers %d-%d, %.1f / %.1f GiB (%s): ", k, stage_dev_[k],
                      plan_.begin[k], plan_.end[k] - 1, plan_.need[k] / 1073741824.0, plan_.cap[k] / 1073741824.0,
                      plan_.resident[k] ? "resident" : "offload");
        s += b + stages_[k]->describe();
    }
    return s;
}

std::string DeepseekV41Pipeline::tier_stats() const {
    std::string s;
    for (size_t k = 0; k < stages_.size(); ++k) s += (k ? " | " : "") + std::string("stage ") + std::to_string(k) + ": " + stages_[k]->tier_stats();
    return s;
}

} // namespace xe2
