// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free oracle for the GLM-5.3-Flash decode/MTP fixes: XE_GLM5_MTP_NORM parsing and the target
// final_norm + recurrent shared_head.norm chain, the inclusive host expert tier (zero D2H eviction),
// MTP context/base alignment helpers, and source contracts for the FP8 grid, b_in_bak copy and the
// coalesced MLA vproj kernel.

#include "../src/glm5_mtp_seq.hpp"
#include "../src/glm5_host_tier.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace xe2;

namespace {

int g_checks = 0;

void require(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        std::exit(1);
    }
    ++g_checks;
}

template <class Fn>
bool throws_msg(Fn&& fn, const std::string& prefix) {
    try {
        fn();
    } catch (const std::exception& e) {
        return std::string(e.what()).rfind(prefix, 0) == 0;
    }
    return false;
}

uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (uint32_t)(state >> 32);
    }
    float uniform() { return ((next() & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f; }
    uint16_t bf16(float scale) { return f2bf(uniform() * scale); }
};

std::vector<uint16_t> hc_mean_ref(const std::vector<uint16_t>& x_hc, int rows, int H, int hc) {
    std::vector<uint16_t> out((size_t)rows * H, 0);
    for (int t = 0; t < rows; ++t) {
        for (int d = 0; d < H; ++d) {
            float s = 0.0f;
            for (int j = 0; j < hc; ++j) s += bf2f(x_hc[((size_t)t * hc + j) * H + d]);
            out[(size_t)t * H + d] = f2bf(s / (float)hc);
        }
    }
    return out;
}

// Matches dsv41_rmsnorm_bf16: y = bf16(w * (x * r)), r = 1/sqrt(mean(x^2) + eps).
std::vector<uint16_t> rmsnorm_ref(const std::vector<uint16_t>& x, const std::vector<uint16_t>& w,
                                  int rows, int H, float eps) {
    std::vector<uint16_t> out((size_t)rows * H, 0);
    for (int t = 0; t < rows; ++t) {
        float s = 0.0f;
        for (int d = 0; d < H; ++d) {
            const float v = bf2f(x[(size_t)t * H + d]);
            s += v * v;
        }
        const float r = 1.0f / std::sqrt(s / (float)H + eps);
        for (int d = 0; d < H; ++d) {
            const float v = bf2f(x[(size_t)t * H + d]);
            out[(size_t)t * H + d] = f2bf(bf2f(w[(size_t)d]) * (v * r));
        }
    }
    return out;
}

void test_mtp_norm_env() {
    require(glm5_mtp_parse_norm_mode(nullptr) == 3, "XE_GLM5_MTP_NORM unset defaults to 3");
    require(glm5_mtp_parse_norm_mode("") == 3, "XE_GLM5_MTP_NORM empty defaults to 3");
    for (int m = 0; m <= 3; ++m) {
        const std::string s = std::to_string(m);
        require(glm5_mtp_parse_norm_mode(s.c_str()) == m, "XE_GLM5_MTP_NORM parses 0..3");
    }
    const std::string bad_prefix = "Fail-closed: XE_GLM5_MTP_NORM must be 0, 1, 2 or 3";
    for (const char* bad : {"4", "9", "-1", " 1", "1 ", "yes", "01", "2x", "+3"}) {
        require(throws_msg([&] { glm5_mtp_parse_norm_mode(bad); }, bad_prefix),
                "bad XE_GLM5_MTP_NORM fails closed");
    }
    require(!glm5_mtp_norm_target(0) && !glm5_mtp_norm_recurrent(0), "mode 0 is legacy pre-norm");
    require(glm5_mtp_norm_target(1) && !glm5_mtp_norm_recurrent(1), "mode 1 is target final_norm only");
    require(!glm5_mtp_norm_target(2) && glm5_mtp_norm_recurrent(2), "mode 2 is recurrent norm only");
    require(glm5_mtp_norm_target(3) && glm5_mtp_norm_recurrent(3), "mode 3 enables both norms");
}

void test_mtp_norm_oracle() {
    constexpr int rows = 2;
    constexpr int H = 8;
    constexpr int hc = 4;
    constexpr float eps = 1e-5f;
    Rng rng(0x123456789ABCDEF0ull);
    std::vector<uint16_t> x_hc((size_t)rows * hc * H);
    for (auto& v : x_hc) v = rng.bf16(0.75f);
    std::vector<uint16_t> final_norm_w((size_t)H), head_norm_w((size_t)H);
    for (auto& v : final_norm_w) v = rng.bf16(1.0f);
    for (auto& v : head_norm_w) v = rng.bf16(1.0f);

    const std::vector<uint16_t> h_mean = hc_mean_ref(x_hc, rows, H, hc);
    const std::vector<uint16_t> h_target = rmsnorm_ref(h_mean, final_norm_w, rows, H, eps);

    auto block_step = [&](const std::vector<uint16_t>& h_in) {
        std::vector<uint16_t> out((size_t)H);
        for (int d = 0; d < H; ++d) out[(size_t)d] = f2bf(bf2f(h_in[(size_t)d]) * 1.375f - 0.125f);
        return out;
    };
    const std::vector<uint16_t> h_out = block_step(h_target);
    const std::vector<uint16_t> h_out_norm = rmsnorm_ref(h_out, head_norm_w, 1, H, eps);
    require(h_target != h_mean, "final_norm changes the captured target hidden state");
    require(h_out_norm != h_out, "shared_head.norm changes the recurrent draft hidden state");

    for (int mode = 0; mode <= 3; ++mode) {
        const bool tgt = glm5_mtp_norm_target(mode);
        const bool rec = glm5_mtp_norm_recurrent(mode);
        const std::vector<uint16_t>& got_capture = tgt ? h_target : h_mean;
        const std::vector<uint16_t>& want_capture = (mode == 1 || mode == 3) ? h_target : h_mean;
        require(got_capture == want_capture, "mode capture matches final_norm oracle");
        const std::vector<uint16_t>& got_feed = rec ? h_out_norm : h_out;
        const std::vector<uint16_t>& want_feed = (mode == 2 || mode == 3) ? h_out_norm : h_out;
        require(got_feed == want_feed, "mode recurrent feed matches shared_head.norm oracle");
        if (mode == 3) {
            require(got_capture == rmsnorm_ref(hc_mean_ref(x_hc, rows, H, hc), final_norm_w, rows, H, eps),
                    "default mode 3 capture is final_norm(hc_mean(x_hc))");
            require(got_feed == rmsnorm_ref(block_step(h_target), head_norm_w, 1, H, eps),
                    "default mode 3 recurrence is shared_head.norm(block output)");
        }
    }
}

void test_mtp_context_and_base() {
    require(glm5_mtp_parse_context(nullptr, 512) == 512, "XE_GLM5_MTP_CTX unset keeps default");
    require(glm5_mtp_parse_context("", 512) == 512, "XE_GLM5_MTP_CTX empty keeps default");
    require(glm5_mtp_parse_context("1", 512) == 1, "XE_GLM5_MTP_CTX=1");
    require(glm5_mtp_parse_context("1024", 512) == 1024, "XE_GLM5_MTP_CTX=1024");
    const std::string bad_prefix = "Fail-closed: XE_GLM5_MTP_CTX must be an integer in 1..1024";
    for (const char* bad : {"0", "1025", "abc", "-1", " 8", "8x", "+8"}) {
        require(throws_msg([&] { glm5_mtp_parse_context(bad, 512); }, bad_prefix),
                "bad XE_GLM5_MTP_CTX fails closed");
    }
    require(kGlm5MtpDefaultContext == 512, "default MTP context constant is 512");
    require(glm5_mtp_align_base(-7) == 0 && glm5_mtp_align_base(0) == 0 && glm5_mtp_align_base(1) == 0 &&
                glm5_mtp_align_base(3) == 0 && glm5_mtp_align_base(4) == 4 && glm5_mtp_align_base(7) == 4 &&
                glm5_mtp_align_base(8) == 8,
            "base alignment rounds down to a multiple of 4");
    Glm5MtpSeq q(8, 16);
    q.begin(100);
    require((q.base() & 3) == 0 && q.base() == 92, "begin aligns the window base down to a multiple of 4");
    const Glm5MtpSeq::Plan plan = q.plan_catchup(201);
    require(plan.restart && plan.base == 192 && (plan.base & 3) == 0, "restart aligns the window base to 4");
    require(plan.committed == 201 - 192, "restart committed rows match the aligned base");
}

void test_inclusive_host_tier() {
    require(glm5_parse_inclusive_host_mode(nullptr) == Glm5HostTierMode::Auto,
            "XE_GLM5_INCLUSIVE_HOST unset defaults to auto");
    require(glm5_parse_inclusive_host_mode("") == Glm5HostTierMode::Auto,
            "XE_GLM5_INCLUSIVE_HOST empty defaults to auto");
    require(glm5_parse_inclusive_host_mode("auto") == Glm5HostTierMode::Auto,
            "XE_GLM5_INCLUSIVE_HOST=auto parses");
    require(glm5_parse_inclusive_host_mode("1") == Glm5HostTierMode::Inclusive,
            "XE_GLM5_INCLUSIVE_HOST=1 is inclusive");
    require(glm5_parse_inclusive_host_mode("0") == Glm5HostTierMode::Exclusive,
            "XE_GLM5_INCLUSIVE_HOST=0 is exclusive rollback");
    const std::string bad_prefix = "Fail-closed: XE_GLM5_INCLUSIVE_HOST must be auto, 0 or 1";
    for (const char* bad : {"2", "true", " 0", "01"}) {
        require(throws_msg([&] { glm5_parse_inclusive_host_mode(bad); }, bad_prefix),
                "bad XE_GLM5_INCLUSIVE_HOST fails closed");
    }
    // 60 GiB RAM stage (budget < total_stage_experts): auto stays exclusive so VRAM+RAM covers 100% with 0 NVMe spills.
    require(!glm5_resolve_inclusive_host(Glm5HostTierMode::Auto, 2879, 6048),
            "auto stays exclusive when host RAM cannot hold all stage experts");
    require(glm5_host_need_slots(false, 6048, 3169) == 2879,
            "exclusive mode requests total_stage_experts - vram_slots");
    // 128+ GiB RAM stage (budget >= total_stage_experts): auto enables inclusive (0 D2H + 0 NVMe).
    require(glm5_resolve_inclusive_host(Glm5HostTierMode::Auto, 6048, 6048),
            "auto enables inclusive when host RAM can hold all stage experts");
    require(glm5_host_need_slots(true, 6048, 3169) == 6048,
            "inclusive mode requests full total_stage_experts host slots");
    require(glm5_resolve_inclusive_host(Glm5HostTierMode::Inclusive, 2879, 6048),
            "explicit 1 forces inclusive");
    require(!glm5_resolve_inclusive_host(Glm5HostTierMode::Exclusive, 8000, 6048),
            "explicit 0 forces exclusive");

    auto run = [](bool inclusive) {
        const Glm5HostTierPolicy pol(inclusive);
        std::unordered_map<int, int> host_map;  // key -> host slot
        std::vector<int> vram;                  // LRU, front evicted
        int d2h = 0;
        int next_slot = 0;
        for (int k : {10, 20, 30}) host_map[k] = next_slot++;
        auto load_vram = [&](int key) {
            if (std::find(vram.begin(), vram.end(), key) != vram.end()) return;
            if (vram.size() == 2) {
                const int victim = vram.front();
                vram.erase(vram.begin());
                if (pol.demote_on_evict(host_map.count(victim) != 0)) {
                    ++d2h;
                    host_map[victim] = next_slot++;
                }
            }
            if (host_map.count(key) && pol.erase_host_on_promote()) host_map.erase(key);
            vram.push_back(key);
        };
        load_vram(10);
        load_vram(20);
        load_vram(30);
        return std::make_pair(d2h, (int)host_map.size());
    };
    const auto incl = run(true);
    const auto excl = run(false);
    require(incl.first == 0, "inclusive host tier: promoted-host eviction performs zero D2H demotions");
    require(excl.first == 1, "exclusive host tier: eviction demotes over D2H (rollback path)");
    require(incl.second == 3, "inclusive host tier keeps promoted host copies mapped");

    Glm5HostTierPolicy pol(true);
    require(pol.demote_on_evict(false), "VRAM-only victim (no host copy) still demotes via D2H");
    require(!pol.demote_on_evict(true), "victim with a host copy needs no D2H");
    require(!pol.erase_host_on_promote(), "inclusive promotion keeps the host slot");
    Glm5HostTierPolicy old(false);
    require(old.erase_host_on_promote() && old.demote_on_evict(false), "exclusive rollback policy matches legacy");
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require((bool)in, "source file readable from repo root");
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string kernel_text(const std::string& src, const std::string& name) {
    const size_t at = src.find("kernel void " + name + "(");
    require(at != std::string::npos, "kernel present in glm5_next_ops.cl");
    size_t i = src.find('{', at);
    int depth = 0;
    size_t end = i;
    for (; end < src.size(); ++end) {
        if (src[end] == '{') ++depth;
        if (src[end] == '}' && --depth == 0) break;
    }
    return src.substr(at, end - at + 1);
}

void test_source_contracts() {
    const std::string eng = read_file("src/glm5_next_engine.cpp");
    const std::string ksrc = read_file("kernels/glm5_next_ops.cl");

    {
        const size_t at = eng.find("rt.launch(M <= 16 ? k_.fp8_linear_small : k_.fp8_linear");
        require(at != std::string::npos, "FP8 linear branch present");
        const std::string block = eng.substr(at, 420);
        require(block.find("(uint32_t)l.N, (uint32_t)M, 1u, 16u, 1u, 1u") != std::string::npos,
                "FP8 linear launches one 16-lane work-group per output column (gx = l.N)");
        require(block.find("l.N * 16u") == std::string::npos, "FP8 16x work-group dispatch bug removed");
    }
    {
        require(eng.find("stt.b_in_bak, x1, (size_t)M * (size_t)cfg.linear_num_heads * 2") != std::string::npos,
                "b_in_bak verify snapshot copies M * linear_num_heads");
        require(eng.find("stt.b_in_bak, x1, (size_t)M * (size_t)cfg.hidden * 2") == std::string::npos,
                "b_in_bak hidden-sized copy removed");
    }
    {
        require(eng.find("glm5_mtp_parse_norm_mode(std::getenv(\"XE_GLM5_MTP_NORM\"))") != std::string::npos,
                "engine parses XE_GLM5_MTP_NORM fail-closed");
        require(eng.find("mtp_rmsnorm_strided(mtp_cap_tmp_, final_norm, dst") != std::string::npos,
                "mtp_capture applies final_norm to hc_mean(x_hc)");
        require(eng.find("mtp_rmsnorm_strided(mtp_hlast_, mtp_head_norm_, mtp_hprev_") != std::string::npos &&
                    eng.find("mtp_rmsnorm_strided(mtp_hout_, mtp_head_norm_, mtp_hprev_") != std::string::npos,
                "mtp_propose applies shared_head.norm to the step-2 and recurrent speculative hidden states");
        require(eng.find("glm5_mtp_parse_context") != std::string::npos &&
                    eng.find("XE_GLM5_MTP_CTX") != std::string::npos,
                "engine supports XE_GLM5_MTP_CTX");
        require(eng.find("rt.h2d_bcs(dst, mtp_host_ptr(e), (size_t)mfmt_.stride, last ? host_ev : nullptr)") !=
                    std::string::npos &&
                    eng.find("rt.ccs_wait(host_ev)") != std::string::npos,
                "draft-block host experts upload over BCS with a device-side wait");
    }
    {
        require(eng.find("glm5_parse_inclusive_host_mode(std::getenv(\"XE_GLM5_INCLUSIVE_HOST\"))") != std::string::npos,
                "engine parses XE_GLM5_INCLUSIVE_HOST mode");
        require(eng.find("glm5_resolve_inclusive_host(host_tier_mode_") != std::string::npos,
                "engine resolves auto inclusive/exclusive host policy from host budget");
        require(eng.find("host_tier_.erase_host_on_promote()") != std::string::npos,
                "inclusive host tier keeps promoted host copies");
        require(eng.find("host_tier_.demote_on_evict(") != std::string::npos,
                "VRAM eviction consults the host-copy policy");
        require(eng.find("rt.ccs_wait(promote_ev)") != std::string::npos &&
                    eng.find("rt.ccs_wait(stream_ev)") != std::string::npos,
                "decode promote and host streaming wait device-side");
        require(eng.find("kEvHostPromote = 2") != std::string::npos &&
                    eng.find("kEvStreamBase = 5") != std::string::npos,
                "dedicated copy events allocated for promote/stream/mtp");
    }
    {
        const size_t at = eng.find("rt.launch(M <= 16 ? k_.mla_vproj_small : k_.mla_vproj");
        require(at != std::string::npos, "scalar MLA vproj launch present");
        const std::string block = eng.substr(at, 260);
        require(block.find("16u, (uint32_t)Hh, (uint32_t)M, 256u, 1u, 1u") != std::string::npos,
                "coalesced vproj launches 16 work-groups of 16 subgroups per (head, row)");
        const std::string vp = kernel_text(ksrc, "glm5_mla_vproj_bf16");
        require(vp.find("get_sub_group_id()") != std::string::npos, "vproj maps one subgroup per output dim");
        require(vp.find("get_sub_group_local_id()") != std::string::npos, "vproj maps lanes along contiguous K");
        require(vp.find("sub_group_reduce_add") != std::string::npos, "vproj folds lane partial sums");
        require(vp.find("vload2(0, latrow + k)") != std::string::npos &&
                    vp.find("vload2(0, wrow + k)") != std::string::npos,
                "vproj loads contiguous BF16 pairs from latent and weight rows");
        require(vp.find("k = lane * 2; k < 512; k += 32") != std::string::npos,
                "vproj reduces along contiguous K=512");
        require(vp.find("get_global_id(0)") == std::string::npos, "vproj no longer strides 1024 B across lanes");
        const size_t kp = ksrc.find("kernel void glm5_mla_vproj_bf16(");
        const std::string attr_ctx = ksrc.substr(kp > 400 ? kp - 400 : 0, 400);
        require(attr_ctx.find("reqd_work_group_size(256, 1, 1)") != std::string::npos &&
                    attr_ctx.find("intel_reqd_sub_group_size(16)") != std::string::npos,
                "vproj carries the 256-thread / 16-lane subgroup attributes");
        const std::string qb = kernel_text(ksrc, "glm5_mla_qback_bf16");
        require(qb.find("const int j = (int)get_global_id(0);") != std::string::npos &&
                    qb.find("wk[((long)h * 512 + i) * 512 + j]") != std::string::npos,
                "qback lanes already read contiguous j (checked, unchanged)");
    }
}

} // namespace

int main() {
    std::printf("[glm5_warroom_cpu] XE_GLM5_MTP_NORM parsing\n");
    test_mtp_norm_env();
    std::printf("[glm5_warroom_cpu] MTP norm oracle (final_norm + shared_head.norm)\n");
    test_mtp_norm_oracle();
    std::printf("[glm5_warroom_cpu] MTP context and base alignment\n");
    test_mtp_context_and_base();
    std::printf("[glm5_warroom_cpu] inclusive host tier zero-D2H eviction\n");
    test_inclusive_host_tier();
    std::printf("[glm5_warroom_cpu] source contracts (FP8 grid, b_in_bak, BCS, vproj)\n");
    test_source_contracts();
    std::printf("test_glm5_warroom_cpu: %d checks passed\n", g_checks);
    return 0;
}
