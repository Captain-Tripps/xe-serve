// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "xedraft_ar32.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// Brute-force reference suffix matcher for exact parity verification.
int32_t brute_match_next(const std::vector<int32_t>& committed, const std::vector<int32_t>& pending,
                         uint32_t cap, int min_len, int& out_ml) {
    out_ml = 0;
    const size_t total = committed.size();
    const size_t start = (total > cap) ? (total - cap) : 0;
    std::vector<int32_t> virt(committed.begin() + static_cast<ptrdiff_t>(start), committed.end());
    const size_t c_len = virt.size();
    virt.insert(virt.end(), pending.begin(), pending.end());
    if (virt.size() < 3 || c_len < 4) return -1;
    int best_len = 0;
    int32_t best_next = -1;
    int hits = 0;
    for (int pos = static_cast<int>(c_len) - 2; pos >= 2; --pos) {
        if (virt[static_cast<size_t>(pos)] == virt[virt.size() - 1] &&
            virt[static_cast<size_t>(pos - 1)] == virt[virt.size() - 2] &&
            virt[static_cast<size_t>(pos - 2)] == virt[virt.size() - 3]) {
            ++hits;
            int ml = 3;
            while (ml < xe2::XeDraftHashSuffixRing::kMaxMatchLen &&
                   pos - ml >= 0 &&
                   virt.size() > static_cast<size_t>(ml) &&
                   virt[static_cast<size_t>(pos - ml)] == virt[virt.size() - 1 - static_cast<size_t>(ml)]) {
                ++ml;
            }
            if (ml > best_len) {
                best_len = ml;
                best_next = virt[static_cast<size_t>(pos + 1)];
                if (best_len >= xe2::XeDraftHashSuffixRing::kMaxMatchLen) break;
            }
            if (hits >= xe2::XeDraftHashSuffixRing::kMaxChainWalk) break;
        }
    }
    if (best_len >= min_len) {
        out_ml = best_len;
        return best_next;
    }
    return -1;
}

void test_hash_suffix_ring() {
    xe2::XeDraftHashSuffixRing ring(256u);
    std::mt19937 rng(42);
    std::vector<int32_t> committed;
    // Generate structured repeating spans across ring wraparound (> 512 tokens for cap=256).
    for (int i = 0; i < 600; ++i) {
        int32_t tok = (i % 40 < 12) ? (1000 + (i % 12)) : static_cast<int32_t>(rng() % 50);
        committed.push_back(tok);
        ring.append_one(tok);
        if (i >= 10 && (i % 7 == 0)) {
            std::vector<int32_t> pend = {committed[static_cast<size_t>(i - 3)],
                                         committed[static_cast<size_t>(i - 2)],
                                         committed[static_cast<size_t>(i - 1)]};
            int ml_fast = 0, ml_ref = 0;
            int32_t nxt_fast = ring.match_next(pend.data(), static_cast<int>(pend.size()), 3, ml_fast);
            int32_t nxt_ref = brute_match_next(committed, pend, 256u, 3, ml_ref);
            check(nxt_fast == nxt_ref && ml_fast == ml_ref, "hash suffix ring matches brute-force across wraparound");
        }
    }
    // Verify assign() rebuild matches fresh ring
    xe2::XeDraftHashSuffixRing rebuilt(256u);
    rebuilt.assign(committed.data(), committed.size());
    int32_t q[4] = {1000, 1001, 1002, 1003};
    int ml1 = 0, ml2 = 0;
    int32_t r1 = ring.match_next(q, 4, 3, ml1);
    int32_t r2 = rebuilt.match_next(q, 4, 3, ml2);
    check(r1 == 1004 && ml1 == 4 && r1 == r2 && ml1 == ml2, "hash suffix ring assign() rebuild parity");
}

xe2::XeDraftAR32Weights make_random_weights(int D, int ffn_dim, int V, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    xe2::XeDraftAR32Weights w;
    w.ar_dim = D;
    w.n_heads = 4;
    w.ffn_dim = ffn_dim;
    w.cal_hidden = 64;
    w.max_k = 16;
    w.vocab_size = V;
    auto fill_f32 = [&](std::vector<float>& v, size_t n, float val = 0.0f, bool ones = false) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = ones ? 1.0f : (val != 0.0f ? val : nd(rng));
    };
    auto fill_bf16 = [&](std::vector<uint16_t>& v, size_t n) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = xe2::dspine_f32_to_bf16(nd(rng));
    };
    const size_t Du = static_cast<size_t>(D);
    const size_t Fu = static_cast<size_t>(ffn_dim);
    fill_bf16(w.v_in_bf16, static_cast<size_t>(V) * Du);
    fill_bf16(w.v_out_bf16, static_cast<size_t>(V) * Du);
    fill_f32(w.b_out_f32, static_cast<size_t>(V));
    fill_f32(w.w_hist, Du * 2 * Du);
    fill_f32(w.rms_hist, Du, 0.0f, true);
    fill_f32(w.e_depth, 16 * Du);
    fill_f32(w.rms_in, Du, 0.0f, true);
    fill_f32(w.w_rg, 2 * Du * 2 * Du);
    fill_f32(w.b_rg, 2 * Du);
    fill_f32(w.w_h, Du * 2 * Du);
    fill_f32(w.b_h, Du);
    fill_f32(w.w_q, Du * Du);
    fill_f32(w.w_k, Du * Du);
    fill_f32(w.w_v, Du * Du);
    fill_f32(w.w_o, Du * Du);
    fill_f32(w.w_gate, Fu * 2 * Du);
    fill_f32(w.w_up, Fu * 2 * Du);
    fill_f32(w.w_down, Du * Fu);
    fill_f32(w.rms_out, Du, 0.0f, true);
    fill_f32(w.w_sel, Du * Du);
    fill_f32(w.w_gamma, 4 * Du);
    fill_f32(w.b_gamma, 4);
    fill_f32(w.w_cal1, 64 * (Du + 5));
    fill_f32(w.b_cal1, 64);
    fill_f32(w.w_cal2, 4 * 64);
    fill_f32(w.b_cal2, 4);
    w.validate();
    return w;
}

void test_ar32_validation_and_step() {
    auto w = make_random_weights(256, 384, 512, 123);
    // Fail-closed validation check
    bool caught = false;
    try {
        auto bad = w;
        bad.w_rg.pop_back();
        bad.validate();
    } catch (const std::runtime_error&) {
        caught = true;
    }
    check(caught, "validate() rejects mismatched weight sizes fail-closed");

    // Verify step execution, copy injection, finite outputs, and alpha/beta/p_acc bounds
    xe2::XeDraftAR32Workspace ws;
    xe2::xedraft_ar32_warm_start(w, ws, 7, 10, 20);
    std::vector<uint16_t> z(7 * 3 * 256, xe2::dspine_f32_to_bf16(0.1f));
    int cids[32];
    float unary[32];
    float scores[32];
    for (int c = 0; c < 32; ++c) {
        cids[c] = c + 1;
        unary[c] = 10.0f - 0.25f * static_cast<float>(c);
    }
    auto out = xe2::xedraft_ar32_step(w, ws, 0, 30, z.data(), cids, unary, 32,
                                      /*copy_tok=*/400, /*copy_len=*/5, /*copy_inject_min_len=*/3, scores);
    check(cids[31] == 400, "OOV suffix-copy token injected into slot top_k-1");
    check(out.alpha >= 0.4f && out.alpha <= 2.2f, "alpha within [0.4, 2.2]");
    check(out.beta >= 0.4f && out.beta <= 2.2f, "beta within [0.4, 2.2]");
    check(out.p_acc_hat > 0.0f && out.p_acc_hat < 1.0f, "p_acc_hat in (0, 1)");
    bool all_fin = true;
    for (int c = 0; c < 32; ++c) all_fin = all_fin && std::isfinite(scores[c]);
    check(all_fin, "all 32 output scores finite");

    // Microbenchmark 7-step round latency for D=256 (ffn=384) and D=192 (ffn=256), FP32 vs INT8 core
    for (auto [D, F] : std::array<std::pair<int, int>, 2>{{{256, 384}, {192, 256}}}) {
        auto wb = make_random_weights(D, F, 4096, 7);
        xe2::XeDraftAR32Workspace wsb;
        std::vector<uint16_t> zb(7 * 3 * D, xe2::dspine_f32_to_bf16(0.05f));
        int cid_b[32];
        float u_b[32], sc_f32[32], sc_i8[32];
        for (int c = 0; c < 32; ++c) { cid_b[c] = (c * 97) % 4096; u_b[c] = 10.0f - 0.2f * c; }
        // Compare FP32 vs INT8 output closeness
        xe2::xedraft_ar32_warm_start(wb, wsb, 7, 1, 2);
        for (int d = 0; d < 7; ++d) {
            xe2::xedraft_ar32_step(wb, wsb, d, 3 + d, zb.data() + d * 3 * D, cid_b, u_b, 32, -1, 0, 3, sc_f32);
        }
        auto bench_run = [&](const char* tag) {
            for (int it = 0; it < 20; ++it) {
                xe2::xedraft_ar32_warm_start(wb, wsb, 7, 1, 2);
                for (int d = 0; d < 7; ++d) {
                    xe2::xedraft_ar32_step(wb, wsb, d, 3 + d, zb.data() + d * 3 * D, cid_b, u_b, 32, -1, 0, 3, sc_i8);
                }
            }
            constexpr int kIters = 200;
            auto t0 = std::chrono::steady_clock::now();
            volatile float sink = 0.0f;
            for (int it = 0; it < kIters; ++it) {
                xe2::xedraft_ar32_warm_start(wb, wsb, 7, 1, 2);
                for (int d = 0; d < 7; ++d) {
                    auto o = xe2::xedraft_ar32_step(wb, wsb, d, 3 + d, zb.data() + d * 3 * D, cid_b, u_b, 32, -1, 0, 3, sc_i8);
                    sink += sc_i8[0] + o.p_acc_hat;
                }
            }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;
            std::printf("[bench] XeDraft-AR32 %-4s D=%d F=%d K=7 M=32: %.3f ms/round (sink=%.3f)\n",
                        tag, D, F, ms, static_cast<float>(sink));
        };
        bench_run("FP32");
        wb.prepare_i8();
        xe2::xedraft_ar32_warm_start(wb, wsb, 7, 1, 2);
        for (int d = 0; d < 7; ++d) {
            xe2::xedraft_ar32_step(wb, wsb, d, 3 + d, zb.data() + d * 3 * D, cid_b, u_b, 32, -1, 0, 3, sc_i8);
        }
        float max_diff = 0.0f;
        for (int c = 0; c < 32; ++c) max_diff = std::max(max_diff, std::fabs(sc_f32[c] - sc_i8[c]));
        std::printf("[parity] D=%d FP32 vs INT8 max_abs_diff = %.6f\n", D, max_diff);
        check(max_diff < 0.15f, "INT8 core matches FP32 within 0.15 logit across 7 recurrent steps");
        bench_run("INT8");
    }
}

} // namespace

int main() {
    test_hash_suffix_ring();
    test_ar32_validation_and_step();
    if (g_fail == 0) {
        std::printf("test_xedraft_ar32_cpu: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_xedraft_ar32_cpu: %d FAIL(s)\n", g_fail);
    return 1;
}
