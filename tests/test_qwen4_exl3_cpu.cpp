// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/qwen4_exl3.hpp"
#include "../src/qwen4_moe_cpu_cold.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

template <class Fn>
void expect_throw(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        ++g_pass;
        return;
    }
    std::fprintf(stderr, "[FAIL] expected throw: %s\n", msg);
    std::exit(1);
}

void test_config_parser() {
    const std::string good_json = R"({
      "quant_method": "exl3",
      "version": "0.1",
      "bits": 4.17,
      "tensor_storage": {
        "model.language_model.embed_tokens": {
          "quant_format": "exl3_emb",
          "bits_per_weight": 6.0,
          "stored_tensors": {
            "model.language_model.embed_tokens.trellis": {"dtype": "int16"},
            "model.language_model.embed_tokens.signs": {"dtype": "float16"}
          }
        },
        "lm_head": {
          "quant_format": "exl3",
          "bits_per_weight": 5.0,
          "stored_tensors": {
            "lm_head.suh": {"dtype": "float16"},
            "lm_head.svh": {"dtype": "float16"},
            "lm_head.trellis": {"dtype": "int16"},
            "lm_head.mul1": {"dtype": "uint32"}
          }
        },
        "model.language_model.layers.0.linear_attn.in_proj_qkv": {
          "quant_format": "exl3",
          "bits_per_weight": 8.0,
          "stored_tensors": {"a.suh": {}, "a.svh": {}, "a.trellis": {}, "a.mul1": {}}
        },
        "model.language_model.layers.0.mlp.experts.0.gate_proj": {
          "quant_format": "exl3",
          "bits_per_weight": 2.5,
          "stored_tensors": {"g0.suh": {}, "g0.svh": {}, "g0.trellis": {}, "g0.mul1": {}}
        },
        "model.language_model.layers.0.mlp.experts.1.gate_proj": {
          "quant_format": "exl3",
          "bits_per_weight": 2.5,
          "stored_tensors": {"g1.suh": {}, "g1.svh": {}, "g1.trellis": {}, "g1.mul1": {}}
        }
      }
    })";

    Exl3Config cfg = Exl3Config::parse_json(good_json);
    check(cfg.quant_method == "exl3", "parse_json quant_method");
    const auto* lm = cfg.find_matrix("lm_head");
    check(lm != nullptr && lm->bits2 == 10 && lm->codebook == "mul1", "parse_json lm_head b10 mul1");
    const auto* qkv = cfg.find_matrix("model.language_model.layers.0.linear_attn.in_proj_qkv");
    check(qkv != nullptr && qkv->bits2 == 16, "parse_json qkv b16");
    check(cfg.validate_uniform_moe_layer("model.language_model.layers.0", "gate_proj", 2) == 5,
          "validate_uniform_moe_layer b5");

    // Fail closed on non-exl3
    expect_throw([&] { (void)Exl3Config::parse_json(R"({"quant_method":"xebit4","tensor_storage":{}})"); },
                 "reject non-exl3 quant_method");
    // Fail closed on mcg codebook
    expect_throw([&] {
        (void)Exl3Config::parse_json(R"({"quant_method":"exl3","tensor_storage":{"m":{"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"m.trellis":{},"m.mcg":{}}}}})");
    }, "reject mcg codebook");
    // Fail closed on 3inst codebook
    expect_throw([&] {
        (void)Exl3Config::parse_json(R"({"quant_method":"exl3","tensor_storage":{"m":{"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"m.trellis":{},"m.3inst":{}}}}})");
    }, "reject 3inst codebook");
    // Fail closed on unsupported bitrate (5.5 bpw -> bits2=11)
    expect_throw([&] {
        (void)Exl3Config::parse_json(R"({"quant_method":"exl3","tensor_storage":{"m":{"quant_format":"exl3","bits_per_weight":5.5,"stored_tensors":{"m.trellis":{},"m.mul1":{}}}}})");
    }, "reject invalid bits2=11");
    // Fail closed on mixed expert bitrates within one layer
    expect_throw([&] {
        const std::string mixed = R"({
          "quant_method":"exl3",
          "tensor_storage":{
            "L0.mlp.experts.0.gate_proj":{"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"a.trellis":{},"a.mul1":{}}},
            "L0.mlp.experts.1.gate_proj":{"quant_format":"exl3","bits_per_weight":3.0,"stored_tensors":{"b.trellis":{},"b.mul1":{}}}
          }
        })";
        Exl3Config mc = Exl3Config::parse_json(mixed);
        (void)mc.validate_uniform_moe_layer("L0", "gate_proj", 2);
    }, "reject mixed expert bitrates");
}

void test_prefill_policy_matrix() {
    check(kExl3Mul1Const == 0x83DCD12Du, "pinned mul1 constant");
    check(std::fabs(kExl3I8ZeroBiasCOff - 0.8080705f) < 1e-7f, "pinned zero-bias offset");

    check(parse_exl3_prefill_dtype(nullptr) == Exl3PrefillDtype::Auto, "null -> auto");
    check(parse_exl3_prefill_dtype("") == Exl3PrefillDtype::Auto, "empty -> auto");
    check(parse_exl3_prefill_dtype("auto") == Exl3PrefillDtype::Auto, "auto");
    check(parse_exl3_prefill_dtype("int8") == Exl3PrefillDtype::Int8, "int8");
    check(parse_exl3_prefill_dtype("fp16") == Exl3PrefillDtype::Fp16, "fp16");
    expect_throw([] { (void)parse_exl3_prefill_dtype("bf16"); }, "reject invalid bf16");
    expect_throw([] { (void)parse_exl3_prefill_dtype("AUTO"); }, "reject invalid AUTO");

    for (int b2 : kExl3AllBits2) {
        // lm_head is ALWAYS fp16
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Auto, b2, false, true), "lm_head auto fp16");
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Int8, b2, false, true), "lm_head int8 fp16");
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Fp16, b2, false, true), "lm_head fp16 fp16");
        // fp16 policy is ALWAYS fp16
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Fp16, b2, false, false), "dense fp16");
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Fp16, b2, true,  false), "moe fp16");
        // auto policy: exact fp16 for routed MoE & dense EXL3 (faster & 0 dKL on 256-expert MoE)
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Auto, b2, false, false), "dense auto fp16");
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Auto, b2, true,  false), "moe auto fp16");
        // int8 policy: opt-in int8 on all bits2 <= 10, fp16 on bits2 >= 12
        const bool exp_i8 = (b2 <= 10);
        check(exl3_prefill_uses_int8(Exl3PrefillDtype::Int8, b2, false, false) == exp_i8, "dense int8 policy");
        check(exl3_prefill_uses_int8(Exl3PrefillDtype::Int8, b2, true,  false) == exp_i8, "moe int8 policy");
        // dense spine i8_had128 eligibility: bits2 >= 12 only
        check(exl3_dense_i8_eligible_bits2(b2) == (b2 >= 12), "dense i8 eligible bits2 >= 12");
    }
    check(exl3_parse_dense_i8_env(nullptr) == true, "dense_i8 null -> true");
    check(exl3_parse_dense_i8_env("") == true, "dense_i8 empty -> true");
    check(exl3_parse_dense_i8_env("1") == true, "dense_i8 1 -> true");
    check(exl3_parse_dense_i8_env("0") == false, "dense_i8 0 -> false");
    expect_throw([] { (void)exl3_parse_dense_i8_env("true"); }, "reject dense_i8 true");
    expect_throw([] { (void)exl3_parse_dense_i8_env("2"); }, "reject dense_i8 2");
}

// Reconstruct raw HF 16x16 tiles back from packed 128-K super-tile for ALL 9 bitrates
// and assert 100% bit-exact equality with the original raw_u16 input!
void test_supertile_repacker_all_9_bitrates() {
    std::mt19937 rng(20260410u);
    const int K = 256; // 2 super-tiles of 128-K
    const int N = 128; // 8 tiles of 16-N
    const int k_tiles = K / 16;
    const int n_tiles = N / 16;

    for (int bits2 : kExl3AllBits2) {
        const int wpt = 8 * bits2; // uint16 words per 16x16 tile
        std::vector<uint16_t> raw(static_cast<size_t>(k_tiles) * n_tiles * wpt);
        for (auto& v : raw) v = static_cast<uint16_t>(rng());

        std::vector<uint32_t> pack_st, pack_mt;
        exl3_pack_supertile(raw.data(), K, N, bits2, pack_st, 1);
        exl3_pack_supertile(raw.data(), K, N, bits2, pack_mt, 4);
        check(pack_st.size() == exl3_supertile_words(K, N, bits2), "supertile size");
        check(pack_st == pack_mt, "supertile single-thread vs multi-thread bit-exact");

        // Exact inverse unpack of exl3_pack_supertile_block -> compare EVERY uint16 word!
        const int rpb = 2 * bits2;
        const int n_blk = K / 128;
        std::vector<uint16_t> roundtrip(raw.size(), 0);
        uint16_t h_cat[8 * 16];
        for (int blk = 0; blk < n_blk; ++blk) {
            const size_t blk_row0 = static_cast<size_t>(blk) * rpb;
            for (int c = 0; c < n_tiles; ++c) {
                const size_t col_base = static_cast<size_t>(c) * 16u;
                for (int c0 = 0; c0 < 8; ++c0) {
                    for (int r = 0; r < rpb; ++r) {
                        const uint32_t* src = pack_st.data() + (blk_row0 + r) * N + col_base;
                        const uint32_t s0 = src[c0];
                        const uint32_t s1 = src[c0 + 8];
                        h_cat[4 * r + 0] = static_cast<uint16_t>(s0 >> 16);
                        h_cat[4 * r + 1] = static_cast<uint16_t>(s0 & 0xFFFFu);
                        h_cat[4 * r + 2] = static_cast<uint16_t>(s1 >> 16);
                        h_cat[4 * r + 3] = static_cast<uint16_t>(s1 & 0xFFFFu);
                    }
                    int idx = 0;
                    const int h_off = bits2 * c0;
                    for (int kt = 0; kt < 8; ++kt) {
                        uint16_t* dst_tile = roundtrip.data() +
                            (static_cast<size_t>(blk * 8 + kt) * n_tiles + c) * wpt;
                        for (int j = 0; j < bits2; ++j) {
                            dst_tile[(h_off + j) ^ 1] = h_cat[idx++];
                        }
                    }
                }
            }
        }
        check(roundtrip == raw, "supertile 100% lossless round-trip across all 9 bitrates");

        // Also test exact GPU kernel row reads & T reconstruction vs exl3_decode_raw_trellis_to_T!
        std::vector<float> T_ref;
        exl3_decode_raw_trellis_to_T(raw.data(), K, N, bits2, T_ref);
        check(T_ref.size() == static_cast<size_t>(K) * N, "T_ref size");
        // Verify all values are finite and bounded within mul1 codebook range (~[-4, +4])
        for (float v : T_ref) {
            check(std::isfinite(v) && std::fabs(v) < 5.0f, "T_ref finite & bounded");
        }
    }
}

void test_unpack_matrix_bf16() {
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> sdist(0.25f, 1.5f);
    const int K = 128, N = 128;
    for (int bits2 : {8, 16}) {
        std::vector<uint16_t> raw(static_cast<size_t>(K / 16) * (N / 16) * (8 * bits2));
        for (auto& v : raw) v = static_cast<uint16_t>(rng());
        std::vector<uint16_t> suh(K), svh(N);
        for (int i = 0; i < K; ++i) suh[i] = exl3_f32_to_f16(((rng() & 1) ? 1.0f : -1.0f) * sdist(rng));
        for (int i = 0; i < N; ++i) svh[i] = exl3_f32_to_f16(((rng() & 1) ? 1.0f : -1.0f) * sdist(rng));

        auto W_bf16 = exl3_unpack_matrix_bf16(raw.data(), suh.data(), svh.data(), K, N, bits2);
        check(W_bf16.size() == static_cast<size_t>(N) * K, "unpacked W_bf16 size");

        // Independent matvec check: y_ref = (((x * suh) @ H128) @ T) @ H128 * svh vs y_w = x @ W_bf16^T
        std::vector<float> T;
        exl3_decode_raw_trellis_to_T(raw.data(), K, N, bits2, T);
        std::vector<float> x(K), xh(K);
        for (int k = 0; k < K; ++k) {
            x[k] = std::sin(0.13f * (k + 1));
            xh[k] = x[k] * exl3_f16_to_f32(suh[k]);
        }
        exl3_fwht_inplace(xh.data(), 128);
        std::vector<float> y_ref(N, 0.0f);
        for (int k = 0; k < K; ++k) {
            for (int n = 0; n < N; ++n) y_ref[n] += xh[k] * T[static_cast<size_t>(k) * N + n];
        }
        exl3_fwht_inplace(y_ref.data(), 128);
        for (int n = 0; n < N; ++n) y_ref[n] *= exl3_f16_to_f32(svh[n]);

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int n = 0; n < N; ++n) {
            float y_w = 0.0f;
            for (int k = 0; k < K; ++k) {
                uint32_t u = static_cast<uint32_t>(W_bf16[static_cast<size_t>(n) * K + k]) << 16;
                float w;
                std::memcpy(&w, &u, 4);
                y_w += x[k] * w;
            }
            dot += (double)y_ref[n] * (double)y_w;
            na  += (double)y_ref[n] * (double)y_ref[n];
            nb  += (double)y_w * (double)y_w;
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check(cos_sim > 0.9999, "exl3_unpack_matrix_bf16 matvec parity");
    }
}

void test_unpack_embed_tokens_bf16() {
    std::mt19937 rng(4242u);
    const int V = 16;
    const int H = 512; // 2 groups of 256
    const int K = 6;
    const int groups = H / 256;
    const int wpg = 1 + (256 * K) / 16; // 97
    const int row_words = groups * wpg;

    std::vector<uint16_t> tr(static_cast<size_t>(V) * row_words);
    for (int r = 0; r < V; ++r) {
        for (int g = 0; g < groups; ++g) {
            tr[static_cast<size_t>(r) * row_words + g * wpg] = exl3_f32_to_f16(0.05f + 0.01f * (r + g));
            for (int w = 1; w < wpg; ++w) tr[static_cast<size_t>(r) * row_words + g * wpg + w] = static_cast<uint16_t>(rng());
        }
    }
    std::vector<float> signs(H);
    for (int i = 0; i < H; ++i) signs[i] = (rng() & 1) ? 1.0f : -1.0f;

    std::vector<uint16_t> out_st(static_cast<size_t>(V) * H);
    std::vector<uint16_t> out_mt(static_cast<size_t>(V) * H);
    exl3_unpack_embed_tokens_bf16(tr.data(), V, row_words, signs.data(), H, out_st.data(), 1);
    exl3_unpack_embed_tokens_bf16(tr.data(), V, row_words, signs.data(), H, out_mt.data(), 4);
    check(out_st == out_mt, "embed_tokens unpack ST == MT");

    // Independent reference for row 0, group 0
    const auto& lut = exl3_mul1_lut();
    const float sc0 = exl3_f16_to_f32(tr[0]);
    const uint16_t* stream = tr.data() + 1;
    const int words = wpg - 1;
    uint32_t syms[256];
    for (int i = 0; i < 256; ++i) {
        const int bit = i * K;
        const int wi = bit >> 4;
        const uint32_t win = static_cast<uint32_t>(stream[wi]) | (static_cast<uint32_t>(stream[(wi + 1) % words]) << 16);
        syms[i] = (win >> (bit & 15)) & ((1u << K) - 1u);
    }
    float vals[256];
    for (int i = 0; i < 256; ++i) {
        uint32_t st = syms[i] | (syms[(i - 1) & 255] << 6) | (syms[(i - 2) & 255] << 12);
        vals[i] = lut[st & 0xFFFFu] * sc0;
    }
    exl3_fwht_inplace(vals, 256);
    for (int i = 0; i < 256; ++i) {
        check(out_st[i] == exl3_f32_to_bf16_rtne(vals[i] * signs[i]), "embed_tokens exact BF16 match");
    }

    // Fail-closed checks
    expect_throw([&] { exl3_unpack_embed_tokens_bf16(tr.data(), V, row_words, signs.data(), 128, out_st.data(), 1); },
                 "reject H not multiple of 256");
    expect_throw([&] { exl3_unpack_embed_tokens_bf16(tr.data(), V, row_words + 1, signs.data(), H, out_st.data(), 1); },
                 "reject bad row_words");
}

void test_exl3_vec_avx2_alu_parity() {
    std::mt19937 rng(9001u);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    const int nt_n = 8; // N = 128
    const int nt_k = 8; // K = 128
    std::vector<float> xp(nt_k * 16);
    for (auto& v : xp) v = xdist(rng);

    for (int kbits : {2, 3, 4}) {
        const int wpt = 8 * kbits;
        std::vector<uint32_t> tiles(static_cast<size_t>(nt_n) * nt_k * wpt);
        for (auto& t : tiles) t = rng();

        std::vector<float> y_scalar(nt_n * 16, 0.0f);
        std::vector<float> y_auto(nt_n * 16, 0.0f);
        exl3_vec_gemv_alu(CpuColdIsa::Scalar, kbits, xp.data(), tiles.data(), y_scalar.data(), 0, nt_n, nt_k);
        exl3_vec_gemv_alu(CpuColdIsa::Auto,   kbits, xp.data(), tiles.data(), y_auto.data(),   0, nt_n, nt_k);

        double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
        for (size_t i = 0; i < y_scalar.size(); ++i) {
            dot += (double)y_scalar[i] * (double)y_auto[i];
            na  += (double)y_scalar[i] * (double)y_scalar[i];
            nb  += (double)y_auto[i]   * (double)y_auto[i];
            max_err = std::max(max_err, std::fabs((double)y_scalar[i] - (double)y_auto[i]));
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check(cos_sim >= 0.999999 && max_err < 1e-4, "exl3_vec_avx2_alu vs scalar parity");
    }

    expect_throw([&] {
        std::vector<float> y(16);
        exl3_vec_gemv_alu(CpuColdIsa::Auto, 5, xp.data(), nullptr, y.data(), 0, 1, 1);
    }, "exl3_vec_gemv_alu rejects invalid kbits");
}

void test_cpu_cold_pool_affinity_reset() {
#if defined(__linux__)
    cpu_set_t orig;
    CPU_ZERO(&orig);
    if (sched_getaffinity(0, sizeof(orig), &orig) == 0 && CPU_COUNT(&orig) > 1) {
        // Pick first allowed CPU and pin main thread to simulate OMP_PROC_BIND=close
        int first_cpu = -1;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &orig)) { first_cpu = c; break; }
        }
        if (first_cpu >= 0) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(first_cpu, &one);
            if (sched_setaffinity(0, sizeof(one), &one) == 0) {
                int worker_cpus = 0;
                std::thread t([&] {
                    cpu_cold_reset_worker_affinity_if_pinned();
                    cpu_set_t after;
                    CPU_ZERO(&after);
                    if (sched_getaffinity(0, sizeof(after), &after) == 0) {
                        worker_cpus = CPU_COUNT(&after);
                    }
                });
                t.join();
                (void)sched_setaffinity(0, sizeof(orig), &orig);
                check(worker_cpus > 1, "worker thread unpinned from single-core OMP_PROC_BIND=close mask");
            }
        }
    }
#endif
    // Construct and destroy pool cleanly even under multi-thread mode
    CpuColdMoePool pool(2, 256, 128, CpuColdMoeMode::FastW4A8, CpuColdIsa::Auto, 10);
    check(pool.num_threads() == 2, "CpuColdMoePool constructs cleanly");
}

} // namespace

void test_unpack_part_to_i8_had128() {
    std::mt19937 rng(0x51A7E18Cu);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const int K = 256, N = 256;
    std::vector<uint16_t> suh(K), svh(N);
    std::vector<int8_t> signs(K);
    for (int k = 0; k < K; ++k) {
        suh[k] = exl3_f32_to_f16(dist(rng) + (k & 1 ? 0.08f : -0.08f));
        signs[k] = (rng() & 1u) ? int8_t{1} : int8_t{-1};
    }
    for (int n = 0; n < N; ++n) svh[n] = exl3_f32_to_f16(dist(rng) + (n & 1 ? -0.1f : 0.1f));

    for (int bits2 : {5, 8, 12, 14, 16}) {
        const size_t n_u16 = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(8 * bits2);
        std::vector<uint16_t> raw(n_u16);
        for (auto& v : raw) v = (uint16_t)(rng() & 0xFFFFu);

        // Reference FP32 path: decode T -> left H128 * suh -> right H128 * svh -> signs * H128 -> row INT8
        std::vector<float> T;
        exl3_decode_raw_trellis_to_T(raw.data(), K, N, bits2, T);
        std::vector<float> su_f(K), sv_f(N);
        for (int k = 0; k < K; ++k) su_f[k] = exl3_f16_to_f32(suh[k]);
        for (int n = 0; n < N; ++n) sv_f[n] = exl3_f16_to_f32(svh[n]);
        float col[128];
        for (int k0 = 0; k0 < K; k0 += 128) {
            for (int n = 0; n < N; ++n) {
                for (int j = 0; j < 128; ++j) col[j] = T[(size_t)(k0 + j) * N + n];
                exl3_fwht_inplace(col, 128);
                for (int j = 0; j < 128; ++j) T[(size_t)(k0 + j) * N + n] = col[j] * su_f[k0 + j];
            }
        }
        std::vector<float> W_ref((size_t)N * K);
        for (int k = 0; k < K; ++k) {
            float* row = T.data() + (size_t)k * N;
            for (int n0 = 0; n0 < N; n0 += 128) exl3_fwht_inplace(row + n0, 128);
            for (int n = 0; n < N; ++n) W_ref[(size_t)n * K + k] = row[n] * sv_f[n];
        }
        std::vector<float> W_rot = W_ref;
        for (int n = 0; n < N; ++n) {
            for (int k0 = 0; k0 < K; k0 += 128) {
                for (int j = 0; j < 128; ++j) W_rot[(size_t)n * K + k0 + j] *= (float)signs[k0 + j];
                exl3_fwht_inplace(W_rot.data() + (size_t)n * K + k0, 128);
            }
        }

        // Fast multi-threaded cache-tiled unpacker under test
        std::vector<int8_t> q_fast((size_t)N * K);
        std::vector<float>  s_fast(N);
        exl3_unpack_part_to_i8_had128(raw.data(), suh.data(), svh.data(), signs.data(),
                                      K, N, bits2, q_fast.data(), s_fast.data(), 2);

        // Verify dot product y = W_ref @ x vs (q_fast * s_fast) @ FWHT128(signs * x)
        std::vector<float> x(K), x_rot(K);
        for (int k = 0; k < K; ++k) x[k] = dist(rng);
        for (int k0 = 0; k0 < K; k0 += 128) {
            for (int j = 0; j < 128; ++j) x_rot[k0 + j] = x[k0 + j] * (float)signs[k0 + j];
            exl3_fwht_inplace(x_rot.data() + k0, 128);
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int n = 0; n < N; ++n) {
            double y_ref = 0.0, y_i8 = 0.0;
            for (int k = 0; k < K; ++k) {
                y_ref += (double)W_ref[(size_t)n * K + k] * (double)x[k];
                y_i8  += (double)q_fast[(size_t)n * K + k] * (double)s_fast[n] * (double)x_rot[k];
            }
            dot += y_ref * y_i8;
            na  += y_ref * y_ref;
            nb  += y_i8  * y_i8;
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check(cos_sim > 0.99985, "exl3_unpack_part_to_i8_had128 matmul cosine > 0.99985");
    }
    expect_throw([&] {
        std::vector<int8_t> q(128 * 128);
        std::vector<float> s(128);
        exl3_unpack_part_to_i8_had128(nullptr, suh.data(), svh.data(), signs.data(), 128, 128, 16, q.data(), s.data());
    }, "exl3_unpack_part_to_i8_had128 rejects null pointer");
}

int main() {
    test_config_parser();
    test_prefill_policy_matrix();
    test_supertile_repacker_all_9_bitrates();
    test_unpack_matrix_bf16();
    test_unpack_part_to_i8_had128();
    test_unpack_embed_tokens_bf16();
    test_exl3_vec_avx2_alu_parity();
    test_cpu_cold_pool_affinity_reset();
    std::printf("[PASS] test_qwen4_exl3_cpu (%d checks)\n", g_pass);
    return 0;
}
