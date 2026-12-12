// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native Zero-Conversion EXL3 (MUL1) Checkpoint Contract, Super-Tile Repacker,
// Embedding Ring Unpacker, and Auxiliary Matrix Unpacker for Qwen4-35B-A3B on Intel Xe2.
//
// Pure host C++20 (no Level-Zero dependency), so CPU unit tests verify every parser,
// fail-closed gate, integer + fractional (2.5 / 3.5 bpw) super-tile repacker, and
// embedding/matrix unpacker without a GPU.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xe2 {

// =========================================================================
// EXL3 MUL1 Constants & Bitrate Tables (pinned to kernels/qwen4_exl3.cl)
// =========================================================================

inline constexpr uint32_t kExl3Mul1Const      = 0x83DCD12Du;
inline constexpr uint16_t kExl3KInvF16Bits    = 0x1EEEu; // 0.00676727294921875
inline constexpr uint16_t kExl3KBiasF16Bits   = 0xC931u; // -10.3828125
inline constexpr float    kExl3CMul1F32       = 0.00676727294921875f;
inline constexpr float    kExl3DMul1F32       = -10.3828125f;
inline constexpr float    kExl3CMul14xF32     = 0.027069091796875f;
// Exact 65536-state mul1 zero-bias floor W8 offset: u8 = bsum >> 2, q_s8 = u8 ^ 0x80,
// w_hat = 4 * C_MUL1 * (q_s8 + kExl3I8ZeroBiasCOff) (0.000000 DC bias, kills 128x Hadamard-0 spike).
inline constexpr float    kExl3I8ZeroBiasCOff = 0.8080705f;
inline constexpr float    kExl3InvSqrt128     = 0.08838834764831845f;
inline constexpr uint16_t kExl3FracMask       = 0xAAAAu;

inline constexpr int kExl3NumAllBitrates    = 9; // b4, b5, b6, b7, b8, b10, b12, b14, b16
inline constexpr int kExl3NumI8Bitrates     = 6; // b4, b5, b6, b7, b8, b10
inline constexpr int kExl3NumMoeBitrates    = 7; // b4, b5, b6, b7, b8, b10, b12
inline constexpr int kExl3NumLmHeadBitrates = 4; // b8, b10, b12, b16

inline constexpr std::array<int, kExl3NumAllBitrates> kExl3AllBits2 = {4, 5, 6, 7, 8, 10, 12, 14, 16};
inline constexpr std::array<int, kExl3NumLmHeadBitrates> kExl3LmHeadBits2 = {8, 10, 12, 16};

inline constexpr bool exl3_valid_bits2(int bits2) noexcept {
    return bits2 == 4 || bits2 == 5 || bits2 == 6 || bits2 == 7 ||
           bits2 == 8 || bits2 == 10 || bits2 == 12 || bits2 == 14 || bits2 == 16;
}

inline constexpr int exl3_bits2_index(int bits2) noexcept {
    switch (bits2) {
        case 4:  return 0;
        case 5:  return 1;
        case 6:  return 2;
        case 7:  return 3;
        case 8:  return 4;
        case 10: return 5;
        case 12: return 6;
        case 14: return 7;
        case 16: return 8;
        default: return -1;
    }
}

inline constexpr int exl3_i8_bits2_index(int bits2) noexcept {
    const int idx = exl3_bits2_index(bits2);
    return (idx >= 0 && idx < kExl3NumI8Bitrates) ? idx : -1;
}

inline constexpr int exl3_moe_bits2_index(int bits2) noexcept {
    const int idx = exl3_bits2_index(bits2);
    return (idx >= 0 && idx < kExl3NumMoeBitrates) ? idx : -1;
}

inline constexpr bool exl3_moe_valid_bits2(int bits2) noexcept {
    return exl3_moe_bits2_index(bits2) >= 0;
}

inline constexpr int exl3_lmhead_bits2_index(int bits2) noexcept {
    switch (bits2) {
        case 8:  return 0;
        case 10: return 1;
        case 12: return 2;
        case 16: return 3;
        default: return -1;
    }
}

inline constexpr int exl3_rows_per_blk(int bits2) noexcept {
    return 2 * bits2;
}

inline constexpr size_t exl3_supertile_words(int K, int N, int bits2) noexcept {
    return static_cast<size_t>(K / 128) * static_cast<size_t>(2 * bits2) * static_cast<size_t>(N);
}

// =========================================================================
// --exl3-prefill-dtype Policy (auto | int8 | fp16)
// =========================================================================

enum class Exl3PrefillDtype {
    Auto = 0, // Exact FP16 DPAS for routed MoE & dense EXL3 (measured +5.1%..8.8% faster & 0 dKL on 256-expert MoE vs W8xA8)
    Int8 = 1, // Opt-in Zero-Bias INT8 (W8 x g128 A8) for all bits2 <= 10 (K <= 5); exact FP16 for bits2 >= 12 and lm_head
    Fp16 = 2  // Exact FP16 DPAS everywhere
};

inline const char* exl3_prefill_dtype_name(Exl3PrefillDtype d) noexcept {
    switch (d) {
        case Exl3PrefillDtype::Auto: return "auto";
        case Exl3PrefillDtype::Int8: return "int8";
        case Exl3PrefillDtype::Fp16: return "fp16";
    }
    return "auto";
}

inline Exl3PrefillDtype parse_exl3_prefill_dtype(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "auto") == 0) {
        return Exl3PrefillDtype::Auto;
    }
    if (std::strcmp(raw, "int8") == 0) return Exl3PrefillDtype::Int8;
    if (std::strcmp(raw, "fp16") == 0) return Exl3PrefillDtype::Fp16;
    throw std::runtime_error(
        "Fail-closed: --exl3-prefill-dtype / XE_EXL3_PREFILL_DTYPE must be auto, int8, or fp16 (got '" +
        std::string(raw) + "')");
}

inline constexpr bool exl3_prefill_uses_int8(Exl3PrefillDtype policy, int bits2,
                                             bool is_routed_moe, bool is_lm_head = false) noexcept {
    (void)is_routed_moe;
    if (is_lm_head) return false;
    if (!exl3_valid_bits2(bits2)) return false;
    if (bits2 >= 12) return false; // K >= 6 always exact FP16 DPAS
    switch (policy) {
        case Exl3PrefillDtype::Fp16:
        case Exl3PrefillDtype::Auto:
            return false;
        case Exl3PrefillDtype::Int8:
            return bits2 <= 10;
    }
    return false;
}

inline bool exl3_parse_dense_i8_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "1") == 0) return true;
    if (std::strcmp(raw, "0") == 0) return false;
    throw std::runtime_error("Fail-closed: XE_EXL3_DENSE_I8 must be 0 or 1 (got '" + std::string(raw) + "')");
}

// Dense spine projections with bits2 >= 12 (>= 6.0 bpw) unpack cleanly into native fused int8_had128
// (367 TOPS W8A8 prefill, fused qkvz/qkv/sh_gate_up, fused HC/GDN/QSA/SiLU rotations, 0 B extra VRAM at 8.0b).
inline constexpr bool exl3_dense_i8_eligible_bits2(int bits2) noexcept {
    return exl3_valid_bits2(bits2) && bits2 >= 12;
}

// =========================================================================
// IEEE FP16 / BF16 Host Conversion Helpers
// =========================================================================

inline float exl3_f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t exl3_f32_to_f16_rtne(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t s = (x >> 16) & 0x8000u;
    const uint32_t exp_raw = (x >> 23) & 0xFFu;
    uint32_t m = x & 0x7FFFFFu;
    if (exp_raw == 0xFFu) {
        return static_cast<uint16_t>(s | 0x7C00u | (m ? (0x0200u | (m >> 13)) : 0u));
    }
    const int32_t e = static_cast<int32_t>(exp_raw) - 127 + 15;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        m = (m | 0x800000u) >> (1 - e);
        return static_cast<uint16_t>(s | ((m + 0x1000u + ((m >> 13) & 1u)) >> 13));
    }
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    const uint32_t round_bit = 0x0FFFu + ((m >> 13) & 1u);
    const uint32_t res = (static_cast<uint32_t>(e) << 10) + ((m + round_bit) >> 13);
    return static_cast<uint16_t>(s | res);
}

inline uint16_t exl3_f32_to_f16(float f) noexcept {
    return exl3_f32_to_f16_rtne(f);
}

inline uint16_t exl3_f32_to_bf16_rtne(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float exl3_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float exl3_mul1_codebook_f32(uint16_t state) noexcept {
    const uint32_t h = static_cast<uint32_t>(state) * kExl3Mul1Const;
    const uint32_t bsum = (h & 255u) + ((h >> 8) & 255u) + ((h >> 16) & 255u) + ((h >> 24) & 255u);
    const float vf = static_cast<float>(1024u + bsum) * kExl3CMul1F32 + kExl3DMul1F32;
    return exl3_f16_to_f32(exl3_f32_to_f16_rtne(vf));
}

inline const std::array<float, 65536>& exl3_mul1_lut() noexcept {
    static const std::array<float, 65536> lut = []() {
        std::array<float, 65536> t{};
        for (uint32_t s = 0; s < 65536u; ++s) {
            t[s] = exl3_mul1_codebook_f32(static_cast<uint16_t>(s));
        }
        return t;
    }();
    return lut;
}

inline void exl3_fwht_inplace(float* v, int n) noexcept {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

// =========================================================================
// Device Descriptor for One EXL3 Projection Part (1..3 parts per Q4Linear)
// =========================================================================

struct Q4Exl3Part {
    int   bits2 = 0;          // 4, 5, 6, 7, 8, 10, 12, 14, 16
    int   K = 0;
    int   N = 0;
    int   col_offset = 0;     // column offset inside parent fused output [0..parent_N)
    void* w_pack = nullptr;   // [(K/128) * (2*bits2), N] uint32 (device)
    void* suh = nullptr;      // [K] fp16 (device)
    void* svh = nullptr;      // [N] fp16 (device)
};

// =========================================================================
// Fast Streaming Fail-Closed Parser for EXL3 quantization_config.json
//   Handles 40+ MiB 31,280-entry tensor_storage files in < 50 ms without a DOM.
// =========================================================================

struct Exl3TensorMeta {
    bool        is_exl3 = false;
    int         bits2 = 0;
    std::string codebook; // "mul1", "mcg", "3inst", etc.
};

struct Exl3Config {
    std::string quant_method;
    std::string version;
    std::string codebook;
    double      bits = 0.0;
    int         head_bits = 0;
    std::unordered_map<std::string, Exl3TensorMeta> tensors;

    const Exl3TensorMeta* find(const std::string& base) const noexcept {
        auto it = tensors.find(base);
        return (it != tensors.end()) ? &it->second : nullptr;
    }

    const Exl3TensorMeta* find_matrix(const std::string& base) const noexcept {
        const Exl3TensorMeta* m = find(base);
        return (m && m->is_exl3) ? m : nullptr;
    }

    const Exl3TensorMeta& require_exl3_mul1(const std::string& base) const {
        const Exl3TensorMeta* m = find(base);
        if (!m || !m->is_exl3) {
            throw std::runtime_error("Fail-closed: EXL3 tensor_storage missing EXL3 entry for '" + base + "'");
        }
        if (m->codebook != "mul1") {
            throw std::runtime_error("Fail-closed: unsupported EXL3 codebook '" + m->codebook +
                                     "' at '" + base + "' (only 'mul1' 0x83DCD12D is supported)");
        }
        if (!exl3_valid_bits2(m->bits2)) {
            throw std::runtime_error("Fail-closed: unsupported EXL3 bitrate bits2=" + std::to_string(m->bits2) +
                                     " at '" + base + "'");
        }
        return *m;
    }

    // Validates that all E experts in (layer_prefix, proj_name) share uniform EXL3 mul1 bitrate.
    // proj_name may be "gate_proj" / "up_proj" / "down_proj" (or shorthand "gate"/"up"/"down").
    int validate_uniform_moe_layer(const std::string& layer_prefix, const std::string& proj_name, int E) const {
        if (E <= 0) {
            throw std::runtime_error("Fail-closed: validate_uniform_moe_layer requires E > 0");
        }
        const std::string suffix = (proj_name.size() >= 5 && proj_name.compare(proj_name.size() - 5, 5, "_proj") == 0)
                                       ? proj_name
                                       : (proj_name + "_proj");
        int bits2_ref = 0;
        const std::string lp = layer_prefix + ".mlp.experts.";
        for (int e = 0; e < E; ++e) {
            const std::string base = lp + std::to_string(e) + "." + suffix;
            const auto& meta = require_exl3_mul1(base);
            if (e == 0) {
                bits2_ref = meta.bits2;
            } else if (meta.bits2 != bits2_ref) {
                throw std::runtime_error(
                    "Fail-closed: mixed EXL3 expert bitrates within " + layer_prefix +
                    " " + suffix + " (expert 0 has bits2=" + std::to_string(bits2_ref) +
                    ", expert " + std::to_string(e) + " has bits2=" + std::to_string(meta.bits2) + ")");
            }
        }
        return bits2_ref;
    }

    int validate_uniform_moe_layer(int layer, const std::string& proj, int E) const {
        return validate_uniform_moe_layer("model.language_model.layers." + std::to_string(layer), proj, E);
    }

    static bool is_exl3_dir(const std::string& model_dir) {
        std::ifstream ifs(model_dir + "/quantization_config.json");
        if (!ifs) return false;
        // Read first 4 KiB (quant_method is always at the top of the JSON object).
        std::string head(4096, '\0');
        ifs.read(head.data(), static_cast<std::streamsize>(head.size()));
        head.resize(static_cast<size_t>(ifs.gcount()));
        const auto pos = head.find("\"quant_method\"");
        if (pos == std::string::npos) return false;
        const auto colon = head.find(':', pos + 14);
        if (colon == std::string::npos) return false;
        const auto q0 = head.find('"', colon + 1);
        if (q0 == std::string::npos) return false;
        const auto q1 = head.find('"', q0 + 1);
        if (q1 == std::string::npos) return false;
        return head.substr(q0 + 1, q1 - q0 - 1) == "exl3";
    }

    static Exl3Config parse_json(const std::string& txt) {
        struct Scanner {
            const char* p;
            const char* end;

            void ws() noexcept {
                while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
            }
            bool peek_ch(char c) noexcept {
                ws();
                return p < end && *p == c;
            }
            void expect(char c) {
                ws();
                if (p >= end || *p != c) {
                    throw std::runtime_error(std::string("Fail-closed: EXL3 JSON syntax error: expected '") + c + "'");
                }
                ++p;
            }
            std::string parse_str() {
                expect('"');
                std::string out;
                while (p < end && *p != '"') {
                    if (*p == '\\') {
                        ++p;
                        if (p >= end) throw std::runtime_error("Fail-closed: EXL3 JSON truncated escape");
                        switch (*p) {
                            case '"':  out.push_back('"');  break;
                            case '\\': out.push_back('\\'); break;
                            case '/':  out.push_back('/');  break;
                            case 'b':  out.push_back('\b'); break;
                            case 'f':  out.push_back('\f'); break;
                            case 'n':  out.push_back('\n'); break;
                            case 'r':  out.push_back('\r'); break;
                            case 't':  out.push_back('\t'); break;
                            case 'u': {
                                if (end - p < 5) throw std::runtime_error("Fail-closed: EXL3 JSON bad \\u escape");
                                p += 4;
                                out.push_back('?');
                                break;
                            }
                            default: out.push_back(*p); break;
                        }
                        ++p;
                    } else {
                        out.push_back(*p++);
                    }
                }
                expect('"');
                return out;
            }
            double parse_num() {
                ws();
                const char* start = p;
                if (p < end && (*p == '-' || *p == '+')) ++p;
                while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '-' || *p == '+')) ++p;
                if (p == start) throw std::runtime_error("Fail-closed: EXL3 JSON expected number");
                char* eptr = nullptr;
                const std::string num_s(start, static_cast<size_t>(p - start));
                const double val = std::strtod(num_s.c_str(), &eptr);
                if (eptr != num_s.c_str() + num_s.size() || !std::isfinite(val)) {
                    throw std::runtime_error("Fail-closed: EXL3 JSON invalid number '" + num_s + "'");
                }
                return val;
            }
            void skip_value() {
                ws();
                if (p >= end) throw std::runtime_error("Fail-closed: EXL3 JSON unexpected EOF");
                if (*p == '"') { (void)parse_str(); return; }
                if (*p == '{') {
                    ++p;
                    if (peek_ch('}')) { ++p; return; }
                    for (;;) {
                        (void)parse_str();
                        expect(':');
                        skip_value();
                        if (peek_ch(',')) { ++p; continue; }
                        expect('}');
                        return;
                    }
                }
                if (*p == '[') {
                    ++p;
                    if (peek_ch(']')) { ++p; return; }
                    for (;;) {
                        skip_value();
                        if (peek_ch(',')) { ++p; continue; }
                        expect(']');
                        return;
                    }
                }
                if (*p == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; return; }
                if (*p == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; return; }
                if (*p == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; return; }
                (void)parse_num();
            }
        };

        Scanner sc{txt.data(), txt.data() + txt.size()};
        Exl3Config cfg;
        sc.expect('{');
        if (!sc.peek_ch('}')) {
            for (;;) {
                const std::string key = sc.parse_str();
                sc.expect(':');
                if (key == "quant_method") {
                    cfg.quant_method = sc.parse_str();
                } else if (key == "version") {
                    cfg.version = sc.parse_str();
                } else if (key == "codebook") {
                    cfg.codebook = sc.parse_str();
                } else if (key == "bits") {
                    cfg.bits = sc.parse_num();
                } else if (key == "head_bits") {
                    cfg.head_bits = static_cast<int>(std::llround(sc.parse_num()));
                } else if (key == "tensor_storage") {
                    sc.expect('{');
                    cfg.tensors.reserve(32768);
                    if (!sc.peek_ch('}')) {
                        for (;;) {
                            const std::string base = sc.parse_str();
                            sc.expect(':');
                            sc.expect('{');
                            std::string qfmt;
                            double bpw = -1.0;
                            bool has_mul1 = false, has_mcg = false, has_3inst = false;
                            if (!sc.peek_ch('}')) {
                                for (;;) {
                                    const std::string ek = sc.parse_str();
                                    sc.expect(':');
                                    if (ek == "quant_format") {
                                        qfmt = sc.parse_str();
                                    } else if (ek == "bits_per_weight") {
                                        bpw = sc.parse_num();
                                    } else if (ek == "stored_tensors") {
                                        sc.expect('{');
                                        if (!sc.peek_ch('}')) {
                                            for (;;) {
                                                const std::string tkey = sc.parse_str();
                                                sc.expect(':');
                                                sc.skip_value();
                                                if (tkey.size() > 5 && tkey.compare(tkey.size() - 5, 5, ".mul1") == 0) has_mul1 = true;
                                                else if (tkey.size() > 4 && tkey.compare(tkey.size() - 4, 4, ".mcg") == 0) has_mcg = true;
                                                else if (tkey.size() > 6 && tkey.compare(tkey.size() - 6, 6, ".3inst") == 0) has_3inst = true;
                                                if (sc.peek_ch(',')) { ++sc.p; continue; }
                                                sc.expect('}');
                                                break;
                                            }
                                        } else {
                                            ++sc.p;
                                        }
                                    } else {
                                        sc.skip_value();
                                    }
                                    if (sc.peek_ch(',')) { ++sc.p; continue; }
                                    sc.expect('}');
                                    break;
                                }
                            } else {
                                ++sc.p;
                            }
                            if (qfmt == "exl3") {
                                Exl3TensorMeta meta;
                                meta.is_exl3 = true;
                                const double b2_d = bpw * 2.0;
                                const int b2 = static_cast<int>(std::llround(b2_d));
                                if (bpw <= 0.0 || std::fabs(b2_d - static_cast<double>(b2)) > 1e-6 || !exl3_valid_bits2(b2)) {
                                    throw std::runtime_error(
                                        "Fail-closed: unsupported EXL3 bits_per_weight=" + std::to_string(bpw) +
                                        " at '" + base + "' (supported: 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)");
                                }
                                meta.bits2 = b2;
                                if (has_mul1) {
                                    meta.codebook = "mul1";
                                } else if (has_mcg) {
                                    throw std::runtime_error(
                                        "Fail-closed: unsupported EXL3 codebook 'mcg' at '" + base +
                                        "' (only 'mul1' 0x83DCD12D is supported)");
                                } else if (has_3inst) {
                                    throw std::runtime_error(
                                        "Fail-closed: unsupported EXL3 codebook '3inst' at '" + base +
                                        "' (only 'mul1' 0x83DCD12D is supported)");
                                } else {
                                    throw std::runtime_error(
                                        "Fail-closed: EXL3 tensor '" + base +
                                        "' is missing '.mul1' codebook marker (only 'mul1' 0x83DCD12D is supported)");
                                }
                                cfg.tensors.emplace(base, std::move(meta));
                            }
                            if (sc.peek_ch(',')) { ++sc.p; continue; }
                            sc.expect('}');
                            break;
                        }
                    } else {
                        ++sc.p;
                    }
                } else {
                    sc.skip_value();
                }
                if (sc.peek_ch(',')) { ++sc.p; continue; }
                sc.expect('}');
                break;
            }
        } else {
            ++sc.p;
        }

        if (cfg.quant_method != "exl3") {
            throw std::runtime_error("Fail-closed: quantization_config.json quant_method is '" +
                                     cfg.quant_method + "', expected 'exl3'");
        }
        if (!cfg.codebook.empty() && cfg.codebook != "mul1") {
            throw std::runtime_error("Fail-closed: unsupported EXL3 checkpoint codebook '" +
                                     cfg.codebook + "' (only 'mul1' 0x83DCD12D is supported)");
        }
        return cfg;
    }

    static Exl3Config load_dir(const std::string& model_dir) {
        const std::string path = model_dir + "/quantization_config.json";
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("Fail-closed: cannot open " + path);
        }
        ifs.seekg(0, std::ios::end);
        const std::streamoff sz = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        std::string txt(static_cast<size_t>(sz), '\0');
        if (sz > 0) ifs.read(txt.data(), sz);
        return parse_json(txt);
    }
};

// =========================================================================
// Canonical 128-K Super-Tile Repacker (matches kernels/qwen4_exl3.cl byte-for-byte)
//   Raw HF EXL3 trellis: [K/16, N/16, 8*bits2] uint16 (little-endian int16/uint16)
//   Output W_pack:       [(K/128) * (2*bits2), N] uint32
//   Supports ALL 9 bitrates: integer b4,b6,b8,b10,b12,b14,b16 AND fractional b5,b7!
// =========================================================================

inline void exl3_pack_supertile_block(const uint16_t* raw_u16, int K, int N, int bits2,
                                      int blk_begin, int blk_end, uint32_t* w_pack) {
    const int tn = N / 16;
    const int nw16 = 8 * bits2;
    const int rpb = 2 * bits2;

    uint16_t h_cat[8 * 16]; // max 8 * bits2 = 128 halfwords
    for (int blk = blk_begin; blk < blk_end; ++blk) {
        const size_t blk_row0 = static_cast<size_t>(blk) * static_cast<size_t>(rpb);
        for (int c = 0; c < tn; ++c) {
            const uint16_t* tile_ptrs[8];
            for (int kt = 0; kt < 8; ++kt) {
                tile_ptrs[kt] = raw_u16 + (static_cast<size_t>(blk * 8 + kt) * static_cast<size_t>(tn) +
                                           static_cast<size_t>(c)) * static_cast<size_t>(nw16);
            }
            const size_t col_base = static_cast<size_t>(c) * 16u;
            for (int c0 = 0; c0 < 8; ++c0) {
                const int h_off = bits2 * c0;
                int out_h = 0;
                for (int kt = 0; kt < 8; ++kt) {
                    const uint16_t* tile = tile_ptrs[kt];
                    for (int j = 0; j < bits2; ++j) {
                        // Raw little-endian u32 words are stored as (lo16, hi16); MSB-first halfword
                        // stream H_kt[idx] is simply tile[idx ^ 1] for BOTH integer & fractional rates!
                        h_cat[out_h++] = tile[(h_off + j) ^ 1];
                    }
                }
                for (int r = 0; r < rpb; ++r) {
                    const uint32_t s0 = (static_cast<uint32_t>(h_cat[4 * r + 0]) << 16) |
                                        static_cast<uint32_t>(h_cat[4 * r + 1]);
                    const uint32_t s1 = (static_cast<uint32_t>(h_cat[4 * r + 2]) << 16) |
                                        static_cast<uint32_t>(h_cat[4 * r + 3]);
                    uint32_t* dst = w_pack + (blk_row0 + static_cast<size_t>(r)) * static_cast<size_t>(N) + col_base;
                    dst[c0]     = s0;
                    dst[c0 + 8] = s1;
                }
            }
        }
    }
    (void)K;
}

inline void exl3_pack_supertile_into(const uint16_t* raw_u16, int K, int N, int bits2,
                                     uint32_t* w_pack, int num_threads = 1) {
    if (!exl3_valid_bits2(bits2)) {
        throw std::runtime_error("Fail-closed: exl3_pack_supertile unsupported bits2=" + std::to_string(bits2));
    }
    if (K <= 0 || (K & 127) != 0 || N <= 0 || (N & 15) != 0) {
        throw std::runtime_error("Fail-closed: exl3_pack_supertile requires K % 128 == 0 and N % 16 == 0 (got K=" +
                                 std::to_string(K) + ", N=" + std::to_string(N) + ")");
    }
    const int n_blk = K / 128;
    const int nt = std::max(1, std::min(num_threads, n_blk));
    if (nt <= 1 || static_cast<size_t>(K) * static_cast<size_t>(N) < (1ULL << 20)) {
        exl3_pack_supertile_block(raw_u16, K, N, bits2, 0, n_blk, w_pack);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) {
        const int b0 = (t * n_blk) / nt;
        const int b1 = ((t + 1) * n_blk) / nt;
        workers.emplace_back([=]() {
            exl3_pack_supertile_block(raw_u16, K, N, bits2, b0, b1, w_pack);
        });
    }
    exl3_pack_supertile_block(raw_u16, K, N, bits2, 0, n_blk / nt, w_pack);
    for (auto& w : workers) w.join();
}

inline void exl3_pack_supertile(const uint16_t* raw_u16, int K, int N, int bits2,
                                uint32_t* w_pack, int num_threads = 1) {
    exl3_pack_supertile_into(raw_u16, K, N, bits2, w_pack, num_threads);
}

inline void exl3_pack_supertile(const uint16_t* raw_u16, int K, int N, int bits2,
                                std::vector<uint32_t>& w_pack, int num_threads = 0) {
    if (!exl3_valid_bits2(bits2) || K <= 0 || (K & 127) != 0 || N <= 0 || (N & 15) != 0) {
        exl3_pack_supertile_into(raw_u16, K, N, bits2, nullptr, 1); // throws fail-closed
    }
    w_pack.resize(exl3_supertile_words(K, N, bits2));
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int nt = (num_threads > 0) ? num_threads : std::max(1, std::min(16, hw > 0 ? hw : 4));
    exl3_pack_supertile_into(raw_u16, K, N, bits2, w_pack.data(), nt);
}

// =========================================================================
// Exact CPU EXL3 Reference Decoder & Auxiliary Matrix BF16 Unpacker
//   Supports ALL 9 integer & fractional bitrates (b4..b16, incl. b5 & b7).
// =========================================================================

inline const std::array<int, 256>& exl3_tensor_core_perm() noexcept {
    static const std::array<int, 256> perm = []() {
        std::array<int, 256> p{};
        int idx = 0;
        for (int t = 0; t < 32; ++t) {
            const int r0 = 2 * (t % 4);
            const int c0 = t / 4;
            const int coords[8][2] = {
                {r0, c0}, {r0 + 1, c0}, {r0 + 8, c0}, {r0 + 9, c0},
                {r0, c0 + 8}, {r0 + 1, c0 + 8}, {r0 + 8, c0 + 8}, {r0 + 9, c0 + 8}
            };
            for (int i = 0; i < 8; ++i) {
                p[static_cast<size_t>(idx++)] = 16 * coords[i][0] + coords[i][1];
            }
        }
        return p;
    }();
    return perm;
}

inline std::array<int, 256> exl3_bit_end_positions(int bits2) {
    std::array<int, 256> ends{};
    if ((bits2 & 1) == 0) {
        const int k = bits2 / 2;
        for (int j = 0; j < 256; ++j) ends[static_cast<size_t>(j)] = (j + 1) * k;
    } else {
        const int ka = bits2 / 2;
        int ds[16];
        int csum[16];
        int bpb = 0;
        for (int j = 0; j < 16; ++j) {
            ds[j] = ka + ((kExl3FracMask >> j) & 1);
            bpb += ds[j];
            csum[j] = bpb;
        }
        for (int j = 0; j < 256; ++j) {
            ends[static_cast<size_t>(j)] = (j / 16) * bpb + csum[j & 15];
        }
    }
    return ends;
}

struct Exl3BitWindow {
    uint8_t w0;
    uint8_t w1;
    uint8_t bo;
    uint8_t dst; // tensor_core_perm[j] in 0..255
};

inline std::array<Exl3BitWindow, 256> exl3_make_bit_windows(int bits2) {
    const auto& perm = exl3_tensor_core_perm();
    const auto  ends = exl3_bit_end_positions(bits2);
    const int nbits  = 128 * bits2;
    const int nwords = 4 * bits2;
    std::array<Exl3BitWindow, 256> win{};
    for (int j = 0; j < 256; ++j) {
        int start = ends[static_cast<size_t>(j)] - 16;
        if (start < 0) start += nbits;
        const int w0 = start >> 5;
        const int bo = start & 31;
        const int w1 = (w0 + 1 == nwords) ? 0 : (w0 + 1);
        win[static_cast<size_t>(j)] = {
            static_cast<uint8_t>(w0),
            static_cast<uint8_t>(w1),
            static_cast<uint8_t>(bo),
            static_cast<uint8_t>(perm[static_cast<size_t>(j)])
        };
    }
    return win;
}

inline void exl3_decode_tile16_fast(const uint16_t* tile, int nwords,
                                    const std::array<Exl3BitWindow, 256>& win,
                                    const std::array<float, 65536>& lut,
                                    float* dst_base, size_t dst_stride) noexcept {
    uint32_t words[64]; // max 4 * 16 = 64
    for (int w = 0; w < nwords; ++w) {
        words[w] = static_cast<uint32_t>(tile[2 * w]) |
                   (static_cast<uint32_t>(tile[2 * w + 1]) << 16);
    }
    float tile_out[256];
    for (int j = 0; j < 256; ++j) {
        const auto& b = win[static_cast<size_t>(j)];
        uint32_t st;
        if (b.bo <= 16u) {
            st = (words[b.w0] >> (16u - b.bo)) & 0xFFFFu;
        } else {
            st = ((words[b.w0] << (b.bo - 16u)) | (words[b.w1] >> (48u - b.bo))) & 0xFFFFu;
        }
        tile_out[b.dst] = lut[st];
    }
    for (int rr = 0; rr < 16; ++rr) {
        std::memcpy(dst_base + static_cast<size_t>(rr) * dst_stride, tile_out + rr * 16, 16 * sizeof(float));
    }
}

// Decodes raw HF EXL3 trellis [K/16, N/16, 8*bits2] uint16 -> exact FP32 T[K, N] (pre-H128).
inline void exl3_decode_raw_trellis_to_T(const uint16_t* raw_u16, int K, int N, int bits2,
                                         std::vector<float>& T_kn) {
    if (!exl3_valid_bits2(bits2) || K <= 0 || (K & 15) != 0 || N <= 0 || (N & 15) != 0) {
        throw std::runtime_error("Fail-closed: exl3_decode_raw_trellis_to_T invalid geometry/bits2");
    }
    const auto& lut  = exl3_mul1_lut();
    const auto  win  = exl3_make_bit_windows(bits2);
    const int tk     = K / 16;
    const int tn     = N / 16;
    const int nw16   = 8 * bits2;
    const int nwords = 4 * bits2;

    T_kn.assign(static_cast<size_t>(K) * static_cast<size_t>(N), 0.0f);
    for (int r = 0; r < tk; ++r) {
        for (int c = 0; c < tn; ++c) {
            const uint16_t* tile = raw_u16 + (static_cast<size_t>(r) * static_cast<size_t>(tn) +
                                              static_cast<size_t>(c)) * static_cast<size_t>(nw16);
            exl3_decode_tile16_fast(tile, nwords, win, lut,
                                    T_kn.data() + static_cast<size_t>(r * 16) * static_cast<size_t>(N) + static_cast<size_t>(c * 16),
                                    static_cast<size_t>(N));
        }
    }
}

// Fast multi-threaded cache-tiled EXL3 -> native int8_had128 unpacker for dense spine layers (bits2 >= 12):
//   W(k, n)      = suh[k] * (H128 * T * H128)[k, n] * svh[n]
//   w'[n, k]     = FWHT128_k(signs[k] * W(k, n))   (per 128-K block)
//   out_s[n]     = max(|w'[n, :]|, 1e-12) / 127.0
//   out_q[n, k]  = clamp(lrintf(w'[n, k] / out_s[n]), -127, 127)
// Processes 128-N stripes in parallel with only ~1-2 MiB scratch per thread (zero full FP32 matrix allocation).
inline void exl3_unpack_part_to_i8_had128(const uint16_t* raw_u16,
                                          const uint16_t* suh_f16,
                                          const uint16_t* svh_f16,
                                          const int8_t* signs_k,
                                          int K, int N, int bits2,
                                          int8_t* out_q,
                                          float* out_s,
                                          int num_threads = 0) {
    if (!exl3_valid_bits2(bits2) || K <= 0 || (K & 127) != 0 || N <= 0 || (N & 127) != 0) {
        throw std::runtime_error("Fail-closed: exl3_unpack_part_to_i8_had128 invalid geometry/bits2 (K=" +
                                 std::to_string(K) + ", N=" + std::to_string(N) + ", bits2=" + std::to_string(bits2) + ")");
    }
    if (!raw_u16 || !suh_f16 || !svh_f16 || !signs_k || !out_q || !out_s) {
        throw std::runtime_error("Fail-closed: exl3_unpack_part_to_i8_had128 null pointer");
    }
    const auto& lut  = exl3_mul1_lut();
    const auto  win  = exl3_make_bit_windows(bits2);
    const int n_kblk = K / 128;
    const int n_nblk = N / 128;
    const int tn     = N / 16;
    const int nw16   = 8 * bits2;
    const int nwords = 4 * bits2;

    std::vector<float> suh(static_cast<size_t>(K));
    std::vector<float> svh(static_cast<size_t>(N));
    for (int k = 0; k < K; ++k) suh[static_cast<size_t>(k)] = exl3_f16_to_f32(suh_f16[k]);
    for (int n = 0; n < N; ++n) svh[static_cast<size_t>(n)] = exl3_f16_to_f32(svh_f16[n]);

    auto run_nblks = [&](int nb0, int nb1) {
        alignas(64) float tile128[128 * 128];
        std::vector<float> w_stripe(128u * static_cast<size_t>(K));
        for (int nb = nb0; nb < nb1; ++nb) {
            const int n0 = nb * 128;
            const float* sv_blk = svh.data() + n0;
            for (int kb = 0; kb < n_kblk; ++kb) {
                const int k0 = kb * 128;
                const float* su_blk = suh.data() + k0;
                const int8_t* sg_blk = signs_k + k0;

                // 1. Decode 8x8 trellis tiles into 128x128 L1-resident block
                for (int kt = 0; kt < 8; ++kt) {
                    const size_t tr_row = static_cast<size_t>(kb * 8 + kt) * static_cast<size_t>(tn) + static_cast<size_t>(nb * 8);
                    for (int nt = 0; nt < 8; ++nt) {
                        const uint16_t* tsrc = raw_u16 + (tr_row + static_cast<size_t>(nt)) * static_cast<size_t>(nw16);
                        exl3_decode_tile16_fast(tsrc, nwords, win, lut,
                                                tile128 + static_cast<size_t>(kt * 16) * 128u + static_cast<size_t>(nt * 16),
                                                128u);
                    }
                }

                // 2. Left H128 along K (vectorized across 128 columns n=0..127)
                for (int len = 1; len < 128; len <<= 1) {
                    for (int i = 0; i < 128; i += 2 * len) {
                        for (int j = 0; j < len; ++j) {
                            float* r0 = tile128 + static_cast<size_t>(i + j) * 128u;
                            float* r1 = tile128 + static_cast<size_t>(i + j + len) * 128u;
                            for (int c = 0; c < 128; ++c) {
                                const float a = r0[c];
                                const float b = r1[c];
                                r0[c] = a + b;
                                r1[c] = a - b;
                            }
                        }
                    }
                }

                // 3. Apply (1/sqrt(128)) * suh[k], Right H128 along N, apply svh[n] * signs[k], transpose -> w_stripe[128, K]
                for (int k = 0; k < 128; ++k) {
                    float* row = tile128 + static_cast<size_t>(k) * 128u;
                    const float su = su_blk[k] * kExl3InvSqrt128;
                    for (int c = 0; c < 128; ++c) row[c] *= su;
                    exl3_fwht_inplace(row, 128);
                    const float sg = static_cast<float>(sg_blk[k]);
                    for (int c = 0; c < 128; ++c) {
                        w_stripe[static_cast<size_t>(c) * static_cast<size_t>(K) + static_cast<size_t>(k0 + k)] =
                            (row[c] * sv_blk[c]) * sg;
                    }
                }

                // 4. Fold int8_had128 FWHT128 along K for this 128-K block
                for (int c = 0; c < 128; ++c) {
                    exl3_fwht_inplace(w_stripe.data() + static_cast<size_t>(c) * static_cast<size_t>(K) + k0, 128);
                }
            }

            // 5. Per-row symmetric INT8 quantization into out_q[n0..n0+127, K] and out_s[n0..n0+127]
            for (int c = 0; c < 128; ++c) {
                const float* wr = w_stripe.data() + static_cast<size_t>(c) * static_cast<size_t>(K);
                float amax = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float a = std::fabs(wr[k]);
                    if (a > amax) amax = a;
                }
                const float sc = std::max(amax, 1e-12f) / 127.0f;
                const float inv = 1.0f / sc;
                out_s[n0 + c] = sc;
                int8_t* dst = out_q + static_cast<size_t>(n0 + c) * static_cast<size_t>(K);
                for (int k = 0; k < K; ++k) {
                    const long q = std::lrintf(wr[k] * inv);
                    dst[k] = static_cast<int8_t>(q > 127 ? 127 : (q < -127 ? -127 : q));
                }
            }
        }
    };

    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    int nt = (num_threads > 0) ? num_threads : std::max(1, std::min(16, hw > 0 ? hw : 4));
    nt = std::max(1, std::min(nt, n_nblk));
    if (nt <= 1 || static_cast<size_t>(K) * static_cast<size_t>(N) < (1ULL << 19)) {
        run_nblks(0, n_nblk);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) {
        const int nb0 = (t * n_nblk) / nt;
        const int nb1 = ((t + 1) * n_nblk) / nt;
        workers.emplace_back([=]() { run_nblks(nb0, nb1); });
    }
    run_nblks(0, n_nblk / nt);
    for (auto& w : workers) w.join();
}

// Reconstructs a full EXL3 matrix into HF [N, K] BF16 layout:
//   W(in, out) = diag(suh) * H128 * T * H128 * diag(svh), then transposed to [N, K] BF16.
// Used only for tiny auxiliary tensors (e.g. QSA indexer index_qk_proj ~2.5 MiB/layer)
// so existing QSA indexer & PLE BF16 kernels run untouched.
inline std::vector<uint16_t> exl3_unpack_matrix_bf16(const uint16_t* raw_u16,
                                                     const uint16_t* suh_f16,
                                                     const uint16_t* svh_f16,
                                                     int K, int N, int bits2) {
    if ((K & 127) != 0 || (N & 127) != 0) {
        throw std::runtime_error("Fail-closed: exl3_unpack_matrix_bf16 requires K % 128 == 0 and N % 128 == 0 (got K=" +
                                 std::to_string(K) + ", N=" + std::to_string(N) + ")");
    }
    std::vector<float> T;
    exl3_decode_raw_trellis_to_T(raw_u16, K, N, bits2, T);

    std::vector<float> suh(static_cast<size_t>(K));
    std::vector<float> svh(static_cast<size_t>(N));
    for (int k = 0; k < K; ++k) suh[static_cast<size_t>(k)] = exl3_f16_to_f32(suh_f16[k]);
    for (int n = 0; n < N; ++n) svh[static_cast<size_t>(n)] = exl3_f16_to_f32(svh_f16[n]);

    // Left H128 along K (columns of T) + multiply by suh[k]
    float col_buf[128];
    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int n = 0; n < N; ++n) {
            for (int j = 0; j < 128; ++j) {
                col_buf[j] = T[static_cast<size_t>(k0 + j) * static_cast<size_t>(N) + static_cast<size_t>(n)];
            }
            exl3_fwht_inplace(col_buf, 128);
            for (int j = 0; j < 128; ++j) {
                T[static_cast<size_t>(k0 + j) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                    col_buf[j] * suh[static_cast<size_t>(k0 + j)];
            }
        }
    }

    // Right H128 along N (rows of T) + multiply by svh[n], store transposed [N, K] BF16
    std::vector<uint16_t> out(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        float* row = T.data() + static_cast<size_t>(k) * static_cast<size_t>(N);
        for (int n0 = 0; n0 < N; n0 += 128) {
            exl3_fwht_inplace(row + n0, 128);
        }
        for (int n = 0; n < N; ++n) {
            out[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                exl3_f32_to_bf16_rtne(row[n] * svh[static_cast<size_t>(n)]);
        }
    }
    return out;
}

// =========================================================================
// CPU EXL3 Embedding Ring Unpacker (matches bench_sota_trellis_pareto.py)
//   trellis: [vocab_size, row_words] int16/uint16
//   signs:   [H] float16 (or [groups, 256] float16)
//   output:  [vocab_size, H] BF16
// =========================================================================

inline void exl3_unpack_embed_tokens_bf16(const uint16_t* trellis_u16,
                                          int vocab_size, int row_words,
                                          const float* signs_f32, int H,
                                          uint16_t* out_bf16,
                                          int num_threads = 0) {
    if (vocab_size <= 0 || H <= 0 || (H & 255) != 0) {
        throw std::runtime_error("Fail-closed: EXL3 embed_tokens requires H > 0 and H % 256 == 0 (got H=" +
                                 std::to_string(H) + ")");
    }
    const int groups = H / 256;
    if (row_words <= 0 || (row_words % groups) != 0) {
        throw std::runtime_error("Fail-closed: EXL3 embed_tokens row_words=" + std::to_string(row_words) +
                                 " not divisible by groups=" + std::to_string(groups));
    }
    const int wpg = row_words / groups;
    if (wpg <= 1 || ((wpg - 1) * 16) % 256 != 0) {
        throw std::runtime_error("Fail-closed: EXL3 embed_tokens invalid words-per-group=" + std::to_string(wpg));
    }
    const int K = ((wpg - 1) * 16) / 256;
    if (K < 1 || K > 8 || 1 + (256 * K) / 16 != wpg) {
        throw std::runtime_error("Fail-closed: EXL3 embed_tokens unsupported ring rate K=" + std::to_string(K));
    }
    const int words = wpg - 1;
    const uint32_t sym_mask = (1u << K) - 1u;
    const int n_roll = (15 + K) / K;
    const auto& lut = exl3_mul1_lut();

    auto run_range = [&](int r0, int r1) {
        uint32_t syms[256];
        float vals[256];
        for (int r = r0; r < r1; ++r) {
            const uint16_t* row_in = trellis_u16 + static_cast<size_t>(r) * static_cast<size_t>(row_words);
            uint16_t* row_out = out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(H);
            for (int g = 0; g < groups; ++g) {
                const uint16_t* part = row_in + g * wpg;
                const float scale = exl3_f16_to_f32(part[0]);
                const uint16_t* stream = part + 1;
                for (int i = 0; i < 256; ++i) {
                    const int bit = i * K;
                    const int wi = bit >> 4;
                    const uint32_t w0 = stream[wi];
                    const uint32_t w1 = stream[(wi + 1 == words) ? 0 : (wi + 1)];
                    const uint32_t win = w0 | (w1 << 16);
                    syms[i] = (win >> (bit & 15)) & sym_mask;
                }
                for (int i = 0; i < 256; ++i) {
                    uint32_t st = 0;
                    for (int j = 0; j < n_roll; ++j) {
                        st |= syms[(i - j) & 255] << (j * K);
                    }
                    vals[i] = lut[st & 0xFFFFu] * scale;
                }
                exl3_fwht_inplace(vals, 256);
                const float* sg = signs_f32 + g * 256;
                uint16_t* dst = row_out + g * 256;
                for (int i = 0; i < 256; ++i) {
                    dst[i] = exl3_f32_to_bf16_rtne(vals[i] * sg[i]);
                }
            }
        }
    };

    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    int nt = (num_threads > 0) ? num_threads : std::max(1, std::min(16, hw > 0 ? hw : 4));
    nt = std::max(1, std::min(nt, vocab_size));
    if (nt <= 1 || vocab_size < 1024) {
        run_range(0, vocab_size);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    for (int t = 1; t < nt; ++t) {
        const int r0 = (t * vocab_size) / nt;
        const int r1 = ((t + 1) * vocab_size) / nt;
        workers.emplace_back([=]() { run_range(r0, r1); });
    }
    run_range(0, vocab_size / nt);
    for (auto& w : workers) w.join();
}

} // namespace xe2
