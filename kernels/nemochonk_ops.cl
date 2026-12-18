// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// ============================================================================================================
// NemoChonk / Mistral 5 Xe2 kernels (bmg_g21 / bmg_g31, hard 0 B spill gate).
// Covers both Nano 95B-A7B and Flash 422B-A24B architectures:
//   * 3-stream Wide Residual (init, read+RMSNorm, fused write+read+RMSNorm)
//   * Row-invariant BF16 XMX GEMM (M=1..N identical DPAS reduction order -> ndiff=0 for serial vs MTP verify)
//   * FP8 e4m3 (1x32 ue8m0) GEMV + XMX GEMM for qscale_weight layers
//   * Gated DeltaProduct (GDP): causal conv1d+SiLU, register-resident H=3 Householder recurrence, gated group RMSNorm
//   * Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2
//   * Shortcut Latent MXFP4 (e2m1 + 1x32 ue8m0) MoE: sigmoid+bias top-k router, fused w1+clamped_relu2, w2, reduce+RMSNorm
//   * DSA Sparse MQA (head_dim=256, n_kv_heads=1, NoPE): 528B FP8 KV store/attn, BF16 MTP KV store/attn,
//     FP8 Lightning Indexer (LayerNorm + ReLU(q.k)*w + causal top-k)
//   * EP-2 FP32/BF16 peer-reduce + 2-stage vocab argmax
// ============================================================================================================

#define NC_SG 16

inline float nc_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort nc_f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float nc_bfr(float f) { return nc_bf2f(nc_f2bf(f)); }
inline float nc_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float nc_silu(float x) { return x / (1.0f + exp(-x)); }
inline float nc_softplus(float x) { return x <= 20.0f ? log(1.0f + exp(x)) : x; }

// Exact OCP E2M1 (4-bit) -> fp32 unscaled (2^-14 * val) and full value.
// Folding * 16384.0f into the block UE8M0 scale gives 0-ULP identical FP32 math with 16 fewer fmuls per block!
inline float nc_e2m1_raw(uint c) {
    ushort h = (ushort)(((c & 7u) << 9) | ((c & 8u) << 12));
    return convert_float(as_half(h));
}
inline float nc_e2m1_to_f(uint c) { return nc_e2m1_raw(c) * 16384.0f; }
// Exact FP8 E4M3FN (8-bit) -> fp32 unscaled (2^-8 * val) and full value.
inline float nc_e4m3_raw(uint c) {
    ushort h = (ushort)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    return convert_float(as_half(h));
}
inline float nc_e4m3_to_f(uint c) { return nc_e4m3_raw(c) * 256.0f; }
// Exact UE8M0 -> 2^(c - 127)
inline float nc_e8m0_to_f(uint c) { return c == 0u ? 0x1p-127f : as_float((c & 0xFFu) << 23); }

// Upward power-of-two scale matching Triton's ((bits + 0x7FFFFF) & 0x7F800000)
inline float nc_pow2_ceil(float v) {
    if (v <= 0.0f) return 0.0f;
    uint bits = (as_uint(v) + 0x007FFFFFu) & 0x7F800000u;
    return as_float(bits);
}

// fp32 -> e4m3fn (round-to-nearest-even, clamped to [-448, 448])
inline uchar nc_f_to_e4m3(float x) {
    uint sign = (as_uint(x) >> 24) & 0x80u;
    float a = fabs(x);
    if (a > 448.0f) a = 448.0f;
    if (a < 0x1p-6f) {
        uint m = (uint)rint(a * 512.0f);
        return (uchar)(sign | m);
    }
    uint b = as_uint(a);
    uint r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    uint e = (r >> 23) - 120u;
    return (uchar)(sign | (e << 3) | ((r >> 20) & 7u));
}

// ------------------------------------------------------------------------------------------------------------
// 1. Wide Residual (3 streams) + RMSNorm + LayerNorm
// ------------------------------------------------------------------------------------------------------------

// Copy token embeddings [M, D] into 3 residual streams [M, 3, D].
// Grid: (ceil(M*D/256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_init_bf16(
    global const ushort* restrict emb,
    global ushort*       restrict streams,
    const int M, const int D
) {
    long idx = (long)get_global_id(0);
    long tot = (long)M * D;
    if (idx >= tot) return;
    long m = idx / D;
    long d = idx - m * D;
    ushort v = emb[idx];
    long base = m * 3L * D + d;
    streams[base] = v;
    streams[base + D] = v;
    streams[base + 2L * D] = v;
}

// Read 3 residual streams with sigmoid(read_logit) + RMSNorm -> [M, D] BF16.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_read_rmsnorm_bf16(
    global const ushort* restrict streams,    // [M, 3*D]
    global const ushort* restrict read_logit, // [3]
    global const ushort* restrict norm_w,     // [D]
    global ushort*       restrict out_bf16,   // [M, D]
    const int D, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const float f0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[0])));
    const float f1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[1])));
    const float f2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[2])));
    global const ushort* srow = streams + (long)m * 3L * D;

    float sum2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float x = f0 * nc_bf2f(srow[d]) + f1 * nc_bf2f(srow[D + d]) + f2 * nc_bf2f(srow[2 * D + d]);
        float xb = nc_bfr(x);
        sum2 += xb * xb;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    global ushort* dst = out_bf16 + (long)m * D;
    for (int d = tid; d < D; d += 256) {
        float x = f0 * nc_bf2f(srow[d]) + f1 * nc_bf2f(srow[D + d]) + f2 * nc_bf2f(srow[2 * D + d]);
        float xb = nc_bfr(x);
        dst[d] = nc_f2bf(xb * inv * nc_bf2f(norm_w[d]));
    }
}

// Fused dual wide-residual read + RMSNorm for ShortcutMoE blocks (reads streams ONCE for both mixer & shortcut inputs).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_read2_rmsnorm_bf16(
    global const ushort* restrict streams,     // [M, 3*D]
    global const ushort* restrict read_logit0, // [3]
    global const ushort* restrict norm_w0,     // [D]
    global ushort*       restrict out_bf16_0,  // [M, D]
    global const ushort* restrict read_logit1, // [3]
    global const ushort* restrict norm_w1,     // [D]
    global ushort*       restrict out_bf16_1,  // [M, D]
    const int D, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const float a0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[0])));
    const float a1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[1])));
    const float a2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit0[2])));
    const float b0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[0])));
    const float b1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[1])));
    const float b2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit1[2])));
    global const ushort* srow = streams + (long)m * 3L * D;

    float sum2_0 = 0.0f, sum2_1 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float s0 = nc_bf2f(srow[d]), s1 = nc_bf2f(srow[D + d]), s2 = nc_bf2f(srow[2 * D + d]);
        float x0 = nc_bfr(a0 * s0 + a1 * s1 + a2 * s2);
        float x1 = nc_bfr(b0 * s0 + b1 * s1 + b2 * s2);
        sum2_0 += x0 * x0;
        sum2_1 += x1 * x1;
    }
    local float sg_red0[16], sg_red1[16];
    float sgs0 = sub_group_reduce_add(sum2_0);
    float sgs1 = sub_group_reduce_add(sum2_1);
    if (get_sub_group_local_id() == 0) {
        sg_red0[get_sub_group_id()] = sgs0;
        sg_red1[get_sub_group_id()] = sgs1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        float t0 = sub_group_reduce_add(sg_red0[tid]);
        float t1 = sub_group_reduce_add(sg_red1[tid]);
        if (tid == 0) {
            sg_red0[0] = rsqrt(t0 / (float)D + eps);
            sg_red1[0] = rsqrt(t1 / (float)D + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv0 = sg_red0[0];
    const float inv1 = sg_red1[0];

    global ushort* dst0 = out_bf16_0 + (long)m * D;
    global ushort* dst1 = out_bf16_1 + (long)m * D;
    for (int d = tid; d < D; d += 256) {
        float s0 = nc_bf2f(srow[d]), s1 = nc_bf2f(srow[D + d]), s2 = nc_bf2f(srow[2 * D + d]);
        float x0 = nc_bfr(a0 * s0 + a1 * s1 + a2 * s2);
        float x1 = nc_bfr(b0 * s0 + b1 * s1 + b2 * s2);
        dst0[d] = nc_f2bf(x0 * inv0 * nc_bf2f(norm_w0[d]));
        dst1[d] = nc_f2bf(x1 * inv1 * nc_bf2f(norm_w1[d]));
    }
}

// Write update (+ optional extra_update) into 3 residual streams in-place.
// Grid: (ceil(M*D/256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_write_bf16(
    global ushort*       restrict streams,      // [M, 3*D]
    global const ushort* restrict update,       // [M, D]
    global const ushort* restrict extra_update, // [M, D] (may alias update when has_extra==0)
    global const ushort* restrict write_logit,  // [3]
    global const ushort* restrict ret_logit,    // [3]
    const int M, const int D, const float max_forget, const int has_extra
) {
    long idx = (long)get_global_id(0);
    long tot = (long)M * D;
    if (idx >= tot) return;
    long m = idx / D;
    long d = idx - m * D;
    float u = nc_bf2f(update[idx]);
    if (has_extra) u += nc_bf2f(extra_update[idx]);

    long base = m * 3L * D + d;
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float w = 2.0f * nc_sigmoid(nc_bf2f(write_logit[s]));
        float ret = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[s]));
        float x = nc_bf2f(streams[base + (long)s * D]);
        streams[base + (long)s * D] = nc_f2bf(x * ret + u * w);
    }
}

// Fused write + next read + RMSNorm (avoids writing & re-reading 3*D streams between sublayers).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_wide_write_read_rmsnorm_bf16(
    global ushort*       restrict streams,      // [M, 3*D] updated in place
    global const ushort* restrict update,       // [M, D]
    global const ushort* restrict extra_update, // [M, D]
    global const ushort* restrict write_logit,  // [3]
    global const ushort* restrict ret_logit,    // [3]
    global const ushort* restrict read_logit,   // [3]
    global const ushort* restrict norm_w,       // [D]
    global ushort*       restrict out_bf16,     // [M, D]
    const int D, const float max_forget, const float eps, const int has_extra
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const float w0 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[0]));
    const float w1 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[1]));
    const float w2 = 2.0f * nc_sigmoid(nc_bf2f(write_logit[2]));
    const float r0 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[0]));
    const float r1 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[1]));
    const float r2 = 1.0f - max_forget * nc_sigmoid(-nc_bf2f(ret_logit[2]));
    const float f0 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[0])));
    const float f1 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[1])));
    const float f2 = nc_bfr(nc_sigmoid(nc_bf2f(read_logit[2])));

    global ushort* srow = streams + (long)m * 3L * D;
    global const ushort* urow = update + (long)m * D;
    global const ushort* erow = extra_update + (long)m * D;
    global ushort* dst = out_bf16 + (long)m * D;

    float sum2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float u = nc_bf2f(urow[d]);
        if (has_extra) u += nc_bf2f(erow[d]);
        float s0 = nc_bfr(nc_bf2f(srow[d]) * r0 + u * w0);
        float s1 = nc_bfr(nc_bf2f(srow[D + d]) * r1 + u * w1);
        float s2 = nc_bfr(nc_bf2f(srow[2 * D + d]) * r2 + u * w2);
        srow[d] = nc_f2bf(s0);
        srow[D + d] = nc_f2bf(s1);
        srow[2 * D + d] = nc_f2bf(s2);
        float xb = nc_bfr(f0 * s0 + f1 * s1 + f2 * s2);
        dst[d] = nc_f2bf(xb); // temp stash avoids 2nd read of 3*D streams
        sum2 += xb * xb;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int d = tid; d < D; d += 256) {
        dst[d] = nc_f2bf(nc_bf2f(dst[d]) * inv * nc_bf2f(norm_w[d]));
    }
}

// Standard RMSNorm: [M, D] BF16 -> [M, D] BF16 (with optional residual add: r += x before norm when add_res!=0).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_rmsnorm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global ushort*       restrict y,
    global ushort*       restrict res_io, // optional residual updated in place when add_res!=0
    const int D, const float eps, const int add_res
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    global const ushort* xr = x + (long)m * D;
    global ushort* yr = y + (long)m * D;
    global ushort* rr = res_io + (long)m * D;

    float sum2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = nc_bf2f(xr[d]);
        if (add_res) {
            v = nc_bfr(v + nc_bf2f(rr[d]));
            rr[d] = nc_f2bf(v);
        }
        sum2 += v * v;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int d = tid; d < D; d += 256) {
        float v = add_res ? nc_bf2f(rr[d]) : nc_bf2f(xr[d]);
        yr[d] = nc_f2bf(v * inv * nc_bf2f(w[d]));
    }
}

// Standard LayerNorm (with mean subtraction + affine weight/bias): [M, D] BF16 -> [M, D] BF16.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_layernorm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global const ushort* restrict b,
    global ushort*       restrict y,
    const int D, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    global const ushort* xr = x + (long)m * D;
    global ushort* yr = y + (long)m * D;

    float s1 = 0.0f;
    for (int d = tid; d < D; d += 256) s1 += nc_bf2f(xr[d]);
    local float sg_red[16];
    float sgs = sub_group_reduce_add(s1);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot1 = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) tot1 = sub_group_reduce_add(tot1);
    if (tid == 0) sg_red[0] = tot1 / (float)D;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float mean = sg_red[0];

    float s2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float diff = nc_bf2f(xr[d]) - mean;
        s2 += diff * diff;
    }
    float sgs2 = sub_group_reduce_add(s2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs2;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot2 = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) tot2 = sub_group_reduce_add(tot2);
    if (tid == 0) sg_red[0] = rsqrt(tot2 / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int d = tid; d < D; d += 256) {
        float v = (nc_bf2f(xr[d]) - mean) * inv * nc_bf2f(w[d]) + nc_bf2f(b[d]);
        yr[d] = nc_f2bf(v);
    }
}

// MTP input concat + dual RMSNorm: [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> [M, 2*D] BF16.
// Grid: (M, 2, 1), Local: (256, 1, 1)  (group_id(1) == 0 -> e half, 1 -> h half)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mtp_concat_rmsnorm_bf16(
    global const ushort* restrict e_in,
    global const ushort* restrict h_in,
    global const ushort* restrict norm_e,
    global const ushort* restrict norm_h,
    global ushort*       restrict out_cat, // [M, 2*D]
    const int D, const float eps
) {
    const int m = (int)get_group_id(0);
    const int half_id = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    global const ushort* src = (half_id == 0 ? e_in : h_in) + (long)m * D;
    global const ushort* nw = (half_id == 0 ? norm_e : norm_h);
    global ushort* dst = out_cat + (long)m * (2L * D) + (long)half_id * D;

    float sum2 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = nc_bf2f(src[d]);
        sum2 += v * v;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)D + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int d = tid; d < D; d += 256) {
        dst[d] = nc_f2bf(nc_bf2f(src[d]) * inv * nc_bf2f(nw[d]));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 2. Row-Invariant BF16 XMX GEMM (M=1..N identical DPAS reduction order!) + FP8 (1x32 ue8m0) Linear
// ------------------------------------------------------------------------------------------------------------

// Computes C[M, c_stride] (at col c_col_off) = A[M, K] @ W[N, K]^T in BF16 (out_f32==0) or FP32 (out_f32!=0)
// using Xe2 XMX DPAS with L2-resident 128-col weight panels (M varying fastest).
// Identical ascending 16-wide DPAS K-steps for M=1..N -> bit-exact row invariance (ndiff=0 for serial vs MTP verify!).
// Requires: K % 32 == 0, A row pitch (K*2) 16B aligned.
// Grid: (ceil(M / 32) * ceil(N / 128), 1, 1), Local: (128, 1, 1)
#ifndef NC_DECODE128_ONLY
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_xmx_gemm(
    global const ushort* restrict A, // [M, a_stride] BF16
    global const ushort* restrict W, // [N, K] BF16
    global void*         restrict C, // [M, c_stride] BF16 or FP32
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off, const int out_f32
) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int m_groups = (M + 31) / 32;
    const int lin = (int)get_group_id(0);
    const int mb = lin % m_groups;
    const int nb = lin / m_groups;
    const int m0 = mb * 32 + (sg >> 2) * 16;   // 2 M blocks of 8
    const int n0 = nb * 128 + (sg & 3) * 32;   // 2 N panels of 16
    if (m0 >= M || n0 >= N) return;

    const int col0 = n0 + lane, col1 = n0 + 16 + lane;
    const int wcol0 = min(col0, N - 1), wcol1 = min(col1, N - 1);
    global const ushort* wrow0 = W + (size_t)wcol0 * (size_t)K;
    global const ushort* wrow1 = W + (size_t)wcol1 * (size_t)K;
    const bool has_m1 = (m0 + 8 < M);
    const int a_pitch = a_stride * 2;
    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;

    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(k0, m0), ab0);
        if (has_m1)
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A, a_pitch, M, a_pitch, (int2)(k0, m0 + 8), ab1);
        const short8 x00 = as_short8(vload8(0, &ab0[0]));
        const short8 x01 = as_short8(vload8(0, &ab0[8]));
        short8 x10 = x00, x11 = x01;
        if (has_m1) {
            x10 = as_short8(vload8(0, &ab1[0]));
            x11 = as_short8(vload8(0, &ab1[8]));
        }
        {
            global const uint4* wp = (global const uint4*)(wrow0 + k0);
            const int8 w0 = as_int8((uint8)(wp[0], wp[1]));
            const int8 w1 = as_int8((uint8)(wp[2], wp[3]));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
            if (has_m1) {
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
            }
        }
        {
            global const uint4* wp = (global const uint4*)(wrow1 + k0);
            const int8 w0 = as_int8((uint8)(wp[0], wp[1]));
            const int8 w1 = as_int8((uint8)(wp[2], wp[3]));
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c01);
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c01);
            if (has_m1) {
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c11);
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c11);
            }
        }
    }

    if (col0 < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) {
                size_t off = (size_t)row * (size_t)c_stride + (size_t)(c_col_off + col0);
                if (out_f32) ((global float*)C)[off] = c00[r];
                else         ((global ushort*)C)[off] = nc_f2bf(c00[r]);
            }
            const int row1 = row + 8;
            if (has_m1 && row1 < M) {
                size_t off = (size_t)row1 * (size_t)c_stride + (size_t)(c_col_off + col0);
                if (out_f32) ((global float*)C)[off] = c10[r];
                else         ((global ushort*)C)[off] = nc_f2bf(c10[r]);
            }
        }
    }
    if (col1 < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) {
                size_t off = (size_t)row * (size_t)c_stride + (size_t)(c_col_off + col1);
                if (out_f32) ((global float*)C)[off] = c01[r];
                else         ((global ushort*)C)[off] = nc_f2bf(c01[r]);
            }
            const int row1 = row + 8;
            if (has_m1 && row1 < M) {
                size_t off = (size_t)row1 * (size_t)c_stride + (size_t)(c_col_off + col1);
                if (out_f32) ((global float*)C)[off] = c11[r];
                else         ((global ushort*)C)[off] = nc_f2bf(c11[r]);
            }
        }
    }
}

// Fast exact E4M3FN byte * 2^(e8-127) -> BF16 bits: normal FP8 uses 2 integer ops (0 fp16/fp32/fmul!).
inline uint nc_e4m3_to_bf16_u16(uint b, uint e8_bias, float sc256) {
    if ((b & 0x78u) != 0u) {
        return ((b & 0x80u) << 8) | (e8_bias + ((b & 0x7Fu) << 4));
    }
    if ((b & 7u) == 0u) return 0u;
    return as_uint(nc_e4m3_raw(b) * sc256) >> 16;
}

// Helper: unpack 4 E4M3FN bytes * 2^(e8-127) -> 2 packed uints of BF16 pairs (exact: E4M3 has 3 mantissa bits <= 7 in BF16!).
inline uint2 nc_fp8_u32_to_bf16x4(uint v, uint e8, float sc256) {
    if (e8 >= 8u && e8 <= 246u) {
        const uint eb = (e8 - 7u) << 7;
        uint b0 = nc_e4m3_to_bf16_u16(v & 0xFFu, eb, sc256);
        uint b1 = nc_e4m3_to_bf16_u16((v >> 8) & 0xFFu, eb, sc256);
        uint b2 = nc_e4m3_to_bf16_u16((v >> 16) & 0xFFu, eb, sc256);
        uint b3 = nc_e4m3_to_bf16_u16((v >> 24) & 0xFFu, eb, sc256);
        return (uint2)(b0 | (b1 << 16), b2 | (b3 << 16));
    }
    uint u0 = as_uint(nc_e4m3_raw(v & 0xFFu) * sc256);
    uint u1 = as_uint(nc_e4m3_raw((v >> 8) & 0xFFu) * sc256);
    uint u2 = as_uint(nc_e4m3_raw((v >> 16) & 0xFFu) * sc256);
    uint u3 = as_uint(nc_e4m3_raw((v >> 24) & 0xFFu) * sc256);
    return (uint2)((u0 >> 16) | (u1 & 0xFFFF0000u), (u2 >> 16) | (u3 & 0xFFFF0000u));
}

// Coalesced FP8 E4M3 (1x32 UE8M0) -> BF16 dequant for L2-strip prefill with 75-TFLOP/s 2D-block-read nc_bf16_xmx_gemm!
// Each WG (256 threads) dequants 1 row x 256 cols (8 blocks of 32) with 100% coalesced reads & writes.
// Grid: (N, K / 256, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_dequant_bf16(
    global const uchar* restrict W,     // [N, K] E4M3FN
    global const uchar* restrict W_sc,  // [N, K/32] UE8M0
    global ushort*      restrict W_out, // [N, K] BF16
    const int N, const int K
) {
    const int n = (int)get_group_id(0);
    if (n >= N) return;
    const int k_base = (int)get_group_id(1) * 256;
    const int tid = (int)get_local_id(0);
    const int k = k_base + tid;
    if (k >= K) return;
    const int K32 = K >> 5;
    const int blk = k >> 5;
    const uint e8 = (uint)W_sc[(size_t)n * (size_t)K32 + (size_t)blk];
    const uint b = (uint)W[(size_t)n * (size_t)K + (size_t)k];
    ushort out_v;
    if (e8 >= 8u && e8 <= 246u) {
        out_v = (ushort)nc_e4m3_to_bf16_u16(b, (e8 - 7u) << 7, nc_e8m0_to_f(e8) * 256.0f);
    } else {
        out_v = nc_f2bf(nc_e4m3_raw(b) * (nc_e8m0_to_f(e8) * 256.0f));
    }
    W_out[(size_t)n * (size_t)K + (size_t)k] = out_v;
}

// Gather token latent activations u_in[pair_tok[p], :] -> contiguous u_sorted[p, :] for 2D-block-read MXFP4 MoE prefill.
// Grid: (n_pairs, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_gather_bf16(
    global const ushort* restrict src,      // [M, K] BF16
    global const int*    restrict pair_tok, // [n_pairs]
    global ushort*       restrict dst,      // [n_pairs, K] BF16
    const int K
) {
    const int p = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const int tok = pair_tok[p];
    const int n_vec = K >> 3; // uint4 = 8 ushorts = 16 B
    global const uint4* sp = (global const uint4*)(src + (size_t)tok * (size_t)K);
    global uint4* dp = (global uint4*)(dst + (size_t)p * (size_t)K);
    for (int v = tid; v < n_vec; v += 256) dp[v] = sp[v];
}

// Swapped-DPAS Coalesced FP8 E4M3 (1x32 UE8M0) XMX GEMM: C[M, N] = A[M, K] @ dequant(W[N, K], W_sc[N, K/32])^T.
// Uses C^T = W @ A^T in DPAS so lanes 0..15 read 16 contiguous FP8 bytes per row of W -> 100% coalesced cache-line
// loads, ZERO SLM, ZERO barriers, exact 2-op integer E4M3->BF16 synthesis, 8 SGs x (16N x 32M) = 32M x 128N per WG!
// Grid: (ceil(M / 32) * ceil(N / 128), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_xmx_gemm(
    global const ushort* restrict A,    // [M, a_stride] BF16
    global const uchar*  restrict W,    // [N, K] E4M3FN
    global const uchar*  restrict W_sc, // [N, K/32] UE8M0
    global ushort*       restrict C,    // [M, c_stride] BF16
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off
) {
    const int sg = (int)get_sub_group_id();        // 0..7 -> 16 N-rows each = 128 N/WG
    const int lane = (int)get_sub_group_local_id(); // 0..15 -> 16 K-cols (for W) / 16 M-rows (for A & C)
    const int m_groups = (M + 31) / 32;
    const int lin = (int)get_group_id(0);
    const int mb = lin % m_groups;
    const int nb = lin / m_groups;
    const int m0 = mb * 32;
    const int n0 = nb * 128 + sg * 16;
    if (m0 >= M || n0 >= N) return;

    const int K32 = K >> 5;
    const int rm0 = m0 + lane;
    const int rm1 = m0 + 16 + lane;
    const bool valid_m0 = (rm0 < M);
    const bool valid_m1 = (rm1 < M);
    const bool has_m1 = (m0 + 16 < M);
    const bool has_n1 = (n0 + 8 < N);

    global const ushort* arow0 = A + (size_t)min(rm0, M - 1) * (size_t)a_stride;
    global const ushort* arow1 = A + (size_t)min(rm1, M - 1) * (size_t)a_stride;

    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;

    for (int blk = 0; blk < K32; ++blk) {
        const int k0 = blk << 5;
        int8 a00 = (int8)(0), a01 = (int8)(0);
        if (valid_m0) {
            global const uint4* ap = (global const uint4*)(arow0 + k0);
            a00 = as_int8((uint8)(ap[0], ap[1]));
            a01 = as_int8((uint8)(ap[2], ap[3]));
        }
        int8 a10 = (int8)(0), a11 = (int8)(0);
        if (has_m1 && valid_m1) {
            global const uint4* ap = (global const uint4*)(arow1 + k0);
            a10 = as_int8((uint8)(ap[0], ap[1]));
            a11 = as_int8((uint8)(ap[2], ap[3]));
        }

        // First 8 N-rows [n0 .. n0+7]: coalesced 16-byte subgroup reads on W!
        {
            ushort w0a[8], w1a[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int nr = min(n0 + r, N - 1);
                const uint e8 = (uint)W_sc[(size_t)nr * (size_t)K32 + (size_t)blk];
                global const uchar* wr = W + (size_t)nr * (size_t)K + k0;
                const uint b0 = (uint)wr[lane];
                const uint b1 = (uint)wr[16 + lane];
                if (e8 >= 8u && e8 <= 246u) {
                    const uint eb = (e8 - 7u) << 7;
                    const float sc = nc_e8m0_to_f(e8) * 256.0f;
                    w0a[r] = (ushort)nc_e4m3_to_bf16_u16(b0, eb, sc);
                    w1a[r] = (ushort)nc_e4m3_to_bf16_u16(b1, eb, sc);
                } else {
                    const float sc = nc_e8m0_to_f(e8) * 256.0f;
                    w0a[r] = nc_f2bf(nc_e4m3_raw(b0) * sc);
                    w1a[r] = nc_f2bf(nc_e4m3_raw(b1) * sc);
                }
            }
            const short8 w0 = as_short8(vload8(0, w0a));
            const short8 w1 = as_short8(vload8(0, w1a));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, a00, c00);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, a01, c00);
            if (has_m1) {
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, a10, c10);
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, a11, c10);
            }
        }
        // Second 8 N-rows [n0+8 .. n0+15]
        if (has_n1) {
            ushort w0a[8], w1a[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int nr = min(n0 + 8 + r, N - 1);
                const uint e8 = (uint)W_sc[(size_t)nr * (size_t)K32 + (size_t)blk];
                global const uchar* wr = W + (size_t)nr * (size_t)K + k0;
                const uint b0 = (uint)wr[lane];
                const uint b1 = (uint)wr[16 + lane];
                if (e8 >= 8u && e8 <= 246u) {
                    const uint eb = (e8 - 7u) << 7;
                    const float sc = nc_e8m0_to_f(e8) * 256.0f;
                    w0a[r] = (ushort)nc_e4m3_to_bf16_u16(b0, eb, sc);
                    w1a[r] = (ushort)nc_e4m3_to_bf16_u16(b1, eb, sc);
                } else {
                    const float sc = nc_e8m0_to_f(e8) * 256.0f;
                    w0a[r] = nc_f2bf(nc_e4m3_raw(b0) * sc);
                    w1a[r] = nc_f2bf(nc_e4m3_raw(b1) * sc);
                }
            }
            const short8 w0 = as_short8(vload8(0, w0a));
            const short8 w1 = as_short8(vload8(0, w1a));
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, a00, c01);
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, a01, c01);
            if (has_m1) {
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, a10, c11);
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, a11, c11);
            }
        }
    }

    if (valid_m0) {
        global ushort* crow = C + (size_t)rm0 * (size_t)c_stride + (size_t)(c_col_off + n0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r < N) crow[r] = nc_f2bf(c00[r]);
            if (has_n1 && n0 + 8 + r < N) crow[8 + r] = nc_f2bf(c01[r]);
        }
    }
    if (has_m1 && valid_m1) {
        global ushort* crow = C + (size_t)rm1 * (size_t)c_stride + (size_t)(c_col_off + n0);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r < N) crow[r] = nc_f2bf(c10[r]);
            if (has_n1 && n0 + 8 + r < N) crow[8 + r] = nc_f2bf(c11[r]);
        }
    }
}
#endif

// 128-GRF High-Bandwidth Vectorized BF16 Decode/Verify GEMV (M = 1..4, out_f32 = 0|1).
// 8 subgroups/WG (Local=128) -> 2x L1 activation sharing & 2x fewer WG launches; branchless M==1 fast path (ndiff=0)!
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_gemv_bf16(
    global const ushort* restrict A, // [M, a_stride] BF16
    global const ushort* restrict W, // [N, K] BF16
    global void*         restrict C, // [M, c_stride] BF16 or FP32
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off, const int out_f32
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    global const ushort* wrow = W + (size_t)n * (size_t)K;
    if (M == 1) {
        float acc0 = 0.0f;
        for (int k = lane * 8; k < K; k += 128) {
            ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
            ushort8 av = as_ushort8(*(global const uint4*)(A + k));
            acc0 += nc_bf2f(av.s0)*nc_bf2f(wv.s0) + nc_bf2f(av.s1)*nc_bf2f(wv.s1)
                  + nc_bf2f(av.s2)*nc_bf2f(wv.s2) + nc_bf2f(av.s3)*nc_bf2f(wv.s3)
                  + nc_bf2f(av.s4)*nc_bf2f(wv.s4) + nc_bf2f(av.s5)*nc_bf2f(wv.s5)
                  + nc_bf2f(av.s6)*nc_bf2f(wv.s6) + nc_bf2f(av.s7)*nc_bf2f(wv.s7);
        }
        float t0 = sub_group_reduce_add(acc0);
        if (lane == 0) {
            size_t o0 = (size_t)(c_col_off + n);
            if (out_f32) ((global float*)C)[o0] = t0;
            else         ((global ushort*)C)[o0] = nc_f2bf(t0);
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k = lane * 8; k < K; k += 128) {
        ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
        float w0 = nc_bf2f(wv.s0), w1 = nc_bf2f(wv.s1), w2 = nc_bf2f(wv.s2), w3 = nc_bf2f(wv.s3);
        float w4 = nc_bf2f(wv.s4), w5 = nc_bf2f(wv.s5), w6 = nc_bf2f(wv.s6), w7 = nc_bf2f(wv.s7);
        {
            ushort8 av = as_ushort8(*(global const uint4*)(A + k));
            acc0 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)a_stride + k));
            acc1 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        if (M > 2) {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)2 * a_stride + k));
            acc2 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        if (M > 3) {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)3 * a_stride + k));
            acc3 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
    }
    float t0 = sub_group_reduce_add(acc0);
    float t1 = sub_group_reduce_add(acc1);
    float t2 = (M > 2) ? sub_group_reduce_add(acc2) : 0.0f;
    float t3 = (M > 3) ? sub_group_reduce_add(acc3) : 0.0f;
    if (lane == 0) {
        size_t o0 = (size_t)(c_col_off + n);
        if (out_f32) {
            ((global float*)C)[o0] = t0;
            ((global float*)C)[o0 + (size_t)c_stride] = t1;
            if (M > 2) ((global float*)C)[o0 + (size_t)2 * c_stride] = t2;
            if (M > 3) ((global float*)C)[o0 + (size_t)3 * c_stride] = t3;
        } else {
            ((global ushort*)C)[o0] = nc_f2bf(t0);
            ((global ushort*)C)[o0 + (size_t)c_stride] = nc_f2bf(t1);
            if (M > 2) ((global ushort*)C)[o0 + (size_t)2 * c_stride] = nc_f2bf(t2);
            if (M > 3) ((global ushort*)C)[o0 + (size_t)3 * c_stride] = nc_f2bf(t3);
        }
    }
}

// 128-GRF High-MBU Narrow BF16 Router GEMV (N <= 1024, M = 1..4, FP32 output).
// 1 output row per WG with 4 subgroups cooperatively splitting K -> 512 WGs on B70 (>=80% MBU vs 20% MBU!).
// Deterministic fixed reduction order sg[0]+sg[1]+sg[2]+sg[3] -> 100% M-invariant (ndiff=0)!
// Grid: (N, 1, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_bf16_narrow_gemv_f32(
    global const ushort* restrict A,
    global const ushort* restrict W,
    global float*        restrict C,
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n = (int)get_group_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    global const ushort* wrow = W + (size_t)n * (size_t)K;
    local float sg_red[4][4];
    if (M == 1) {
        float acc0 = 0.0f;
        for (int k = (sg * 16 + lane) * 8; k < K; k += 512) {
            ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
            ushort8 av = as_ushort8(*(global const uint4*)(A + k));
            acc0 += nc_bf2f(av.s0)*nc_bf2f(wv.s0) + nc_bf2f(av.s1)*nc_bf2f(wv.s1)
                  + nc_bf2f(av.s2)*nc_bf2f(wv.s2) + nc_bf2f(av.s3)*nc_bf2f(wv.s3)
                  + nc_bf2f(av.s4)*nc_bf2f(wv.s4) + nc_bf2f(av.s5)*nc_bf2f(wv.s5)
                  + nc_bf2f(av.s6)*nc_bf2f(wv.s6) + nc_bf2f(av.s7)*nc_bf2f(wv.s7);
        }
        float s0 = sub_group_reduce_add(acc0);
        if (lane == 0) sg_red[0][sg] = s0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0 && lane == 0) {
            C[(size_t)(c_col_off + n)] = (sg_red[0][0] + sg_red[0][1]) + (sg_red[0][2] + sg_red[0][3]);
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k = (sg * 16 + lane) * 8; k < K; k += 512) {
        ushort8 wv = as_ushort8(*(global const uint4*)(wrow + k));
        float w0 = nc_bf2f(wv.s0), w1 = nc_bf2f(wv.s1), w2 = nc_bf2f(wv.s2), w3 = nc_bf2f(wv.s3);
        float w4 = nc_bf2f(wv.s4), w5 = nc_bf2f(wv.s5), w6 = nc_bf2f(wv.s6), w7 = nc_bf2f(wv.s7);
        {
            ushort8 av = as_ushort8(*(global const uint4*)(A + k));
            acc0 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)a_stride + k));
            acc1 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        if (M > 2) {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)2 * (size_t)a_stride + k));
            acc2 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
        if (M > 3) {
            ushort8 av = as_ushort8(*(global const uint4*)(A + (size_t)3 * (size_t)a_stride + k));
            acc3 += nc_bf2f(av.s0)*w0 + nc_bf2f(av.s1)*w1 + nc_bf2f(av.s2)*w2 + nc_bf2f(av.s3)*w3
                  + nc_bf2f(av.s4)*w4 + nc_bf2f(av.s5)*w5 + nc_bf2f(av.s6)*w6 + nc_bf2f(av.s7)*w7;
        }
    }
    float s0 = sub_group_reduce_add(acc0);
    float s1 = sub_group_reduce_add(acc1);
    float s2 = (M > 2) ? sub_group_reduce_add(acc2) : 0.0f;
    float s3 = (M > 3) ? sub_group_reduce_add(acc3) : 0.0f;
    if (lane == 0) {
        sg_red[0][sg] = s0; sg_red[1][sg] = s1; sg_red[2][sg] = s2; sg_red[3][sg] = s3;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        size_t o0 = (size_t)(c_col_off + n);
        C[o0] = (sg_red[0][0] + sg_red[0][1]) + (sg_red[0][2] + sg_red[0][3]);
        C[o0 + (size_t)c_stride] = (sg_red[1][0] + sg_red[1][1]) + (sg_red[1][2] + sg_red[1][3]);
        if (M > 2) C[o0 + (size_t)2 * (size_t)c_stride] = (sg_red[2][0] + sg_red[2][1]) + (sg_red[2][2] + sg_red[2][3]);
        if (M > 3) C[o0 + (size_t)3 * (size_t)c_stride] = (sg_red[3][0] + sg_red[3][1]) + (sg_red[3][2] + sg_red[3][3]);
    }
}

// 128-GRF High-Bandwidth W8A16 Per-Row INT8 Decode/Verify GEMV (M = 1..4, out_f32 = 0|1).
// Used for fast INT8 lm_head (0.75 GiB vs 1.50 GiB -> 2x faster lm_head on every decode & MTP step!).
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_i8_row_gemv(
    global const ushort* restrict A,     // [M, a_stride] BF16
    global const char*   restrict W,     // [N, K] INT8
    global const float*  restrict W_sc,  // [N] FP32 per-row scale
    global void*         restrict C,     // [M, c_stride] BF16 or FP32
    const int M, const int N, const int K, const int a_stride,
    const int c_stride, const int c_col_off, const int out_f32
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    global const char* wrow = W + (size_t)n * (size_t)K;
    const float sc = W_sc[n];
    if (M == 1) {
        float acc0 = 0.0f;
        for (int k = lane * 16; k < K; k += 256) {
            char16 wq = vload16(0, wrow + k);
            global const uint4* ap = (global const uint4*)(A + k);
            ushort8 a0 = as_ushort8(ap[0]);
            ushort8 a1 = as_ushort8(ap[1]);
            acc0 += nc_bf2f(a0.s0)*(float)wq.s0 + nc_bf2f(a0.s1)*(float)wq.s1
                  + nc_bf2f(a0.s2)*(float)wq.s2 + nc_bf2f(a0.s3)*(float)wq.s3
                  + nc_bf2f(a0.s4)*(float)wq.s4 + nc_bf2f(a0.s5)*(float)wq.s5
                  + nc_bf2f(a0.s6)*(float)wq.s6 + nc_bf2f(a0.s7)*(float)wq.s7
                  + nc_bf2f(a1.s0)*(float)wq.s8 + nc_bf2f(a1.s1)*(float)wq.s9
                  + nc_bf2f(a1.s2)*(float)wq.sa + nc_bf2f(a1.s3)*(float)wq.sb
                  + nc_bf2f(a1.s4)*(float)wq.sc + nc_bf2f(a1.s5)*(float)wq.sd
                  + nc_bf2f(a1.s6)*(float)wq.se + nc_bf2f(a1.s7)*(float)wq.sf;
        }
        float t0 = sub_group_reduce_add(acc0) * sc;
        if (lane == 0) {
            size_t o0 = (size_t)(c_col_off + n);
            if (out_f32) ((global float*)C)[o0] = t0;
            else         ((global ushort*)C)[o0] = nc_f2bf(t0);
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k = lane * 16; k < K; k += 256) {
        char16 wq = vload16(0, wrow + k);
        float8 wf0 = (float8)((float)wq.s0, (float)wq.s1, (float)wq.s2, (float)wq.s3,
                              (float)wq.s4, (float)wq.s5, (float)wq.s6, (float)wq.s7);
        float8 wf1 = (float8)((float)wq.s8, (float)wq.s9, (float)wq.sa, (float)wq.sb,
                              (float)wq.sc, (float)wq.sd, (float)wq.se, (float)wq.sf);
        {
            global const uint4* ap = (global const uint4*)(A + k);
            ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
            acc0 += nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                  + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                  + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                  + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
        }
        {
            global const uint4* ap = (global const uint4*)(A + (size_t)a_stride + k);
            ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
            acc1 += nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                  + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                  + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                  + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
        }
        if (M > 2) {
            global const uint4* ap = (global const uint4*)(A + (size_t)2 * (size_t)a_stride + k);
            ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
            acc2 += nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                  + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                  + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                  + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
        }
        if (M > 3) {
            global const uint4* ap = (global const uint4*)(A + (size_t)3 * (size_t)a_stride + k);
            ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
            acc3 += nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                  + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                  + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                  + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
        }
    }
    float t0 = sub_group_reduce_add(acc0) * sc;
    float t1 = sub_group_reduce_add(acc1) * sc;
    float t2 = (M > 2) ? sub_group_reduce_add(acc2) * sc : 0.0f;
    float t3 = (M > 3) ? sub_group_reduce_add(acc3) * sc : 0.0f;
    if (lane == 0) {
        size_t o0 = (size_t)(c_col_off + n);
        if (out_f32) {
            ((global float*)C)[o0] = t0;
            ((global float*)C)[o0 + (size_t)c_stride] = t1;
            if (M > 2) ((global float*)C)[o0 + (size_t)2 * c_stride] = t2;
            if (M > 3) ((global float*)C)[o0 + (size_t)3 * c_stride] = t3;
        } else {
            ((global ushort*)C)[o0] = nc_f2bf(t0);
            ((global ushort*)C)[o0 + (size_t)c_stride] = nc_f2bf(t1);
            if (M > 2) ((global ushort*)C)[o0 + (size_t)2 * c_stride] = nc_f2bf(t2);
            if (M > 3) ((global ushort*)C)[o0 + (size_t)3 * c_stride] = nc_f2bf(t3);
        }
    }
}

// 128-GRF High-Bandwidth Vectorized FP8 E4M3 (1x32 UE8M0) Decode/Verify GEMV (M = 1..4).
// 16 lanes = 8 consecutive 32-elem blocks x 2 halves of 16 bytes (uint4/lane = 256B/subgroup burst)!
// 8 subgroups/WG (Local=128) -> 2x L1 activation sharing; branchless M==1 fast path (ndiff=0)!
// Grid: (ceil(N / 8), 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_fp8_u8_gemv_bf16(
    global const ushort* restrict A,     // [M, a_stride] BF16
    global const uchar*  restrict W,     // [N, K] E4M3FN
    global const uchar*  restrict W_sc,  // [N, K/32] UE8M0
    global ushort*       restrict C,     // [M, c_stride] BF16
    const int M, const int N, const int K, const int a_stride, const int c_stride, const int c_col_off
) {
    const int n = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N) return;

    const int K32 = K >> 5;
    const int bsub = lane >> 1, hh = lane & 1;
    global const uchar* wrow = W + (size_t)n * (size_t)K;
    global const uchar* srow = W_sc + (size_t)n * (size_t)K32;

    if (M == 1) {
        float acc0 = 0.0f;
        for (int kb0 = 0; kb0 < K32; kb0 += 8) {
            const int kb = kb0 + bsub;
            if (kb < K32) {
                const float sc = nc_e8m0_to_f((uint)srow[kb]) * 256.0f;
                const int k = (kb << 5) + (hh << 4);
                const uint4 wq = *(global const uint4*)(wrow + k);
                global const uint4* ap = (global const uint4*)(A + k);
                ushort8 a0 = as_ushort8(ap[0]);
                ushort8 a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*nc_e4m3_raw(wq.x & 255u)        + nc_bf2f(a0.s1)*nc_e4m3_raw((wq.x >> 8) & 255u)
                        + nc_bf2f(a0.s2)*nc_e4m3_raw((wq.x >> 16) & 255u)+ nc_bf2f(a0.s3)*nc_e4m3_raw((wq.x >> 24) & 255u)
                        + nc_bf2f(a0.s4)*nc_e4m3_raw(wq.y & 255u)        + nc_bf2f(a0.s5)*nc_e4m3_raw((wq.y >> 8) & 255u)
                        + nc_bf2f(a0.s6)*nc_e4m3_raw((wq.y >> 16) & 255u)+ nc_bf2f(a0.s7)*nc_e4m3_raw((wq.y >> 24) & 255u)
                        + nc_bf2f(a1.s0)*nc_e4m3_raw(wq.z & 255u)        + nc_bf2f(a1.s1)*nc_e4m3_raw((wq.z >> 8) & 255u)
                        + nc_bf2f(a1.s2)*nc_e4m3_raw((wq.z >> 16) & 255u)+ nc_bf2f(a1.s3)*nc_e4m3_raw((wq.z >> 24) & 255u)
                        + nc_bf2f(a1.s4)*nc_e4m3_raw(wq.w & 255u)        + nc_bf2f(a1.s5)*nc_e4m3_raw((wq.w >> 8) & 255u)
                        + nc_bf2f(a1.s6)*nc_e4m3_raw((wq.w >> 16) & 255u)+ nc_bf2f(a1.s7)*nc_e4m3_raw((wq.w >> 24) & 255u);
                acc0 += d * sc;
            }
        }
        float t0 = sub_group_reduce_add(acc0);
        if (lane == 0) C[(size_t)(c_col_off + n)] = nc_f2bf(t0);
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const float sc = nc_e8m0_to_f((uint)srow[kb]) * 256.0f;
            const int k = (kb << 5) + (hh << 4);
            const uint4 wq = *(global const uint4*)(wrow + k);
            float8 wf0 = (float8)(nc_e4m3_raw(wq.x & 255u),        nc_e4m3_raw((wq.x >> 8) & 255u),
                                  nc_e4m3_raw((wq.x >> 16) & 255u),nc_e4m3_raw((wq.x >> 24) & 255u),
                                  nc_e4m3_raw(wq.y & 255u),        nc_e4m3_raw((wq.y >> 8) & 255u),
                                  nc_e4m3_raw((wq.y >> 16) & 255u),nc_e4m3_raw((wq.y >> 24) & 255u));
            float8 wf1 = (float8)(nc_e4m3_raw(wq.z & 255u),        nc_e4m3_raw((wq.z >> 8) & 255u),
                                  nc_e4m3_raw((wq.z >> 16) & 255u),nc_e4m3_raw((wq.z >> 24) & 255u),
                                  nc_e4m3_raw(wq.w & 255u),        nc_e4m3_raw((wq.w >> 8) & 255u),
                                  nc_e4m3_raw((wq.w >> 16) & 255u),nc_e4m3_raw((wq.w >> 24) & 255u));
            {
                global const uint4* ap = (global const uint4*)(A + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc0 += d * sc;
            }
            {
                global const uint4* ap = (global const uint4*)(A + (size_t)a_stride + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc1 += d * sc;
            }
            if (M > 2) {
                global const uint4* ap = (global const uint4*)(A + (size_t)2 * (size_t)a_stride + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc2 += d * sc;
            }
            if (M > 3) {
                global const uint4* ap = (global const uint4*)(A + (size_t)3 * (size_t)a_stride + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc3 += d * sc;
            }
        }
    }
    float t0 = sub_group_reduce_add(acc0);
    float t1 = sub_group_reduce_add(acc1);
    float t2 = (M > 2) ? sub_group_reduce_add(acc2) : 0.0f;
    float t3 = (M > 3) ? sub_group_reduce_add(acc3) : 0.0f;
    if (lane == 0) {
        size_t o0 = (size_t)(c_col_off + n);
        C[o0] = nc_f2bf(t0);
        C[o0 + (size_t)c_stride] = nc_f2bf(t1);
        if (M > 2) C[o0 + (size_t)2 * c_stride] = nc_f2bf(t2);
        if (M > 3) C[o0 + (size_t)3 * c_stride] = nc_f2bf(t3);
    }
}

// Clamped Squared-ReLU: relu(scale * tanh(x / scale))^2 in-place or out-of-place.
// Grid: (ceil(total/256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_clamped_relu2_bf16(
    global const ushort* restrict x,
    global ushort*       restrict y,
    const long total, const float clamp_scale, const float inv_clamp_scale
) {
    long idx = (long)get_global_id(0);
    if (idx >= total) return;
    float c = nc_bfr(clamp_scale * tanh(nc_bf2f(x[idx]) * inv_clamp_scale));
    float r = fmax(0.0f, c);
    y[idx] = nc_f2bf(r * r);
}

// ------------------------------------------------------------------------------------------------------------
// 3. Gated DeltaProduct (GDP): conv1d(k=4)+SiLU, register-resident H=3 recurrence, gated group RMSNorm
// ------------------------------------------------------------------------------------------------------------

// Causal depthwise Conv1D (k=4, no bias) + SiLU over [M, C] (Q|K|V channels).
// Reads initial 3-row history from conv_ring[3, C] (oldest=0, newest=2) when has_init!=0.
// Updates conv_ring with final 3 raw input rows when commit_ring!=0.
// When write_snap!=0, stores per-token post-update ring into conv_snap[t, 3, C] for exact MTP rollback.
// Grid: (ceil(C / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_conv_silu_bf16(
    global const ushort* restrict qkv_in,    // [M, in_stride] BF16 (channel c at col c)
    global const ushort* restrict conv_w,    // [C, 4] BF16
    global ushort*       restrict conv_ring, // [3, C] BF16 (row 0 = t-3, row 1 = t-2, row 2 = t-1)
    global ushort*       restrict conv_snap, // [M, 3, C] BF16 (when write_snap!=0, else may alias conv_ring)
    global ushort*       restrict qkv_out,   // [M, C] BF16
    const int M, const int C, const int in_stride, const int has_init, const int commit_ring, const int write_snap
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;

    const float w0 = nc_bf2f(conv_w[(long)c * 4 + 0]);
    const float w1 = nc_bf2f(conv_w[(long)c * 4 + 1]);
    const float w2 = nc_bf2f(conv_w[(long)c * 4 + 2]);
    const float w3 = nc_bf2f(conv_w[(long)c * 4 + 3]);

    float h0 = has_init ? nc_bf2f(conv_ring[0L * C + c]) : 0.0f;
    float h1 = has_init ? nc_bf2f(conv_ring[1L * C + c]) : 0.0f;
    float h2 = has_init ? nc_bf2f(conv_ring[2L * C + c]) : 0.0f;

    for (int t = 0; t < M; ++t) {
        float x = nc_bf2f(qkv_in[(long)t * in_stride + c]);
        float acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        qkv_out[(long)t * C + c] = nc_f2bf(nc_silu(acc));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (write_snap) {
            long sb = (long)t * 3L * C + c;
            conv_snap[sb] = nc_f2bf(h0);
            conv_snap[sb + C] = nc_f2bf(h1);
            conv_snap[sb + 2L * C] = nc_f2bf(h2);
        }
    }
    if (commit_ring) {
        conv_ring[0L * C + c] = nc_f2bf(h0);
        conv_ring[1L * C + c] = nc_f2bf(h1);
        conv_ring[2L * C + c] = nc_f2bf(h2);
    }
}

// Register-resident Gated DeltaProduct recurrence (dk=128, dv=64, num_householder=3).
// Each subgroup (16 lanes) owns 4 V-rows x 128 K-cols (each lane holds 4x8=32 FP32 state regs = 16 GRFs -> 0 B spill!).
// Reads S_state ONCE, runs all M tokens x 3 Householder updates in registers, writes S_state ONCE!
// When write_snap!=0, also writes post-token state to S_snap[t, n_heads, 64, 128] for exact MTP rollback (ndiff=0!).
// Identical FP32 arithmetic for M=1 decode, M=4 verify, and M=N prefill -> ndiff=0!
// Grid: (n_heads * 8, 1, 1), Local: (32, 1, 1)  [2 subgroups/WG x 4 V-rows = 8 V-rows/WG; 8 WGs/head = 64 V-rows -> 96 WGs on TP2 = 0 wave quantization!]
__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_recur_h3_bf16(
    global const ushort* restrict qkv_conv,  // [M, Q_dim + K_dim + V_dim] BF16
    global const ushort* restrict db_raw,    // [M, db_stride] BF16 (decay(H) | beta(3*H) at col db_off)
    global const ushort* restrict a_log,     // [n_heads] BF16
    global const ushort* restrict dt_bias,   // [n_heads] BF16
    global float*        restrict S_state,   // [n_heads, 64, 128] FP32
    global float*        restrict S_snap,    // [M, n_heads, 64, 128] FP32 (when write_snap!=0, else aliases S_state)
    global ushort*       restrict out_bf16,  // [M, n_heads, 64] BF16
    const int M, const int n_heads, const int db_stride, const int db_off,
    const int has_lb, const float lb, const int write_state, const int write_snap
) {
    const int gid = (int)get_group_id(0);
    const int h = gid >> 3;
    const int v_blk = (gid & 7) * 8 + (int)get_sub_group_id() * 4; // 0,4,8,...,60
    const int lane = (int)get_sub_group_local_id();
    const int k_base = lane * 8; // 8 K-cols per lane -> 16*8 = 128

    const long q_dim = (long)n_heads * 128L;
    const long k_dim = (long)n_heads * 3L * 128L;
    const long v_dim = (long)n_heads * 3L * 64L;
    const long conv_stride = q_dim + k_dim + v_dim;

    global float* sh = S_state + (long)h * 64L * 128L;
    float8 s0 = vload8(0, sh + (long)(v_blk + 0) * 128L + k_base);
    float8 s1 = vload8(0, sh + (long)(v_blk + 1) * 128L + k_base);
    float8 s2 = vload8(0, sh + (long)(v_blk + 2) * 128L + k_base);
    float8 s3 = vload8(0, sh + (long)(v_blk + 3) * 128L + k_base);

    const float alog_exp = exp(nc_bf2f(a_log[h]));
    const float dtb = nc_bf2f(dt_bias[h]);
    const float qscale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int t = 0; t < M; ++t) {
        // 1. Decay S once per token
        global const ushort* db_row = db_raw + (long)t * (long)db_stride + db_off;
        float g = -alog_exp * nc_softplus(nc_bf2f(db_row[h]) + dtb);
        if (has_lb && g < lb) g = lb;
        float dec = exp(g);
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;

        global const ushort* row = qkv_conv + (long)t * conv_stride;
        global const ushort* k_head = row + q_dim + (long)h * 384L;
        global const ushort* v_head = row + q_dim + k_dim + (long)h * 192L;

        // 2. Three sequential Householder delta-rule updates
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            ushort8 kb = vload8(0, k_head + (long)r * 128L + k_base);
            float8 kf = (float8)(nc_bf2f(kb.s0), nc_bf2f(kb.s1), nc_bf2f(kb.s2), nc_bf2f(kb.s3),
                                 nc_bf2f(kb.s4), nc_bf2f(kb.s5), nc_bf2f(kb.s6), nc_bf2f(kb.s7));
            float kn2 = kf.s0*kf.s0 + kf.s1*kf.s1 + kf.s2*kf.s2 + kf.s3*kf.s3
                      + kf.s4*kf.s4 + kf.s5*kf.s5 + kf.s6*kf.s6 + kf.s7*kf.s7;
            float kinv = rsqrt(sub_group_reduce_add(kn2) + 1e-6f);
            kf *= kinv;

            float p0 = s0.s0*kf.s0 + s0.s1*kf.s1 + s0.s2*kf.s2 + s0.s3*kf.s3
                     + s0.s4*kf.s4 + s0.s5*kf.s5 + s0.s6*kf.s6 + s0.s7*kf.s7;
            float p1 = s1.s0*kf.s0 + s1.s1*kf.s1 + s1.s2*kf.s2 + s1.s3*kf.s3
                     + s1.s4*kf.s4 + s1.s5*kf.s5 + s1.s6*kf.s6 + s1.s7*kf.s7;
            float p2 = s2.s0*kf.s0 + s2.s1*kf.s1 + s2.s2*kf.s2 + s2.s3*kf.s3
                     + s2.s4*kf.s4 + s2.s5*kf.s5 + s2.s6*kf.s6 + s2.s7*kf.s7;
            float p3 = s3.s0*kf.s0 + s3.s1*kf.s1 + s3.s2*kf.s2 + s3.s3*kf.s3
                     + s3.s4*kf.s4 + s3.s5*kf.s5 + s3.s6*kf.s6 + s3.s7*kf.s7;
            p0 = sub_group_reduce_add(p0);
            p1 = sub_group_reduce_add(p1);
            p2 = sub_group_reduce_add(p2);
            p3 = sub_group_reduce_add(p3);

            float br = nc_sigmoid(nc_bf2f(db_row[n_heads + h * 3 + r]));
            global const ushort* vr = v_head + (long)r * 64L + v_blk;
            float d0 = br * (nc_bf2f(vr[0]) - p0);
            float d1 = br * (nc_bf2f(vr[1]) - p1);
            float d2 = br * (nc_bf2f(vr[2]) - p2);
            float d3 = br * (nc_bf2f(vr[3]) - p3);

            s0 = fma(kf, (float8)(d0), s0);
            s1 = fma(kf, (float8)(d1), s1);
            s2 = fma(kf, (float8)(d2), s2);
            s3 = fma(kf, (float8)(d3), s3);
        }

        // 3. Read output once with L2-normalized Q * (1/sqrt(128))
        ushort8 qb = vload8(0, row + (long)h * 128L + k_base);
        float8 qf = (float8)(nc_bf2f(qb.s0), nc_bf2f(qb.s1), nc_bf2f(qb.s2), nc_bf2f(qb.s3),
                             nc_bf2f(qb.s4), nc_bf2f(qb.s5), nc_bf2f(qb.s6), nc_bf2f(qb.s7));
        float qn2 = qf.s0*qf.s0 + qf.s1*qf.s1 + qf.s2*qf.s2 + qf.s3*qf.s3
                  + qf.s4*qf.s4 + qf.s5*qf.s5 + qf.s6*qf.s6 + qf.s7*qf.s7;
        float qinv = qscale * rsqrt(sub_group_reduce_add(qn2) + 1e-6f);
        qf *= qinv;

        float o0 = sub_group_reduce_add(s0.s0*qf.s0 + s0.s1*qf.s1 + s0.s2*qf.s2 + s0.s3*qf.s3
                                      + s0.s4*qf.s4 + s0.s5*qf.s5 + s0.s6*qf.s6 + s0.s7*qf.s7);
        float o1 = sub_group_reduce_add(s1.s0*qf.s0 + s1.s1*qf.s1 + s1.s2*qf.s2 + s1.s3*qf.s3
                                      + s1.s4*qf.s4 + s1.s5*qf.s5 + s1.s6*qf.s6 + s1.s7*qf.s7);
        float o2 = sub_group_reduce_add(s2.s0*qf.s0 + s2.s1*qf.s1 + s2.s2*qf.s2 + s2.s3*qf.s3
                                      + s2.s4*qf.s4 + s2.s5*qf.s5 + s2.s6*qf.s6 + s2.s7*qf.s7);
        float o3 = sub_group_reduce_add(s3.s0*qf.s0 + s3.s1*qf.s1 + s3.s2*qf.s2 + s3.s3*qf.s3
                                      + s3.s4*qf.s4 + s3.s5*qf.s5 + s3.s6*qf.s6 + s3.s7*qf.s7);
        if (lane == 0) {
            global ushort* dst = out_bf16 + ((long)t * n_heads + h) * 64L + v_blk;
            dst[0] = nc_f2bf(o0);
            dst[1] = nc_f2bf(o1);
            dst[2] = nc_f2bf(o2);
            dst[3] = nc_f2bf(o3);
        }
        if (write_snap) {
            global float* sn = S_snap + ((long)t * n_heads + h) * 64L * 128L;
            vstore8(s0, 0, sn + (long)(v_blk + 0) * 128L + k_base);
            vstore8(s1, 0, sn + (long)(v_blk + 1) * 128L + k_base);
            vstore8(s2, 0, sn + (long)(v_blk + 2) * 128L + k_base);
            vstore8(s3, 0, sn + (long)(v_blk + 3) * 128L + k_base);
        }
    }

    if (write_state) {
        vstore8(s0, 0, sh + (long)(v_blk + 0) * 128L + k_base);
        vstore8(s1, 0, sh + (long)(v_blk + 1) * 128L + k_base);
        vstore8(s2, 0, sh + (long)(v_blk + 2) * 128L + k_base);
        vstore8(s3, 0, sh + (long)(v_blk + 3) * 128L + k_base);
    }
}

// Gated Group RMSNorm (norm_before_gate=false, activation=silu, group_size=64):
//   u = o * silu(gate), out = rmsnorm_group64(u) * w
// Grid: (M * n_heads, 1, 1), Local: (64, 1, 1)  [1 WG of 64 threads = 1 head of 64 elems]
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_gdp_gated_rmsnorm_bf16(
    global const ushort* restrict o_in,     // [M, n_heads * 64]
    global const ushort* restrict gate_in,  // [M, gate_stride] (gate at col gate_off + h*64)
    global const ushort* restrict norm_w,   // [n_heads * 64]
    global ushort*       restrict out_bf16, // [M, n_heads * 64]
    const int n_heads, const int gate_stride, const int gate_off, const float eps
) {
    const int gid = (int)get_group_id(0);
    const int m = gid / n_heads;
    const int h = gid - m * n_heads;
    const int tid = (int)get_local_id(0); // 0..63
    const int col = h * 64 + tid;

    float o = nc_bf2f(o_in[(long)m * (n_heads * 64) + col]);
    float g = nc_bf2f(gate_in[(long)m * gate_stride + gate_off + col]);
    float u = o * nc_silu(g);

    local float sg_red[4];
    float sgs = sub_group_reduce_add(u * u);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
    float inv = rsqrt(total * 0.015625f + eps); // / 64.0f
    out_bf16[(long)m * (n_heads * 64) + col] = nc_f2bf(u * inv * nc_bf2f(norm_w[col]));
}

// ------------------------------------------------------------------------------------------------------------
// 4. Shortcut Latent MXFP4 MoE (E=512, top_k=10, latent=768/1536, inter=4096/7168)
// ------------------------------------------------------------------------------------------------------------

// Parallel 256-thread Sigmoid + load-balancing bias top-k router (exact tie-break: lower expert id wins).
// Supports E <= 512 (2 experts/thread in registers, 10 parallel subgroup+SLM max rounds -> ~5 us instead of 215 us!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_router_sigmoid_topk_f32(
    global const float* restrict logits, // [M, E]
    global const float* restrict bias,   // [E]
    global int*         restrict out_ids,// [M, K]
    global float*       restrict out_w,  // [M, K]
    const int E, const int K, const float routed_scale, const int bias_on_logits
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    global const float* lrow = logits + (long)m * E;

    const int e0 = tid;
    const int e1 = tid + 256;
    float k0 = -INFINITY, s0 = 0.0f;
    float k1 = -INFINITY, s1 = 0.0f;
    if (e0 < E) {
        float l = lrow[e0];
        s0 = nc_sigmoid(l);
        k0 = bias_on_logits ? (l + bias[e0]) : (s0 + bias[e0]);
        if (isnan(k0)) k0 = -INFINITY;
    }
    if (e1 < E) {
        float l = lrow[e1];
        s1 = nc_sigmoid(l);
        k1 = bias_on_logits ? (l + bias[e1]) : (s1 + bias[e1]);
        if (isnan(k1)) k1 = -INFINITY;
    }

    local float sg_val[16];
    local int   sg_eid[16];
    local float sg_sc[16];
    local int   win_id_slm;
    local int   picked_ids[16];
    local float picked_sc[16];

    for (int step = 0; step < K; ++step) {
        // Local best of this thread's 2 experts (strict > so lower e0 wins ties over e1)
        float bv = (k1 > k0) ? k1 : k0;
        int   be = (k1 > k0) ? e1 : e0;
        float bs = (k1 > k0) ? s1 : s0;

        float smax = sub_group_reduce_max(bv);
        int cand_e = (bv == smax) ? be : 0x7FFFFFFF;
        int win_e = sub_group_reduce_min(cand_e);
        float win_s = sub_group_reduce_max((be == win_e) ? bs : -INFINITY);
        if (lane == 0) {
            sg_val[sg] = smax;
            sg_eid[sg] = win_e;
            sg_sc[sg]  = win_s;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (tid == 0) {
            float gv = -INFINITY;
            int   ge = 0;
            float gs = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float v = sg_val[i];
                int   e = sg_eid[i];
                if (v > gv || (v == gv && e < ge)) { gv = v; ge = e; gs = sg_sc[i]; }
            }
            win_id_slm = ge;
            picked_ids[step] = ge;
            picked_sc[step]  = gs;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int picked = win_id_slm;
        if (e0 == picked) k0 = -INFINITY;
        if (e1 == picked) k1 = -INFINITY;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += picked_sc[k];
        float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < K; ++k) {
            out_ids[(long)m * K + k] = picked_ids[k];
            out_w[(long)m * K + k]   = picked_sc[k] * inv;
        }
    }
}

// Vectorized 4-row MXFP4 (e2m1 + 1x32 ue8m0) Expert W1 GEMV + Clamped Squared-ReLU!
// 8 SGs/WG (Local=128) x 4 rows/SG = 32 output rows/WG sharing u_in 4x in registers; instant return on unowned slots!
// Grid: (ceil(N_inter / 32), M * top_k, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w1_relu2_bf16(
    global const ushort* restrict u_in,      // [M, K_lat] BF16
    global const int*    restrict topk_ids,  // [M, top_k]
    global const int*    restrict slot_map,  // [num_experts] -> slot id or -1
    global const uchar*  restrict w1_u8,     // [num_slots, N_inter, K_lat/2] packed e2m1
    global const uchar*  restrict w1_sc_u8,  // [num_slots, N_inter, K_lat/32] ue8m0
    global ushort*       restrict h_out,     // [M * top_k, N_inter] BF16
    const int top_k, const int N_inter, const int K_lat,
    const float clamp_scale, const float inv_clamp_scale
) {
    const int mk = (int)get_group_id(1);
    const int e = topk_ids[mk];
    const int slot = (e >= 0) ? slot_map[e] : -1;
    if (slot < 0) return;

    const int n0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 4;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N_inter) return;

    const int m = mk / top_k;
    const int K2 = K_lat >> 1;
    const int K32 = K_lat >> 5;
    const int bsub = lane >> 1, hh = lane & 1;

    global const ushort* arow = u_in + (long)m * K_lat;
    global const uchar*  wrow0 = w1_u8 + ((long)slot * N_inter + n0) * K2;
    global const uchar*  srow0 = w1_sc_u8 + ((long)slot * N_inter + n0) * K32;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const int k = (kb << 5) + (hh << 4);
            global const uint4* ap = (global const uint4*)(arow + k);
            ushort8 a0 = as_ushort8(ap[0]);
            ushort8 a1 = as_ushort8(ap[1]);
            float8 af0 = (float8)(nc_bf2f(a0.s0), nc_bf2f(a0.s1), nc_bf2f(a0.s2), nc_bf2f(a0.s3),
                                  nc_bf2f(a0.s4), nc_bf2f(a0.s5), nc_bf2f(a0.s6), nc_bf2f(a0.s7));
            float8 af1 = (float8)(nc_bf2f(a1.s0), nc_bf2f(a1.s1), nc_bf2f(a1.s2), nc_bf2f(a1.s3),
                                  nc_bf2f(a1.s4), nc_bf2f(a1.s5), nc_bf2f(a1.s6), nc_bf2f(a1.s7));
            const int woff = (kb << 4) + (hh << 3);
            #define NC_MXFP4_ROW_DOT(ACC, R_IDX) do { \
                const float sc = nc_e8m0_to_f((uint)srow0[(long)(R_IDX) * K32 + kb]) * 16384.0f; \
                const uint2 wv = *(global const uint2*)(wrow0 + (long)(R_IDX) * K2 + woff); \
                uint w0 = wv.x, w1 = wv.y; \
                float d = af0.s0*nc_e2m1_raw(w0 & 15u)        + af0.s1*nc_e2m1_raw((w0 >> 4) & 15u) \
                        + af0.s2*nc_e2m1_raw((w0 >> 8) & 15u) + af0.s3*nc_e2m1_raw((w0 >> 12) & 15u) \
                        + af0.s4*nc_e2m1_raw((w0 >> 16) & 15u)+ af0.s5*nc_e2m1_raw((w0 >> 20) & 15u) \
                        + af0.s6*nc_e2m1_raw((w0 >> 24) & 15u)+ af0.s7*nc_e2m1_raw((w0 >> 28) & 15u) \
                        + af1.s0*nc_e2m1_raw(w1 & 15u)        + af1.s1*nc_e2m1_raw((w1 >> 4) & 15u) \
                        + af1.s2*nc_e2m1_raw((w1 >> 8) & 15u) + af1.s3*nc_e2m1_raw((w1 >> 12) & 15u) \
                        + af1.s4*nc_e2m1_raw((w1 >> 16) & 15u)+ af1.s5*nc_e2m1_raw((w1 >> 20) & 15u) \
                        + af1.s6*nc_e2m1_raw((w1 >> 24) & 15u)+ af1.s7*nc_e2m1_raw((w1 >> 28) & 15u); \
                (ACC) += d * sc; \
            } while (0)
            NC_MXFP4_ROW_DOT(acc0, 0);
            if (n0 + 1 < N_inter) NC_MXFP4_ROW_DOT(acc1, 1);
            if (n0 + 2 < N_inter) NC_MXFP4_ROW_DOT(acc2, 2);
            if (n0 + 3 < N_inter) NC_MXFP4_ROW_DOT(acc3, 3);
        }
    }
    float t0 = sub_group_reduce_add(acc0);
    float t1 = sub_group_reduce_add(acc1);
    float t2 = sub_group_reduce_add(acc2);
    float t3 = sub_group_reduce_add(acc3);
    if (lane == 0) {
        global ushort* dst = h_out + (long)mk * N_inter + n0;
        { float c = nc_bfr(clamp_scale * tanh(t0 * inv_clamp_scale)); float r = fmax(0.0f, c); dst[0] = nc_f2bf(r * r); }
        if (n0 + 1 < N_inter) { float c = nc_bfr(clamp_scale * tanh(t1 * inv_clamp_scale)); float r = fmax(0.0f, c); dst[1] = nc_f2bf(r * r); }
        if (n0 + 2 < N_inter) { float c = nc_bfr(clamp_scale * tanh(t2 * inv_clamp_scale)); float r = fmax(0.0f, c); dst[2] = nc_f2bf(r * r); }
        if (n0 + 3 < N_inter) { float c = nc_bfr(clamp_scale * tanh(t3 * inv_clamp_scale)); float r = fmax(0.0f, c); dst[3] = nc_f2bf(r * r); }
    }
}

// Vectorized 4-row MXFP4 Expert W2 GEMV -> per-(m,k) latent output [M * top_k, N_lat] BF16 (deterministic, 0 atomics!).
// Grid: (ceil(N_lat / 32), M * top_k, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_bf16(
    global const ushort* restrict h_in,      // [M * top_k, K_inter] BF16
    global const int*    restrict topk_ids,  // [M, top_k]
    global const int*    restrict slot_map,  // [num_experts] -> slot id or -1
    global const uchar*  restrict w2_u8,     // [num_slots, N_lat, K_inter/2] packed e2m1
    global const uchar*  restrict w2_sc_u8,  // [num_slots, N_lat, K_inter/32] ue8m0
    global ushort*       restrict y_out,     // [M * top_k, N_lat] BF16
    const int N_lat, const int K_inter
) {
    const int mk = (int)get_group_id(1);
    const int e = topk_ids[mk];
    const int slot = (e >= 0) ? slot_map[e] : -1;
    if (slot < 0) return;

    const int n0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 4;
    const int lane = (int)get_sub_group_local_id();
    if (n0 >= N_lat) return;

    const int K2 = K_inter >> 1;
    const int K32 = K_inter >> 5;
    const int bsub = lane >> 1, hh = lane & 1;

    global const ushort* arow = h_in + (long)mk * K_inter;
    global const uchar*  wrow0 = w2_u8 + ((long)slot * N_lat + n0) * K2;
    global const uchar*  srow0 = w2_sc_u8 + ((long)slot * N_lat + n0) * K32;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const int k = (kb << 5) + (hh << 4);
            global const uint4* ap = (global const uint4*)(arow + k);
            ushort8 a0 = as_ushort8(ap[0]);
            ushort8 a1 = as_ushort8(ap[1]);
            float8 af0 = (float8)(nc_bf2f(a0.s0), nc_bf2f(a0.s1), nc_bf2f(a0.s2), nc_bf2f(a0.s3),
                                  nc_bf2f(a0.s4), nc_bf2f(a0.s5), nc_bf2f(a0.s6), nc_bf2f(a0.s7));
            float8 af1 = (float8)(nc_bf2f(a1.s0), nc_bf2f(a1.s1), nc_bf2f(a1.s2), nc_bf2f(a1.s3),
                                  nc_bf2f(a1.s4), nc_bf2f(a1.s5), nc_bf2f(a1.s6), nc_bf2f(a1.s7));
            const int woff = (kb << 4) + (hh << 3);
            NC_MXFP4_ROW_DOT(acc0, 0);
            if (n0 + 1 < N_lat) NC_MXFP4_ROW_DOT(acc1, 1);
            if (n0 + 2 < N_lat) NC_MXFP4_ROW_DOT(acc2, 2);
            if (n0 + 3 < N_lat) NC_MXFP4_ROW_DOT(acc3, 3);
        }
    }
    #undef NC_MXFP4_ROW_DOT
    float t0 = sub_group_reduce_add(acc0);
    float t1 = sub_group_reduce_add(acc1);
    float t2 = sub_group_reduce_add(acc2);
    float t3 = sub_group_reduce_add(acc3);
    if (lane == 0) {
        global ushort* dst = y_out + (long)mk * N_lat + n0;
        dst[0] = nc_f2bf(t0);
        if (n0 + 1 < N_lat) dst[1] = nc_f2bf(t1);
        if (n0 + 2 < N_lat) dst[2] = nc_f2bf(t2);
        if (n0 + 3 < N_lat) dst[3] = nc_f2bf(t3);
    }
}

// Zero-host-sync GPU-side expert deduplication for small verify batches (M = 2..4, M*top_k <= 64).
// Groups identical expert slots across the M tokens so MXFP4 weights are read ONCE per unique expert!
// Grid: (1, 1, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_group_small_m(
    global const int* restrict topk_ids,  // [M * top_k]
    global const int* restrict slot_map,  // [num_experts] -> slot or -1
    global int*       restrict tiles,     // [M * top_k, 3] = (slot, p0, np)
    global int*       restrict pair_tok,  // [M * top_k]
    global int*       restrict pair_mk,   // [M * top_k]
    global int*       restrict tile_cnt,  // [1] -> n_tiles
    const int M, const int top_k
) {
    if (get_local_id(0) != 0) return;
    const int total = M * top_k;
    int slots[64];
    int used[64];
    for (int i = 0; i < total; ++i) {
        int e = topk_ids[i];
        slots[i] = (e >= 0) ? slot_map[e] : -1;
        used[i] = 0;
    }
    int n_tiles = 0;
    int p_out = 0;
    for (int i = 0; i < total; ++i) {
        if (used[i] || slots[i] < 0) continue;
        int sl = slots[i];
        int p0 = p_out;
        int np = 0;
        for (int j = i; j < total && np < 4; ++j) {
            if (!used[j] && slots[j] == sl) {
                used[j] = 1;
                pair_mk[p_out] = j;
                pair_tok[p_out] = j / top_k;
                ++p_out;
                ++np;
            }
        }
        tiles[3 * n_tiles + 0] = sl;
        tiles[3 * n_tiles + 1] = p0;
        tiles[3 * n_tiles + 2] = np;
        ++n_tiles;
    }
    tile_cnt[0] = n_tiles;
}

// 128-GRF Small-M Grouped MXFP4 MoE W1 + Clamped ReLU2 (M=2..4 verify, np <= 4, zero host sync!).
// Reads each unique expert ONCE across all 1..4 tokens sharing it with exact M-invariant K reduction order (ndiff=0)!
// Grid: (ceil(N_inter / 4), M * top_k, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w1_small_grouped(
    global const ushort* restrict u_in,
    global const int*    restrict tiles,
    global const int*    restrict pair_tok,
    global const int*    restrict pair_mk,
    global const int*    restrict tile_cnt,
    global const uchar*  restrict w1_u8,
    global const uchar*  restrict w1_sc_u8,
    global ushort*       restrict h_out,
    const int N_inter, const int K_lat, const float clamp_scale, const float inv_clamp_scale
) {
    const int t = (int)get_group_id(1);
    if (t >= tile_cnt[0]) return;
    const int n = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N_inter) return;

    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    const int m0 = pair_tok[p0];
    const int m1 = (np > 1) ? pair_tok[p0 + 1] : m0;
    const int m2 = (np > 2) ? pair_tok[p0 + 2] : m0;
    const int m3 = (np > 3) ? pair_tok[p0 + 3] : m0;
    const int K2 = K_lat >> 1;
    const int K32 = K_lat >> 5;
    const int bsub = lane >> 1, hh = lane & 1;

    global const uchar* wrow = w1_u8 + ((long)slot * N_inter + n) * K2;
    global const uchar* srow = w1_sc_u8 + ((long)slot * N_inter + n) * K32;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const float sc = nc_e8m0_to_f((uint)srow[kb]) * 16384.0f;
            const uint2 wv = *(global const uint2*)(wrow + (kb << 4) + (hh << 3));
            uint w0 = wv.x, w1 = wv.y;
            float8 wf0 = (float8)(nc_e2m1_raw(w0 & 15u),        nc_e2m1_raw((w0 >> 4) & 15u),
                                  nc_e2m1_raw((w0 >> 8) & 15u), nc_e2m1_raw((w0 >> 12) & 15u),
                                  nc_e2m1_raw((w0 >> 16) & 15u),nc_e2m1_raw((w0 >> 20) & 15u),
                                  nc_e2m1_raw((w0 >> 24) & 15u),nc_e2m1_raw((w0 >> 28) & 15u));
            float8 wf1 = (float8)(nc_e2m1_raw(w1 & 15u),        nc_e2m1_raw((w1 >> 4) & 15u),
                                  nc_e2m1_raw((w1 >> 8) & 15u), nc_e2m1_raw((w1 >> 12) & 15u),
                                  nc_e2m1_raw((w1 >> 16) & 15u),nc_e2m1_raw((w1 >> 20) & 15u),
                                  nc_e2m1_raw((w1 >> 24) & 15u),nc_e2m1_raw((w1 >> 28) & 15u));
            const int k = (kb << 5) + (hh << 4);
            {
                global const uint4* ap = (global const uint4*)(u_in + (long)m0 * K_lat + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc0 += d * sc;
            }
            if (np > 1) {
                global const uint4* ap = (global const uint4*)(u_in + (long)m1 * K_lat + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc1 += d * sc;
            }
            if (np > 2) {
                global const uint4* ap = (global const uint4*)(u_in + (long)m2 * K_lat + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc2 += d * sc;
            }
            if (np > 3) {
                global const uint4* ap = (global const uint4*)(u_in + (long)m3 * K_lat + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc3 += d * sc;
            }
        }
    }
    float t0 = sub_group_reduce_add(acc0);
    float t1 = (np > 1) ? sub_group_reduce_add(acc1) : 0.0f;
    float t2 = (np > 2) ? sub_group_reduce_add(acc2) : 0.0f;
    float t3 = (np > 3) ? sub_group_reduce_add(acc3) : 0.0f;
    if (lane == 0) {
        { float c = nc_bfr(clamp_scale * tanh(t0 * inv_clamp_scale)); float r = fmax(0.0f, c); h_out[(long)pair_mk[p0] * N_inter + n] = nc_f2bf(r * r); }
        if (np > 1) { float c = nc_bfr(clamp_scale * tanh(t1 * inv_clamp_scale)); float r = fmax(0.0f, c); h_out[(long)pair_mk[p0 + 1] * N_inter + n] = nc_f2bf(r * r); }
        if (np > 2) { float c = nc_bfr(clamp_scale * tanh(t2 * inv_clamp_scale)); float r = fmax(0.0f, c); h_out[(long)pair_mk[p0 + 2] * N_inter + n] = nc_f2bf(r * r); }
        if (np > 3) { float c = nc_bfr(clamp_scale * tanh(t3 * inv_clamp_scale)); float r = fmax(0.0f, c); h_out[(long)pair_mk[p0 + 3] * N_inter + n] = nc_f2bf(r * r); }
    }
}

// 128-GRF Small-M Grouped MXFP4 MoE W2 (M=2..4 verify, np <= 4, zero host sync!).
// Grid: (ceil(N_lat / 4), M * top_k, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_small_grouped(
    global const ushort* restrict h_in,
    global const int*    restrict tiles,
    global const int*    restrict pair_mk,
    global const int*    restrict tile_cnt,
    global const uchar*  restrict w2_u8,
    global const uchar*  restrict w2_sc_u8,
    global ushort*       restrict y_out,
    const int N_lat, const int K_inter
) {
    const int t = (int)get_group_id(1);
    if (t >= tile_cnt[0]) return;
    const int n = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (n >= N_lat) return;

    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    const int mk0 = pair_mk[p0];
    const int mk1 = (np > 1) ? pair_mk[p0 + 1] : mk0;
    const int mk2 = (np > 2) ? pair_mk[p0 + 2] : mk0;
    const int mk3 = (np > 3) ? pair_mk[p0 + 3] : mk0;
    const int K2 = K_inter >> 1;
    const int K32 = K_inter >> 5;
    const int bsub = lane >> 1, hh = lane & 1;

    global const uchar* wrow = w2_u8 + ((long)slot * N_lat + n) * K2;
    global const uchar* srow = w2_sc_u8 + ((long)slot * N_lat + n) * K32;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int kb0 = 0; kb0 < K32; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (kb < K32) {
            const float sc = nc_e8m0_to_f((uint)srow[kb]) * 16384.0f;
            const uint2 wv = *(global const uint2*)(wrow + (kb << 4) + (hh << 3));
            uint w0 = wv.x, w1 = wv.y;
            float8 wf0 = (float8)(nc_e2m1_raw(w0 & 15u),        nc_e2m1_raw((w0 >> 4) & 15u),
                                  nc_e2m1_raw((w0 >> 8) & 15u), nc_e2m1_raw((w0 >> 12) & 15u),
                                  nc_e2m1_raw((w0 >> 16) & 15u),nc_e2m1_raw((w0 >> 20) & 15u),
                                  nc_e2m1_raw((w0 >> 24) & 15u),nc_e2m1_raw((w0 >> 28) & 15u));
            float8 wf1 = (float8)(nc_e2m1_raw(w1 & 15u),        nc_e2m1_raw((w1 >> 4) & 15u),
                                  nc_e2m1_raw((w1 >> 8) & 15u), nc_e2m1_raw((w1 >> 12) & 15u),
                                  nc_e2m1_raw((w1 >> 16) & 15u),nc_e2m1_raw((w1 >> 20) & 15u),
                                  nc_e2m1_raw((w1 >> 24) & 15u),nc_e2m1_raw((w1 >> 28) & 15u));
            const int k = (kb << 5) + (hh << 4);
            {
                global const uint4* ap = (global const uint4*)(h_in + (long)mk0 * K_inter + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc0 += d * sc;
            }
            if (np > 1) {
                global const uint4* ap = (global const uint4*)(h_in + (long)mk1 * K_inter + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc1 += d * sc;
            }
            if (np > 2) {
                global const uint4* ap = (global const uint4*)(h_in + (long)mk2 * K_inter + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc2 += d * sc;
            }
            if (np > 3) {
                global const uint4* ap = (global const uint4*)(h_in + (long)mk3 * K_inter + k);
                ushort8 a0 = as_ushort8(ap[0]), a1 = as_ushort8(ap[1]);
                float d = nc_bf2f(a0.s0)*wf0.s0 + nc_bf2f(a0.s1)*wf0.s1 + nc_bf2f(a0.s2)*wf0.s2 + nc_bf2f(a0.s3)*wf0.s3
                        + nc_bf2f(a0.s4)*wf0.s4 + nc_bf2f(a0.s5)*wf0.s5 + nc_bf2f(a0.s6)*wf0.s6 + nc_bf2f(a0.s7)*wf0.s7
                        + nc_bf2f(a1.s0)*wf1.s0 + nc_bf2f(a1.s1)*wf1.s1 + nc_bf2f(a1.s2)*wf1.s2 + nc_bf2f(a1.s3)*wf1.s3
                        + nc_bf2f(a1.s4)*wf1.s4 + nc_bf2f(a1.s5)*wf1.s5 + nc_bf2f(a1.s6)*wf1.s6 + nc_bf2f(a1.s7)*wf1.s7;
                acc3 += d * sc;
            }
        }
    }
    float t0 = sub_group_reduce_add(acc0);
    float t1 = (np > 1) ? sub_group_reduce_add(acc1) : 0.0f;
    float t2 = (np > 2) ? sub_group_reduce_add(acc2) : 0.0f;
    float t3 = (np > 3) ? sub_group_reduce_add(acc3) : 0.0f;
    if (lane == 0) {
        y_out[(long)mk0 * N_lat + n] = nc_f2bf(t0);
        if (np > 1) y_out[(long)mk1 * N_lat + n] = nc_f2bf(t1);
        if (np > 2) y_out[(long)mk2 * N_lat + n] = nc_f2bf(t2);
        if (np > 3) y_out[(long)mk3 * N_lat + n] = nc_f2bf(t3);
    }
}

#ifndef NC_DECODE128_ONLY
// Branchless exact E2M1 nibble * 2^(e8-127) -> BF16 bits in 4 integer ops (0 branches, 0 fp16/fp32/fmul!).
inline uint nc_e2m1_to_bf16_u16(uint c, uint bf_base) {
    uint mag = c & 7u;
    uint nz = (mag != 0u) ? 0xFFFFu : 0u;
    int off = ((int)mag - 2 - (int)(mag == 1u)) << 6;
    return nz & (((c & 8u) << 12) | ((bf_base + (uint)off) & 0x7FFFu));
}

// Fast branchless unpack of 8 E2M1 nibbles in 1 uint * 2^(e8-127) -> 4 packed uints of BF16 pairs.
inline uint4 nc_e2m1_u32_to_bf16x8_fast(uint v, uint e8) {
    if (e8 >= 1u && e8 <= 252u) {
        const uint bf_base = e8 << 7;
        uint b0 = nc_e2m1_to_bf16_u16(v & 15u, bf_base);
        uint b1 = nc_e2m1_to_bf16_u16((v >> 4) & 15u, bf_base);
        uint b2 = nc_e2m1_to_bf16_u16((v >> 8) & 15u, bf_base);
        uint b3 = nc_e2m1_to_bf16_u16((v >> 12) & 15u, bf_base);
        uint b4 = nc_e2m1_to_bf16_u16((v >> 16) & 15u, bf_base);
        uint b5 = nc_e2m1_to_bf16_u16((v >> 20) & 15u, bf_base);
        uint b6 = nc_e2m1_to_bf16_u16((v >> 24) & 15u, bf_base);
        uint b7 = nc_e2m1_to_bf16_u16((v >> 28) & 15u, bf_base);
        return (uint4)(b0 | (b1 << 16), b2 | (b3 << 16), b4 | (b5 << 16), b6 | (b7 << 16));
    }
    const float sc16k = nc_e8m0_to_f(e8) * 16384.0f;
    uint u0 = as_uint(nc_e2m1_raw(v & 15u) * sc16k);
    uint u1 = as_uint(nc_e2m1_raw((v >> 4) & 15u) * sc16k);
    uint u2 = as_uint(nc_e2m1_raw((v >> 8) & 15u) * sc16k);
    uint u3 = as_uint(nc_e2m1_raw((v >> 12) & 15u) * sc16k);
    uint u4 = as_uint(nc_e2m1_raw((v >> 16) & 15u) * sc16k);
    uint u5 = as_uint(nc_e2m1_raw((v >> 20) & 15u) * sc16k);
    uint u6 = as_uint(nc_e2m1_raw((v >> 24) & 15u) * sc16k);
    uint u7 = as_uint(nc_e2m1_raw((v >> 28) & 15u) * sc16k);
    return (uint4)((u0 >> 16) | (u1 & 0xFFFF0000u),
                   (u2 >> 16) | (u3 & 0xFFFF0000u),
                   (u4 >> 16) | (u5 & 0xFFFF0000u),
                   (u6 >> 16) | (u7 & 0xFFFF0000u));
}

// 64B-Coalesced SLM-Transposed + Hardware 2D-Block-Read 32M x 128N XMX Grouped MXFP4 MoE W1 + Clamped ReLU2!
// * u_sorted[p0..p0+np-1, K_lat] is 100% contiguous (64B-aligned) -> hardware 2D block read for A!
// * All 128 threads cooperatively load 128 rows x 64B (128 K = 4 blocks = 1 FULL 64B cache line/row!) into 8.5 KiB
//   bank-conflict-free transposed SLM W_raw[16][128] + S_raw[4][128] -> ONLY 1 barrier per 128 K!
// * Writes h_sorted contiguously at [p0..p0+np-1, N_inter] so W2 ALSO gets 2D block reads with ZERO extra gather!
// Grid: (ceil(N_inter / 128), n_tiles, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w1_grouped_bf16(
    global const ushort* restrict u_sorted,  // [n_pairs, K_lat] contiguous BF16
    global const int*    restrict tiles,     // [n_tiles, 3] = (slot, p0, np <= 32)
    global const uchar*  restrict w1_u8,     // [num_slots, N_inter, K_lat/2]
    global const uchar*  restrict w1_sc_u8,  // [num_slots, N_inter, K_lat/32]
    global ushort*       restrict h_sorted,  // [n_pairs, N_inter] contiguous BF16
    const int N_inter, const int K_lat, const float clamp_scale, const float inv_clamp_scale
) {
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_inter) return;
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_m = sg >> 2; // 0 or 1
    const int sg_n = sg & 3;  // 0..3
    const int m_base = sg_m * 16;
    const int col_off0 = sg_n * 32 + lane;
    const int col_off1 = col_off0 + 16;
    const int col0 = wg_n0 + col_off0;
    const int col1 = wg_n0 + col_off1;
    const int t = (int)get_group_id(1);

    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    const bool has_m0 = (m_base < np);
    const bool has_m1 = (m_base + 8 < np);
    const int K2 = K_lat >> 1;
    const int K32 = K_lat >> 5;

    const int my_n = min(wg_n0 + tid, N_inter - 1);
    global const uchar* my_wrow = w1_u8 + ((size_t)slot * (size_t)N_inter + (size_t)my_n) * (size_t)K2;
    global const uchar* my_srow = w1_sc_u8 + ((size_t)slot * (size_t)N_inter + (size_t)my_n) * (size_t)K32;
    global const ushort* a_base = u_sorted + (size_t)p0 * (size_t)K_lat;
    const int a_pitch = K_lat * 2;

    local uint  W_raw[16][128]; // 8 KiB transposed packed E2M1 (zero bank conflicts!)
    local uchar S_raw[4][128];  // 512 B transposed UE8M0 scales

    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;

    for (int kb0 = 0; kb0 < K32; kb0 += 4) {
        // 128 threads x 64 B = 1 full 64B cache line per row (4 blocks of 32 = 128 K)!
        const uint4 q0 = *(global const uint4*)(my_wrow + (kb0 << 4) + 0);
        const uint4 q1 = *(global const uint4*)(my_wrow + (kb0 << 4) + 16);
        const uint4 q2 = *(global const uint4*)(my_wrow + (kb0 << 4) + 32);
        const uint4 q3 = *(global const uint4*)(my_wrow + (kb0 << 4) + 48);
        W_raw[0][tid] = q0.x;  W_raw[1][tid] = q0.y;  W_raw[2][tid] = q0.z;  W_raw[3][tid] = q0.w;
        W_raw[4][tid] = q1.x;  W_raw[5][tid] = q1.y;  W_raw[6][tid] = q1.z;  W_raw[7][tid] = q1.w;
        W_raw[8][tid] = q2.x;  W_raw[9][tid] = q2.y;  W_raw[10][tid] = q2.z; W_raw[11][tid] = q2.w;
        W_raw[12][tid] = q3.x; W_raw[13][tid] = q3.y; W_raw[14][tid] = q3.z; W_raw[15][tid] = q3.w;
        const uchar4 sc4 = vload4(0, my_srow + kb0);
        S_raw[0][tid] = sc4.s0; S_raw[1][tid] = sc4.s1; S_raw[2][tid] = sc4.s2; S_raw[3][tid] = sc4.s3;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (has_m0) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int k0 = (kb0 + b) << 5;
                ushort ab0[16], ab1[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)a_base, a_pitch, np, a_pitch, (int2)(k0, m_base), ab0);
                if (has_m1)
                    intel_sub_group_2d_block_read_16b_8r16x2c((global void*)a_base, a_pitch, np, a_pitch, (int2)(k0, m_base + 8), ab1);
                const short8 x00 = as_short8(vload8(0, &ab0[0]));
                const short8 x01 = as_short8(vload8(0, &ab0[8]));
                short8 x10 = x00, x11 = x01;
                if (has_m1) {
                    x10 = as_short8(vload8(0, &ab1[0]));
                    x11 = as_short8(vload8(0, &ab1[8]));
                }
                const int wb = b * 4;
                {
                    const uint e8 = (uint)S_raw[b][col_off0];
                    const int8 w0 = as_int8((uint8)(nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 0][col_off0], e8),
                                                    nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 1][col_off0], e8)));
                    const int8 w1 = as_int8((uint8)(nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 2][col_off0], e8),
                                                    nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 3][col_off0], e8)));
                    c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
                    c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
                    if (has_m1) {
                        c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
                        c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
                    }
                }
                {
                    const uint e8 = (uint)S_raw[b][col_off1];
                    const int8 w0 = as_int8((uint8)(nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 0][col_off1], e8),
                                                    nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 1][col_off1], e8)));
                    const int8 w1 = as_int8((uint8)(nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 2][col_off1], e8),
                                                    nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 3][col_off1], e8)));
                    c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c01);
                    c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c01);
                    if (has_m1) {
                        c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c11);
                        c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c11);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (has_m0 && col0 < N_inter) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_base + r < np) {
                float c = nc_bfr(clamp_scale * tanh(c00[r] * inv_clamp_scale));
                float a = fmax(0.0f, c);
                h_sorted[(size_t)(p0 + m_base + r) * (size_t)N_inter + (size_t)col0] = nc_f2bf(a * a);
            }
            if (has_m1 && m_base + 8 + r < np) {
                float c = nc_bfr(clamp_scale * tanh(c10[r] * inv_clamp_scale));
                float a = fmax(0.0f, c);
                h_sorted[(size_t)(p0 + m_base + 8 + r) * (size_t)N_inter + (size_t)col0] = nc_f2bf(a * a);
            }
        }
    }
    if (has_m0 && col1 < N_inter) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_base + r < np) {
                float c = nc_bfr(clamp_scale * tanh(c01[r] * inv_clamp_scale));
                float a = fmax(0.0f, c);
                h_sorted[(size_t)(p0 + m_base + r) * (size_t)N_inter + (size_t)col1] = nc_f2bf(a * a);
            }
            if (has_m1 && m_base + 8 + r < np) {
                float c = nc_bfr(clamp_scale * tanh(c11[r] * inv_clamp_scale));
                float a = fmax(0.0f, c);
                h_sorted[(size_t)(p0 + m_base + 8 + r) * (size_t)N_inter + (size_t)col1] = nc_f2bf(a * a);
            }
        }
    }
}

// 64B-Coalesced SLM-Transposed + Hardware 2D-Block-Read 32M x 128N XMX Grouped MXFP4 MoE W2!
// Reads contiguous h_sorted[p0..p0+np-1, K_inter] via hardware 2D block reads, scatters final latent outputs to pair_mk.
// Grid: (ceil(N_lat / 128), n_tiles, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_mxfp4_moe_w2_grouped_bf16(
    global const ushort* restrict h_sorted,  // [n_pairs, K_inter] contiguous BF16
    global const int*    restrict tiles,     // [n_tiles, 3] = (slot, p0, np <= 32)
    global const int*    restrict pair_mk,   // [n_pairs] -> output row mk in y_out
    global const uchar*  restrict w2_u8,     // [num_slots, N_lat, K_inter/2]
    global const uchar*  restrict w2_sc_u8,  // [num_slots, N_lat, K_inter/32]
    global ushort*       restrict y_out,     // [M * top_k, N_lat] BF16
    const int N_lat, const int K_inter
) {
    const int wg_n0 = (int)get_group_id(0) * 128;
    if (wg_n0 >= N_lat) return;
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int m_base = sg_m * 16;
    const int col_off0 = sg_n * 32 + lane;
    const int col_off1 = col_off0 + 16;
    const int col0 = wg_n0 + col_off0;
    const int col1 = wg_n0 + col_off1;
    const int t = (int)get_group_id(1);

    const int slot = tiles[3 * t];
    const int p0 = tiles[3 * t + 1];
    const int np = tiles[3 * t + 2];
    const bool has_m0 = (m_base < np);
    const bool has_m1 = (m_base + 8 < np);
    const int K2 = K_inter >> 1;
    const int K32 = K_inter >> 5;

    const int my_n = min(wg_n0 + tid, N_lat - 1);
    global const uchar* my_wrow = w2_u8 + ((size_t)slot * (size_t)N_lat + (size_t)my_n) * (size_t)K2;
    global const uchar* my_srow = w2_sc_u8 + ((size_t)slot * (size_t)N_lat + (size_t)my_n) * (size_t)K32;
    global const ushort* a_base = h_sorted + (size_t)p0 * (size_t)K_inter;
    const int a_pitch = K_inter * 2;

    local uint  W_raw[16][128];
    local uchar S_raw[4][128];

    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;

    for (int kb0 = 0; kb0 < K32; kb0 += 4) {
        const uint4 q0 = *(global const uint4*)(my_wrow + (kb0 << 4) + 0);
        const uint4 q1 = *(global const uint4*)(my_wrow + (kb0 << 4) + 16);
        const uint4 q2 = *(global const uint4*)(my_wrow + (kb0 << 4) + 32);
        const uint4 q3 = *(global const uint4*)(my_wrow + (kb0 << 4) + 48);
        W_raw[0][tid] = q0.x;  W_raw[1][tid] = q0.y;  W_raw[2][tid] = q0.z;  W_raw[3][tid] = q0.w;
        W_raw[4][tid] = q1.x;  W_raw[5][tid] = q1.y;  W_raw[6][tid] = q1.z;  W_raw[7][tid] = q1.w;
        W_raw[8][tid] = q2.x;  W_raw[9][tid] = q2.y;  W_raw[10][tid] = q2.z; W_raw[11][tid] = q2.w;
        W_raw[12][tid] = q3.x; W_raw[13][tid] = q3.y; W_raw[14][tid] = q3.z; W_raw[15][tid] = q3.w;
        const uchar4 sc4 = vload4(0, my_srow + kb0);
        S_raw[0][tid] = sc4.s0; S_raw[1][tid] = sc4.s1; S_raw[2][tid] = sc4.s2; S_raw[3][tid] = sc4.s3;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (has_m0) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int k0 = (kb0 + b) << 5;
                ushort ab0[16], ab1[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)a_base, a_pitch, np, a_pitch, (int2)(k0, m_base), ab0);
                if (has_m1)
                    intel_sub_group_2d_block_read_16b_8r16x2c((global void*)a_base, a_pitch, np, a_pitch, (int2)(k0, m_base + 8), ab1);
                const short8 x00 = as_short8(vload8(0, &ab0[0]));
                const short8 x01 = as_short8(vload8(0, &ab0[8]));
                short8 x10 = x00, x11 = x01;
                if (has_m1) {
                    x10 = as_short8(vload8(0, &ab1[0]));
                    x11 = as_short8(vload8(0, &ab1[8]));
                }
                const int wb = b * 4;
                {
                    const uint e8 = (uint)S_raw[b][col_off0];
                    const int8 w0 = as_int8((uint8)(nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 0][col_off0], e8),
                                                    nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 1][col_off0], e8)));
                    const int8 w1 = as_int8((uint8)(nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 2][col_off0], e8),
                                                    nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 3][col_off0], e8)));
                    c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
                    c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
                    if (has_m1) {
                        c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
                        c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
                    }
                }
                {
                    const uint e8 = (uint)S_raw[b][col_off1];
                    const int8 w0 = as_int8((uint8)(nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 0][col_off1], e8),
                                                    nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 1][col_off1], e8)));
                    const int8 w1 = as_int8((uint8)(nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 2][col_off1], e8),
                                                    nc_e2m1_u32_to_bf16x8_fast(W_raw[wb + 3][col_off1], e8)));
                    c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c01);
                    c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c01);
                    if (has_m1) {
                        c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c11);
                        c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c11);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (has_m0 && col0 < N_lat) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_base + r < np) y_out[(size_t)pair_mk[p0 + m_base + r] * (size_t)N_lat + (size_t)col0] = nc_f2bf(c00[r]);
            if (has_m1 && m_base + 8 + r < np) y_out[(size_t)pair_mk[p0 + m_base + 8 + r] * (size_t)N_lat + (size_t)col0] = nc_f2bf(c10[r]);
        }
    }
    if (has_m0 && col1 < N_lat) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m_base + r < np) y_out[(size_t)pair_mk[p0 + m_base + r] * (size_t)N_lat + (size_t)col1] = nc_f2bf(c01[r]);
            if (has_m1 && m_base + 8 + r < np) y_out[(size_t)pair_mk[p0 + m_base + 8 + r] * (size_t)N_lat + (size_t)col1] = nc_f2bf(c11[r]);
        }
    }
}
#endif

// Weighted reduce over top_k routed latent outputs -> FP32 [M, N_lat] (for optional EP-2 all-reduce),
// or fused reduce + latent RMSNorm -> BF16 [M, N_lat] when do_norm != 0 (EP-1 fast path!).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_moe_latent_reduce_rmsnorm_bf16(
    global const ushort* restrict y_k,      // [M * top_k, N_lat] BF16
    global const float*  restrict topk_w,   // [M, top_k]
    global const int*    restrict topk_ids, // [M, top_k]
    global const ushort* restrict norm_w,   // [N_lat] BF16
    global float*        restrict out_f32,  // [M, N_lat] FP32 (written when do_norm==0)
    global ushort*       restrict out_bf16, // [M, N_lat] BF16 (written when do_norm!=0)
    const int top_k, const int N_lat, const float eps,
    const int ep_rank, const int ep_size, const int do_norm
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);

    float sum2 = 0.0f;
    for (int d = tid; d < N_lat; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int e = topk_ids[(long)m * top_k + k];
            if (e >= 0 && (e % ep_size) == ep_rank) {
                acc += topk_w[(long)m * top_k + k] * nc_bf2f(y_k[((long)m * top_k + k) * N_lat + d]);
            }
        }
        if (!do_norm) {
            out_f32[(long)m * N_lat + d] = acc;
        } else {
            float ab = nc_bfr(acc);
            out_bf16[(long)m * N_lat + d] = nc_f2bf(ab);
            sum2 += ab * ab;
        }
    }
    if (!do_norm) return;

    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)N_lat + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int d = tid; d < N_lat; d += 256) {
        float v = nc_bf2f(out_bf16[(long)m * N_lat + d]);
        out_bf16[(long)m * N_lat + d] = nc_f2bf(v * inv * nc_bf2f(norm_w[d]));
    }
}

// EP-2 latent add + RMSNorm: sums local_f32 + peer_f32, applies latent RMSNorm -> BF16 [M, N_lat].
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_ep2_latent_sum_rmsnorm_bf16(
    global const float*  restrict local_f32,
    global const float*  restrict peer_f32,
    global const ushort* restrict norm_w,
    global ushort*       restrict out_bf16,
    const int N_lat, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    float sum2 = 0.0f;
    for (int d = tid; d < N_lat; d += 256) {
        float ab = nc_bfr(local_f32[(long)m * N_lat + d] + peer_f32[(long)m * N_lat + d]);
        out_bf16[(long)m * N_lat + d] = nc_f2bf(ab);
        sum2 += ab * ab;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (tid < 16) ? sg_red[tid] : 0.0f;
    if (tid < 16) total = sub_group_reduce_add(total);
    if (tid == 0) sg_red[0] = rsqrt(total / (float)N_lat + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];

    for (int d = tid; d < N_lat; d += 256) {
        float v = nc_bf2f(out_bf16[(long)m * N_lat + d]);
        out_bf16[(long)m * N_lat + d] = nc_f2bf(v * inv * nc_bf2f(norm_w[d]));
    }
}

// ------------------------------------------------------------------------------------------------------------
// 5. DSA Sparse MQA (head_dim=256, n_kv_heads=1, NoPE) + 528B FP8 KV Cache + FP8 Lightning Indexer
// ------------------------------------------------------------------------------------------------------------

// Store M tokens of K[M,256] and V[M,256] into 528-byte FP8 rows:
//   [K_fp8(256B) | V_fp8(256B) | 4 x FP32 pow2_ceil scales (1 per 128 elems)]
// Grid: (M, 4, 1), Local: (128, 1, 1)  [group_id(1) = 0:K0, 1:K1, 2:V0, 3:V1]
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_kv_store_fp8(
    global const ushort* restrict k_bf16,    // [M, k_stride] (K at col k_off)
    global const ushort* restrict v_bf16,    // [M, v_stride] (V at col v_off)
    global uchar*        restrict kv_cache,  // [max_seq, 528]
    const int start_pos, const int k_stride, const int k_off, const int v_stride, const int v_off
) {
    const int m = (int)get_group_id(0);
    const int grp = (int)get_group_id(1); // 0..3
    const int tid = (int)get_local_id(0); // 0..127
    const int is_v = grp >> 1;
    const int half_idx = grp & 1;

    global const ushort* src = is_v ? (v_bf16 + (long)m * v_stride + v_off + half_idx * 128)
                                    : (k_bf16 + (long)m * k_stride + k_off + half_idx * 128);
    float x = nc_bf2f(src[tid]);
    float ax = fabs(x);
    local float sg_max[8];
    float sm = sub_group_reduce_max(ax);
    if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmax(amax, sg_max[i]);
    float scale = nc_pow2_ceil(amax * (1.0f / 448.0f));
    float inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    global uchar* row = kv_cache + (long)(start_pos + m) * 528L;
    row[grp * 128 + tid] = nc_f_to_e4m3(x * inv);
    if (tid == 0) {
        global float* scales = (global float*)(row + 512);
        scales[grp] = scale;
    }
}

// Store M tokens of K[M,256] and V[M,256] into BF16 rows [max_seq, 512] (for MTP).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_kv_store_bf16(
    global const ushort* restrict k_bf16,
    global const ushort* restrict v_bf16,
    global ushort*       restrict kv_cache, // [max_seq, 512]
    const int start_pos, const int k_stride, const int k_off, const int v_stride, const int v_off
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    global ushort* row = kv_cache + (long)(start_pos + m) * 512L;
    row[tid]       = k_bf16[(long)m * k_stride + k_off + tid];
    row[256 + tid] = v_bf16[(long)m * v_stride + v_off + tid];
}

// Fused DSA Indexer K LayerNorm(128) + FP8 quantize + store into [max_seq, 128] + [max_seq] scales.
// Grid: (M, 1, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_k_store_fp8(
    global const ushort* restrict k_raw,    // [M, k_stride] BF16 (K at col 0..127)
    global const ushort* restrict ln_w,     // [128]
    global const ushort* restrict ln_b,     // [128]
    global uchar*        restrict k_fp8,    // [max_seq, 128]
    global float*        restrict k_scale,  // [max_seq]
    const int start_pos, const int k_stride, const float eps
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    float x = nc_bf2f(k_raw[(long)m * k_stride + tid]);

    local float sg_red[8];
    float s1 = sub_group_reduce_add(x);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = s1;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mean += sg_red[i];
    mean *= 0.0078125f; // / 128

    float diff = x - mean;
    float s2 = sub_group_reduce_add(diff * diff);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) var += sg_red[i];
    float rstd = rsqrt(var * 0.0078125f + eps);

    float normed = nc_bfr(diff * rstd * nc_bf2f(ln_w[tid]) + nc_bf2f(ln_b[tid]));
    float sm = sub_group_reduce_max(fabs(normed));
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = 1e-10f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmax(amax, sg_red[i]);
    float scale = nc_pow2_ceil(amax * (1.0f / 448.0f));
    float inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    k_fp8[(long)(start_pos + m) * 128 + tid] = nc_f_to_e4m3(normed * inv);
    if (tid == 0) k_scale[start_pos + m] = scale;
}

// Quantize DSA Indexer Q[M, n_idx_heads, 128] -> FP8 + fold q_scale * weights_scale into w_scaled[M, n_idx_heads].
// Grid: (M, n_idx_heads, 1), Local: (128, 1, 1)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_q_quant_fp8(
    global const ushort* restrict q_bf16,    // [M, n_idx_heads, 128]
    global const ushort* restrict w_bf16,    // [M, w_stride] (weights at col w_off)
    global uchar*        restrict q_fp8,     // [M, n_idx_heads, 128]
    global float*        restrict w_scaled,  // [M, n_idx_heads]
    const int n_idx_heads, const int w_stride, const int w_off, const float weights_scale
) {
    const int m = (int)get_group_id(0);
    const int h = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    const long q_off = ((long)m * n_idx_heads + h) * 128L + tid;
    float x = nc_bf2f(q_bf16[q_off]);

    local float sg_max[8];
    float sm = sub_group_reduce_max(fabs(x));
    if (get_sub_group_local_id() == 0) sg_max[get_sub_group_id()] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = 1e-10f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmax(amax, sg_max[i]);
    float scale = nc_pow2_ceil(amax * (1.0f / 448.0f));
    float inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    q_fp8[q_off] = nc_f_to_e4m3(x * inv);
    if (tid == 0) {
        w_scaled[(long)m * n_idx_heads + h] = nc_bf2f(w_bf16[(long)m * w_stride + w_off + h]) * scale * weights_scale;
    }
}

// Register-hoisted 16-key/SG DSA Indexer causal score computation:
//   scores[m, s] = k_scale[s] * sum_{h=0..H-1} w_scaled[m, h] * ReLU(dot(q_fp8[m, h], k_fp8[s]))
// Hoists all 4 query heads (Nano & Flash) into registers ONCE per 16 keys -> eliminates 16x redundant Q reads!
// Grid: (ceil(seq_len / 128), M, 1), Local: (128, 1, 1) [8 subgroups x 16 keys = 128 keys/WG]
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_idx_score_fp8(
    global const uchar* restrict q_fp8,     // [M, n_idx_heads, 128]
    global const float* restrict w_scaled,  // [M, n_idx_heads]
    global const uchar* restrict k_fp8,     // [max_seq, 128]
    global const float* restrict k_scale,   // [max_seq]
    global float*       restrict scores,    // [M, seq_len]
    const int start_pos, const int seq_len, const int n_idx_heads
) {
    const int s0 = ((int)get_group_id(0) * 8 + (int)get_sub_group_id()) * 16;
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (s0 >= seq_len) return;
    const int q_pos = start_pos + m;
    const int s_end = min(seq_len, s0 + 16);
    global float* s_dst = scores + (long)m * seq_len;

    if (s0 > q_pos) {
        const int s = s0 + lane;
        if (s < s_end) s_dst[s] = -INFINITY;
        return;
    }

    if (n_idx_heads == 4) {
        global const uchar* qb = q_fp8 + (long)m * 512L + lane * 8;
        uchar8 qv0 = vload8(0, qb + 0);
        uchar8 qv1 = vload8(0, qb + 128);
        uchar8 qv2 = vload8(0, qb + 256);
        uchar8 qv3 = vload8(0, qb + 384);
        float8 q0 = (float8)(nc_e4m3_raw(qv0.s0), nc_e4m3_raw(qv0.s1), nc_e4m3_raw(qv0.s2), nc_e4m3_raw(qv0.s3),
                             nc_e4m3_raw(qv0.s4), nc_e4m3_raw(qv0.s5), nc_e4m3_raw(qv0.s6), nc_e4m3_raw(qv0.s7));
        float8 q1 = (float8)(nc_e4m3_raw(qv1.s0), nc_e4m3_raw(qv1.s1), nc_e4m3_raw(qv1.s2), nc_e4m3_raw(qv1.s3),
                             nc_e4m3_raw(qv1.s4), nc_e4m3_raw(qv1.s5), nc_e4m3_raw(qv1.s6), nc_e4m3_raw(qv1.s7));
        float8 q2 = (float8)(nc_e4m3_raw(qv2.s0), nc_e4m3_raw(qv2.s1), nc_e4m3_raw(qv2.s2), nc_e4m3_raw(qv2.s3),
                             nc_e4m3_raw(qv2.s4), nc_e4m3_raw(qv2.s5), nc_e4m3_raw(qv2.s6), nc_e4m3_raw(qv2.s7));
        float8 q3 = (float8)(nc_e4m3_raw(qv3.s0), nc_e4m3_raw(qv3.s1), nc_e4m3_raw(qv3.s2), nc_e4m3_raw(qv3.s3),
                             nc_e4m3_raw(qv3.s4), nc_e4m3_raw(qv3.s5), nc_e4m3_raw(qv3.s6), nc_e4m3_raw(qv3.s7));
        global const float* wp = w_scaled + (long)m * 4L;
        const float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];

        for (int s = s0; s < s_end; ++s) {
            if (s > q_pos) {
                if (lane == 0) s_dst[s] = -INFINITY;
                continue;
            }
            uchar8 kv = vload8(0, k_fp8 + (long)s * 128L + lane * 8);
            float8 kf = (float8)(nc_e4m3_raw(kv.s0), nc_e4m3_raw(kv.s1), nc_e4m3_raw(kv.s2), nc_e4m3_raw(kv.s3),
                                 nc_e4m3_raw(kv.s4), nc_e4m3_raw(kv.s5), nc_e4m3_raw(kv.s6), nc_e4m3_raw(kv.s7));
            float d0 = sub_group_reduce_add(q0.s0*kf.s0 + q0.s1*kf.s1 + q0.s2*kf.s2 + q0.s3*kf.s3
                                          + q0.s4*kf.s4 + q0.s5*kf.s5 + q0.s6*kf.s6 + q0.s7*kf.s7);
            float d1 = sub_group_reduce_add(q1.s0*kf.s0 + q1.s1*kf.s1 + q1.s2*kf.s2 + q1.s3*kf.s3
                                          + q1.s4*kf.s4 + q1.s5*kf.s5 + q1.s6*kf.s6 + q1.s7*kf.s7);
            float d2 = sub_group_reduce_add(q2.s0*kf.s0 + q2.s1*kf.s1 + q2.s2*kf.s2 + q2.s3*kf.s3
                                          + q2.s4*kf.s4 + q2.s5*kf.s5 + q2.s6*kf.s6 + q2.s7*kf.s7);
            float d3 = sub_group_reduce_add(q3.s0*kf.s0 + q3.s1*kf.s1 + q3.s2*kf.s2 + q3.s3*kf.s3
                                          + q3.s4*kf.s4 + q3.s5*kf.s5 + q3.s6*kf.s6 + q3.s7*kf.s7);
            if (lane == 0) {
                float total = (d0 > 0.0f ? w0 * d0 : 0.0f) + (d1 > 0.0f ? w1 * d1 : 0.0f)
                            + (d2 > 0.0f ? w2 * d2 : 0.0f) + (d3 > 0.0f ? w3 * d3 : 0.0f);
                s_dst[s] = total * (k_scale[s] * 65536.0f);
            }
        }
        return;
    }

    for (int s = s0; s < s_end; ++s) {
        if (s > q_pos) {
            if (lane == 0) s_dst[s] = -INFINITY;
            continue;
        }
        uchar8 kv = vload8(0, k_fp8 + (long)s * 128L + lane * 8);
        float8 kf = (float8)(nc_e4m3_raw(kv.s0), nc_e4m3_raw(kv.s1), nc_e4m3_raw(kv.s2), nc_e4m3_raw(kv.s3),
                             nc_e4m3_raw(kv.s4), nc_e4m3_raw(kv.s5), nc_e4m3_raw(kv.s6), nc_e4m3_raw(kv.s7));
        float total = 0.0f;
        for (int h = 0; h < n_idx_heads; ++h) {
            uchar8 qv = vload8(0, q_fp8 + ((long)m * n_idx_heads + h) * 128L + lane * 8);
            float d = nc_e4m3_raw(qv.s0) * kf.s0 + nc_e4m3_raw(qv.s1) * kf.s1
                    + nc_e4m3_raw(qv.s2) * kf.s2 + nc_e4m3_raw(qv.s3) * kf.s3
                    + nc_e4m3_raw(qv.s4) * kf.s4 + nc_e4m3_raw(qv.s5) * kf.s5
                    + nc_e4m3_raw(qv.s6) * kf.s6 + nc_e4m3_raw(qv.s7) * kf.s7;
            float hd = sub_group_reduce_add(d);
            if (hd > 0.0f) total += w_scaled[(long)m * n_idx_heads + h] * hd;
        }
        if (lane == 0) s_dst[s] = total * (k_scale[s] * 65536.0f);
    }
}

// Order-preserving float -> uint key (larger float => larger uint).
inline uint nc_ord_key(const float v) {
    const uint u = as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline void nc_rs_pick(local uint* hist, local uint* pick, const uint need) {
    const int lid = (int)get_local_id(0);
    const uint c = hist[255 - lid];
    const uint cum = work_group_scan_inclusive_add(c);
    if (cum >= need && cum - c < need) { pick[0] = (uint)(255 - lid); pick[1] = cum - c; }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Exact 4-level radix-select top-k over causal indexer scores [M, seq_len].
// Writes top-k positions in ascending position order (ties -> lower position), padded with -1.
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_topk_sorted(
    global const float* restrict scores, // [M, seq_len]
    global int*         restrict out_idx,// [M, topk]
    const int start_pos, const int seq_len, const int topk
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int lim = min(seq_len, start_pos + m + 1);
    global const float* sr = scores + (long)m * seq_len;
    global int* orow = out_idx + (long)m * topk;

    if (lim <= topk) {
        for (int i = lid; i < topk; i += 256) orow[i] = (i < lim) ? i : -1;
        return;
    }

    local uint hist[256];
    local uint pick[2];
    local int seg_cnt[2][16];
    local uint key_and, key_or;

    uint prefix = 0u, pmask = 0u, need = (uint)topk;
    int k = 0, all = 0;
    for (int level = 0; level < 4; ++level) {
        const int shift = 24 - 8 * level;
        hist[lid] = 0u;
        if (lid == 0) { key_and = 0xFFFFFFFFu; key_or = 0u; }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint my_and = 0xFFFFFFFFu, my_or = 0u;
        for (int t = lid; t < lim; t += 256) {
            const float v = sr[t];
            if (v > -INFINITY) {
                const uint key = nc_ord_key(v);
                if ((key & pmask) == prefix) {
                    atomic_inc(&hist[(key >> shift) & 255u]);
                    my_and &= key;
                    my_or |= key;
                }
            }
        }
        atomic_and(&key_and, my_and);
        atomic_or(&key_or, my_or);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (level == 0) {
            const int n_fin = work_group_reduce_add((int)hist[lid]);
            k = min(topk, n_fin);
            all = (k == n_fin);
            if (all) break;
            need = (uint)k;
        }
        nc_rs_pick(hist, pick, need);
        prefix |= pick[0] << shift;
        pmask |= 0xFFu << shift;
        need -= pick[1];
        const uint low = shift ? ((1u << shift) - 1u) : 0u;
        const int done = ((key_and ^ key_or) & low) == 0u;
        if (done) prefix |= key_and & low;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (done) break;
    }

    const uint thr = prefix;
    const int tie_take = all ? 0 : (int)need;
    const int seg = (((lim + 15) >> 4) + 15) & ~15;
    const int t_beg = min(lim, sg * seg), t_end = min(lim, t_beg + seg);
    int n_gt = 0, n_tie = 0;
    for (int t = t_beg + lane; t < t_end; t += NC_SG) {
        const float v = sr[t];
        if (v > -INFINITY) {
            const uint key = nc_ord_key(v);
            n_gt += (all || key > thr);
            n_tie += (!all && key == thr);
        }
    }
    n_gt = sub_group_reduce_add(n_gt);
    n_tie = sub_group_reduce_add(n_tie);
    if (lane == 0) { seg_cnt[0][sg] = n_gt; seg_cnt[1][sg] = n_tie; }
    barrier(CLK_LOCAL_MEM_FENCE);
    int gt_base = 0, tie_base = 0;
    for (int i = 0; i < sg; ++i) { gt_base += seg_cnt[0][i]; tie_base += seg_cnt[1][i]; }
    int written = gt_base + min(tie_base, tie_take);
    for (int t0 = t_beg; t0 < t_end; t0 += NC_SG) {
        const int t = t0 + lane;
        int is_gt = 0, is_tie = 0;
        if (t < t_end) {
            const float v = sr[t];
            if (v > -INFINITY) {
                const uint key = nc_ord_key(v);
                is_gt = (all || key > thr);
                is_tie = (!all && key == thr);
            }
        }
        const int tie_rank = tie_base + sub_group_scan_exclusive_add(is_tie);
        const int take = is_gt || (is_tie && tie_rank < tie_take);
        const int slot = written + sub_group_scan_exclusive_add(take);
        if (take) orow[slot] = t;
        written += sub_group_reduce_add(take);
        tie_base += sub_group_reduce_add(is_tie);
    }
    for (int i = k + lid; i < topk; i += 256) orow[i] = -1;
}

// Zero-barrier Subgroup DSA Sparse/Dense MQA Attention (head_dim=256, n_kv_heads=1, FP8 528B KV rows).
// 1 subgroup (16 lanes) owns 1 head (16 D-elements/lane = 4 x uint4/uchar4); 4 subgroups = 4 heads/WG!
// ZERO workgroup barriers inside the key loop -> 10x+ faster at 2048 sparse keys!
// Grid: (ceil(n_heads / 4), M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_fp8_bf16(
    global const ushort* restrict q_bf16,    // [M, q_stride] BF16 (head h at h*256)
    global const uchar*  restrict kv_cache,  // [max_seq, 528]
    global const int*    restrict topk_idx,  // [M, topk] (unused when is_sparse==0)
    global ushort*       restrict out_bf16,  // [M, n_heads * 256]
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale
) {
    const int h = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id(); // 0..15 -> 16 D-cols: d = lane*16 .. lane*16+15
    if (h >= n_heads) return;
    const int d0 = lane * 16;
    const int grp = lane >> 3; // 0 for d<128 (lanes 0..7), 1 for d>=128 (lanes 8..15)

    global const uint4* qp = (global const uint4*)(q_bf16 + (long)m * q_stride + (long)h * 256L + d0);
    ushort8 qb0 = as_ushort8(qp[0]);
    ushort8 qb1 = as_ushort8(qp[1]);
    float8 q0 = (float8)(nc_bf2f(qb0.s0), nc_bf2f(qb0.s1), nc_bf2f(qb0.s2), nc_bf2f(qb0.s3),
                         nc_bf2f(qb0.s4), nc_bf2f(qb0.s5), nc_bf2f(qb0.s6), nc_bf2f(qb0.s7)) * scale;
    float8 q1 = (float8)(nc_bf2f(qb1.s0), nc_bf2f(qb1.s1), nc_bf2f(qb1.s2), nc_bf2f(qb1.s3),
                         nc_bf2f(qb1.s4), nc_bf2f(qb1.s5), nc_bf2f(qb1.s6), nc_bf2f(qb1.s7)) * scale;

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    float emax = -INFINITY;
    float esum = 0.0f;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int i = 0; i < n_steps; ++i) {
        int pos = is_sparse ? topk_idx[(long)m * topk + i] : i;
        if (pos < 0) continue;
        global const uchar* row = kv_cache + (long)pos * 528L;
        global const float* scales = (global const float*)(row + 512);
        float ksc = scales[grp] * 256.0f;
        uint4 kq = *(global const uint4*)(row + d0);
        float dot = (q0.s0*nc_e4m3_raw(kq.x & 255u)        + q0.s1*nc_e4m3_raw((kq.x >> 8) & 255u)
                   + q0.s2*nc_e4m3_raw((kq.x >> 16) & 255u)+ q0.s3*nc_e4m3_raw((kq.x >> 24) & 255u)
                   + q0.s4*nc_e4m3_raw(kq.y & 255u)        + q0.s5*nc_e4m3_raw((kq.y >> 8) & 255u)
                   + q0.s6*nc_e4m3_raw((kq.y >> 16) & 255u)+ q0.s7*nc_e4m3_raw((kq.y >> 24) & 255u)
                   + q1.s0*nc_e4m3_raw(kq.z & 255u)        + q1.s1*nc_e4m3_raw((kq.z >> 8) & 255u)
                   + q1.s2*nc_e4m3_raw((kq.z >> 16) & 255u)+ q1.s3*nc_e4m3_raw((kq.z >> 24) & 255u)
                   + q1.s4*nc_e4m3_raw(kq.w & 255u)        + q1.s5*nc_e4m3_raw((kq.w >> 8) & 255u)
                   + q1.s6*nc_e4m3_raw((kq.w >> 16) & 255u)+ q1.s7*nc_e4m3_raw((kq.w >> 24) & 255u)) * ksc;
        float score = sub_group_reduce_add(dot);

        float nmax = fmax(emax, score);
        float corr = (emax == -INFINITY) ? 0.0f : exp(emax - nmax);
        float p = exp(score - nmax);
        esum = esum * corr + p;
        emax = nmax;

        float vsc = scales[2 + grp] * (p * 256.0f);
        uint4 vq = *(global const uint4*)(row + 256 + d0);
        float8 vf0 = (float8)(nc_e4m3_raw(vq.x & 255u),        nc_e4m3_raw((vq.x >> 8) & 255u),
                              nc_e4m3_raw((vq.x >> 16) & 255u),nc_e4m3_raw((vq.x >> 24) & 255u),
                              nc_e4m3_raw(vq.y & 255u),        nc_e4m3_raw((vq.y >> 8) & 255u),
                              nc_e4m3_raw((vq.y >> 16) & 255u),nc_e4m3_raw((vq.y >> 24) & 255u));
        float8 vf1 = (float8)(nc_e4m3_raw(vq.z & 255u),        nc_e4m3_raw((vq.z >> 8) & 255u),
                              nc_e4m3_raw((vq.z >> 16) & 255u),nc_e4m3_raw((vq.z >> 24) & 255u),
                              nc_e4m3_raw(vq.w & 255u),        nc_e4m3_raw((vq.w >> 8) & 255u),
                              nc_e4m3_raw((vq.w >> 16) & 255u),nc_e4m3_raw((vq.w >> 24) & 255u));
        a0 = a0 * corr + vf0 * vsc;
        a1 = a1 * corr + vf1 * vsc;
    }

    float inv = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
    a0 *= inv; a1 *= inv;
    global ushort* dst = out_bf16 + (long)m * (n_heads * 256L) + (long)h * 256L + d0;
    dst[0]=nc_f2bf(a0.s0); dst[1]=nc_f2bf(a0.s1); dst[2]=nc_f2bf(a0.s2); dst[3]=nc_f2bf(a0.s3);
    dst[4]=nc_f2bf(a0.s4); dst[5]=nc_f2bf(a0.s5); dst[6]=nc_f2bf(a0.s6); dst[7]=nc_f2bf(a0.s7);
    dst[8]=nc_f2bf(a1.s0); dst[9]=nc_f2bf(a1.s1); dst[10]=nc_f2bf(a1.s2); dst[11]=nc_f2bf(a1.s3);
    dst[12]=nc_f2bf(a1.s4); dst[13]=nc_f2bf(a1.s5); dst[14]=nc_f2bf(a1.s6); dst[15]=nc_f2bf(a1.s7);
}

// Zero-barrier Subgroup MQA Attention for MTP's BF16 KV cache ([max_seq, 512] BF16).
// Grid: (ceil(n_heads / 4), M, 1), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_bf16_bf16(
    global const ushort* restrict q_bf16,
    global const ushort* restrict kv_cache, // [max_seq, 512] BF16
    global const int*    restrict topk_idx,
    global ushort*       restrict out_bf16,
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale
) {
    const int h = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (h >= n_heads) return;
    const int d0 = lane * 16;

    global const uint4* qp = (global const uint4*)(q_bf16 + (long)m * q_stride + (long)h * 256L + d0);
    ushort8 qb0 = as_ushort8(qp[0]);
    ushort8 qb1 = as_ushort8(qp[1]);
    float8 q0 = (float8)(nc_bf2f(qb0.s0), nc_bf2f(qb0.s1), nc_bf2f(qb0.s2), nc_bf2f(qb0.s3),
                         nc_bf2f(qb0.s4), nc_bf2f(qb0.s5), nc_bf2f(qb0.s6), nc_bf2f(qb0.s7)) * scale;
    float8 q1 = (float8)(nc_bf2f(qb1.s0), nc_bf2f(qb1.s1), nc_bf2f(qb1.s2), nc_bf2f(qb1.s3),
                         nc_bf2f(qb1.s4), nc_bf2f(qb1.s5), nc_bf2f(qb1.s6), nc_bf2f(qb1.s7)) * scale;

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    float emax = -INFINITY;
    float esum = 0.0f;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int i = 0; i < n_steps; ++i) {
        int pos = is_sparse ? topk_idx[(long)m * topk + i] : i;
        if (pos < 0) continue;
        global const ushort* row = kv_cache + (long)pos * 512L;
        global const uint4* kp = (global const uint4*)(row + d0);
        ushort8 k0 = as_ushort8(kp[0]);
        ushort8 k1 = as_ushort8(kp[1]);
        float dot = q0.s0*nc_bf2f(k0.s0) + q0.s1*nc_bf2f(k0.s1) + q0.s2*nc_bf2f(k0.s2) + q0.s3*nc_bf2f(k0.s3)
                  + q0.s4*nc_bf2f(k0.s4) + q0.s5*nc_bf2f(k0.s5) + q0.s6*nc_bf2f(k0.s6) + q0.s7*nc_bf2f(k0.s7)
                  + q1.s0*nc_bf2f(k1.s0) + q1.s1*nc_bf2f(k1.s1) + q1.s2*nc_bf2f(k1.s2) + q1.s3*nc_bf2f(k1.s3)
                  + q1.s4*nc_bf2f(k1.s4) + q1.s5*nc_bf2f(k1.s5) + q1.s6*nc_bf2f(k1.s6) + q1.s7*nc_bf2f(k1.s7);
        float score = sub_group_reduce_add(dot);

        float nmax = fmax(emax, score);
        float corr = (emax == -INFINITY) ? 0.0f : exp(emax - nmax);
        float p = exp(score - nmax);
        esum = esum * corr + p;
        emax = nmax;

        global const uint4* vp = (global const uint4*)(row + 256 + d0);
        ushort8 v0 = as_ushort8(vp[0]);
        ushort8 v1 = as_ushort8(vp[1]);
        a0 = a0 * corr + (float8)(nc_bf2f(v0.s0), nc_bf2f(v0.s1), nc_bf2f(v0.s2), nc_bf2f(v0.s3),
                                  nc_bf2f(v0.s4), nc_bf2f(v0.s5), nc_bf2f(v0.s6), nc_bf2f(v0.s7)) * p;
        a1 = a1 * corr + (float8)(nc_bf2f(v1.s0), nc_bf2f(v1.s1), nc_bf2f(v1.s2), nc_bf2f(v1.s3),
                                  nc_bf2f(v1.s4), nc_bf2f(v1.s5), nc_bf2f(v1.s6), nc_bf2f(v1.s7)) * p;
    }

    float inv = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
    a0 *= inv; a1 *= inv;
    global ushort* dst = out_bf16 + (long)m * (n_heads * 256L) + (long)h * 256L + d0;
    dst[0]=nc_f2bf(a0.s0); dst[1]=nc_f2bf(a0.s1); dst[2]=nc_f2bf(a0.s2); dst[3]=nc_f2bf(a0.s3);
    dst[4]=nc_f2bf(a0.s4); dst[5]=nc_f2bf(a0.s5); dst[6]=nc_f2bf(a0.s6); dst[7]=nc_f2bf(a0.s7);
    dst[8]=nc_f2bf(a1.s0); dst[9]=nc_f2bf(a1.s1); dst[10]=nc_f2bf(a1.s2); dst[11]=nc_f2bf(a1.s3);
    dst[12]=nc_f2bf(a1.s4); dst[13]=nc_f2bf(a1.s5); dst[14]=nc_f2bf(a1.s6); dst[15]=nc_f2bf(a1.s7);
}

// Split-K FlashDecoding for DSA FP8 MQA Attention (fixed 64-key chunks -> 100% M-invariant ndiff=0, 15-30x faster at 2K..1M!).
// Saturates all 32 Xe-cores on Arc Pro B70 for M=1..8 decode/verify instead of starving at 4 WGs!
// Grid: (ceil(n_heads / 4), M, n_splits), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_fp8_splitk(
    global const ushort* restrict q_bf16,
    global const uchar*  restrict kv_cache,
    global const int*    restrict topk_idx,
    global float*        restrict part_max,  // [M, n_heads, n_splits]
    global float*        restrict part_sum,  // [M, n_heads, n_splits]
    global float*        restrict part_out,  // [M, n_heads, n_splits, 256]
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale, const int n_splits
) {
    const int h = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int s = (int)get_group_id(2);
    const int lane = (int)get_sub_group_local_id();
    if (h >= n_heads) return;

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    const int i0 = s * 64;
    const int i1 = min(n_steps, i0 + 64);
    const long slot = ((long)m * n_heads + h) * n_splits + s;
    const int d0 = lane * 16;

    if (i0 >= i1) {
        if (lane == 0) { part_max[slot] = -INFINITY; part_sum[slot] = 0.0f; }
        return;
    }

    const int grp = lane >> 3;
    global const uint4* qp = (global const uint4*)(q_bf16 + (long)m * q_stride + (long)h * 256L + d0);
    ushort8 qb0 = as_ushort8(qp[0]);
    ushort8 qb1 = as_ushort8(qp[1]);
    float8 q0 = (float8)(nc_bf2f(qb0.s0), nc_bf2f(qb0.s1), nc_bf2f(qb0.s2), nc_bf2f(qb0.s3),
                         nc_bf2f(qb0.s4), nc_bf2f(qb0.s5), nc_bf2f(qb0.s6), nc_bf2f(qb0.s7)) * scale;
    float8 q1 = (float8)(nc_bf2f(qb1.s0), nc_bf2f(qb1.s1), nc_bf2f(qb1.s2), nc_bf2f(qb1.s3),
                         nc_bf2f(qb1.s4), nc_bf2f(qb1.s5), nc_bf2f(qb1.s6), nc_bf2f(qb1.s7)) * scale;

    float emax = -INFINITY;
    float esum = 0.0f;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int i = i0; i < i1; ++i) {
        int pos = is_sparse ? topk_idx[(long)m * topk + i] : i;
        if (pos < 0) continue;
        global const uchar* row = kv_cache + (long)pos * 528L;
        global const float* scales = (global const float*)(row + 512);
        float ksc = scales[grp] * 256.0f;
        uint4 kq = *(global const uint4*)(row + d0);
        float dot = (q0.s0*nc_e4m3_raw(kq.x & 255u)        + q0.s1*nc_e4m3_raw((kq.x >> 8) & 255u)
                   + q0.s2*nc_e4m3_raw((kq.x >> 16) & 255u)+ q0.s3*nc_e4m3_raw((kq.x >> 24) & 255u)
                   + q0.s4*nc_e4m3_raw(kq.y & 255u)        + q0.s5*nc_e4m3_raw((kq.y >> 8) & 255u)
                   + q0.s6*nc_e4m3_raw((kq.y >> 16) & 255u)+ q0.s7*nc_e4m3_raw((kq.y >> 24) & 255u)
                   + q1.s0*nc_e4m3_raw(kq.z & 255u)        + q1.s1*nc_e4m3_raw((kq.z >> 8) & 255u)
                   + q1.s2*nc_e4m3_raw((kq.z >> 16) & 255u)+ q1.s3*nc_e4m3_raw((kq.z >> 24) & 255u)
                   + q1.s4*nc_e4m3_raw(kq.w & 255u)        + q1.s5*nc_e4m3_raw((kq.w >> 8) & 255u)
                   + q1.s6*nc_e4m3_raw((kq.w >> 16) & 255u)+ q1.s7*nc_e4m3_raw((kq.w >> 24) & 255u)) * ksc;
        float score = sub_group_reduce_add(dot);

        float nmax = fmax(emax, score);
        float corr = (emax == -INFINITY) ? 0.0f : exp(emax - nmax);
        float p = exp(score - nmax);
        esum = esum * corr + p;
        emax = nmax;

        float vsc = scales[2 + grp] * (p * 256.0f);
        uint4 vq = *(global const uint4*)(row + 256 + d0);
        float8 vf0 = (float8)(nc_e4m3_raw(vq.x & 255u),        nc_e4m3_raw((vq.x >> 8) & 255u),
                              nc_e4m3_raw((vq.x >> 16) & 255u),nc_e4m3_raw((vq.x >> 24) & 255u),
                              nc_e4m3_raw(vq.y & 255u),        nc_e4m3_raw((vq.y >> 8) & 255u),
                              nc_e4m3_raw((vq.y >> 16) & 255u),nc_e4m3_raw((vq.y >> 24) & 255u));
        float8 vf1 = (float8)(nc_e4m3_raw(vq.z & 255u),        nc_e4m3_raw((vq.z >> 8) & 255u),
                              nc_e4m3_raw((vq.z >> 16) & 255u),nc_e4m3_raw((vq.z >> 24) & 255u),
                              nc_e4m3_raw(vq.w & 255u),        nc_e4m3_raw((vq.w >> 8) & 255u),
                              nc_e4m3_raw((vq.w >> 16) & 255u),nc_e4m3_raw((vq.w >> 24) & 255u));
        a0 = a0 * corr + vf0 * vsc;
        a1 = a1 * corr + vf1 * vsc;
    }

    if (lane == 0) { part_max[slot] = emax; part_sum[slot] = esum; }
    global float* dst = part_out + slot * 256L + d0;
    vstore8(a0, 0, dst);
    vstore8(a1, 0, dst + 8);
}

// Split-K FlashDecoding for MTP BF16 MQA Attention (fixed 64-key chunks -> 100% M-invariant ndiff=0!).
// Grid: (ceil(n_heads / 4), M, n_splits), Local: (64, 1, 1)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_bf16_splitk(
    global const ushort* restrict q_bf16,
    global const ushort* restrict kv_cache,
    global const int*    restrict topk_idx,
    global float*        restrict part_max,
    global float*        restrict part_sum,
    global float*        restrict part_out,
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale, const int n_splits
) {
    const int h = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m = (int)get_group_id(1);
    const int s = (int)get_group_id(2);
    const int lane = (int)get_sub_group_local_id();
    if (h >= n_heads) return;

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    const int i0 = s * 64;
    const int i1 = min(n_steps, i0 + 64);
    const long slot = ((long)m * n_heads + h) * n_splits + s;
    const int d0 = lane * 16;

    if (i0 >= i1) {
        if (lane == 0) { part_max[slot] = -INFINITY; part_sum[slot] = 0.0f; }
        return;
    }

    global const uint4* qp = (global const uint4*)(q_bf16 + (long)m * q_stride + (long)h * 256L + d0);
    ushort8 qb0 = as_ushort8(qp[0]);
    ushort8 qb1 = as_ushort8(qp[1]);
    float8 q0 = (float8)(nc_bf2f(qb0.s0), nc_bf2f(qb0.s1), nc_bf2f(qb0.s2), nc_bf2f(qb0.s3),
                         nc_bf2f(qb0.s4), nc_bf2f(qb0.s5), nc_bf2f(qb0.s6), nc_bf2f(qb0.s7)) * scale;
    float8 q1 = (float8)(nc_bf2f(qb1.s0), nc_bf2f(qb1.s1), nc_bf2f(qb1.s2), nc_bf2f(qb1.s3),
                         nc_bf2f(qb1.s4), nc_bf2f(qb1.s5), nc_bf2f(qb1.s6), nc_bf2f(qb1.s7)) * scale;

    float emax = -INFINITY;
    float esum = 0.0f;
    float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f);

    for (int i = i0; i < i1; ++i) {
        int pos = is_sparse ? topk_idx[(long)m * topk + i] : i;
        if (pos < 0) continue;
        global const ushort* row = kv_cache + (long)pos * 512L;
        global const uint4* kp = (global const uint4*)(row + d0);
        ushort8 k0 = as_ushort8(kp[0]);
        ushort8 k1 = as_ushort8(kp[1]);
        float dot = q0.s0*nc_bf2f(k0.s0) + q0.s1*nc_bf2f(k0.s1) + q0.s2*nc_bf2f(k0.s2) + q0.s3*nc_bf2f(k0.s3)
                  + q0.s4*nc_bf2f(k0.s4) + q0.s5*nc_bf2f(k0.s5) + q0.s6*nc_bf2f(k0.s6) + q0.s7*nc_bf2f(k0.s7)
                  + q1.s0*nc_bf2f(k1.s0) + q1.s1*nc_bf2f(k1.s1) + q1.s2*nc_bf2f(k1.s2) + q1.s3*nc_bf2f(k1.s3)
                  + q1.s4*nc_bf2f(k1.s4) + q1.s5*nc_bf2f(k1.s5) + q1.s6*nc_bf2f(k1.s6) + q1.s7*nc_bf2f(k1.s7);
        float score = sub_group_reduce_add(dot);

        float nmax = fmax(emax, score);
        float corr = (emax == -INFINITY) ? 0.0f : exp(emax - nmax);
        float p = exp(score - nmax);
        esum = esum * corr + p;
        emax = nmax;

        global const uint4* vp = (global const uint4*)(row + 256 + d0);
        ushort8 v0 = as_ushort8(vp[0]);
        ushort8 v1 = as_ushort8(vp[1]);
        a0 = a0 * corr + (float8)(nc_bf2f(v0.s0), nc_bf2f(v0.s1), nc_bf2f(v0.s2), nc_bf2f(v0.s3),
                                  nc_bf2f(v0.s4), nc_bf2f(v0.s5), nc_bf2f(v0.s6), nc_bf2f(v0.s7)) * p;
        a1 = a1 * corr + (float8)(nc_bf2f(v1.s0), nc_bf2f(v1.s1), nc_bf2f(v1.s2), nc_bf2f(v1.s3),
                                  nc_bf2f(v1.s4), nc_bf2f(v1.s5), nc_bf2f(v1.s6), nc_bf2f(v1.s7)) * p;
    }

    if (lane == 0) { part_max[slot] = emax; part_sum[slot] = esum; }
    global float* dst = part_out + slot * 256L + d0;
    vstore8(a0, 0, dst);
    vstore8(a1, 0, dst + 8);
}

// Deterministic Split-K FlashDecoding reduction across n_splits -> BF16 [M, n_heads * 256].
// Grid: (n_heads, M, 1), Local: (64, 1, 1)  [64 threads x 4 D-cols = 256]
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_splitk_reduce(
    global const float* restrict part_max,
    global const float* restrict part_sum,
    global const float* restrict part_out,
    global ushort*      restrict out_bf16,
    const int n_heads, const int n_splits
) {
    const int h = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int tid = (int)get_local_id(0); // 0..63 -> d = tid*4 .. tid*4+3
    const long base = ((long)m * n_heads + h) * n_splits;

    float gmax = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        float pm = part_max[base + s];
        if (pm > gmax) gmax = pm;
    }
    float gsum = 0.0f;
    float4 acc = (float4)(0.0f);
    const int d0 = tid * 4;
    for (int s = 0; s < n_splits; ++s) {
        float ps = part_sum[base + s];
        if (ps == 0.0f) continue;
        float w = exp(part_max[base + s] - gmax);
        gsum += ps * w;
        float4 po = vload4(0, part_out + (base + s) * 256L + d0);
        acc = fma(po, (float4)(w), acc);
    }
    float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    acc *= inv;
    global ushort* dst = out_bf16 + ((long)m * n_heads + h) * 256L + d0;
    dst[0] = nc_f2bf(acc.s0);
    dst[1] = nc_f2bf(acc.s1);
    dst[2] = nc_f2bf(acc.s2);
    dst[3] = nc_f2bf(acc.s3);
}

// ------------------------------------------------------------------------------------------------------------
// 6. Elementwise add + 2-stage Vocab Argmax (tie-break lowest token id)
// ------------------------------------------------------------------------------------------------------------

// out[i] = bf16(a[i] + b[i])
// Grid: (ceil(total/256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_add_bf16(
    global const ushort* restrict a,
    global const ushort* restrict b,
    global ushort*       restrict out,
    const long total
) {
    long idx = (long)get_global_id(0);
    if (idx >= total) return;
    out[idx] = nc_f2bf(nc_bf2f(a[idx]) + nc_bf2f(b[idx]));
}

// Fast 2-stage argmax over FP32 logits [M, V]
// Stage 1: Grid: (num_wg, M, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_argmax_f32_s1(
    global const float* restrict logits,
    global float*       restrict wg_val,
    global int*         restrict wg_idx,
    const int V, const int num_wg
) {
    const int wg = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    global const float* row = logits + (long)m * V;

    float bv = -INFINITY;
    int bi = 0;
    for (int i = wg * 256 + tid; i < V; i += num_wg * 256) {
        float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    local float sv[256];
    local int si[256];
    sv[tid] = bv;
    si[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            int oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        wg_val[(long)m * num_wg + wg] = sv[0];
        wg_idx[(long)m * num_wg + wg] = si[0];
    }
}

// Stage 2: Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_argmax_f32_s2(
    global const float* restrict wg_val,
    global const int*   restrict wg_idx,
    global int*         restrict out_tok,
    const int num_wg
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    float bv = -INFINITY;
    int bi = 0;
    for (int i = tid; i < num_wg; i += 256) {
        float v = wg_val[(long)m * num_wg + i];
        int idx = wg_idx[(long)m * num_wg + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    local float sv[256];
    local int si[256];
    sv[tid] = bv;
    si[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            int oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) out_tok[m] = si[0];
}

// Stage 2 with max value output (for --tp 2 sharded vocab lm_head).
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_argmax_f32_s2_val(
    global const float* restrict wg_val,
    global const int*   restrict wg_idx,
    global int*         restrict out_tok,
    global float*       restrict out_val,
    const int num_wg
) {
    const int m = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    float bv = -INFINITY;
    int bi = 0;
    for (int i = tid; i < num_wg; i += 256) {
        float v = wg_val[(long)m * num_wg + i];
        int idx = wg_idx[(long)m * num_wg + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    local float sv[256];
    local int si[256];
    sv[tid] = bv;
    si[tid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            int oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        out_tok[m] = si[0];
        out_val[m] = sv[0];
    }
}

#ifndef NC_DECODE128_ONLY
// 256-GRF XMX DPAS MQA FlashAttention for FP8 528B KV cache during prefill (M > 8, n_heads % 8 == 0).
// 2 subgroups (32 threads) split D=256 (sg0: d=0..127, sg1: d=128..255) over 8 Q-heads x 16 keys/tile:
//   * Q@K^T via 8x16x16 BF16 XMX DPAS (zero SLM for K; exact 2-op integer E4M3->BF16 bit synthesis)
//   * Online softmax + P@V via 8x16x16 BF16 XMX DPAS using 8 KiB SLM V_slm[16][256]
// Reads each KV row ONCE across 8 Q-heads -> 8x lower KV bandwidth + full Xe2 XMX Tensor Core throughput!
// Grid: (ceil(n_heads / 8), M, 1), Local: (32, 1, 1)
__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_dsa_mqa_attn_fp8_xmx_prefill(
    global const ushort* restrict q_bf16,    // [M, q_stride] BF16
    global const uchar*  restrict kv_cache,  // [max_seq, 528]
    global const int*    restrict topk_idx,  // [M, topk] (unused when is_sparse==0)
    global ushort*       restrict out_bf16,  // [M, n_heads * 256]
    const int start_pos, const int n_heads, const int q_stride,
    const int topk, const int is_sparse, const float scale
) {
    const int h0 = (int)get_group_id(0) * 8;
    const int m = (int)get_group_id(1);
    const int tid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();        // 0: d=0..127, 1: d=128..255
    const int lane = (int)get_sub_group_local_id(); // 0..15
    if (h0 >= n_heads) return;

    const int d_half = sg * 128;
    global const ushort* q_base = q_bf16 + (long)m * q_stride;

    // Hoist Q[h0..h0+7, d_half..d_half+127] into 8 short8 DPAS tiles (32 GRFs)
    short8 q_reg[8];
    #pragma unroll
    for (int k_blk = 0; k_blk < 8; ++k_blk) {
        ushort qa[8];
        const int d = d_half + k_blk * 16 + lane;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int hr = min(h0 + r, n_heads - 1);
            qa[r] = q_base[(long)hr * 256L + d];
        }
        q_reg[k_blk] = as_short8(vload8(0, qa));
    }

    float emax[8], esum[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { emax[r] = -INFINITY; esum[r] = 0.0f; }
    float8 o_acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) o_acc[c] = (float8)(0.0f);

    local int    pos_slm[16];
    local float  S_slm[2][8][16];
    local ushort V_slm[16][256];

    const int n_steps = is_sparse ? topk : (start_pos + m + 1);
    const int v_col = tid * 8;      // 32 threads x 8 cols = 256
    const int v_grp = tid >> 4;     // 0 for d<128, 1 for d>=128

    for (int i0 = 0; i0 < n_steps; i0 += 16) {
        if (tid < 16) {
            const int idx = i0 + tid;
            pos_slm[tid] = (idx < n_steps) ? (is_sparse ? topk_idx[(long)m * topk + idx] : idx) : -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 1. Q @ K^T for 8 heads x 16 keys (lane owns key `kp = pos_slm[lane]`, zero SLM for K)
        const int kp = pos_slm[lane];
        float8 s_part = (float8)(0.0f);
        if (kp >= 0) {
            global const uchar* krow = kv_cache + (long)kp * 528L;
            const float ksc = ((global const float*)(krow + 512))[sg];
            const uint k_e8 = (ksc == 0.0f) ? 0u : ((as_uint(ksc) >> 23) & 0xFFu);
            const float k_sc256 = ksc * 256.0f;
            global const uint4* kptr = (global const uint4*)(krow + d_half);
            #pragma unroll
            for (int k_blk = 0; k_blk < 8; ++k_blk) {
                const uint4 kv = kptr[k_blk];
                const int8 kb = as_int8((uint8)(
                    nc_fp8_u32_to_bf16x4(kv.x, k_e8, k_sc256),
                    nc_fp8_u32_to_bf16x4(kv.y, k_e8, k_sc256),
                    nc_fp8_u32_to_bf16x4(kv.z, k_e8, k_sc256),
                    nc_fp8_u32_to_bf16x4(kv.w, k_e8, k_sc256)));
                s_part = intel_sub_group_bf16_bf16_matrix_mad_k16(q_reg[k_blk], kb, s_part);
            }
        }
        S_slm[sg][0][lane] = s_part.s0; S_slm[sg][1][lane] = s_part.s1;
        S_slm[sg][2][lane] = s_part.s2; S_slm[sg][3][lane] = s_part.s3;
        S_slm[sg][4][lane] = s_part.s4; S_slm[sg][5][lane] = s_part.s5;
        S_slm[sg][6][lane] = s_part.s6; S_slm[sg][7][lane] = s_part.s7;

        // 2. Cooperatively dequant 16 keys' V[16, 256] into V_slm (each SG loads 8 keys with coalesced uint4 = 256B/row!)
        const int v_col16 = lane * 16;
        const int v_grp16 = lane >> 3; // 0 for d<128, 1 for d>=128
        for (int j = sg * 8; j < sg * 8 + 8; ++j) {
            const int vp = pos_slm[j];
            if (vp >= 0) {
                global const uchar* vrow = kv_cache + (long)vp * 528L;
                const float vsc = ((global const float*)(vrow + 512))[2 + v_grp16];
                const uint v_e8 = (vsc == 0.0f) ? 0u : ((as_uint(vsc) >> 23) & 0xFFu);
                const float v_sc256 = vsc * 256.0f;
                const uint4 vv = *(global const uint4*)(vrow + 256 + v_col16);
                const uint2 b0 = nc_fp8_u32_to_bf16x4(vv.x, v_e8, v_sc256);
                const uint2 b1 = nc_fp8_u32_to_bf16x4(vv.y, v_e8, v_sc256);
                const uint2 b2 = nc_fp8_u32_to_bf16x4(vv.z, v_e8, v_sc256);
                const uint2 b3 = nc_fp8_u32_to_bf16x4(vv.w, v_e8, v_sc256);
                V_slm[j][v_col16 + 0] = (ushort)(b0.x & 0xFFFFu); V_slm[j][v_col16 + 1] = (ushort)(b0.x >> 16);
                V_slm[j][v_col16 + 2] = (ushort)(b0.y & 0xFFFFu); V_slm[j][v_col16 + 3] = (ushort)(b0.y >> 16);
                V_slm[j][v_col16 + 4] = (ushort)(b1.x & 0xFFFFu); V_slm[j][v_col16 + 5] = (ushort)(b1.x >> 16);
                V_slm[j][v_col16 + 6] = (ushort)(b1.y & 0xFFFFu); V_slm[j][v_col16 + 7] = (ushort)(b1.y >> 16);
                V_slm[j][v_col16 + 8] = (ushort)(b2.x & 0xFFFFu); V_slm[j][v_col16 + 9] = (ushort)(b2.x >> 16);
                V_slm[j][v_col16 + 10] = (ushort)(b2.y & 0xFFFFu); V_slm[j][v_col16 + 11] = (ushort)(b2.y >> 16);
                V_slm[j][v_col16 + 12] = (ushort)(b3.x & 0xFFFFu); V_slm[j][v_col16 + 13] = (ushort)(b3.x >> 16);
                V_slm[j][v_col16 + 14] = (ushort)(b3.y & 0xFFFFu); V_slm[j][v_col16 + 15] = (ushort)(b3.y >> 16);
            } else {
                #pragma unroll
                for (int u = 0; u < 16; ++u) V_slm[j][v_col16 + u] = (ushort)0;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Online softmax over 16 keys for all 8 heads + pack P[8,16] directly into DPAS short8
        short p_arr[8];
        float corr_arr[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float sc_val = (kp >= 0) ? ((S_slm[0][r][lane] + S_slm[1][r][lane]) * scale) : -INFINITY;
            const float tmax = sub_group_reduce_max(sc_val);
            const float nmax = fmax(emax[r], tmax);
            const float corr = (emax[r] == -INFINITY || nmax == -INFINITY) ? 0.0f : exp(emax[r] - nmax);
            const float pv = (kp >= 0 && nmax > -INFINITY) ? exp(sc_val - nmax) : 0.0f;
            esum[r] = esum[r] * corr + sub_group_reduce_add(pv);
            emax[r] = nmax;
            corr_arr[r] = corr;
            p_arr[r] = (short)nc_f2bf(pv);
        }
        const short8 p_bf16 = vload8(0, p_arr);
        const float8 corr_v = (float8)(corr_arr[0], corr_arr[1], corr_arr[2], corr_arr[3],
                                       corr_arr[4], corr_arr[5], corr_arr[6], corr_arr[7]);

        // 4. P @ V via 8 XMX DPAS calls (each covers 16 output dims -> 128 dims per SG)
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            o_acc[c] *= corr_v;
            const int d = d_half + c * 16 + lane;
            uint vp_arr[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                vp_arr[j] = (uint)V_slm[2 * j][d] | ((uint)V_slm[2 * j + 1][d] << 16);
            }
            const int8 vb = as_int8(vload8(0, vp_arr));
            o_acc[c] = intel_sub_group_bf16_bf16_matrix_mad_k16(p_bf16, vb, o_acc[c]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) inv[r] = (esum[r] > 0.0f) ? (1.0f / esum[r]) : 0.0f;
    global ushort* out_m = out_bf16 + (long)m * (n_heads * 256L);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = d_half + c * 16 + lane;
        const float8 ov = o_acc[c];
        if (h0 + 0 < n_heads) out_m[(long)(h0 + 0) * 256L + d] = nc_f2bf(ov.s0 * inv[0]);
        if (h0 + 1 < n_heads) out_m[(long)(h0 + 1) * 256L + d] = nc_f2bf(ov.s1 * inv[1]);
        if (h0 + 2 < n_heads) out_m[(long)(h0 + 2) * 256L + d] = nc_f2bf(ov.s2 * inv[2]);
        if (h0 + 3 < n_heads) out_m[(long)(h0 + 3) * 256L + d] = nc_f2bf(ov.s3 * inv[3]);
        if (h0 + 4 < n_heads) out_m[(long)(h0 + 4) * 256L + d] = nc_f2bf(ov.s4 * inv[4]);
        if (h0 + 5 < n_heads) out_m[(long)(h0 + 5) * 256L + d] = nc_f2bf(ov.s5 * inv[5]);
        if (h0 + 6 < n_heads) out_m[(long)(h0 + 6) * 256L + d] = nc_f2bf(ov.s6 * inv[6]);
        if (h0 + 7 < n_heads) out_m[(long)(h0 + 7) * 256L + d] = nc_f2bf(ov.s7 * inv[7]);
    }
}
#endif

// ------------------------------------------------------------------------------------------------------------
// 7. Zero-CPU-Sync GPU-Direct P2P AllReduce for --tp 2 / --ep 2 (dual Arc Pro B70)
// ------------------------------------------------------------------------------------------------------------

// Small-M (M <= 32) in-place BF16 P2P AllReduce: peer-store + atomic arrival + bounded peer-flag wait + ordered add.
// Grid: (M, 1, 1), Local: (256, 1, 1). H must be multiple of 8 (3072 Nano, 4096 Flash).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_bf16(
    global ushort*      restrict buf,        // [M, H] BF16 in-place
    global const ulong* restrict peer_bufs,  // [2] device ptrs to each rank's recv buf (2 slots x slot_stride ushorts)
    global const ulong* restrict peer_flags, // [2] device ptrs to each rank's flag array (uint[2])
    global uint*        restrict sync,       // [0] epoch, [8] arrival counter, [16] error flag
    const int rank, const int M, const int H, const int slot_stride
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int bail_slm;
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const int n_vec = H >> 3; // uint4 = 8 ushorts = 16 B
    const long row_off = (long)m * (long)H;
    const long slot_off = (long)slot * (long)slot_stride;
    global const uint4* src_v = (global const uint4*)(buf + row_off);
    global uint4* pdst = (global uint4*)(((global ushort*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);
    for (int v = lid; v < n_vec; v += 256) pdst[v] = src_v[v];

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == (int)get_num_groups(0) - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        uint spins = 0u;
        while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; bail = 1; break; }
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (bail_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    global const uint4* recv_v = (global const uint4*)(((global ushort*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off);
    global uint4* out_v = (global uint4*)(buf + row_off);
    for (int v = lid; v < n_vec; v += 256) {
        ushort8 a = as_ushort8(src_v[v]);
        ushort8 b = as_ushort8(recv_v[v]);
        ushort8 s;
        if (rank == 0) {
            s = (ushort8)(nc_f2bf(nc_bf2f(a.s0) + nc_bf2f(b.s0)), nc_f2bf(nc_bf2f(a.s1) + nc_bf2f(b.s1)),
                          nc_f2bf(nc_bf2f(a.s2) + nc_bf2f(b.s2)), nc_f2bf(nc_bf2f(a.s3) + nc_bf2f(b.s3)),
                          nc_f2bf(nc_bf2f(a.s4) + nc_bf2f(b.s4)), nc_f2bf(nc_bf2f(a.s5) + nc_bf2f(b.s5)),
                          nc_f2bf(nc_bf2f(a.s6) + nc_bf2f(b.s6)), nc_f2bf(nc_bf2f(a.s7) + nc_bf2f(b.s7)));
        } else {
            s = (ushort8)(nc_f2bf(nc_bf2f(b.s0) + nc_bf2f(a.s0)), nc_f2bf(nc_bf2f(b.s1) + nc_bf2f(a.s1)),
                          nc_f2bf(nc_bf2f(b.s2) + nc_bf2f(a.s2)), nc_f2bf(nc_bf2f(b.s3) + nc_bf2f(a.s3)),
                          nc_f2bf(nc_bf2f(b.s4) + nc_bf2f(a.s4)), nc_f2bf(nc_bf2f(b.s5) + nc_bf2f(a.s5)),
                          nc_f2bf(nc_bf2f(b.s6) + nc_bf2f(a.s6)), nc_f2bf(nc_bf2f(b.s7) + nc_bf2f(a.s7)));
        }
        out_v[v] = as_uint4(s);
    }
}

// Small-M (M <= 32) Fused MoE Latent FP32 P2P AllReduce + BF16 round + RMSNorm -> out_bf16 [M, L].
// Zero CPU syncs, ONE kernel launch per MoE layer!
// Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_ar_latent_rmsnorm(
    global const float*  restrict local_f32,  // [M, L] FP32
    global const ushort* restrict norm_w,     // [L] BF16
    global ushort*       restrict out_bf16,   // [M, L] BF16
    global const ulong*  restrict peer_bufs,  // [2] device ptrs to each rank's recv buf (2 slots x slot_stride floats)
    global const ulong*  restrict peer_flags, // [2] device ptrs to each rank's flag array (uint[2])
    global uint*         restrict sync,       // [0] epoch, [8] arrival counter, [16] error flag
    const int rank, const int L, const int slot_stride, const float eps
) {
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int peer = 1 - rank;
    local uint ep_slm;
    local int bail_slm;
    if (lid == 0) ep_slm = sync[0] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_slm;
    const uint slot = ep & 1u;
    const int n_vec = L >> 2;
    const long row_off = (long)m * (long)L;
    const long slot_off = (long)slot * (long)slot_stride;
    global const float4* src_v = (global const float4*)(local_f32 + row_off);
    global float4* pdst = (global float4*)(((global float*)(uintptr_t)peer_bufs[peer]) + slot_off + row_off);
    for (int v = lid; v < n_vec; v += 256) pdst[v] = src_v[v];

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        volatile global atomic_uint* cnt = (volatile global atomic_uint*)(sync + 8);
        const uint old = atomic_fetch_add_explicit(cnt, 1u, memory_order_acq_rel, memory_scope_device);
        if ((int)old == (int)get_num_groups(0) - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed, memory_scope_device);
            sync[0] = ep;
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_all_svm_devices);
            volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
            atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
        }
        volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
        int bail = 0;
        uint spins = 0u;
        while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; bail = 1; break; }
        }
        bail_slm = bail;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (bail_slm) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    global const float* recv_f = ((global const float*)(uintptr_t)peer_bufs[rank]) + slot_off + row_off;
    global const float* loc_f = local_f32 + row_off;
    float sum2 = 0.0f;
    for (int d = lid; d < L; d += 256) {
        float ab = nc_bfr((rank == 0) ? (loc_f[d] + recv_f[d]) : (recv_f[d] + loc_f[d]));
        out_bf16[row_off + d] = nc_f2bf(ab);
        sum2 += ab * ab;
    }
    local float sg_red[16];
    float sgs = sub_group_reduce_add(sum2);
    if (get_sub_group_local_id() == 0) sg_red[get_sub_group_id()] = sgs;
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = (lid < 16) ? sg_red[lid] : 0.0f;
    if (lid < 16) total = sub_group_reduce_add(total);
    if (lid == 0) sg_red[0] = rsqrt(total / (float)L + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = sg_red[0];
    for (int d = lid; d < L; d += 256) {
        float v = nc_bf2f(out_bf16[row_off + d]);
        out_bf16[row_off + d] = nc_f2bf(v * inv * nc_bf2f(norm_w[d]));
    }
}

// Single-thread cross-GPU P2P barrier for large prefill chunks (M > 32) between d2d copy and reduce.
// Grid: (1, 1, 1), Local: (1, 1, 1)
kernel void nc_tp2_barrier_peer(
    global const ulong* restrict peer_flags, // [2]
    global uint*        restrict sync,       // [0] epoch, [16] error flag
    const int rank
) {
    if (get_global_id(0) != 0) return;
    const int peer = 1 - rank;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
    const uint ep = ++sync[0];
    volatile global atomic_uint* pf = (volatile global atomic_uint*)(uintptr_t)peer_flags[peer];
    atomic_store_explicit(&pf[rank], ep, memory_order_release, memory_scope_all_svm_devices);
    volatile global atomic_uint* mf = (volatile global atomic_uint*)(uintptr_t)peer_flags[rank];
    uint spins = 0u;
    while ((int)(atomic_load_explicit(&mf[peer], memory_order_acquire, memory_scope_all_svm_devices) - ep) < 0) {
        if (++spins > 0x3FFFFFFFu) { sync[16] = 1u; return; }
    }
}

// Ordered in-place BF16 add for large-M TP2 P2P and XE_TP_NO_P2P=1 host-relay fallback.
// Grid: (ceil(total / 256), 1, 1), Local: (256, 1, 1)
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(NC_SG)))
kernel void nc_tp2_reduce_bf16(
    global ushort*       restrict acc,
    global const ushort* restrict peer_buf,
    const long total, const int rank
) {
    long idx = (long)get_global_id(0);
    if (idx >= total) return;
    float a = nc_bf2f(acc[idx]);
    float b = nc_bf2f(peer_buf[idx]);
    acc[idx] = nc_f2bf((rank == 0) ? (a + b) : (b + a));
}
