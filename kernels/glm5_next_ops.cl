// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// GLM-5.3 Kimi Delta Attention kernels. Geometry is fixed at head_dim = 128 and a 4-tap causal depthwise
// convolution; unlike Qwen GDN the forget gate is per key dimension and its safe lower bound multiplies the sigmoid.
#define SG 16
inline float g5_bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort g5_f2bf(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}
inline float g5_dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}
inline float8 g5_bf16x8(ushort8 x) {
    return (float8)(g5_bf2f(x.s0), g5_bf2f(x.s1), g5_bf2f(x.s2), g5_bf2f(x.s3),
                    g5_bf2f(x.s4), g5_bf2f(x.s5), g5_bf2f(x.s6), g5_bf2f(x.s7));
}
inline ushort f2bf(float f) { return g5_f2bf(f); }
inline float bf2f(ushort b) { return g5_bf2f(b); }

// Depthwise causal conv1d over a fused [M, 3 * H * 128] BF16 qkv stream. conv_ring is a 16-slot ring of raw
// pre-convolution rows; raw_save receives this call's raw rows so the ring can be committed exactly once after
// any speculative outcome is known. positions[0] is the absolute position of row 0. Grid (C/256, M), local 256.
kernel void glm5_kda_conv_silu_bf16(
    global const ushort* restrict raw_in,    // [M, C]
    global const ushort* restrict conv_ring, // [16, C]
    global const ushort* restrict conv_w,    // [C, 4] BF16
    global ushort* restrict qkv_conv,        // [M, C]
    global ushort* restrict raw_save,        // [M, C]
    global const int* restrict positions,
    const int C,
    const int in_stride
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    const int m = (int)get_group_id(1);
    const int pos = positions[0] + m;
    const ushort cur_b = raw_in[(long)m * in_stride + c];
    raw_save[(long)m * C + c] = cur_b;
    const float p3 = (m >= 3) ? g5_bf2f(raw_in[(long)(m - 3) * in_stride + c])
                              : ((pos >= 3) ? g5_bf2f(conv_ring[(long)((pos - 3) & 15) * C + c]) : 0.0f);
    const float p2 = (m >= 2) ? g5_bf2f(raw_in[(long)(m - 2) * in_stride + c])
                              : ((pos >= 2) ? g5_bf2f(conv_ring[(long)((pos - 2) & 15) * C + c]) : 0.0f);
    const float p1 = (m >= 1) ? g5_bf2f(raw_in[(long)(m - 1) * in_stride + c])
                              : ((pos >= 1) ? g5_bf2f(conv_ring[(long)((pos - 1) & 15) * C + c]) : 0.0f);
    float acc = g5_bf2f(conv_w[(long)c * 4]) * p3;
    acc = fma(g5_bf2f(conv_w[(long)c * 4 + 1]), p2, acc);
    acc = fma(g5_bf2f(conv_w[(long)c * 4 + 2]), p1, acc);
    acc = fma(g5_bf2f(conv_w[(long)c * 4 + 3]), g5_bf2f(cur_b), acc);
    qkv_conv[(long)m * C + c] = g5_f2bf(acc / (1.0f + exp(-acc)));
}

// Commit the newest min(M, 3) raw rows into the 16-slot convolution ring at absolute positions pos0..pos0+M-1.
kernel void glm5_kda_conv_commit_bf16(
    global const ushort* restrict raw_save, // [M, C]
    global ushort* restrict conv_ring,      // [16, C]
    const int C,
    const int M,
    const int pos0
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    const int n = min(M, 3);
    for (int i = 0; i < n; ++i) {
        const int m = M - n + i;
        conv_ring[(long)((pos0 + m) & 15) * C + c] = raw_save[(long)m * C + c];
    }
}

// Kimi delta recurrence, FP32 state [H, 128, 128]. One subgroup owns one value row v; lanes hold key dimensions
// j*16+lane in float8 registers. a_in is the raw forget projection [M, H*128] BF16 (before dt_bias/sigmoid);
// b_in is [M, H] BF16. Grid (H, 16), local (128): subgroups 0..7 cover v rows vblk*8+sg.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_kda_step_f32(
    global const ushort* restrict qkv_conv, // [M, 3*H*128]
    global const ushort* restrict a_in,     // [M, H*128]
    global const ushort* restrict b_in,     // [M, H]
    global const float* restrict A_log,     // [H]
    global const float* restrict dt_bias,   // [H*128]
    global float* restrict S_state,         // [H, 128, 128]
    global ushort* restrict o_out,          // [M, H*128]
    const int M,
    const int H,
    const float lower_bound,
    const int commit_state,
    const int write_out
) {
    const int hv = (int)get_group_id(0);
    const int vblk = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int v = vblk * 8 + sg;
    const int qd = H * 128;
    const int cd = 3 * qd;
    const float a_exp = exp(A_log[hv]);
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    const long s_off = ((long)hv * 128 + v) * 128;
    global uint* s_ptr = (global uint*)(S_state + s_off);
    float8 s_row = as_float8(intel_sub_group_block_read8(s_ptr));

    for (int t = 0; t < M; ++t) {
        global const ushort* row = qkv_conv + (long)t * cd;
        const float8 qv0 = g5_bf16x8(intel_sub_group_block_read_us8(row + (long)hv * 128));
        const float8 kv0 = g5_bf16x8(intel_sub_group_block_read_us8(row + (long)(qd + hv * 128)));
        float8 qv = qv0;
        float8 kv = kv0;
        const float q_sq = sub_group_reduce_add(g5_dot8(qv, qv));
        const float k_sq = sub_group_reduce_add(g5_dot8(kv, kv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        kv *= rsqrt(k_sq + 1e-6f);

        // The 8 key dimensions owned by this lane are j*16+lane. dt_bias is per key dimension.
        float8 xv;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kd = j * 16 + lane;
            xv[j] = g5_bf2f(a_in[(long)t * qd + hv * 128 + kd]) + dt_bias[hv * 128 + kd];
        }
        const float8 sig = 1.0f / (1.0f + exp(-a_exp * xv));
        const float8 decay = lower_bound * sig;
        const float beta = 1.0f / (1.0f + exp(-g5_bf2f(b_in[(long)t * H + hv])));
        const float v_val = g5_bf2f(row[2 * qd + hv * 128 + v]);

        s_row *= decay;
        const float kv_mem = sub_group_reduce_add(g5_dot8(s_row, kv));
        const float delta = (v_val - kv_mem) * beta;
        s_row = fma((float8)(delta), kv, s_row);
        if (write_out) {
            const float o_val = sub_group_reduce_add(g5_dot8(s_row, qv));
            if (lane == 0) o_out[(long)t * qd + hv * 128 + v] = g5_f2bf(o_val);
        }
    }
    if (commit_state) intel_sub_group_block_write8(s_ptr, as_uint8(s_row));
}

// GLM gated RMSNorm: y = rmsnorm(o) * weight * sigmoid(gate). One subgroup per (head,row).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void glm5_kda_norm_gate_bf16(
    global const ushort* restrict o_in,   // [M, H*128]
    global const ushort* restrict gate,   // [M, H*128]
    global const ushort* restrict norm_w, // [128]
    global ushort* restrict y_out,        // [M, H*128]
    const int H,
    const float eps
) {
    const int hv = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const long off = ((long)m * H + hv) * 128;
    const ushort8 ob = intel_sub_group_block_read_us8(o_in + off);
    const ushort8 gb = intel_sub_group_block_read_us8(gate + off);
    const ushort8 wb = intel_sub_group_block_read_us8(norm_w);
    float ov[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) ov[j] = g5_bf2f(ob[j]);
    float part = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float tj = sub_group_reduce_add(ov[j] * ov[j]);
        if (lane == j) part = tj;
    }
    const float inv = rsqrt(sub_group_reduce_add(part) / 128.0f + eps);
    ushort yv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float z = g5_bf2f(gb[j]);
        yv[j] = g5_f2bf(ov[j] * inv * g5_bf2f(wb[j]) / (1.0f + exp(-z)));
    }
    intel_sub_group_block_write_us8(y_out + off, vload8(0, yv));
}

// Compress complete 4-token indexer groups. raw_kg is [Tvalid, 136] BF16 (128 key dims + 8 fp32-as-bf16-pair? no:
// this kernel consumes keys and fp32 gates separately), where rows are contiguous valid tokens. For each complete
// group g, weights = softmax(gate[r] + ape[r, :], axis r), out = sum_r weight[r] * key[r].
// Grid (ceil(groups*128/256)), local 256.
kernel void glm5_index_compress4_bf16(
    global const ushort* restrict keys,  // [T, 128] BF16, physically contiguous valid rows
    global const float* restrict gates,  // [T, 128] F32
    global const float* restrict ape,    // [4, 128] F32
    global ushort* restrict out,         // [groups, 128] BF16
    const int groups
) {
    const int i = (int)get_global_id(0);
    const int n = groups * 128;
    if (i >= n) return;
    const int g = i >> 7;
    const int d = i & 127;
    float w[4];
    float mx = -INFINITY;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        w[r] = gates[(long)(g * 4 + r) * 128 + d] + ape[r * 128 + d];
        mx = fmax(mx, w[r]);
    }
    float den = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) { w[r] = exp(w[r] - mx); den += w[r]; }
    float acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) acc = fma(w[r] / den, g5_bf2f(keys[(long)(g * 4 + r) * 128 + d]), acc);
    out[i] = g5_f2bf(acc);
}

// LayerNorm with weight and bias (indexer k_norm), FP32 accumulation, BF16 rows. One work-group per row.
kernel void glm5_layernorm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global const ushort* restrict b,
    global ushort* restrict y,
    const int N,
    const float eps
) {
    const int row = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    global const ushort* xr = x + (long)row * N;
    local float red[256];
    float ss = 0.0f, sm = 0.0f;
    for (int i = lid; i < N; i += 256) {
        const float v = g5_bf2f(xr[i]);
        sm += v;
        ss = fma(v, v, ss);
    }
    red[lid] = sm;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = red[0] / (float)N;
    barrier(CLK_LOCAL_MEM_FENCE);
    red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(red[0] / (float)N - mean * mean + eps);
    global ushort* yr = y + (long)row * N;
    for (int i = lid; i < N; i += 256)
        yr[i] = g5_f2bf((g5_bf2f(xr[i]) - mean) * inv * g5_bf2f(w[i]) + g5_bf2f(b[i]));
}

// Split kv_b rows [M,H,512] (256 k_nope then 256 v per head) plus shared k_rot [M,64] into padded per-head
// attention caches. Out rows are [M,H,512] so dsv41_sparse_attn (AD=512) can be reused unchanged:
// key = k_nope|k_rot|zeros, value = v|zeros. One work-item per output element.
kernel void glm5_mla_expand_store_bf16(
    global const ushort* restrict kvb,  // [M, H*512]
    global const ushort* restrict krot, // [M, 64]
    global ushort* restrict kout,       // [M, H*512]
    global ushort* restrict vout,       // [M, H*512]
    const int H
) {
    const int i = (int)get_global_id(0);
    const int n = H * 512;
    const int m = (int)get_group_id(1);
    if (i >= n) return;
    const int h = i / 512;
    const int d = i - h * 512;
    const long kvb_off = (long)m * H * 512 + h * 512;
    if (d < 256) {
        const ushort kn = kvb[kvb_off + d];
        kout[(long)m * n + i] = kn;
        vout[(long)m * n + i] = kvb[kvb_off + 256 + d];
    } else {
        kout[(long)m * n + i] = (d < 320) ? krot[(long)m * 64 + d - 256] : (ushort)0;
        vout[(long)m * n + i] = 0;
    }
}

// Pad q_b rows [M,H,320] into the AD=512 sparse-attention query layout, zeroing dims 320..511.
kernel void glm5_mla_pad_q_bf16(global const ushort* restrict qin, global ushort* restrict qout, const int H) {
    const int i = (int)get_global_id(0);
    const int n = H * 512;
    const int m = (int)get_group_id(1);
    if (i >= n) return;
    const int h = i / 512, d = i - h * 512;
    qout[(long)m * n + i] = (d < 320) ? qin[((long)m * H + h) * 320 + d] : (ushort)0;
}

// Compact sparse-attention output rows [M,H,512] to value rows [M,H,256].
kernel void glm5_mla_compact_v_bf16(global const ushort* restrict ain, global ushort* restrict vout, const int H) {
    const int i = (int)get_global_id(0);
    const int n = H * 256;
    const int m = (int)get_group_id(1);
    if (i >= n) return;
    const int h = i / 256, d = i - h * 256;
    vout[(long)m * n + i] = ain[((long)m * H + h) * 512 + d];
}

// Expand compressed-group selections into physical token indices and append the always-selected unfinished tail.
// topk_in is [M,KG] compressed group ids (or -1); out is [M,KG*4+3]. pos0 is the absolute position of row 0.
kernel void glm5_index_expand4_bf16(
    global const int* restrict topk_in,
    global int* restrict out,
    const int M,
    const int KG,
    const int pos0
) {
    const int s = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (s >= M) return;
    global int* orow = out + (long)s * (KG * 4 + 3);
    for (int g = lid; g < KG; g += 256) {
        const int v = topk_in[(long)s * KG + g];
        for (int r = 0; r < 4; ++r) orow[g * 4 + r] = v < 0 ? -1 : v * 4 + r;
    }
    if (lid < 3) {
        const int pos = pos0 + s;
        const int complete = (pos + 1) / 4;
        const int t = complete * 4 + lid;
        orow[KG * 4 + lid] = t <= pos ? t : -1;
    }
}

// Explicit-key/value sparse attention, adapted from dsv41_sparse_attn. Rows are zero-padded to 512 dims;
// keys and values are separate caches at the same physical token index.
#define G5_AD 512   // head dim
#define G5_SA_TK 128
#ifdef GLM5_GRF128
#define G5_SA_NG 1  // 8-head groups per sub-group
#else
#define G5_SA_NG 2
#endif
#define G5_SA_HG (2 * G5_SA_NG)  // 8-head groups per work-group
inline int g5_sa_index(const global int* iw, const global int* ic, const int nw, const int topk, const int pos) {
    return pos < nw ? iw[pos] : (pos < topk ? ic[pos - nw] : -1);
}
inline const global ushort* g5_sa_row(const global ushort* kv_a, const global ushort* kv_b, const int n_a, const int id) {
    return id < n_a ? kv_a + (size_t)id * G5_AD : kv_b + (size_t)(id - n_a) * G5_AD;
}
inline float8 g5_sa_bcast8(const float v) {
    return (float8)(sub_group_broadcast(v, 0), sub_group_broadcast(v, 1), sub_group_broadcast(v, 2),
                    sub_group_broadcast(v, 3), sub_group_broadcast(v, 4), sub_group_broadcast(v, 5),
                    sub_group_broadcast(v, 6), sub_group_broadcast(v, 7));
}
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void glm5_sparse_attn320(const global ushort* q, const global ushort* kv_a, const global ushort* kv_b,
                                const global ushort* v_cache, const global float* sink, const global int* idx_w, const global int* idx_c,
                                global ushort* o, const int n_heads, const int n_a, const int nw, const int nc,
                                const float scale) {
    const int s = get_group_id(1);
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int r8 = lane & 7;
    const int g0 = G5_SA_NG * (sg & 1);
    const int part = sg >> 1;   // key chunk in 1-2, dim slice in 3
    const int wg_h0 = get_group_id(0) * (8 * G5_SA_HG);

    local ushort q_slm[G5_SA_HG][G5_AD / SG][SG][8];   // [head group][16-dim tile][dim][head]: one 16-byte read per A operand
    local ushort p_slm[2][G5_SA_HG][8][SG][8];      // [buffer][head group][chunk][key][head]: bf16 probabilities
    local float m_slm[2][G5_SA_HG][8][8];           // [buffer][head group][chunk][head]: chunk max of the scores
    local float ps_slm[2][G5_SA_HG][8][8];          // [buffer][head group][chunk][head]: chunk sum of the fp32 probabilities

    for (int i = lid; i < 8 * G5_SA_HG * G5_AD; i += 256) {
        const int hh = i >> 9, d = i & (G5_AD - 1);
        const int h = wg_h0 + hh;
        q_slm[hh >> 3][d >> 4][d & 15][hh & 7] = h < n_heads ? q[((size_t)s * n_heads + h) * G5_AD + d] : (ushort)0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int topk = nw + nc;
    const global int* iw = idx_w + (size_t)s * nw;
    const global int* ic = idx_c + (size_t)s * nc;
    float8 acc[G5_SA_NG][4];
    #pragma unroll
    for (int g = 0; g < G5_SA_NG; ++g) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc[g][t] = (float8)(0.0f);
    }
    // Softmax state of head (8 * (g0 + g) + r) in lane r of smax[g] / sum_exp[g] (lanes 8..15 mirror lanes 0..7).
    float smax[G5_SA_NG], sum_exp[G5_SA_NG];
    #pragma unroll
    for (int g = 0; g < G5_SA_NG; ++g) { smax[g] = -1e30f; sum_exp[g] = 0.0f; }
    int buf = 0;
    for (int base = 0; base < topk; base += G5_SA_TK) {
        int any0 = 0, any1 = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            any0 |= g5_sa_index(iw, ic, nw, topk, base + c * SG + lane) >= 0;
            any1 |= g5_sa_index(iw, ic, nw, topk, base + 64 + c * SG + lane) >= 0;
        }
        any0 = sub_group_any(any0);
        any1 = sub_group_any(any1);
        if (!any0 && !any1) continue;   // same ids in every sub-group: uniform over the work-group

        // 1. Q.K^T: lane l holds key base + part*16 + l (its 16 dims per tile are one VNNI B column)
        const int idq = g5_sa_index(iw, ic, nw, topk, base + part * SG + lane);
        const global uint* kr = (const global uint*)(idq >= 0 ? g5_sa_row(kv_a, kv_b, n_a, idq) : kv_a);
        float8 sc[G5_SA_NG];
        #pragma unroll
        for (int g = 0; g < G5_SA_NG; ++g) sc[g] = (float8)(0.0f);
        for (int dt = 0; dt < G5_AD / SG; dt += 2) {
            const uint16 kk = idq >= 0 ? vload16(0, kr + dt * 8) : (uint16)(0u);
            #pragma unroll
            for (int g = 0; g < G5_SA_NG; ++g)
                sc[g] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &q_slm[g0 + g][dt][lane][0])), as_int8(kk.lo), sc[g]);
            #pragma unroll
            for (int g = 0; g < G5_SA_NG; ++g)
                sc[g] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &q_slm[g0 + g][dt + 1][lane][0])), as_int8(kk.hi), sc[g]);
        }
        #pragma unroll
        for (int g = 0; g < G5_SA_NG; ++g) {
            sc[g] = idq >= 0 ? sc[g] * scale : (float8)(-INFINITY);
            float mc = -INFINITY;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float m = sub_group_reduce_max(sc[g][r]);
                mc = lane == r ? m : mc;
            }
            if (lane < 8) m_slm[buf][g0 + g][part][lane] = mc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. running max after block 0 and block 1; probabilities of this sub-group's chunk against its block's max
        float nm0[G5_SA_NG], nm1[G5_SA_NG];
        #pragma unroll
        for (int g = 0; g < G5_SA_NG; ++g) {
            const int hg = g0 + g;
            const float bmax0 = fmax(fmax(m_slm[buf][hg][0][r8], m_slm[buf][hg][1][r8]), fmax(m_slm[buf][hg][2][r8], m_slm[buf][hg][3][r8]));
            const float bmax1 = fmax(fmax(m_slm[buf][hg][4][r8], m_slm[buf][hg][5][r8]), fmax(m_slm[buf][hg][6][r8], m_slm[buf][hg][7][r8]));
            nm0[g] = fmax(smax[g], bmax0);
            nm1[g] = fmax(nm0[g], bmax1);
            const float nmb = part < 4 ? nm0[g] : nm1[g];
            float8 p;
            #pragma unroll
            for (int r = 0; r < 8; ++r) p[r] = exp(sc[g][r] - sub_group_broadcast(nmb, r));
            float pc = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float t = sub_group_reduce_add(p[r]);
                pc = lane == r ? t : pc;
            }
            if (lane < 8) ps_slm[buf][hg][part][lane] = pc;
            vstore8((ushort8)(f2bf(p.s0), f2bf(p.s1), f2bf(p.s2), f2bf(p.s3), f2bf(p.s4), f2bf(p.s5), f2bf(p.s6), f2bf(p.s7)),
                    0, &p_slm[buf][hg][part][lane][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. P.V over the two 64-key blocks of the tile, in order
        float resc0[G5_SA_NG], resc1[G5_SA_NG];
        #pragma unroll
        for (int g = 0; g < G5_SA_NG; ++g) { resc0[g] = exp(smax[g] - nm0[g]); resc1[g] = exp(nm0[g] - nm1[g]); }
        __attribute__((opencl_unroll_hint(1)))
        for (int blk = 0; blk < 2; ++blk) {
            if (!(blk ? any1 : any0)) continue;
            #pragma unroll
            for (int g = 0; g < G5_SA_NG; ++g) {
                const float8 rv = g5_sa_bcast8(blk ? resc1[g] : resc0[g]);
                #pragma unroll
                for (int t = 0; t < 4; ++t) acc[g][t] *= rv;
            }
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                short8 pa[G5_SA_NG];
                #pragma unroll
                for (int g = 0; g < G5_SA_NG; ++g) pa[g] = as_short8(vload8(0, &p_slm[buf][g0 + g][blk * 4 + c][lane][0]));
                const int idc = g5_sa_index(iw, ic, nw, topk, base + blk * 64 + c * SG + lane);
                // An empty index (-1) reads row 0 of kv_a, which always holds a finite cached row; its probability is
                // exactly 0, so it adds nothing, and the loads stay branch-free.
                ushort4 v[SG];   // v[j]: dims part*64 + t*16 + lane (t = 0..3) of key c*16 + j
                #pragma unroll
                for (int j = 0; j < SG; ++j) {
                    const int idj = sub_group_broadcast(idc, j);
                    v[j] = intel_sub_group_block_read_us4(g5_sa_row(kv_a, v_cache, n_a, max(idj, 0)) + part * 64);
                }
                #define G5_SA_PV_B(T) (int8)(                                                                        \
                    as_int((ushort2)(v[0][T], v[1][T])), as_int((ushort2)(v[2][T], v[3][T])),                    \
                    as_int((ushort2)(v[4][T], v[5][T])), as_int((ushort2)(v[6][T], v[7][T])),                    \
                    as_int((ushort2)(v[8][T], v[9][T])), as_int((ushort2)(v[10][T], v[11][T])),                  \
                    as_int((ushort2)(v[12][T], v[13][T])), as_int((ushort2)(v[14][T], v[15][T])))
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int8 bt = G5_SA_PV_B(t);
                    #pragma unroll
                    for (int g = 0; g < G5_SA_NG; ++g) acc[g][t] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[g], bt, acc[g][t]);
                }
                #undef G5_SA_PV_B
            }
        }
        #pragma unroll
        for (int g = 0; g < G5_SA_NG; ++g) {
            const int hg = g0 + g;
            const float ps0 = ((ps_slm[buf][hg][0][r8] + ps_slm[buf][hg][1][r8]) + ps_slm[buf][hg][2][r8]) + ps_slm[buf][hg][3][r8];
            const float ps1 = ((ps_slm[buf][hg][4][r8] + ps_slm[buf][hg][5][r8]) + ps_slm[buf][hg][6][r8]) + ps_slm[buf][hg][7][r8];
            sum_exp[g] = (sum_exp[g] * resc0[g] + ps0) * resc1[g] + ps1;
            smax[g] = nm1[g];
        }
        buf ^= 1;
    }

    // lane r: head h0 + r of each group
    #pragma unroll
    for (int g = 0; g < G5_SA_NG; ++g) {
        const int h0 = wg_h0 + 8 * (g0 + g);
        const float se = lane < 8 && h0 + lane < n_heads ? sum_exp[g] + exp(sink[h0 + lane] - smax[g]) : 1.0f;
        global ushort* ob = o + ((size_t)s * n_heads + h0) * G5_AD + part * 64;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (h0 + r >= n_heads) break;
            const float d = sub_group_broadcast(se, r);
            const ushort4 w = (ushort4)(f2bf(acc[g][0][r] / d), f2bf(acc[g][1][r] / d), f2bf(acc[g][2][r] / d), f2bf(acc[g][3][r] / d));
            intel_sub_group_block_write_us4(ob + (size_t)r * G5_AD, w);
        }
    }
}


