pub const SM89_MOE_KERNELS_SRC: &str = r#"#include <caldera/ptx_common.cuh>
#include <caldera/fp_cvt.cuh>
#include <caldera/reduce.cuh>
#include <caldera/rope_math.cuh>

#define SM89_MOE_NEG_INF (-3.402823466e+38f)

__device__ __forceinline__ u16 sm89_moe_load_u16_unaligned(const u8* p) {
    if ((((u64)p) & 1ull) == 0ull) {
        return *(const u16*)p;
    }
    return (u16)p[0] | ((u16)p[1] << 8);
}

__device__ __forceinline__ u32 sm89_moe_load_u32_maybe_unaligned(const u8* p) {
    if ((((u64)p) & 3ull) == 0ull) {
        return *(const u32*)p;
    }
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

__device__ __forceinline__ float sm89_moe_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sm89_moe_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float sm89_moe_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float sm89_moe_block_sum_256(float v, float* s_warp) {
    u32 tid = threadIdx.x;
    v = warp_reduce_sum(v);
    if ((tid & 31u) == 0u) {
        s_warp[tid >> 5] = v;
    }
    __syncthreads();
    float acc = (tid < 8u) ? s_warp[tid] : 0.0f;
    if (tid < 32u) {
        acc = warp_reduce_sum(acc);
        if (tid == 0u) {
            s_warp[0] = acc;
        }
    }
    __syncthreads();
    float out = s_warp[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float sm89_moe_block_max_256(float v, float* s_warp) {
    u32 tid = threadIdx.x;
    v = warp_reduce_max(v);
    if ((tid & 31u) == 0u) {
        s_warp[tid >> 5] = v;
    }
    __syncthreads();
    float acc = (tid < 8u) ? s_warp[tid] : SM89_MOE_NEG_INF;
    if (tid < 32u) {
        acc = warp_reduce_max(acc);
        if (tid == 0u) {
            s_warp[0] = acc;
        }
    }
    __syncthreads();
    float out = s_warp[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ u64 sm89_moe_dtype_bytes(u32 dtype) {
    if (dtype == 0u) return 4ull;
    if (dtype == 1u || dtype == 2u) return 2ull;
    return 1ull;
}

__device__ __forceinline__ float sm89_moe_read_elem(const void* ptr, u64 idx, u32 dtype) {
    if (dtype == 0u) return ((const float*)ptr)[idx];
    if (dtype == 1u) return bf16_to_f32(((const u16*)ptr)[idx]);
    if (dtype == 2u) return f16_to_f32(((const u16*)ptr)[idx]);
    return fp8_e4m3_to_f32(((const u8*)ptr)[idx]);
}

__device__ __forceinline__ void sm89_moe_write_elem(void* ptr, u64 idx, float val, u32 dtype) {
    if (dtype == 0u) {
        ((float*)ptr)[idx] = val;
    } else if (dtype == 1u) {
        ((u16*)ptr)[idx] = f32_to_bf16(val);
    } else if (dtype == 2u) {
        ((u16*)ptr)[idx] = f32_to_f16(val);
    } else {
        ((u8*)ptr)[idx] = f32_to_fp8_e4m3(val);
    }
}

__device__ __forceinline__ void sm89_moe_bf16x2_to_f32x2(u32 packed, float& f0, float& f1) {
    f0 = __uint_as_float(packed << 16);
    f1 = __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ void sm89_moe_f16x2_to_f32x2(u32 packed, float& f0, float& f1) {
    f0 = f16_to_f32((u16)(packed & 0xffffu));
    f1 = f16_to_f32((u16)(packed >> 16));
}

__device__ __forceinline__ float sm89_moe_e2m1_to_f32(u32 nib) {
    u32 s = (nib >> 3) & 1u;
    u32 e = (nib >> 1) & 3u;
    u32 f = nib & 1u;
    u32 bits;
    if (e == 0u) {
        bits = (s << 31) | (f ? 0x3f000000u : 0u);
    } else {
        bits = (s << 31) | ((e + 126u) << 23) | (f << 22);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float sm89_moe_ue4m3_to_f32(u8 b) {
    u32 sign = ((u32)(b & 0x80u)) << 24;
    u32 exp = (b >> 3) & 0x0fu;
    u32 mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = ((float)mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return 0.0f;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ void sm89_moe_get_scale_min_k4(
    u32 j,
    const u8* q,
    u32& sc,
    u32& m
) {
    if (j < 4u) {
        sc = (u32)(q[j] & 63u);
        m = (u32)(q[j + 4u] & 63u);
    } else {
        sc = (u32)((q[j + 4u] & 0x0fu) | ((q[j - 4u] >> 6) << 4));
        m = (u32)((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ __forceinline__ void sm89_moe_read_act_quad(
    const void* x_row,
    u32 col,
    u32 x_dtype,
    bool x_aligned8,
    float& x0,
    float& x1,
    float& x2,
    float& x3
) {
    if (x_dtype == 1u && x_aligned8) {
        uint2 p = *(const uint2*)((const u16*)x_row + col);
        sm89_moe_bf16x2_to_f32x2(p.x, x0, x1);
        sm89_moe_bf16x2_to_f32x2(p.y, x2, x3);
    } else if (x_dtype == 0u && (((u64)x_row & 15ull) == 0ull) && ((col & 3u) == 0u)) {
        float4 p = *(const float4*)((const float*)x_row + col);
        x0 = p.x;
        x1 = p.y;
        x2 = p.z;
        x3 = p.w;
    } else {
        x0 = sm89_moe_read_elem(x_row, col, x_dtype);
        x1 = sm89_moe_read_elem(x_row, col + 1u, x_dtype);
        x2 = sm89_moe_read_elem(x_row, col + 2u, x_dtype);
        x3 = sm89_moe_read_elem(x_row, col + 3u, x_dtype);
    }
}

__device__ __forceinline__ void sm89_moe_read_act_pair(
    const void* x_row,
    u32 col,
    u32 x_dtype,
    bool x_aligned4,
    float& x0,
    float& x1
) {
    if (x_dtype == 1u && x_aligned4) {
        u32 p = *(const u32*)((const u16*)x_row + col);
        sm89_moe_bf16x2_to_f32x2(p, x0, x1);
    } else if (x_dtype == 0u && (((u64)x_row & 7ull) == 0ull) && ((col & 1u) == 0u)) {
        float2 p = *(const float2*)((const float*)x_row + col);
        x0 = p.x;
        x1 = p.y;
    } else {
        x0 = sm89_moe_read_elem(x_row, col, x_dtype);
        x1 = sm89_moe_read_elem(x_row, col + 1u, x_dtype);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ float sm89_moe_dot_half_pair(u32 w_pair, float x0, float x1, float acc) {
    float w0, w1;
    if constexpr (IS_BF16) {
        sm89_moe_bf16x2_to_f32x2(w_pair, w0, w1);
    } else {
        sm89_moe_f16x2_to_f32x2(w_pair, w0, w1);
    }
    acc = fmaf(w0, x0, acc);
    return fmaf(w1, x1, acc);
}

__device__ __forceinline__ float sm89_moe_dot_q8_0_sub4(
    const u8* blk,
    u32 in_sub,
    float x0,
    float x1,
    float x2,
    float x3,
    float acc
) {
    float d = f16_to_f32(sm89_moe_load_u16_unaligned(blk));
    const u8* qp = blk + 2u + (in_sub << 2);
    u16 lo16 = sm89_moe_load_u16_unaligned(qp);
    u16 hi16 = sm89_moe_load_u16_unaligned(qp + 2u);
    float q0 = (float)((i8)(lo16 & 0xffu));
    float q1 = (float)((i8)(lo16 >> 8));
    float q2 = (float)((i8)(hi16 & 0xffu));
    float q3 = (float)((i8)(hi16 >> 8));
    float sub_dot = fmaf(q0, x0, fmaf(q1, x1, fmaf(q2, x2, q3 * x3)));
    return fmaf(d, sub_dot, acc);
}

__device__ __forceinline__ float sm89_moe_dot_q4_k_lane(
    const u8* blk,
    u32 lane,
    u32 chunk,
    float xl0,
    float xl1,
    float xl2,
    float xl3,
    float xl_sum,
    float xh0,
    float xh1,
    float xh2,
    float xh3,
    float xh_sum,
    float acc
) {
    float d = f16_to_f32(sm89_moe_load_u16_unaligned(blk));
    float dmin = f16_to_f32(sm89_moe_load_u16_unaligned(blk + 2u));
    u32 sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
    sm89_moe_get_scale_min_k4(chunk * 2u, blk + 4u, sc0, m0);
    sm89_moe_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, sc1, m1);
    u32 q4 = sm89_moe_load_u32_maybe_unaligned(blk + 16u + lane * 4u);
    float ql0 = (float)(q4 & 0x0fu);
    float qh0 = (float)((q4 >> 4) & 0x0fu);
    float ql1 = (float)((q4 >> 8) & 0x0fu);
    float qh1 = (float)((q4 >> 12) & 0x0fu);
    float ql2 = (float)((q4 >> 16) & 0x0fu);
    float qh2 = (float)((q4 >> 20) & 0x0fu);
    float ql3 = (float)((q4 >> 24) & 0x0fu);
    float qh3 = (float)((q4 >> 28) & 0x0fu);
    float dot_lo = fmaf(ql0, xl0, fmaf(ql1, xl1, fmaf(ql2, xl2, ql3 * xl3)));
    float dot_hi = fmaf(qh0, xh0, fmaf(qh1, xh1, fmaf(qh2, xh2, qh3 * xh3)));
    acc = fmaf(d * (float)sc0, dot_lo, acc);
    acc = fmaf(-dmin * (float)m0, xl_sum, acc);
    acc = fmaf(d * (float)sc1, dot_hi, acc);
    return fmaf(-dmin * (float)m1, xh_sum, acc);
}

__device__ __forceinline__ float sm89_moe_dot_q5_k_lane(
    const u8* blk,
    u32 lane,
    u32 chunk,
    u32 l_base,
    float xl0,
    float xl1,
    float xl2,
    float xl3,
    float xl_sum,
    float xh0,
    float xh1,
    float xh2,
    float xh3,
    float xh_sum,
    float acc
) {
    float d = f16_to_f32(sm89_moe_load_u16_unaligned(blk));
    float dmin = f16_to_f32(sm89_moe_load_u16_unaligned(blk + 2u));
    u32 sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
    sm89_moe_get_scale_min_k4(chunk * 2u, blk + 4u, sc0, m0);
    sm89_moe_get_scale_min_k4(chunk * 2u + 1u, blk + 4u, sc1, m1);
    u32 hb4 = sm89_moe_load_u32_maybe_unaligned(blk + 16u + l_base);
    u32 q4 = sm89_moe_load_u32_maybe_unaligned(blk + 48u + lane * 4u);
    u32 sh_lo = chunk * 2u;
    u32 sh_hi = sh_lo + 1u;

    u32 h0 = hb4 & 0xffu;
    u32 h1 = (hb4 >> 8) & 0xffu;
    u32 h2 = (hb4 >> 16) & 0xffu;
    u32 h3 = hb4 >> 24;

    float ql0 = (float)((q4 & 0x0fu) | (((h0 >> sh_lo) & 1u) << 4));
    float qh0 = (float)(((q4 >> 4) & 0x0fu) | (((h0 >> sh_hi) & 1u) << 4));
    float ql1 = (float)(((q4 >> 8) & 0x0fu) | (((h1 >> sh_lo) & 1u) << 4));
    float qh1 = (float)(((q4 >> 12) & 0x0fu) | (((h1 >> sh_hi) & 1u) << 4));
    float ql2 = (float)(((q4 >> 16) & 0x0fu) | (((h2 >> sh_lo) & 1u) << 4));
    float qh2 = (float)(((q4 >> 20) & 0x0fu) | (((h2 >> sh_hi) & 1u) << 4));
    float ql3 = (float)(((q4 >> 24) & 0x0fu) | (((h3 >> sh_lo) & 1u) << 4));
    float qh3 = (float)(((q4 >> 28) & 0x0fu) | (((h3 >> sh_hi) & 1u) << 4));

    float dot_lo = fmaf(ql0, xl0, fmaf(ql1, xl1, fmaf(ql2, xl2, ql3 * xl3)));
    float dot_hi = fmaf(qh0, xh0, fmaf(qh1, xh1, fmaf(qh2, xh2, qh3 * xh3)));
    acc = fmaf(d * (float)sc0, dot_lo, acc);
    acc = fmaf(-dmin * (float)m0, xl_sum, acc);
    acc = fmaf(d * (float)sc1, dot_hi, acc);
    return fmaf(-dmin * (float)m1, xh_sum, acc);
}

__device__ __forceinline__ float sm89_moe_dot_q6_k_lane(
    const u8* blk,
    u32 half,
    u32 lh,
    u32 is,
    float x1_0,
    float x1_1,
    float x2_0,
    float x2_1,
    float x3_0,
    float x3_1,
    float x4_0,
    float x4_1,
    float acc
) {
    float d = f16_to_f32(sm89_moe_load_u16_unaligned(blk + 208u));
    const u8* ql_h = blk + half * 64u;
    const u8* qh_h = blk + 128u + half * 32u;
    const i8* sc_h = (const i8*)(blk + 192u + half * 8u);

    u16 ql0_p = sm89_moe_load_u16_unaligned(ql_h + lh);
    u16 ql1_p = sm89_moe_load_u16_unaligned(ql_h + 32u + lh);
    u16 qh_p = sm89_moe_load_u16_unaligned(qh_h + lh);

    u32 ql0_a = ql0_p & 0xffu;
    u32 ql0_b = ql0_p >> 8;
    u32 ql1_a = ql1_p & 0xffu;
    u32 ql1_b = ql1_p >> 8;
    u32 qh_a = qh_p & 0xffu;
    u32 qh_b = qh_p >> 8;

    float q1_a = (float)((i32)((ql0_a & 0x0fu) | ((qh_a & 3u) << 4)) - 32);
    float q2_a = (float)((i32)((ql1_a & 0x0fu) | (((qh_a >> 2) & 3u) << 4)) - 32);
    float q3_a = (float)((i32)((ql0_a >> 4) | (((qh_a >> 4) & 3u) << 4)) - 32);
    float q4_a = (float)((i32)((ql1_a >> 4) | (((qh_a >> 6) & 3u) << 4)) - 32);

    float q1_b = (float)((i32)((ql0_b & 0x0fu) | ((qh_b & 3u) << 4)) - 32);
    float q2_b = (float)((i32)((ql1_b & 0x0fu) | (((qh_b >> 2) & 3u) << 4)) - 32);
    float q3_b = (float)((i32)((ql0_b >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32);
    float q4_b = (float)((i32)((ql1_b >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32);

    acc = fmaf(d * (float)sc_h[is], fmaf(q1_a, x1_0, q1_b * x1_1), acc);
    acc = fmaf(d * (float)sc_h[is + 2u], fmaf(q2_a, x2_0, q2_b * x2_1), acc);
    acc = fmaf(d * (float)sc_h[is + 4u], fmaf(q3_a, x3_0, q3_b * x3_1), acc);
    return fmaf(d * (float)sc_h[is + 6u], fmaf(q4_a, x4_0, q4_b * x4_1), acc);
}

__device__ __forceinline__ float sm89_moe_dot_mxfp4_sub(
    const u8* blk,
    u32 in_sub,
    float xl0,
    float xl1,
    float xh0,
    float xh1,
    float acc
) {
    float sc = ue8m0_to_f32(blk[0]);
    u8 p0 = blk[1u + (in_sub << 1)];
    u8 p1 = blk[2u + (in_sub << 1)];
    float sub_dot = fmaf(sm89_moe_e2m1_to_f32(p0 & 0x0fu), xl0, 0.0f);
    sub_dot = fmaf(sm89_moe_e2m1_to_f32(p1 & 0x0fu), xl1, sub_dot);
    sub_dot = fmaf(sm89_moe_e2m1_to_f32(p0 >> 4), xh0, sub_dot);
    sub_dot = fmaf(sm89_moe_e2m1_to_f32(p1 >> 4), xh1, sub_dot);
    return fmaf(sc, sub_dot, acc);
}

__device__ __forceinline__ float sm89_moe_decode_nvfp4_elem(
    const u8* w_row,
    u32 col,
    u32 ggml_interleaved,
    float w_scale
) {
    u32 g16 = col >> 4;
    u32 in16 = col & 15u;
    u8 sb;
    u32 nib;
    if (ggml_interleaved) {
        u32 c64 = g16 >> 2;
        u32 s = g16 & 3u;
        const u8* blk64 = w_row + (u64)c64 * 36ull;
        sb = blk64[s];
        u8 packed = blk64[4u + s * 8u + (in16 & 7u)];
        nib = (in16 < 8u) ? (u32)(packed & 0x0fu) : (u32)(packed >> 4);
    } else {
        const u8* blk16 = w_row + (u64)g16 * 9ull;
        sb = blk16[0];
        u8 packed = blk16[1u + (in16 >> 1)];
        nib = ((in16 & 1u) == 0u) ? (u32)(packed & 0x0fu) : (u32)(packed >> 4);
    }
    return (sm89_moe_ue4m3_to_f32(sb) * w_scale) * sm89_moe_e2m1_to_f32(nib);
}

extern "C" __global__ __launch_bounds__(256) void sm89_moe_router_topk_f32(
    const float* __restrict__ logits,
    u32* __restrict__ top_ids,
    float* __restrict__ top_weights,
    u32 num_tokens,
    u32 num_experts,
    u32 top_k,
    u32 use_sigmoid,
    u32 norm_weights,
    float weights_scale
) {
    u32 tok = blockIdx.x;
    if (tok >= num_tokens || top_k == 0u || num_experts == 0u) return;

    __shared__ float s_scores[512];
    __shared__ float s_warp_v[8];
    __shared__ u32 s_warp_i[8];
    __shared__ float s_top_w[16];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    const float* row = logits + (u64)tok * (u64)num_experts;

    u32 e0 = tid;
    u32 e1 = tid + 256u;
    float l0 = (e0 < num_experts) ? row[e0] : SM89_MOE_NEG_INF;
    float l1 = (e1 < num_experts) ? row[e1] : SM89_MOE_NEG_INF;
    bool ok0 = (e0 < num_experts) && (l0 == l0);
    bool ok1 = (e1 < num_experts) && (l1 == l1);

    if (use_sigmoid) {
        s_scores[e0] = ok0 ? sm89_moe_sigmoid(l0) : -2.0f;
        s_scores[e1] = ok1 ? sm89_moe_sigmoid(l1) : -2.0f;
    } else {
        float m_loc = SM89_MOE_NEG_INF;
        if (ok0) m_loc = fmaxf(m_loc, l0);
        if (ok1) m_loc = fmaxf(m_loc, l1);
        float gmx = sm89_moe_block_max_256(m_loc, s_warp_v);
        bool has_valid = (gmx > SM89_MOE_NEG_INF * 0.5f);
        float ev0 = 0.0f;
        float ev1 = 0.0f;
        if (has_valid) {
            if (isinf(gmx) && gmx > 0.0f) {
                ev0 = (ok0 && isinf(l0) && l0 > 0.0f) ? 1.0f : 0.0f;
                ev1 = (ok1 && isinf(l1) && l1 > 0.0f) ? 1.0f : 0.0f;
            } else {
                ev0 = ok0 ? expf(l0 - gmx) : 0.0f;
                ev1 = ok1 ? expf(l1 - gmx) : 0.0f;
            }
        }
        float sum_e = sm89_moe_block_sum_256(ev0 + ev1, s_warp_v);
        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        s_scores[e0] = ok0 ? (ev0 * inv_s) : -2.0f;
        s_scores[e1] = ok1 ? (ev1 * inv_s) : -2.0f;
    }
    __syncthreads();

    u32 eff_k = (top_k <= 16u) ? top_k : 16u;
    if (eff_k > num_experts) eff_k = num_experts;

    for (u32 k = 0u; k < eff_k; ++k) {
        float bv = -4.0f;
        u32 bi = 0xffffffffu;
        if (e0 < num_experts) {
            bv = s_scores[e0];
            bi = e0;
        }
        if (e1 < num_experts) {
            float v1 = s_scores[e1];
            if (v1 > bv || (v1 == bv && e1 < bi)) {
                bv = v1;
                bi = e1;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            u32 oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_warp_v[warp] = bv;
            s_warp_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float best_v = s_warp_v[0];
            u32 best_i = s_warp_i[0];
#pragma unroll
            for (u32 w = 1u; w < 8u; ++w) {
                float cv = s_warp_v[w];
                u32 ci = s_warp_i[w];
                if (cv > best_v || (cv == best_v && ci < best_i)) {
                    best_v = cv;
                    best_i = ci;
                }
            }
            if (best_i >= num_experts) best_i = 0u;
            float clean_w = (best_v >= 0.0f) ? best_v : 0.0f;
            top_ids[(u64)tok * (u64)top_k + (u64)k] = best_i;
            s_top_w[k] = clean_w;
            s_scores[best_i] = -3.0f;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        for (u32 k = eff_k; k < top_k; ++k) {
            top_ids[(u64)tok * (u64)top_k + (u64)k] = 0u;
            top_weights[(u64)tok * (u64)top_k + (u64)k] = 0.0f;
        }
        float w_sum = 0.0f;
        if (norm_weights) {
            for (u32 k = 0u; k < eff_k; ++k) {
                w_sum += s_top_w[k];
            }
        }
        float inv_w = ((norm_weights && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f) * weights_scale;
        for (u32 k = 0u; k < eff_k; ++k) {
            top_weights[(u64)tok * (u64)top_k + (u64)k] = s_top_w[k] * inv_w;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_shexp_gate_sigmoid_f32(
    const void* __restrict__ x,
    const void* __restrict__ w_shexp,
    float* __restrict__ out_gate,
    u32 num_tokens,
    u32 hidden_size,
    u32 x_dtype,
    u32 w_dtype
) {
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) return;
    __shared__ float s_warp[8];

    u32 tid = threadIdx.x;
    u64 x_base = (u64)tok * (u64)hidden_size;
    float acc = 0.0f;
    for (u32 d = tid; d < hidden_size; d += 256u) {
        float xv = sm89_moe_read_elem(x, x_base + (u64)d, x_dtype);
        float wv = sm89_moe_read_elem(w_shexp, (u64)d, w_dtype);
        acc = fmaf(xv, wv, acc);
    }
    float sum = sm89_moe_block_sum_256(acc, s_warp);
    if (tid == 0u) {
        out_gate[tok] = sm89_moe_sigmoid(sum);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_moe_combine_f32(
    const float* __restrict__ expert_outs,
    const float* __restrict__ top_weights,
    const float* __restrict__ routed_out,
    const void* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate,
    float* __restrict__ out,
    u32 num_tokens,
    u32 hidden_size,
    u32 top_k,
    u32 shexp_dtype
) {
    u64 total = (u64)num_tokens * (u64)hidden_size;
    u64 idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (idx >= total) return;

    u32 tok = (u32)(idx / (u64)hidden_size);
    u32 d = (u32)(idx - (u64)tok * (u64)hidden_size);

    float acc = routed_out ? routed_out[idx] : 0.0f;
    if (expert_outs && top_weights) {
        u64 w_base = (u64)tok * (u64)top_k;
        u64 e_base = w_base * (u64)hidden_size + (u64)d;
        for (u32 k = 0u; k < top_k; ++k) {
            float wk = top_weights[w_base + (u64)k];
            float ev = expert_outs[e_base + (u64)k * (u64)hidden_size];
            acc = fmaf(wk, ev, acc);
        }
    }
    if (shexp_out) {
        float g = shexp_gate ? shexp_gate[tok] : 1.0f;
        float sv = sm89_moe_read_elem(shexp_out, idx, shexp_dtype);
        acc = fmaf(sv, g, acc);
    }
    out[idx] = acc;
}

template <bool IS_BF16>
__device__ __forceinline__ void sm89_moe_gate_up_swiglu_half_impl(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 x_dtype
) {
    u32 row_blocks = (ff_size + 3u) >> 2;
    u32 total_tasks = num_tokens * top_k;
    u32 task = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - task * row_blocks;
    if (task >= total_tasks) return;

    u32 eid = top_ids[task];
    if (eid >= num_experts) return;
    u64 eptr = expert_ptrs[eid];
    if (eptr == 0ull) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= ff_size) return;

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes(x_dtype));
    u64 row_bytes = (u64)hidden_size * 2ull;
    const u8* wg_bytes = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_bytes = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (((hidden_size & 7u) == 0u) && ((((u64)wg_bytes | (u64)wu_bytes) & 15ull) == 0ull)) {
        const u16* wg_row = (const u16*)wg_bytes;
        const u16* wu_row = (const u16*)wu_bytes;
        bool x_bf16_vec = (x_dtype == 1u) && (((u64)x_tok & 15ull) == 0ull);
        for (u32 col = lane * 8u; col < hidden_size; col += 256u) {
            uint4 wgv = *(const uint4*)(wg_row + col);
            uint4 wuv = *(const uint4*)(wu_row + col);
            float x0, x1, x2, x3, x4, x5, x6, x7;
            if (x_bf16_vec) {
                uint4 xv = *(const uint4*)((const u16*)x_tok + col);
                sm89_moe_bf16x2_to_f32x2(xv.x, x0, x1);
                sm89_moe_bf16x2_to_f32x2(xv.y, x2, x3);
                sm89_moe_bf16x2_to_f32x2(xv.z, x4, x5);
                sm89_moe_bf16x2_to_f32x2(xv.w, x6, x7);
            } else {
                x0 = sm89_moe_read_elem(x_tok, col, x_dtype);
                x1 = sm89_moe_read_elem(x_tok, col + 1u, x_dtype);
                x2 = sm89_moe_read_elem(x_tok, col + 2u, x_dtype);
                x3 = sm89_moe_read_elem(x_tok, col + 3u, x_dtype);
                x4 = sm89_moe_read_elem(x_tok, col + 4u, x_dtype);
                x5 = sm89_moe_read_elem(x_tok, col + 5u, x_dtype);
                x6 = sm89_moe_read_elem(x_tok, col + 6u, x_dtype);
                x7 = sm89_moe_read_elem(x_tok, col + 7u, x_dtype);
            }
            acc_g = sm89_moe_dot_half_pair<IS_BF16>(wgv.x, x0, x1, acc_g);
            acc_g = sm89_moe_dot_half_pair<IS_BF16>(wgv.y, x2, x3, acc_g);
            acc_g = sm89_moe_dot_half_pair<IS_BF16>(wgv.z, x4, x5, acc_g);
            acc_g = sm89_moe_dot_half_pair<IS_BF16>(wgv.w, x6, x7, acc_g);
            acc_u = sm89_moe_dot_half_pair<IS_BF16>(wuv.x, x0, x1, acc_u);
            acc_u = sm89_moe_dot_half_pair<IS_BF16>(wuv.y, x2, x3, acc_u);
            acc_u = sm89_moe_dot_half_pair<IS_BF16>(wuv.z, x4, x5, acc_u);
            acc_u = sm89_moe_dot_half_pair<IS_BF16>(wuv.w, x6, x7, acc_u);
        }
    } else {
        for (u32 col = lane; col < hidden_size; col += 32u) {
            float xv = sm89_moe_read_elem(x_tok, col, x_dtype);
            u16 gb = sm89_moe_load_u16_unaligned(wg_bytes + (u64)col * 2ull);
            u16 ub = sm89_moe_load_u16_unaligned(wu_bytes + (u64)col * 2ull);
            float fg = IS_BF16 ? bf16_to_f32(gb) : f16_to_f32(gb);
            float fu = IS_BF16 ? bf16_to_f32(ub) : f16_to_f32(ub);
            acc_g = fmaf(fg, xv, acc_g);
            acc_u = fmaf(fu, xv, acc_u);
        }
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_gate_up_swiglu_bf16(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 x_dtype
) {
    sm89_moe_gate_up_swiglu_half_impl<true>(
        x, expert_ptrs, top_ids, inter_out, up_offset_bytes,
        num_tokens, top_k, num_experts, hidden_size, ff_size, x_dtype
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_gate_up_swiglu_f16(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 x_dtype
) {
    sm89_moe_gate_up_swiglu_half_impl<false>(
        x, expert_ptrs, top_ids, inter_out, up_offset_bytes,
        num_tokens, top_k, num_experts, hidden_size, ff_size, x_dtype
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_gate_up_swiglu_q8_0(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 x_dtype
) {
    u32 row_blocks = (ff_size + 3u) >> 2;
    u32 total_tasks = num_tokens * top_k;
    u32 task = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - task * row_blocks;
    if (task >= total_tasks) return;

    u32 eid = top_ids[task];
    if (eid >= num_experts) return;
    u64 eptr = expert_ptrs[eid];
    if (eptr == 0ull) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= ff_size) return;

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes(x_dtype));
    u32 n_blocks = hidden_size >> 5;
    u64 row_bytes = (u64)n_blocks * 34ull;
    const u8* wg_row = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_row = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;

    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    bool x_aligned8 = (((u64)x_tok) & 7ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 b_base = 0u; b_base < n_blocks; b_base += 4u) {
        u32 b = b_base + sub;
        if (b < n_blocks) {
            u32 col = (b << 5) + (in_sub << 2);
            float x0, x1, x2, x3;
            sm89_moe_read_act_quad(x_tok, col, x_dtype, x_aligned8, x0, x1, x2, x3);
            u64 off = (u64)b * 34ull;
            acc_g = sm89_moe_dot_q8_0_sub4(wg_row + off, in_sub, x0, x1, x2, x3, acc_g);
            acc_u = sm89_moe_dot_q8_0_sub4(wu_row + off, in_sub, x0, x1, x2, x3, acc_u);
        }
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_gate_up_swiglu_q4_k(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 x_dtype
) {
    u32 row_blocks = (ff_size + 3u) >> 2;
    u32 total_tasks = num_tokens * top_k;
    u32 task = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - task * row_blocks;
    if (task >= total_tasks) return;

    u32 eid = top_ids[task];
    if (eid >= num_experts) return;
    u64 eptr = expert_ptrs[eid];
    if (eptr == 0ull) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= ff_size) return;

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes(x_dtype));
    u32 n_sb = hidden_size >> 8;
    u64 row_bytes = (u64)n_sb * 144ull;
    const u8* wg_row = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_row = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;

    u32 chunk = lane >> 3;
    u32 l_base = (lane & 7u) << 2;
    bool x_aligned8 = (((u64)x_tok) & 7ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 c_lo = (sb << 8) + chunk * 64u + l_base;
        u32 c_hi = c_lo + 32u;
        float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
        sm89_moe_read_act_quad(x_tok, c_lo, x_dtype, x_aligned8, xl0, xl1, xl2, xl3);
        sm89_moe_read_act_quad(x_tok, c_hi, x_dtype, x_aligned8, xh0, xh1, xh2, xh3);
        float xl_sum = (xl0 + xl1) + (xl2 + xl3);
        float xh_sum = (xh0 + xh1) + (xh2 + xh3);
        u64 off = (u64)sb * 144ull;
        acc_g = sm89_moe_dot_q4_k_lane(
            wg_row + off, lane, chunk,
            xl0, xl1, xl2, xl3, xl_sum,
            xh0, xh1, xh2, xh3, xh_sum, acc_g
        );
        acc_u = sm89_moe_dot_q4_k_lane(
            wu_row + off, lane, chunk,
            xl0, xl1, xl2, xl3, xl_sum,
            xh0, xh1, xh2, xh3, xh_sum, acc_u
        );
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_gate_up_swiglu_q5_k(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 x_dtype
) {
    u32 row_blocks = (ff_size + 3u) >> 2;
    u32 total_tasks = num_tokens * top_k;
    u32 task = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - task * row_blocks;
    if (task >= total_tasks) return;

    u32 eid = top_ids[task];
    if (eid >= num_experts) return;
    u64 eptr = expert_ptrs[eid];
    if (eptr == 0ull) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= ff_size) return;

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes(x_dtype));
    u32 n_sb = hidden_size >> 8;
    u64 row_bytes = (u64)n_sb * 176ull;
    const u8* wg_row = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_row = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;

    u32 chunk = lane >> 3;
    u32 l_base = (lane & 7u) << 2;
    bool x_aligned8 = (((u64)x_tok) & 7ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 c_lo = (sb << 8) + chunk * 64u + l_base;
        u32 c_hi = c_lo + 32u;
        float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
        sm89_moe_read_act_quad(x_tok, c_lo, x_dtype, x_aligned8, xl0, xl1, xl2, xl3);
        sm89_moe_read_act_quad(x_tok, c_hi, x_dtype, x_aligned8, xh0, xh1, xh2, xh3);
        float xl_sum = (xl0 + xl1) + (xl2 + xl3);
        float xh_sum = (xh0 + xh1) + (xh2 + xh3);
        u64 off = (u64)sb * 176ull;
        acc_g = sm89_moe_dot_q5_k_lane(
            wg_row + off, lane, chunk, l_base,
            xl0, xl1, xl2, xl3, xl_sum,
            xh0, xh1, xh2, xh3, xh_sum, acc_g
        );
        acc_u = sm89_moe_dot_q5_k_lane(
            wu_row + off, lane, chunk, l_base,
            xl0, xl1, xl2, xl3, xl_sum,
            xh0, xh1, xh2, xh3, xh_sum, acc_u
        );
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_gate_up_swiglu_q6_k(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 x_dtype
) {
    u32 row_blocks = (ff_size + 3u) >> 2;
    u32 total_tasks = num_tokens * top_k;
    u32 task = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - task * row_blocks;
    if (task >= total_tasks) return;

    u32 eid = top_ids[task];
    if (eid >= num_experts) return;
    u64 eptr = expert_ptrs[eid];
    if (eptr == 0ull) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= ff_size) return;

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes(x_dtype));
    u32 n_sb = hidden_size >> 8;
    u64 row_bytes = (u64)n_sb * 210ull;
    const u8* wg_row = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_row = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;

    u32 half = lane >> 4;
    u32 lh = (lane & 15u) << 1;
    u32 is = (lane & 15u) >> 3;
    bool x_aligned4 = (((u64)x_tok) & 3ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 c0 = (sb << 8) + half * 128u + lh;
        float x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1;
        sm89_moe_read_act_pair(x_tok, c0, x_dtype, x_aligned4, x1_0, x1_1);
        sm89_moe_read_act_pair(x_tok, c0 + 32u, x_dtype, x_aligned4, x2_0, x2_1);
        sm89_moe_read_act_pair(x_tok, c0 + 64u, x_dtype, x_aligned4, x3_0, x3_1);
        sm89_moe_read_act_pair(x_tok, c0 + 96u, x_dtype, x_aligned4, x4_0, x4_1);
        u64 off = (u64)sb * 210ull;
        acc_g = sm89_moe_dot_q6_k_lane(
            wg_row + off, half, lh, is,
            x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1, acc_g
        );
        acc_u = sm89_moe_dot_q6_k_lane(
            wu_row + off, half, lh, is,
            x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1, acc_u
        );
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_gate_up_swiglu_mxfp4(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 x_dtype
) {
    u32 row_blocks = (ff_size + 3u) >> 2;
    u32 total_tasks = num_tokens * top_k;
    u32 task = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - task * row_blocks;
    if (task >= total_tasks) return;

    u32 eid = top_ids[task];
    if (eid >= num_experts) return;
    u64 eptr = expert_ptrs[eid];
    if (eptr == 0ull) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= ff_size) return;

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes(x_dtype));
    u32 n_blocks = hidden_size >> 5;
    u64 row_bytes = (u64)n_blocks * 17ull;
    const u8* wg_row = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_row = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;

    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    bool x_aligned4 = (((u64)x_tok) & 3ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 b_base = 0u; b_base < n_blocks; b_base += 4u) {
        u32 b = b_base + sub;
        if (b < n_blocks) {
            u32 c_lo = (b << 5) + (in_sub << 1);
            float xl0, xl1, xh0, xh1;
            sm89_moe_read_act_pair(x_tok, c_lo, x_dtype, x_aligned4, xl0, xl1);
            sm89_moe_read_act_pair(x_tok, c_lo + 16u, x_dtype, x_aligned4, xh0, xh1);
            u64 off = (u64)b * 17ull;
            acc_g = sm89_moe_dot_mxfp4_sub(wg_row + off, in_sub, xl0, xl1, xh0, xh1, acc_g);
            acc_u = sm89_moe_dot_mxfp4_sub(wu_row + off, in_sub, xl0, xl1, xh0, xh1, acc_u);
        }
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_gate_up_swiglu_nvfp4(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ expert_gate_scales,
    const float* __restrict__ expert_up_scales,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 x_dtype,
    u32 ggml_interleaved,
    float gate_scale,
    float up_scale
) {
    u32 row_blocks = (ff_size + 3u) >> 2;
    u32 total_tasks = num_tokens * top_k;
    u32 task = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - task * row_blocks;
    if (task >= total_tasks) return;

    u32 eid = top_ids[task];
    if (eid >= num_experts) return;
    u64 eptr = expert_ptrs[eid];
    if (eptr == 0ull) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= ff_size) return;

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes(x_dtype));
    u64 row_bytes = (u64)(hidden_size >> 4) * 9ull;
    const u8* wg_row = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_row = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;
    float sc_g = expert_gate_scales ? (gate_scale * expert_gate_scales[eid]) : gate_scale;
    float sc_u = expert_up_scales ? (up_scale * expert_up_scales[eid]) : up_scale;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (u32 col = lane; col < hidden_size; col += 32u) {
        float xv = sm89_moe_read_elem(x_tok, col, x_dtype);
        acc_g = fmaf(sm89_moe_decode_nvfp4_elem(wg_row, col, ggml_interleaved, sc_g), xv, acc_g);
        acc_u = fmaf(sm89_moe_decode_nvfp4_elem(wu_row, col, ggml_interleaved, sc_u), xv, acc_u);
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void sm89_moe_down_accum_half_impl(
    const float* __restrict__ inter,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    u64 down_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 accumulate
) {
    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= hidden_size) return;

    u64 row_bytes = (u64)ff_size * 2ull;
    float total = (accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        if (eid >= num_experts) continue;
        u64 eptr = expert_ptrs[eid];
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        const u8* wd_bytes = (const u8*)eptr + down_offset_bytes + (u64)row * row_bytes;
        float acc = 0.0f;

        if (((ff_size & 7u) == 0u) && ((((u64)wd_bytes | (u64)iv) & 15ull) == 0ull)) {
            const u16* wd_row = (const u16*)wd_bytes;
            for (u32 col = lane * 8u; col < ff_size; col += 256u) {
                uint4 wv = *(const uint4*)(wd_row + col);
                float4 x0 = *(const float4*)(iv + col);
                float4 x1 = *(const float4*)(iv + col + 4u);
                acc = sm89_moe_dot_half_pair<IS_BF16>(wv.x, x0.x, x0.y, acc);
                acc = sm89_moe_dot_half_pair<IS_BF16>(wv.y, x0.z, x0.w, acc);
                acc = sm89_moe_dot_half_pair<IS_BF16>(wv.z, x1.x, x1.y, acc);
                acc = sm89_moe_dot_half_pair<IS_BF16>(wv.w, x1.z, x1.w, acc);
            }
        } else {
            for (u32 col = lane; col < ff_size; col += 32u) {
                u16 wb = sm89_moe_load_u16_unaligned(wd_bytes + (u64)col * 2ull);
                float fw = IS_BF16 ? bf16_to_f32(wb) : f16_to_f32(wb);
                acc = fmaf(fw, iv[col], acc);
            }
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) {
            total = fmaf(wk, sum, total);
        }
    }

    if (lane == 0u) {
        out[(u64)tok * (u64)hidden_size + (u64)row] = total;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_down_accum_bf16(
    const float* __restrict__ inter,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    u64 down_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 accumulate
) {
    sm89_moe_down_accum_half_impl<true>(
        inter, expert_ptrs, top_ids, top_weights, out, down_offset_bytes,
        num_tokens, top_k, num_experts, hidden_size, ff_size, accumulate
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_down_accum_f16(
    const float* __restrict__ inter,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    u64 down_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 accumulate
) {
    sm89_moe_down_accum_half_impl<false>(
        inter, expert_ptrs, top_ids, top_weights, out, down_offset_bytes,
        num_tokens, top_k, num_experts, hidden_size, ff_size, accumulate
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_down_accum_q8_0(
    const float* __restrict__ inter,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    u64 down_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 accumulate
) {
    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= hidden_size) return;

    u32 n_blocks = ff_size >> 5;
    u64 row_bytes = (u64)n_blocks * 34ull;
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    float total = (accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        if (eid >= num_experts) continue;
        u64 eptr = expert_ptrs[eid];
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_aligned8 = (((u64)iv) & 7ull) == 0ull;
        const u8* wd_row = (const u8*)eptr + down_offset_bytes + (u64)row * row_bytes;
        float acc = 0.0f;

        for (u32 b_base = 0u; b_base < n_blocks; b_base += 4u) {
            u32 b = b_base + sub;
            if (b < n_blocks) {
                u32 col = (b << 5) + (in_sub << 2);
                float x0, x1, x2, x3;
                sm89_moe_read_act_quad(iv, col, 0u, iv_aligned8, x0, x1, x2, x3);
                acc = sm89_moe_dot_q8_0_sub4(wd_row + (u64)b * 34ull, in_sub, x0, x1, x2, x3, acc);
            }
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) {
            total = fmaf(wk, sum, total);
        }
    }

    if (lane == 0u) {
        out[(u64)tok * (u64)hidden_size + (u64)row] = total;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_down_accum_q4_k(
    const float* __restrict__ inter,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    u64 down_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 accumulate
) {
    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= hidden_size) return;

    u32 n_sb = ff_size >> 8;
    u64 row_bytes = (u64)n_sb * 144ull;
    u32 chunk = lane >> 3;
    u32 l_base = (lane & 7u) << 2;
    float total = (accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        if (eid >= num_experts) continue;
        u64 eptr = expert_ptrs[eid];
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_aligned8 = (((u64)iv) & 7ull) == 0ull;
        const u8* wd_row = (const u8*)eptr + down_offset_bytes + (u64)row * row_bytes;
        float acc = 0.0f;

        for (u32 sb = 0u; sb < n_sb; ++sb) {
            u32 c_lo = (sb << 8) + chunk * 64u + l_base;
            u32 c_hi = c_lo + 32u;
            float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
            sm89_moe_read_act_quad(iv, c_lo, 0u, iv_aligned8, xl0, xl1, xl2, xl3);
            sm89_moe_read_act_quad(iv, c_hi, 0u, iv_aligned8, xh0, xh1, xh2, xh3);
            float xl_sum = (xl0 + xl1) + (xl2 + xl3);
            float xh_sum = (xh0 + xh1) + (xh2 + xh3);
            acc = sm89_moe_dot_q4_k_lane(
                wd_row + (u64)sb * 144ull, lane, chunk,
                xl0, xl1, xl2, xl3, xl_sum,
                xh0, xh1, xh2, xh3, xh_sum, acc
            );
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) {
            total = fmaf(wk, sum, total);
        }
    }

    if (lane == 0u) {
        out[(u64)tok * (u64)hidden_size + (u64)row] = total;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_down_accum_q5_k(
    const float* __restrict__ inter,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    u64 down_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 accumulate
) {
    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= hidden_size) return;

    u32 n_sb = ff_size >> 8;
    u64 row_bytes = (u64)n_sb * 176ull;
    u32 chunk = lane >> 3;
    u32 l_base = (lane & 7u) << 2;
    float total = (accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        if (eid >= num_experts) continue;
        u64 eptr = expert_ptrs[eid];
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_aligned8 = (((u64)iv) & 7ull) == 0ull;
        const u8* wd_row = (const u8*)eptr + down_offset_bytes + (u64)row * row_bytes;
        float acc = 0.0f;

        for (u32 sb = 0u; sb < n_sb; ++sb) {
            u32 c_lo = (sb << 8) + chunk * 64u + l_base;
            u32 c_hi = c_lo + 32u;
            float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
            sm89_moe_read_act_quad(iv, c_lo, 0u, iv_aligned8, xl0, xl1, xl2, xl3);
            sm89_moe_read_act_quad(iv, c_hi, 0u, iv_aligned8, xh0, xh1, xh2, xh3);
            float xl_sum = (xl0 + xl1) + (xl2 + xl3);
            float xh_sum = (xh0 + xh1) + (xh2 + xh3);
            acc = sm89_moe_dot_q5_k_lane(
                wd_row + (u64)sb * 176ull, lane, chunk, l_base,
                xl0, xl1, xl2, xl3, xl_sum,
                xh0, xh1, xh2, xh3, xh_sum, acc
            );
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) {
            total = fmaf(wk, sum, total);
        }
    }

    if (lane == 0u) {
        out[(u64)tok * (u64)hidden_size + (u64)row] = total;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_down_accum_q6_k(
    const float* __restrict__ inter,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    u64 down_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 accumulate
) {
    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= hidden_size) return;

    u32 n_sb = ff_size >> 8;
    u64 row_bytes = (u64)n_sb * 210ull;
    u32 half = lane >> 4;
    u32 lh = (lane & 15u) << 1;
    u32 is = (lane & 15u) >> 3;
    float total = (accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        if (eid >= num_experts) continue;
        u64 eptr = expert_ptrs[eid];
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_aligned4 = (((u64)iv) & 3ull) == 0ull;
        const u8* wd_row = (const u8*)eptr + down_offset_bytes + (u64)row * row_bytes;
        float acc = 0.0f;

        for (u32 sb = 0u; sb < n_sb; ++sb) {
            u32 c0 = (sb << 8) + half * 128u + lh;
            float x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1;
            sm89_moe_read_act_pair(iv, c0, 0u, iv_aligned4, x1_0, x1_1);
            sm89_moe_read_act_pair(iv, c0 + 32u, 0u, iv_aligned4, x2_0, x2_1);
            sm89_moe_read_act_pair(iv, c0 + 64u, 0u, iv_aligned4, x3_0, x3_1);
            sm89_moe_read_act_pair(iv, c0 + 96u, 0u, iv_aligned4, x4_0, x4_1);
            acc = sm89_moe_dot_q6_k_lane(
                wd_row + (u64)sb * 210ull, half, lh, is,
                x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1, acc
            );
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) {
            total = fmaf(wk, sum, total);
        }
    }

    if (lane == 0u) {
        out[(u64)tok * (u64)hidden_size + (u64)row] = total;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_down_accum_mxfp4(
    const float* __restrict__ inter,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    float* __restrict__ out,
    u64 down_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 accumulate
) {
    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= hidden_size) return;

    u32 n_blocks = ff_size >> 5;
    u64 row_bytes = (u64)n_blocks * 17ull;
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    float total = (accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        if (eid >= num_experts) continue;
        u64 eptr = expert_ptrs[eid];
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_aligned4 = (((u64)iv) & 3ull) == 0ull;
        const u8* wd_row = (const u8*)eptr + down_offset_bytes + (u64)row * row_bytes;
        float acc = 0.0f;

        for (u32 b_base = 0u; b_base < n_blocks; b_base += 4u) {
            u32 b = b_base + sub;
            if (b < n_blocks) {
                u32 c_lo = (b << 5) + (in_sub << 1);
                float xl0, xl1, xh0, xh1;
                sm89_moe_read_act_pair(iv, c_lo, 0u, iv_aligned4, xl0, xl1);
                sm89_moe_read_act_pair(iv, c_lo + 16u, 0u, iv_aligned4, xh0, xh1);
                acc = sm89_moe_dot_mxfp4_sub(wd_row + (u64)b * 17ull, in_sub, xl0, xl1, xh0, xh1, acc);
            }
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) {
            total = fmaf(wk, sum, total);
        }
    }

    if (lane == 0u) {
        out[(u64)tok * (u64)hidden_size + (u64)row] = total;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_moe_down_accum_nvfp4(
    const float* __restrict__ inter,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ expert_down_scales,
    float* __restrict__ out,
    u64 down_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size,
    u32 ggml_interleaved,
    float down_scale,
    u32 accumulate
) {
    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    if (row >= hidden_size) return;

    u64 row_bytes = (u64)(ff_size >> 4) * 9ull;
    float total = (accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        if (eid >= num_experts) continue;
        u64 eptr = expert_ptrs[eid];
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        const u8* wd_row = (const u8*)eptr + down_offset_bytes + (u64)row * row_bytes;
        float sc_d = expert_down_scales ? (down_scale * expert_down_scales[eid]) : down_scale;
        float acc = 0.0f;

        for (u32 col = lane; col < ff_size; col += 32u) {
            acc = fmaf(sm89_moe_decode_nvfp4_elem(wd_row, col, ggml_interleaved, sc_d), iv[col], acc);
        }
        float sum = warp_reduce_sum(acc);
        if (lane == 0u) {
            total = fmaf(wk, sum, total);
        }
    }

    if (lane == 0u) {
        out[(u64)tok * (u64)hidden_size + (u64)row] = total;
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_hc_read_f32(
    const float* __restrict__ r_streams,
    const void* __restrict__ norm_w,
    const void* __restrict__ down_w,
    const void* __restrict__ down_scales,
    const void* __restrict__ up_w,
    const void* __restrict__ up_scales,
    const void* __restrict__ inject_w,
    const float* __restrict__ pre_gates,
    const float* __restrict__ pre_inject,
    const float* __restrict__ r_mix_w,
    float* __restrict__ r_mixed_out,
    float* __restrict__ x_in_out,
    float* __restrict__ inject_scale_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count,
    u32 hc_lr,
    u32 norm_w_dtype,
    u32 down_w_dtype,
    u32 down_scale_dtype,
    u32 up_w_dtype,
    u32 up_scale_dtype,
    u32 inject_w_dtype,
    u32 r_mix_per_token,
    float eps
) {
    u32 tok = blockIdx.x;
    if (tok >= num_tokens || hidden_size == 0u || hc_count == 0u || hc_count > 8u) return;

    __shared__ float s_xn[8192];
    __shared__ float s_lo[256];
    __shared__ float s_warp[8];
    __shared__ float s_inv[8];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 hc_dim = hc_count * hidden_size;
    bool use_smem_xn = (hc_dim <= 8192u);
    float inv_hc = 1.0f / (float)hc_count;
    const float* r_tok = r_streams + (u64)tok * (u64)hc_dim;

    for (u32 c = 0u; c < hc_count; ++c) {
        u32 s_off = c * hidden_size;
        float sq = 0.0f;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            float v = r_tok[s_off + d];
            sq = fmaf(v, v, sq);
        }
        float tot_sq = sm89_moe_block_sum_256(sq, s_warp);
        float inv = rsqrtf(tot_sq / (float)hidden_size + eps);
        if (tid == 0u) {
            s_inv[c] = inv;
        }
        if (use_smem_xn) {
            for (u32 d = tid; d < hidden_size; d += 256u) {
                float wn = sm89_moe_read_elem(norm_w, (u64)(s_off + d), norm_w_dtype);
                s_xn[s_off + d] = r_tok[s_off + d] * inv * wn;
            }
        }
        __syncthreads();
    }

    if (r_mixed_out) {
        float* rm_tok = r_mixed_out + (u64)tok * (u64)hc_dim;
        if (!r_mix_w) {
            for (u32 i = tid; i < hc_dim; i += 256u) {
                rm_tok[i] = r_tok[i];
            }
        } else {
            const float* mw = r_mix_per_token
                ? (r_mix_w + (u64)tok * (u64)(hc_count * hc_count))
                : r_mix_w;
            for (u32 s = 0u; s < hc_count; ++s) {
                for (u32 d = tid; d < hidden_size; d += 256u) {
                    float acc = 0.0f;
                    for (u32 c = 0u; c < hc_count; ++c) {
                        acc = fmaf(mw[s * hc_count + c], r_tok[c * hidden_size + d], acc);
                    }
                    rm_tok[s * hidden_size + d] = acc;
                }
            }
        }
    }

    if (!pre_gates && down_w && hc_lr > 0u) {
        u32 eff_lr = (hc_lr <= 256u) ? hc_lr : 256u;
        for (u32 r_base = 0u; r_base < eff_lr; r_base += 8u) {
            u32 r = r_base + warp;
            if (r < eff_lr) {
                u64 w_row_off = (u64)r * (u64)hc_dim;
                float acc = 0.0f;
                if (use_smem_xn) {
                    for (u32 k = lane; k < hc_dim; k += 32u) {
                        float wv = sm89_moe_read_elem(down_w, w_row_off + (u64)k, down_w_dtype);
                        acc = fmaf(wv, s_xn[k], acc);
                    }
                } else {
                    for (u32 k = lane; k < hc_dim; k += 32u) {
                        u32 c = k / hidden_size;
                        float wn = sm89_moe_read_elem(norm_w, (u64)k, norm_w_dtype);
                        float xnv = r_tok[k] * s_inv[c] * wn;
                        float wv = sm89_moe_read_elem(down_w, w_row_off + (u64)k, down_w_dtype);
                        acc = fmaf(wv, xnv, acc);
                    }
                }
                float sum = warp_reduce_sum(acc);
                if (lane == 0u) {
                    float dsc = down_scales
                        ? sm89_moe_read_elem(down_scales, (u64)r, down_scale_dtype)
                        : 1.0f;
                    s_lo[r] = sm89_moe_silu(sum * dsc * inv_hc);
                }
            }
        }
    }
    __syncthreads();

    if (inject_scale_out) {
        if (pre_inject) {
            for (u32 c = tid; c < hc_count; c += 256u) {
                inject_scale_out[(u64)tok * (u64)hc_count + (u64)c] =
                    pre_inject[(u64)tok * (u64)hc_count + (u64)c];
            }
        } else if (inject_w) {
            if (warp < hc_count) {
                u32 c = warp;
                u64 iw_off = (u64)c * (u64)hc_dim;
                float acc = 0.0f;
                if (use_smem_xn) {
                    for (u32 k = lane; k < hc_dim; k += 32u) {
                        float wv = sm89_moe_read_elem(inject_w, iw_off + (u64)k, inject_w_dtype);
                        acc = fmaf(wv, s_xn[k], acc);
                    }
                } else {
                    for (u32 k = lane; k < hc_dim; k += 32u) {
                        u32 sc_idx = k / hidden_size;
                        float wn = sm89_moe_read_elem(norm_w, (u64)k, norm_w_dtype);
                        float xnv = r_tok[k] * s_inv[sc_idx] * wn;
                        float wv = sm89_moe_read_elem(inject_w, iw_off + (u64)k, inject_w_dtype);
                        acc = fmaf(wv, xnv, acc);
                    }
                }
                float sum = warp_reduce_sum(acc);
                if (lane == 0u) {
                    inject_scale_out[(u64)tok * (u64)hc_count + (u64)c] =
                        2.0f * sm89_moe_sigmoid(sum * inv_hc);
                }
            }
        } else {
            for (u32 c = tid; c < hc_count; c += 256u) {
                inject_scale_out[(u64)tok * (u64)hc_count + (u64)c] = 1.0f;
            }
        }
    }

    if (x_in_out) {
        u32 eff_lr = (hc_lr <= 256u) ? hc_lr : 256u;
        for (u32 d = warp; d < hidden_size; d += 8u) {
            float mix_sum = 0.0f;
            for (u32 c = 0u; c < hc_count; ++c) {
                u32 col_idx = c * hidden_size + d;
                float usum = 0.0f;
                if (!pre_gates && down_w && up_w && eff_lr > 0u) {
                    u64 uw_off = (u64)col_idx * (u64)hc_lr;
                    float uacc = 0.0f;
                    for (u32 r = lane; r < eff_lr; r += 32u) {
                        float uw = sm89_moe_read_elem(up_w, uw_off + (u64)r, up_w_dtype);
                        uacc = fmaf(uw, s_lo[r], uacc);
                    }
                    usum = warp_reduce_sum(uacc);
                }
                if (lane == 0u) {
                    float gate = 1.0f;
                    if (pre_gates) {
                        gate = pre_gates[(u64)tok * (u64)hc_dim + (u64)col_idx];
                    } else if (up_w && eff_lr > 0u) {
                        float usc = up_scales
                            ? sm89_moe_read_elem(up_scales, (u64)col_idx, up_scale_dtype)
                            : 1.0f;
                        gate = sm89_moe_sigmoid(usum * usc);
                    }
                    float xnv = use_smem_xn
                        ? s_xn[col_idx]
                        : (r_tok[col_idx] * s_inv[c] * sm89_moe_read_elem(norm_w, (u64)col_idx, norm_w_dtype));
                    mix_sum = fmaf(xnv, gate, mix_sum);
                }
            }
            if (lane == 0u) {
                x_in_out[(u64)tok * (u64)hidden_size + (u64)d] = mix_sum * inv_hc;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_hc_write_f32(
    const float* __restrict__ r_mixed,
    const float* __restrict__ inject_scale,
    const void* __restrict__ block_out,
    float* __restrict__ r_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count,
    u32 block_out_dtype
) {
    u32 hc_dim = hc_count * hidden_size;
    u64 total = (u64)num_tokens * (u64)hc_dim;
    u64 idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (idx >= total || hidden_size == 0u || hc_count == 0u) return;

    u32 tok = (u32)(idx / (u64)hc_dim);
    u32 rem = (u32)(idx - (u64)tok * (u64)hc_dim);
    u32 s = rem / hidden_size;
    u32 d = rem - s * hidden_size;

    float rm = r_mixed[idx];
    float isc = inject_scale ? inject_scale[(u64)tok * (u64)hc_count + (u64)s] : 1.0f;
    float bv = sm89_moe_read_elem(block_out, (u64)tok * (u64)hidden_size + (u64)d, block_out_dtype);
    r_out[idx] = fmaf(isc, bv, rm);
}

extern "C" __global__ __launch_bounds__(256) void sm89_gdn_conv1d_silu_f32(
    const void* __restrict__ qkv_in,
    const void* __restrict__ conv_w,
    const void* __restrict__ conv_bias,
    float* __restrict__ conv_state,
    float* __restrict__ out,
    u32 num_tokens,
    u32 channels,
    u32 kernel_size,
    u32 in_stride,
    u32 out_stride,
    u32 in_dtype,
    u32 w_dtype,
    u32 bias_dtype
) {
    u32 ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= channels || num_tokens == 0u || kernel_size == 0u || kernel_size > 8u) return;

    u32 h_len = kernel_size - 1u;
    u64 w_base = (u64)ch * (u64)kernel_size;
    float w7 = sm89_moe_read_elem(conv_w, w_base + (u64)(kernel_size - 1u), w_dtype);
    float w6 = (kernel_size >= 2u) ? sm89_moe_read_elem(conv_w, w_base + (u64)(kernel_size - 2u), w_dtype) : 0.0f;
    float w5 = (kernel_size >= 3u) ? sm89_moe_read_elem(conv_w, w_base + (u64)(kernel_size - 3u), w_dtype) : 0.0f;
    float w4 = (kernel_size >= 4u) ? sm89_moe_read_elem(conv_w, w_base + (u64)(kernel_size - 4u), w_dtype) : 0.0f;
    float w3 = (kernel_size >= 5u) ? sm89_moe_read_elem(conv_w, w_base + (u64)(kernel_size - 5u), w_dtype) : 0.0f;
    float w2 = (kernel_size >= 6u) ? sm89_moe_read_elem(conv_w, w_base + (u64)(kernel_size - 6u), w_dtype) : 0.0f;
    float w1 = (kernel_size >= 7u) ? sm89_moe_read_elem(conv_w, w_base + (u64)(kernel_size - 7u), w_dtype) : 0.0f;
    float w0 = (kernel_size >= 8u) ? sm89_moe_read_elem(conv_w, w_base + (u64)(kernel_size - 8u), w_dtype) : 0.0f;

    float bias = conv_bias ? sm89_moe_read_elem(conv_bias, (u64)ch, bias_dtype) : 0.0f;
    float* hist = (conv_state && h_len > 0u) ? (conv_state + (u64)ch * (u64)h_len) : nullptr;

    float h6 = (hist && h_len >= 1u) ? hist[h_len - 1u] : 0.0f;
    float h5 = (hist && h_len >= 2u) ? hist[h_len - 2u] : 0.0f;
    float h4 = (hist && h_len >= 3u) ? hist[h_len - 3u] : 0.0f;
    float h3 = (hist && h_len >= 4u) ? hist[h_len - 4u] : 0.0f;
    float h2 = (hist && h_len >= 5u) ? hist[h_len - 5u] : 0.0f;
    float h1 = (hist && h_len >= 6u) ? hist[h_len - 6u] : 0.0f;
    float h0 = (hist && h_len >= 7u) ? hist[h_len - 7u] : 0.0f;

    for (u32 t = 0u; t < num_tokens; ++t) {
        float x = sm89_moe_read_elem(qkv_in, (u64)t * (u64)in_stride + (u64)ch, in_dtype);
        float sum = bias;
        if (kernel_size >= 8u) sum = fmaf(h0, w0, sum);
        if (kernel_size >= 7u) sum = fmaf(h1, w1, sum);
        if (kernel_size >= 6u) sum = fmaf(h2, w2, sum);
        if (kernel_size >= 5u) sum = fmaf(h3, w3, sum);
        if (kernel_size >= 4u) sum = fmaf(h4, w4, sum);
        if (kernel_size >= 3u) sum = fmaf(h5, w5, sum);
        if (kernel_size >= 2u) sum = fmaf(h6, w6, sum);
        sum = fmaf(x, w7, sum);

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = x;

        out[(u64)t * (u64)out_stride + (u64)ch] = sm89_moe_silu(sum);
    }

    if (hist) {
        if (h_len >= 1u) hist[h_len - 1u] = h6;
        if (h_len >= 2u) hist[h_len - 2u] = h5;
        if (h_len >= 3u) hist[h_len - 3u] = h4;
        if (h_len >= 4u) hist[h_len - 4u] = h3;
        if (h_len >= 5u) hist[h_len - 5u] = h2;
        if (h_len >= 6u) hist[h_len - 6u] = h1;
        if (h_len >= 7u) hist[h_len - 7u] = h0;
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_gdn_alpha_beta_f32(
    const void* __restrict__ alpha_in,
    const void* __restrict__ beta_raw_in,
    const float* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    u32 num_tokens,
    u32 num_v_heads,
    u32 alpha_stride,
    u32 beta_stride,
    u32 ab_dtype,
    u32 dt_bias_dtype,
    u32 a_is_neg_exp
) {
    u64 total = (u64)num_tokens * (u64)num_v_heads;
    u64 idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (idx >= total || num_v_heads == 0u) return;

    u32 t = (u32)(idx / (u64)num_v_heads);
    u32 h = (u32)(idx - (u64)t * (u64)num_v_heads);

    float alpha_v = sm89_moe_read_elem(alpha_in, (u64)t * (u64)alpha_stride + (u64)h, ab_dtype);
    float beta_v = sm89_moe_read_elem(beta_raw_in, (u64)t * (u64)beta_stride + (u64)h, ab_dtype);
    float dtb = dt_bias ? sm89_moe_read_elem(dt_bias, (u64)h, dt_bias_dtype) : 0.0f;
    float a_val = a_is_neg_exp ? a_log[h] : (-expf(a_log[h]));

    g_out[idx] = a_val * sm89_moe_softplus(alpha_v + dtb);
    beta_out[idx] = sm89_moe_sigmoid(beta_v);
}

extern "C" __global__ __launch_bounds__(512, 1) void sm89_gdn_recurrent_step_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const void* __restrict__ z_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const void* __restrict__ ssm_norm_w,
    float* __restrict__ s_state,
    float* __restrict__ out,
    u32 num_tokens,
    u32 num_qk_heads,
    u32 num_v_heads,
    u32 d_k,
    u32 d_v,
    u32 q_stride,
    u32 k_stride,
    u32 v_stride,
    u32 z_stride,
    u32 z_dtype,
    u32 norm_w_dtype,
    u32 l2_norm_qk,
    u32 gqa_modulo,
    u32 gate_sigmoid,
    float l2_eps,
    float rms_eps
) {
    u32 hv = blockIdx.x;
    if (hv >= num_v_heads || num_qk_heads == 0u || d_k == 0u || d_k > 128u || d_v == 0u || d_v > 128u) {
        return;
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_part[4][128];
    __shared__ float s_wred_q[4];
    __shared__ float s_wred_k[4];

    u32 tid = threadIdx.x;
    u32 col = tid & 127u;
    u32 r_grp = tid >> 7;
    u32 r_base = r_grp * 32u;
    u32 warp_in_grp = (tid & 127u) >> 5;
    u32 lane = tid & 31u;

    u32 gqa_ratio = num_v_heads / num_qk_heads;
    u32 hk = gqa_modulo ? (hv % num_qk_heads) : ((gqa_ratio > 0u) ? (hv / gqa_ratio) : 0u);
    if (hk >= num_qk_heads) hk = num_qk_heads - 1u;

    float* s_head = s_state + (u64)hv * (u64)d_k * (u64)d_v;
    float s[32];
#pragma unroll
    for (u32 i = 0u; i < 32u; ++i) {
        u32 r = r_base + i;
        s[i] = (r < d_k && col < d_v) ? s_head[(u64)r * (u64)d_v + (u64)col] : 0.0f;
    }

    float q_scale = rsqrtf((float)d_k);

    for (u32 t = 0u; t < num_tokens; ++t) {
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        if (r_grp == 0u) {
            if (col < d_k) {
                q_raw = q_in[(u64)t * (u64)q_stride + (u64)hk * (u64)d_k + (u64)col];
            }
            float sq = warp_reduce_sum(q_raw * q_raw);
            if (lane == 0u) {
                s_wred_q[warp_in_grp] = sq;
            }
        } else if (r_grp == 1u) {
            if (col < d_k) {
                k_raw = k_in[(u64)t * (u64)k_stride + (u64)hk * (u64)d_k + (u64)col];
            }
            float sq = warp_reduce_sum(k_raw * k_raw);
            if (lane == 0u) {
                s_wred_k[warp_in_grp] = sq;
            }
        }
        __syncthreads();

        if (r_grp == 0u) {
            float ss_q = s_wred_q[0] + s_wred_q[1] + s_wred_q[2] + s_wred_q[3];
            float mult_q = l2_norm_qk ? (rsqrtf(ss_q + l2_eps) * q_scale) : q_scale;
            s_q[col] = (col < d_k) ? (q_raw * mult_q) : 0.0f;
        } else if (r_grp == 1u) {
            float ss_k = s_wred_k[0] + s_wred_k[1] + s_wred_k[2] + s_wred_k[3];
            float mult_k = l2_norm_qk ? rsqrtf(ss_k + l2_eps) : 1.0f;
            s_k[col] = (col < d_k) ? (k_raw * mult_k) : 0.0f;
        }
        __syncthreads();

        float decay = expf(g_in[(u64)t * (u64)num_v_heads + (u64)hv]);
        float beta = beta_in[(u64)t * (u64)num_v_heads + (u64)hv];
        float part_vp = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < 32u; ++i) {
            s[i] *= decay;
            part_vp = fmaf(s[i], s_k[r_base + i], part_vp);
        }
        s_part[r_grp][col] = part_vp;
        __syncthreads();

        float v_pred = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
        float v_val = (col < d_v)
            ? v_in[(u64)t * (u64)v_stride + (u64)hv * (u64)d_v + (u64)col]
            : 0.0f;
        float delta = (col < d_v) ? ((v_val - v_pred) * beta) : 0.0f;

        float part_o = 0.0f;
#pragma unroll
        for (u32 i = 0u; i < 32u; ++i) {
            float ki = s_k[r_base + i];
            float qi = s_q[r_base + i];
            s[i] = fmaf(ki, delta, s[i]);
            part_o = fmaf(s[i], qi, part_o);
        }
        __syncthreads();

        s_part[r_grp][col] = part_o;
        __syncthreads();

        if (r_grp == 0u) {
            float o_col = (col < d_v)
                ? (s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col])
                : 0.0f;
            float sq_o = warp_reduce_sum(o_col * o_col);
            if (lane == 0u) {
                s_wred_q[warp_in_grp] = sq_o;
            }
        }
        __syncthreads();

        if (r_grp == 0u && col < d_v && out) {
            float o_col = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
            float inv_rms = 1.0f;
            float nw = 1.0f;
            if (ssm_norm_w) {
                float ss_o = s_wred_q[0] + s_wred_q[1] + s_wred_q[2] + s_wred_q[3];
                inv_rms = rsqrtf(ss_o / (float)d_v + rms_eps);
                nw = sm89_moe_read_elem(ssm_norm_w, (u64)col, norm_w_dtype);
            }
            float gate = 1.0f;
            if (z_in) {
                float zv = sm89_moe_read_elem(
                    z_in,
                    (u64)t * (u64)z_stride + (u64)hv * (u64)d_v + (u64)col,
                    z_dtype
                );
                gate = gate_sigmoid ? sm89_moe_sigmoid(zv) : sm89_moe_silu(zv);
            }
            out[((u64)t * (u64)num_v_heads + (u64)hv) * (u64)d_v + (u64)col] =
                (o_col * inv_rms * nw) * gate;
        }
        __syncthreads();
    }

    if (col < d_v) {
#pragma unroll
        for (u32 i = 0u; i < 32u; ++i) {
            u32 r = r_base + i;
            if (r < d_k) {
                s_head[(u64)r * (u64)d_v + (u64)col] = s[i];
            }
        }
    }
}

__device__ __forceinline__ u32 sm89_moe_mrope_axis(
    u32 pair,
    u32 s0,
    u32 s1,
    u32 s2,
    u32 interleaved
) {
    if (interleaved) {
        u32 rem = pair % 3u;
        if (rem == 1u && (s1 == 0u || pair < 3u * s1)) return 1u;
        if (rem == 2u && (s2 == 0u || pair < 3u * s2)) return 2u;
        return 0u;
    }
    if (pair < s0) return 0u;
    if (pair < s0 + s1) return 1u;
    return 2u;
}

__device__ __forceinline__ void sm89_moe_store_kv_vec_256(
    void* cache_ptr,
    u64 slot_idx,
    float val,
    u32 d,
    u32 head_dim,
    u32 kv_is_q8_0
) {
    if (!kv_is_q8_0) {
        if (d < head_dim) {
            ((u16*)cache_ptr)[slot_idx * (u64)head_dim + (u64)d] = f32_to_bf16(val);
        }
        return;
    }
    u32 warp = d >> 5;
    u32 lane = d & 31u;
    u32 n_blocks = head_dim >> 5;
    if (warp >= n_blocks) return;

    float amax = warp_reduce_max(fabsf(val));
    u16 d16 = f32_to_f16((amax > 0.0f) ? (amax / 127.0f) : 0.0f);
    float d_rt = f16_to_f32(d16);
    float inv = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;
    float scaled = fminf(fmaxf(val * inv, -127.0f), 127.0f);
    i32 qi = __float2int_rn(scaled);
    u8* blk = (u8*)cache_ptr + (slot_idx * (u64)n_blocks + (u64)warp) * 34ull;
    if (lane == 0u) {
        blk[0] = (u8)(d16 & 0xffu);
        blk[1] = (u8)(d16 >> 8);
    }
    blk[2u + lane] = (u8)((i8)qi);
}

extern "C" __global__ __launch_bounds__(256) void sm89_qsa_prep_kv_append_f32(
    const void* __restrict__ q_gate_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const void* __restrict__ idx_k_in,
    const void* __restrict__ q_norm_w,
    const void* __restrict__ k_norm_w,
    const void* __restrict__ idx_k_norm_w,
    const u32* __restrict__ positions,
    const i32* __restrict__ mrope_pos3,
    const u32* __restrict__ block_table,
    void* __restrict__ q_out,
    void* __restrict__ gate_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    float* __restrict__ idx_k_tail,
    float* __restrict__ idx_pooled_k,
    u32 num_tokens,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 idx_dim,
    u32 rotary_dim,
    u32 mrope_s0,
    u32 mrope_s1,
    u32 mrope_s2,
    u32 mrope_interleaved,
    u32 page_size,
    u32 block_size,
    u32 start_pos,
    u32 q_gate_stride,
    u32 k_stride,
    u32 v_stride,
    u32 idx_k_stride,
    u32 in_dtype,
    u32 norm_w_dtype,
    u32 q_out_dtype,
    u32 gate_out_dtype,
    u32 kv_is_q8_0,
    float eps,
    float rope_theta
) {
    __shared__ float s_vec[256];
    __shared__ float s_warp[8];

    u32 tok = blockIdx.x;
    u32 job_y = blockIdx.y;
    u32 d = threadIdx.x;
    u32 total_qk_v = num_q_heads + 2u * num_kv_heads;

    if (job_y == total_qk_v) {
        if (tok != 0u || !idx_k_in || !idx_pooled_k || block_size == 0u || idx_dim == 0u || idx_dim > 256u) {
            return;
        }
        u32 half_rot = rotary_dim >> 1;
        for (u32 t = 0u; t < num_tokens; ++t) {
            u32 pos = positions ? positions[t] : (start_pos + t);
            float raw_k = (d < idx_dim)
                ? sm89_moe_read_elem(idx_k_in, (u64)t * (u64)idx_k_stride + (u64)d, in_dtype)
                : 0.0f;
            u32 slot = pos % block_size;
            if (slot + 1u < block_size) {
                if (idx_k_tail && d < idx_dim) {
                    idx_k_tail[(u64)slot * (u64)idx_dim + (u64)d] = raw_k;
                }
            } else {
                u32 blk = pos / block_size;
                float sum_k = raw_k;
                if (idx_k_tail && d < idx_dim) {
                    for (u32 s = 0u; s + 1u < block_size; ++s) {
                        sum_k += idx_k_tail[(u64)s * (u64)idx_dim + (u64)d];
                    }
                }
                float mean_k = (d < idx_dim) ? (sum_k / (float)block_size) : 0.0f;
                float inv_rms = 1.0f;
                if (idx_k_norm_w) {
                    float tot_sq = sm89_moe_block_sum_256(mean_k * mean_k, s_warp);
                    inv_rms = rsqrtf(tot_sq / (float)idx_dim + eps);
                }
                float normed = 0.0f;
                if (d < idx_dim) {
                    float nw = idx_k_norm_w ? sm89_moe_read_elem(idx_k_norm_w, (u64)d, norm_w_dtype) : 1.0f;
                    normed = mean_k * inv_rms * nw;
                }
                s_vec[d] = normed;
                __syncthreads();

                float rot_v = normed;
                u32 blk_pos0 = blk * block_size;
                if (d < rotary_dim && rotary_dim <= idx_dim) {
                    u32 pair = (d < half_rot) ? d : (d - half_rot);
                    u32 axis = sm89_moe_mrope_axis(pair, mrope_s0, mrope_s1, mrope_s2, mrope_interleaved);
                    i32 rpos;
                    if (!mrope_pos3) {
                        rpos = (i32)blk_pos0;
                    } else if (blk_pos0 >= start_pos && (blk_pos0 - start_pos) < num_tokens) {
                        rpos = mrope_pos3[(u64)(blk_pos0 - start_pos) * 3ull + (u64)axis];
                    } else {
                        rpos = mrope_pos3[(u64)t * 3ull + (u64)axis] - (i32)(pos - blk_pos0);
                    }
                    float sn = 0.0f, cs = 1.0f;
                    rope_sincos(rpos, pair, rotary_dim, rope_theta, sn, cs);
                    rot_v = (d < half_rot)
                        ? (s_vec[pair] * cs - s_vec[pair + half_rot] * sn)
                        : (s_vec[pair + half_rot] * cs + s_vec[pair] * sn);
                }
                if (d < idx_dim) {
                    idx_pooled_k[(u64)blk * (u64)idx_dim + (u64)d] = rot_v;
                }
                __syncthreads();
            }
        }
        return;
    }

    if (tok >= num_tokens || job_y >= total_qk_v || head_dim == 0u || head_dim > 256u) return;
    u32 pos = positions ? positions[tok] : (start_pos + tok);

    if (job_y >= num_q_heads + num_kv_heads) {
        u32 vh = job_y - (num_q_heads + num_kv_heads);
        float vv = (d < head_dim)
            ? sm89_moe_read_elem(v_in, (u64)tok * (u64)v_stride + (u64)vh * (u64)head_dim + (u64)d, in_dtype)
            : 0.0f;
        u64 slot_idx;
        if (block_table && page_size > 0u) {
            u32 page_id = block_table[pos / page_size];
            u32 page_off = pos % page_size;
            slot_idx = ((u64)page_id * (u64)num_kv_heads + (u64)vh) * (u64)page_size + (u64)page_off;
        } else {
            slot_idx = (u64)pos * (u64)num_kv_heads + (u64)vh;
        }
        sm89_moe_store_kv_vec_256(v_cache, slot_idx, vv, d, head_dim, kv_is_q8_0);
        return;
    }

    bool is_q = (job_y < num_q_heads);
    u32 head = is_q ? job_y : (job_y - num_q_heads);

    float xv = 0.0f;
    if (d < head_dim) {
        if (is_q) {
            u64 qg_base = (u64)tok * (u64)q_gate_stride + (u64)head * (u64)(2u * head_dim);
            xv = sm89_moe_read_elem(q_gate_in, qg_base + (u64)d, in_dtype);
            if (gate_out) {
                float gv = sm89_moe_read_elem(q_gate_in, qg_base + (u64)head_dim + (u64)d, in_dtype);
                sm89_moe_write_elem(
                    gate_out,
                    ((u64)tok * (u64)num_q_heads + (u64)head) * (u64)head_dim + (u64)d,
                    gv,
                    gate_out_dtype
                );
            }
        } else {
            xv = sm89_moe_read_elem(
                k_in,
                (u64)tok * (u64)k_stride + (u64)head * (u64)head_dim + (u64)d,
                in_dtype
            );
        }
    }

    const void* nw_ptr = is_q ? q_norm_w : k_norm_w;
    float inv_rms = 1.0f;
    if (nw_ptr) {
        float tot_sq = sm89_moe_block_sum_256(xv * xv, s_warp);
        inv_rms = rsqrtf(tot_sq / (float)head_dim + eps);
    }
    float normed = 0.0f;
    if (d < head_dim) {
        float nw = nw_ptr ? sm89_moe_read_elem(nw_ptr, (u64)d, norm_w_dtype) : 1.0f;
        normed = xv * inv_rms * nw;
    }
    s_vec[d] = normed;
    __syncthreads();

    float rot_v = normed;
    u32 half_rot = rotary_dim >> 1;
    if (d < rotary_dim && rotary_dim <= head_dim) {
        u32 pair = (d < half_rot) ? d : (d - half_rot);
        u32 axis = sm89_moe_mrope_axis(pair, mrope_s0, mrope_s1, mrope_s2, mrope_interleaved);
        i32 rpos = mrope_pos3
            ? mrope_pos3[(u64)tok * 3ull + (u64)axis]
            : (i32)pos;
        float sn = 0.0f, cs = 1.0f;
        rope_sincos(rpos, pair, rotary_dim, rope_theta, sn, cs);
        rot_v = (d < half_rot)
            ? (s_vec[pair] * cs - s_vec[pair + half_rot] * sn)
            : (s_vec[pair + half_rot] * cs + s_vec[pair] * sn);
    }

    if (is_q) {
        if (d < head_dim) {
            sm89_moe_write_elem(
                q_out,
                ((u64)tok * (u64)num_q_heads + (u64)head) * (u64)head_dim + (u64)d,
                rot_v,
                q_out_dtype
            );
        }
    } else {
        u64 slot_idx;
        if (block_table && page_size > 0u) {
            u32 page_id = block_table[pos / page_size];
            u32 page_off = pos % page_size;
            slot_idx = ((u64)page_id * (u64)num_kv_heads + (u64)head) * (u64)page_size + (u64)page_off;
        } else {
            slot_idx = (u64)pos * (u64)num_kv_heads + (u64)head;
        }
        sm89_moe_store_kv_vec_256(k_cache, slot_idx, rot_v, d, head_dim, kv_is_q8_0);
    }
}

__device__ __forceinline__ u32 sm89_moe_float_to_ord(float x) {
    u32 u = __float_as_uint(x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

extern "C" __global__ __launch_bounds__(256) void sm89_qsa_indexer_select_f32(
    const void* __restrict__ idx_q_in,
    const void* __restrict__ idx_q_norm_w,
    const float* __restrict__ idx_pooled_k,
    const u32* __restrict__ positions,
    const i32* __restrict__ mrope_pos3,
    float* __restrict__ scores_scratch,
    u32* __restrict__ selected_blocks,
    u32* __restrict__ selected_counts,
    u32 num_queries,
    u32 idx_heads,
    u32 idx_dim,
    u32 rotary_dim,
    u32 mrope_s0,
    u32 mrope_s1,
    u32 mrope_s2,
    u32 mrope_interleaved,
    u32 start_pos,
    u32 block_size,
    u32 top_k_budget,
    u32 max_sel,
    u32 idx_q_stride,
    u32 max_blocks_stride,
    u32 emit_token_indices,
    u32 idx_q_dtype,
    u32 norm_w_dtype,
    float eps,
    float rope_theta
) {
    u32 q_idx = blockIdx.x;
    if (q_idx >= num_queries || block_size == 0u || idx_heads == 0u || idx_dim == 0u
        || idx_dim > 256u || idx_heads * idx_dim > 1024u) {
        return;
    }

    __shared__ float s_idx_q[1024];
    __shared__ float s_bscores[4096];
    __shared__ float s_vec[256];
    __shared__ float s_warp[8];
    __shared__ u32 s_hist[256];
    __shared__ u32 s_wsum[8];
    __shared__ u32 s_prefix;
    __shared__ u32 s_thresh_ord;
    __shared__ u32 s_strict_cnt;
    __shared__ u32 s_rem_eq;
    __shared__ u32 s_out_c;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 pos = positions ? positions[q_idx] : (start_pos + q_idx);
    u32 n_kv = pos + 1u;
    u32 n_bid = n_kv / block_size;
    u32 tail_start = n_bid * block_size;
    u32 tail_cnt = n_kv - tail_start;
    u32* dst = selected_blocks + (u64)q_idx * (u64)max_sel;

    u32 need_blocks = 0u;
    u32 partial_last = 0u;

    if (emit_token_indices) {
        u32 max_width = top_k_budget + (block_size - 1u);
        if (n_kv <= max_width) {
            u32 cnt = (n_kv <= max_sel) ? n_kv : max_sel;
            for (u32 c = tid; c < cnt; c += 256u) {
                dst[c] = c;
            }
            if (tid == 0u) {
                selected_counts[q_idx] = cnt;
            }
            return;
        }
        u32 rem_cells = max_width - tail_cnt;
        need_blocks = (rem_cells + block_size - 1u) / block_size;
        partial_last = rem_cells % block_size;
    } else {
        u32 has_tail = (tail_cnt > 0u) ? 1u : 0u;
        if (n_bid <= top_k_budget) {
            u32 total_b = n_bid + has_tail;
            u32 cnt = (total_b <= max_sel) ? total_b : max_sel;
            for (u32 b = tid; b < cnt; b += 256u) {
                dst[b] = b;
            }
            if (tid == 0u) {
                selected_counts[q_idx] = cnt;
            }
            return;
        }
        if (top_k_budget == 0u) {
            if (tid == 0u) {
                if (has_tail && max_sel > 0u) {
                    dst[0] = n_bid;
                    selected_counts[q_idx] = 1u;
                } else {
                    selected_counts[q_idx] = 0u;
                }
            }
            return;
        }
        need_blocks = top_k_budget;
        partial_last = 0u;
    }

    u32 half_rot = rotary_dim >> 1;
    for (u32 ih = 0u; ih < idx_heads; ++ih) {
        float qv = (tid < idx_dim)
            ? sm89_moe_read_elem(
                idx_q_in,
                (u64)q_idx * (u64)idx_q_stride + (u64)ih * (u64)idx_dim + (u64)tid,
                idx_q_dtype
            )
            : 0.0f;
        if (idx_q_norm_w) {
            float tot_sq = sm89_moe_block_sum_256(qv * qv, s_warp);
            float inv_rms = rsqrtf(tot_sq / (float)idx_dim + eps);
            float normed = 0.0f;
            if (tid < idx_dim) {
                float nw = sm89_moe_read_elem(idx_q_norm_w, (u64)tid, norm_w_dtype);
                normed = qv * inv_rms * nw;
            }
            s_vec[tid] = normed;
            __syncthreads();

            float rot_v = normed;
            if (tid < rotary_dim && rotary_dim <= idx_dim) {
                u32 pair = (tid < half_rot) ? tid : (tid - half_rot);
                u32 axis = sm89_moe_mrope_axis(pair, mrope_s0, mrope_s1, mrope_s2, mrope_interleaved);
                i32 rpos = mrope_pos3
                    ? mrope_pos3[(u64)q_idx * 3ull + (u64)axis]
                    : (i32)pos;
                float sn = 0.0f, cs = 1.0f;
                rope_sincos(rpos, pair, rotary_dim, rope_theta, sn, cs);
                rot_v = (tid < half_rot)
                    ? (s_vec[pair] * cs - s_vec[pair + half_rot] * sn)
                    : (s_vec[pair + half_rot] * cs + s_vec[pair] * sn);
            }
            if (tid < idx_dim) {
                s_idx_q[ih * idx_dim + tid] = rot_v;
            }
            __syncthreads();
        } else {
            if (tid < idx_dim) {
                s_idx_q[ih * idx_dim + tid] = qv;
            }
            __syncthreads();
        }
    }

    float* sc_buf = (n_bid <= 4096u)
        ? s_bscores
        : (scores_scratch + (u64)q_idx * (u64)max_blocks_stride);

    for (u32 b = warp; b < n_bid; b += 8u) {
        const float* pk = idx_pooled_k + (u64)b * (u64)idx_dim;
        float tot = 0.0f;
        for (u32 ih = 0u; ih < idx_heads; ++ih) {
            const float* iq = s_idx_q + ih * idx_dim;
            float dot = 0.0f;
            for (u32 d = lane; d < idx_dim; d += 32u) {
                dot = fmaf(iq[d], pk[d], dot);
            }
            float hdot = warp_reduce_sum(dot);
            tot += fmaxf(0.0f, hdot);
        }
        if (lane == 0u) {
            sc_buf[b] = tot;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        s_prefix = 0u;
        s_thresh_ord = 0u;
    }
    __syncthreads();

    u32 rem_k = need_blocks;
    for (i32 shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        u32 pref = s_prefix;
        u32 mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (u32 b = tid; b < n_bid; b += 256u) {
            u32 ord = sm89_moe_float_to_ord(sc_buf[b]);
            if ((ord & mask) == pref) {
                u32 bucket = (ord >> shift) & 0xffu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            u32 acc = 0u;
            u32 chosen = 0u;
            for (i32 bk = 255; bk >= 0; --bk) {
                u32 c = s_hist[bk];
                if (acc + c >= rem_k) {
                    chosen = (u32)bk;
                    rem_k -= acc;
                    break;
                }
                acc += c;
            }
            s_prefix |= (chosen << shift);
            if (shift == 0) {
                s_thresh_ord = s_prefix;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        s_strict_cnt = 0u;
    }
    __syncthreads();

    u32 thresh = s_thresh_ord;
    for (u32 b = tid; b < n_bid; b += 256u) {
        if (sm89_moe_float_to_ord(sc_buf[b]) > thresh) {
            atomicAdd(&s_strict_cnt, 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        s_rem_eq = need_blocks - s_strict_cnt;
        s_out_c = 0u;
    }
    __syncthreads();

    for (u32 b0 = 0u; b0 < n_bid; b0 += 256u) {
        u32 rem_eq = s_rem_eq;
        u32 out_base = s_out_c;
        u32 b = b0 + tid;
        bool valid = (b < n_bid);
        u32 ord = valid ? sm89_moe_float_to_ord(sc_buf[b]) : 0u;
        u32 is_gt = (valid && ord > thresh) ? 1u : 0u;
        u32 is_eq = (valid && ord == thresh) ? 1u : 0u;

        u32 inc_eq = is_eq;
#pragma unroll
        for (u32 dist = 1u; dist < 32u; dist <<= 1) {
            u32 n = __shfl_up_sync(0xffffffffu, inc_eq, dist);
            if (lane >= dist) inc_eq += n;
        }
        if (lane == 31u) s_wsum[warp] = inc_eq;
        __syncthreads();

        u32 eq_wpref = 0u;
        u32 eq_tot = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            u32 sw = s_wsum[w];
            if (w < warp) eq_wpref += sw;
            eq_tot += sw;
        }
        u32 eq_excl = eq_wpref + inc_eq - is_eq;

        u32 emit_n = 0u;
        if (emit_token_indices) {
            if (is_gt) {
                emit_n = block_size;
            } else if (is_eq && eq_excl < rem_eq) {
                emit_n = (eq_excl + 1u == rem_eq && partial_last != 0u) ? partial_last : block_size;
            }
        } else {
            if (is_gt || (is_eq && eq_excl < rem_eq)) {
                emit_n = 1u;
            }
        }
        __syncthreads();

        u32 inc_em = emit_n;
#pragma unroll
        for (u32 dist = 1u; dist < 32u; dist <<= 1) {
            u32 n = __shfl_up_sync(0xffffffffu, inc_em, dist);
            if (lane >= dist) inc_em += n;
        }
        if (lane == 31u) s_wsum[warp] = inc_em;
        __syncthreads();

        u32 em_wpref = 0u;
        u32 em_tot = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            u32 sw = s_wsum[w];
            if (w < warp) em_wpref += sw;
            em_tot += sw;
        }
        u32 em_excl = em_wpref + inc_em - emit_n;

        if (emit_n > 0u) {
            u32 my_off = out_base + em_excl;
            if (emit_token_indices) {
                u32 c0 = b * block_size;
                for (u32 j = 0u; j < emit_n; ++j) {
                    if (my_off + j < max_sel) {
                        dst[my_off + j] = c0 + j;
                    }
                }
            } else if (my_off < max_sel) {
                dst[my_off] = b;
            }
        }
        if (tid == 0u) {
            u32 used_eq = (eq_tot < rem_eq) ? eq_tot : rem_eq;
            s_rem_eq = rem_eq - used_eq;
            s_out_c = out_base + em_tot;
        }
        __syncthreads();
    }

    u32 final_c = s_out_c;
    if (emit_token_indices) {
        for (u32 j = tid; j < tail_cnt; j += 256u) {
            if (final_c + j < max_sel) {
                dst[final_c + j] = tail_start + j;
            }
        }
        if (tid == 0u) {
            u32 tot = final_c + tail_cnt;
            selected_counts[q_idx] = (tot <= max_sel) ? tot : max_sel;
        }
    } else {
        u32 has_tail = (tail_cnt > 0u) ? 1u : 0u;
        if (tid == 0u) {
            if (has_tail && final_c < max_sel) {
                dst[final_c] = n_bid;
                selected_counts[q_idx] = final_c + 1u;
            } else {
                selected_counts[q_idx] = (final_c <= max_sel) ? final_c : max_sel;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_qsa_indexed_attn_f32(
    const void* __restrict__ q,
    const void* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    const u32* __restrict__ selected_blocks,
    const u32* __restrict__ selected_counts,
    const u32* __restrict__ positions,
    void* __restrict__ out,
    u32 num_queries,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    u32 sel_block_size,
    u32 max_sel,
    u32 start_pos,
    u32 total_kv_len,
    u32 q_dtype,
    u32 gate_dtype,
    u32 out_dtype,
    u32 kv_is_q8_0,
    u32 causal,
    float scale
) {
    u32 qh = blockIdx.x;
    u32 q_idx = blockIdx.y;
    if (qh >= num_q_heads || q_idx >= num_queries || num_kv_heads == 0u || head_dim == 0u || head_dim > 256u) {
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 gqa_ratio = num_q_heads / num_kv_heads;
    u32 kvh = (gqa_ratio > 0u) ? (qh / gqa_ratio) : 0u;
    if (kvh >= num_kv_heads) kvh = num_kv_heads - 1u;

    u64 q_base = ((u64)q_idx * (u64)num_q_heads + (u64)qh) * (u64)head_dim;
    float q_reg[8];
    float o_acc[8];
#pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? sm89_moe_read_elem(q, q_base + (u64)d, q_dtype) : 0.0f;
        o_acc[j] = 0.0f;
    }

    u32 q_pos = positions ? positions[q_idx] : (start_pos + q_idx);
    u32 kv_limit = causal ? (q_pos + 1u) : total_kv_len;
    if (total_kv_len > 0u && kv_limit > total_kv_len) {
        kv_limit = total_kv_len;
    }

    bool full_attend = (selected_blocks == nullptr) || (selected_counts == nullptr);
    u32 b_span = full_attend ? 1u : ((sel_block_size > 0u) ? sel_block_size : 1u);
    u32 n_cand = 0u;
    const u32* q_sel = nullptr;
    if (full_attend) {
        n_cand = kv_limit;
    } else {
        u32 n_sel = selected_counts[q_idx];
        if (n_sel > max_sel) n_sel = max_sel;
        n_cand = n_sel * b_span;
        q_sel = selected_blocks + (u64)q_idx * (u64)max_sel;
    }
    u32 n_q8_blocks = head_dim >> 5;

    float m_w = SM89_MOE_NEG_INF;
    float l_w = 0.0f;

    for (u32 idx = warp_id; idx < n_cand; idx += 4u) {
        u32 kv_pos;
        if (full_attend) {
            kv_pos = idx;
        } else if (b_span == 1u) {
            kv_pos = q_sel[idx];
        } else {
            u32 bi = idx / b_span;
            u32 boff = idx - bi * b_span;
            kv_pos = q_sel[bi] * b_span + boff;
        }
        if (kv_pos >= kv_limit) continue;

        u64 slot_idx;
        if (block_table && page_size > 0u) {
            u32 page_id = block_table[kv_pos / page_size];
            u32 page_off = kv_pos % page_size;
            slot_idx = ((u64)page_id * (u64)num_kv_heads + (u64)kvh) * (u64)page_size + (u64)page_off;
        } else {
            slot_idx = (u64)kv_pos * (u64)num_kv_heads + (u64)kvh;
        }

        float dot = 0.0f;
        if (!kv_is_q8_0) {
            const u16* kp = (const u16*)k_cache + slot_idx * (u64)head_dim;
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) {
                    dot = fmaf(q_reg[j], bf16_to_f32(kp[d]), dot);
                }
            }
        } else {
            const u8* k_base = (const u8*)k_cache + slot_idx * (u64)n_q8_blocks * 34ull;
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                if (j < n_q8_blocks) {
                    const u8* blk = k_base + (u64)j * 34ull;
                    float kd = f16_to_f32(sm89_moe_load_u16_unaligned(blk));
                    float kv_f = kd * (float)((i8)blk[2u + lane]);
                    dot = fmaf(q_reg[j], kv_f, dot);
                }
            }
        }

        float score = warp_reduce_sum(dot) * scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = fmaf(l_w, alpha, p);

        if (!kv_is_q8_0) {
            const u16* vp = (const u16*)v_cache + slot_idx * (u64)head_dim;
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) {
                    o_acc[j] = fmaf(p, bf16_to_f32(vp[d]), o_acc[j] * alpha);
                }
            }
        } else {
            const u8* v_base = (const u8*)v_cache + slot_idx * (u64)n_q8_blocks * 34ull;
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                if (j < n_q8_blocks) {
                    const u8* blk = v_base + (u64)j * 34ull;
                    float vd = f16_to_f32(sm89_moe_load_u16_unaligned(blk));
                    float vv_f = vd * (float)((i8)blk[2u + lane]);
                    o_acc[j] = fmaf(p, vv_f, o_acc[j] * alpha);
                }
            }
        }
        m_w = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][256];

    if (lane == 0u) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
#pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        sm_o[warp_id][d] = o_acc[j];
    }
    __syncthreads();

    float m_glob = SM89_MOE_NEG_INF;
#pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        if (sm_l[w] > 0.0f) m_glob = fmaxf(m_glob, sm_m[w]);
    }
    float c_w[4];
    float l_glob = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        if (sm_l[w] > 0.0f) {
            c_w[w] = expf(sm_m[w] - m_glob);
            l_glob = fmaf(sm_l[w], c_w[w], l_glob);
        } else {
            c_w[w] = 0.0f;
        }
    }

    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    for (u32 d = tid; d < head_dim; d += 128u) {
        float o_glob = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {
            if (c_w[w] > 0.0f) {
                o_glob = fmaf(sm_o[w][d], c_w[w], o_glob);
            }
        }
        float val = o_glob * inv_l;
        if (gate) {
            float gv = sm89_moe_read_elem(gate, q_base + (u64)d, gate_dtype);
            val *= sm89_moe_sigmoid(gv);
        }
        sm89_moe_write_elem(out, q_base + (u64)d, val, out_dtype);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_ple_ngram_gather_f32(
    const void* __restrict__ ple_table,
    const u32* __restrict__ token_ids,
    i32* __restrict__ prev_tokens,
    const u64* __restrict__ multipliers,
    const u64* __restrict__ head_vocab_sizes,
    const u64* __restrict__ head_offsets,
    float* __restrict__ ple_emb_out,
    u32 token_offset,
    u32 num_tokens,
    u32 ple_num_heads,
    u32 ple_head_dim,
    i32 eos_token_id,
    u32 table_dtype,
    float table_scale,
    u32 advance_mode
) {
    if (advance_mode == 2u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u && prev_tokens && num_tokens > 0u) {
            i32 new_p1 = (i32)token_ids[token_offset + num_tokens - 1u];
            i32 new_p0 = (num_tokens >= 2u)
                ? (i32)token_ids[token_offset + num_tokens - 2u]
                : prev_tokens[1];
            prev_tokens[0] = new_p0;
            prev_tokens[1] = new_p1;
        }
        return;
    }

    u32 tok_i = blockIdx.x;
    if (tok_i >= num_tokens || ple_num_heads == 0u || ple_num_heads > 32u || ple_head_dim == 0u) {
        return;
    }

    __shared__ u64 s_rows[32];
    u32 tid = threadIdx.x;

    if (tid == 0u) {
        i32 cur = (i32)token_ids[token_offset + tok_i];
        i32 p1 = (tok_i >= 1u)
            ? (i32)token_ids[token_offset + tok_i - 1u]
            : (prev_tokens ? prev_tokens[1] : -1);
        i32 p2 = (tok_i >= 2u)
            ? (i32)token_ids[token_offset + tok_i - 2u]
            : ((tok_i == 1u) ? (prev_tokens ? prev_tokens[1] : -1) : (prev_tokens ? prev_tokens[0] : -1));

        i64 ctx0 = (i64)cur;
        bool cut1 = (p1 < 0) || (p1 == eos_token_id);
        i64 ctx1 = cut1 ? (i64)eos_token_id : (i64)p1;
        bool cut2 = cut1 || (p2 < 0) || (p2 == eos_token_id);
        i64 ctx2 = cut2 ? (i64)eos_token_id : (i64)p2;

        u64 m0 = multipliers[0];
        u64 m1 = multipliers[1];
        u64 m2 = multipliers[2];
        u64 mix2 = ((u64)ctx0 * m0) ^ ((u64)ctx1 * m1);
        u64 mix3 = mix2 ^ ((u64)ctx2 * m2);

        u32 half_h = ple_num_heads >> 1;
        for (u32 h = 0u; h < ple_num_heads; ++h) {
            u64 mx = (h < half_h) ? mix2 : mix3;
            s_rows[h] = (mx % head_vocab_sizes[h]) + head_offsets[h];
        }

        if (advance_mode == 1u && prev_tokens && num_tokens == 1u) {
            prev_tokens[0] = prev_tokens[1];
            prev_tokens[1] = cur;
        }
    }
    __syncthreads();

    u32 total_dim = ple_num_heads * ple_head_dim;
    u64 dst_base = (u64)tok_i * (u64)total_dim;
    for (u32 c = tid; c < total_dim; c += 256u) {
        u32 h = c / ple_head_dim;
        u32 d = c - h * ple_head_dim;
        u64 src_idx = s_rows[h] * (u64)ple_head_dim + (u64)d;
        float val = sm89_moe_read_elem(ple_table, src_idx, table_dtype) * table_scale;
        ple_emb_out[dst_base + (u64)c] = val;
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_ple_gate_conv_f32(
    const float* __restrict__ ple_key_proj,
    const float* __restrict__ ple_val_proj,
    const void* __restrict__ norm_key_w,
    const void* __restrict__ norm_query_w,
    const void* __restrict__ norm_conv_w,
    const void* __restrict__ conv_w,
    float* __restrict__ ple_hist,
    float* __restrict__ r_streams,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count,
    u32 conv_kernel,
    u32 conv_dilation,
    u32 norm_w_dtype,
    u32 conv_w_dtype,
    float eps
) {
    u32 stream_c = blockIdx.x;
    if (stream_c >= hc_count || hidden_size == 0u || conv_kernel == 0u || conv_dilation == 0u) return;

    __shared__ float s_warp[8];
    __shared__ float s_gate;

    u32 tid = threadIdx.x;
    u64 hc_dim = (u64)hc_count * (u64)hidden_size;
    u64 w_off = (u64)stream_c * (u64)hidden_size;
    float inv_sqrt_d = rsqrtf((float)hidden_size);
    u32 hist_len = (conv_kernel - 1u) * conv_dilation;

    for (u32 tok = 0u; tok < num_tokens; ++tok) {
        u64 base = (u64)tok * hc_dim + w_off;

        float sq_k = 0.0f;
        float sq_q = 0.0f;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            float kv = ple_key_proj[base + (u64)d];
            float qv = r_streams[base + (u64)d];
            sq_k = fmaf(kv, kv, sq_k);
            sq_q = fmaf(qv, qv, sq_q);
        }
        float tot_k = sm89_moe_block_sum_256(sq_k, s_warp);
        float ik = rsqrtf(tot_k / (float)hidden_size + eps);
        float tot_q = sm89_moe_block_sum_256(sq_q, s_warp);
        float iq = rsqrtf(tot_q / (float)hidden_size + eps);

        float dot_kq = 0.0f;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            float nkw = sm89_moe_read_elem(norm_key_w, w_off + (u64)d, norm_w_dtype);
            float nqw = sm89_moe_read_elem(norm_query_w, w_off + (u64)d, norm_w_dtype);
            float kn = ple_key_proj[base + (u64)d] * ik * nkw;
            float qn = r_streams[base + (u64)d] * iq * nqw;
            dot_kq = fmaf(kn, qn, dot_kq);
        }
        float tot_dot = sm89_moe_block_sum_256(dot_kq, s_warp);
        if (tid == 0u) {
            float s = tot_dot * inv_sqrt_d;
            float mag = sqrtf(fmaxf(fabsf(s), eps));
            float signed_sqrt = (s < 0.0f) ? (-mag) : mag;
            s_gate = sm89_moe_sigmoid(signed_sqrt);
        }
        __syncthreads();

        float g = s_gate;
        float sq_c = 0.0f;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            float gv = ple_val_proj[(u64)tok * (u64)hidden_size + (u64)d] * g;
            sq_c = fmaf(gv, gv, sq_c);
        }
        float tot_c = sm89_moe_block_sum_256(sq_c, s_warp);
        float ic = rsqrtf(tot_c / (float)hidden_size + eps);

        for (u32 d = tid; d < hidden_size; d += 256u) {
            u64 ch = w_off + (u64)d;
            float gv = ple_val_proj[(u64)tok * (u64)hidden_size + (u64)d] * g;
            float ncw = sm89_moe_read_elem(norm_conv_w, ch, norm_w_dtype);
            float nv = gv * ic * ncw;

            u64 cw_base = ch * (u64)conv_kernel;
            float cv = nv * sm89_moe_read_elem(conv_w, cw_base + (u64)(conv_kernel - 1u), conv_w_dtype);
            if (ple_hist && hist_len > 0u) {
                float* hcol = ple_hist + ch * (u64)hist_len;
                for (u32 k = 0u; k + 1u < conv_kernel; ++k) {
                    float tap = hcol[k * conv_dilation];
                    float wk = sm89_moe_read_elem(conv_w, cw_base + (u64)k, conv_w_dtype);
                    cv = fmaf(tap, wk, cv);
                }
                for (u32 r = 0u; r + 1u < hist_len; ++r) {
                    hcol[r] = hcol[r + 1u];
                }
                hcol[hist_len - 1u] = nv;
            }
            r_streams[base + (u64)d] += gv + sm89_moe_silu(cv);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_nextn_eh_concat_f32(
    const void* __restrict__ e_in,
    const void* __restrict__ enorm_w,
    const float* __restrict__ h_in,
    const void* __restrict__ hnorm_w,
    void* __restrict__ eh_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count,
    u32 e_dtype,
    u32 enorm_w_dtype,
    u32 hnorm_w_dtype,
    u32 out_dtype,
    float eps
) {
    u32 tok = blockIdx.x;
    if (tok >= num_tokens || hidden_size == 0u || hc_count == 0u) return;

    __shared__ float s_warp[8];
    u32 tid = threadIdx.x;
    u64 hc_dim = (u64)hc_count * (u64)hidden_size;
    u64 e_base = (u64)tok * (u64)hidden_size;
    const float* h_tok = h_in + (u64)tok * hc_dim;

    float sq_e = 0.0f;
    for (u32 d = tid; d < hidden_size; d += 256u) {
        float ev = sm89_moe_read_elem(e_in, e_base + (u64)d, e_dtype);
        sq_e = fmaf(ev, ev, sq_e);
    }
    float tot_e = sm89_moe_block_sum_256(sq_e, s_warp);
    float inv_e = rsqrtf(tot_e / (float)hidden_size + eps);

    float sq_h = 0.0f;
    for (u64 k = (u64)tid; k < hc_dim; k += 256ull) {
        float hv = h_tok[k];
        sq_h = fmaf(hv, hv, sq_h);
    }
    float tot_h = sm89_moe_block_sum_256(sq_h, s_warp);
    float inv_h = rsqrtf(tot_h / (float)hc_dim + eps);

    u64 two_h = 2ull * (u64)hidden_size;
    for (u32 d = tid; d < hidden_size; d += 256u) {
        float ev = sm89_moe_read_elem(e_in, e_base + (u64)d, e_dtype);
        float ew = sm89_moe_read_elem(enorm_w, (u64)d, enorm_w_dtype);
        float e_norm = ev * inv_e * ew;
        for (u32 s = 0u; s < hc_count; ++s) {
            u64 k = (u64)s * (u64)hidden_size + (u64)d;
            float hw = sm89_moe_read_elem(hnorm_w, k, hnorm_w_dtype);
            float h_norm = h_tok[k] * inv_h * hw;
            u64 row_off = ((u64)tok * (u64)hc_count + (u64)s) * two_h;
            sm89_moe_write_elem(eh_out, row_off + (u64)d, e_norm, out_dtype);
            sm89_moe_write_elem(eh_out, row_off + (u64)hidden_size + (u64)d, h_norm, out_dtype);
        }
    }
}
"#;
