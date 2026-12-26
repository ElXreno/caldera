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

__device__ __forceinline__ u32 sm89_moe_load_u32_inbounds(const u8* p) {
    u32 mis = (u32)(((u64)p) & 3ull);
    if (mis == 0u) {
        return *(const u32*)p;
    }
    if (mis == 2u) {
        return (u32)(*(const u16*)p) | ((u32)(*(const u16*)(p + 2u)) << 16);
    }
    return (u32)p[0] | ((u32)(*(const u16*)(p + 1u)) << 8) | ((u32)p[3] << 24);
}

__device__ __forceinline__ u32 sm89_moe_load_u32_align2(const u8* p, bool aligned2) {
    if (aligned2) {
        return (u32)(*(const u16*)p) | ((u32)(*(const u16*)(p + 2u)) << 16);
    }
    return sm89_moe_load_u32_inbounds(p);
}

__device__ __forceinline__ i32 sm89_moe_dp4a_s32(i32 a, i32 b, i32 c) {
    i32 res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ i32 sm89_moe_dp4a_u32_s32(u32 a, i32 b, i32 c) {
    i32 res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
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

__device__ __forceinline__ void sm89_moe_fp8x2_to_f32x2(u16 h, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u32 f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h));
    f0 = f16_to_f32((u16)(f16x2 & 0xffffu));
    f1 = f16_to_f32((u16)(f16x2 >> 16));
#else
    f0 = fp8_e4m3_to_f32((u8)(h & 0xffu));
    f1 = fp8_e4m3_to_f32((u8)(h >> 8));
#endif
}

__device__ __forceinline__ void sm89_moe_ue4m3x2_to_f32x2(u16 h, float& f0, float& f1) {
    u32 x = (u32)h;
    u32 flags = ((x & 0x7f7fu) + 0x0101u) & 0x8080u;
    u16 clean = (u16)(x & ~((flags >> 7) * 0xffu));
    sm89_moe_fp8x2_to_f32x2(clean, f0, f1);
}

__device__ __forceinline__ float sm89_moe_ue4m3_to_f32(u8 b) {
    float f0, f1;
    sm89_moe_ue4m3x2_to_f32x2((u16)b, f0, f1);
    return f0;
}

__device__ __forceinline__ float sm89_moe_e2m1_to_f32(u32 nib) {
    u32 sel = (nib & 7u) << 4;
    u32 f16_bits;
    asm("prmt.b32 %0, 0x3e3c3800, 0x46444240, %1;" : "=r"(f16_bits) : "r"(sel));
    return f16_to_f32((u16)(f16_bits | ((nib & 8u) << 12)));
}

__device__ __forceinline__ void sm89_moe_e2m1x2_to_f32x2(u32 byte_val, float& lo_f, float& hi_f) {
    u32 sel = ((byte_val & 0x07u) << 4) | ((byte_val & 0x70u) << 8);
    u32 f16x2;
    asm("prmt.b32 %0, 0x3e3c3800, 0x46444240, %1;" : "=r"(f16x2) : "r"(sel));
    f16x2 |= ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
    lo_f = f16_to_f32((u16)(f16x2 & 0xffffu));
    hi_f = f16_to_f32((u16)(f16x2 >> 16));
}

__device__ __forceinline__ void sm89_moe_e2m1x8_unpack(
    u32 p4,
    float& l0,
    float& h0,
    float& l1,
    float& h1,
    float& l2,
    float& h2,
    float& l3,
    float& h3
) {
    sm89_moe_e2m1x2_to_f32x2(p4 & 0xffu, l0, h0);
    sm89_moe_e2m1x2_to_f32x2((p4 >> 8) & 0xffu, l1, h1);
    sm89_moe_e2m1x2_to_f32x2((p4 >> 16) & 0xffu, l2, h2);
    sm89_moe_e2m1x2_to_f32x2(p4 >> 24, l3, h3);
}

__device__ __forceinline__ void sm89_moe_get_scale_min_k4(
    u32 j,
    const u8* q,
    u32& sc,
    u32& m
) {
    u32 lo_mask = (j < 4u) ? 0xffffffffu : 0u;
    u32 j_lo = j & 3u;
    u32 sc_a = (u32)(q[j_lo] & 63u);
    u32 m_a = (u32)(q[j_lo + 4u] & 63u);
    u32 sc_b = (u32)((q[j_lo + 8u] & 0x0fu) | ((q[j_lo] >> 6) << 4));
    u32 m_b = (u32)((q[j_lo + 8u] >> 4) | ((q[j_lo + 4u] >> 6) << 4));
    sc = lo_mask ? sc_a : sc_b;
    m = lo_mask ? m_a : m_b;
}

template <int X_DTYPE>
__device__ __forceinline__ u64 sm89_moe_dtype_bytes_t() {
    if constexpr (X_DTYPE == 0) return 4ull;
    if constexpr (X_DTYPE == 1 || X_DTYPE == 2) return 2ull;
    return 1ull;
}

template <int X_DTYPE>
__device__ __forceinline__ float sm89_moe_read_elem_t(const void* ptr, u64 idx) {
    if constexpr (X_DTYPE == 0) {
        return ((const float*)ptr)[idx];
    } else if constexpr (X_DTYPE == 1) {
        return bf16_to_f32(((const u16*)ptr)[idx]);
    } else if constexpr (X_DTYPE == 2) {
        return f16_to_f32(((const u16*)ptr)[idx]);
    } else {
        return fp8_e4m3_to_f32(((const u8*)ptr)[idx]);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ bool sm89_moe_act_quad_aligned(const void* x_row) {
    if constexpr (X_DTYPE == 0) return (((u64)x_row) & 15ull) == 0ull;
    if constexpr (X_DTYPE == 1 || X_DTYPE == 2) return (((u64)x_row) & 7ull) == 0ull;
    return (((u64)x_row) & 3ull) == 0ull;
}

template <int X_DTYPE>
__device__ __forceinline__ bool sm89_moe_act_pair_aligned(const void* x_row) {
    if constexpr (X_DTYPE == 0) return (((u64)x_row) & 7ull) == 0ull;
    if constexpr (X_DTYPE == 1 || X_DTYPE == 2) return (((u64)x_row) & 3ull) == 0ull;
    return (((u64)x_row) & 1ull) == 0ull;
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_moe_read_act_pair_t(
    const void* x_row,
    u32 col,
    bool row_aligned,
    float& x0,
    float& x1
) {
    if constexpr (X_DTYPE == 0) {
        if (row_aligned) {
            float2 p = *(const float2*)((const float*)x_row + col);
            x0 = p.x;
            x1 = p.y;
        } else {
            x0 = ((const float*)x_row)[col];
            x1 = ((const float*)x_row)[col + 1u];
        }
    } else if constexpr (X_DTYPE == 1) {
        if (row_aligned) {
            u32 p = *(const u32*)((const u16*)x_row + col);
            sm89_moe_bf16x2_to_f32x2(p, x0, x1);
        } else {
            x0 = bf16_to_f32(((const u16*)x_row)[col]);
            x1 = bf16_to_f32(((const u16*)x_row)[col + 1u]);
        }
    } else if constexpr (X_DTYPE == 2) {
        if (row_aligned) {
            u32 p = *(const u32*)((const u16*)x_row + col);
            sm89_moe_f16x2_to_f32x2(p, x0, x1);
        } else {
            x0 = f16_to_f32(((const u16*)x_row)[col]);
            x1 = f16_to_f32(((const u16*)x_row)[col + 1u]);
        }
    } else {
        const u8* xp = (const u8*)x_row + col;
        u16 p = row_aligned ? *(const u16*)xp : ((u16)xp[0] | ((u16)xp[1] << 8));
        sm89_moe_fp8x2_to_f32x2(p, x0, x1);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_moe_read_act_quad_t(
    const void* x_row,
    u32 col,
    bool row_aligned,
    float& x0,
    float& x1,
    float& x2,
    float& x3
) {
    if constexpr (X_DTYPE == 0) {
        if (row_aligned) {
            float4 p = *(const float4*)((const float*)x_row + col);
            x0 = p.x;
            x1 = p.y;
            x2 = p.z;
            x3 = p.w;
        } else {
            const float* xp = (const float*)x_row + col;
            x0 = xp[0];
            x1 = xp[1];
            x2 = xp[2];
            x3 = xp[3];
        }
    } else if constexpr (X_DTYPE == 1) {
        if (row_aligned) {
            uint2 p = *(const uint2*)((const u16*)x_row + col);
            sm89_moe_bf16x2_to_f32x2(p.x, x0, x1);
            sm89_moe_bf16x2_to_f32x2(p.y, x2, x3);
        } else {
            const u16* xp = (const u16*)x_row + col;
            x0 = bf16_to_f32(xp[0]);
            x1 = bf16_to_f32(xp[1]);
            x2 = bf16_to_f32(xp[2]);
            x3 = bf16_to_f32(xp[3]);
        }
    } else if constexpr (X_DTYPE == 2) {
        if (row_aligned) {
            uint2 p = *(const uint2*)((const u16*)x_row + col);
            sm89_moe_f16x2_to_f32x2(p.x, x0, x1);
            sm89_moe_f16x2_to_f32x2(p.y, x2, x3);
        } else {
            const u16* xp = (const u16*)x_row + col;
            x0 = f16_to_f32(xp[0]);
            x1 = f16_to_f32(xp[1]);
            x2 = f16_to_f32(xp[2]);
            x3 = f16_to_f32(xp[3]);
        }
    } else {
        const u8* xp = (const u8*)x_row + col;
        u32 p = row_aligned ? *(const u32*)xp : sm89_moe_load_u32_inbounds(xp);
        sm89_moe_fp8x2_to_f32x2((u16)(p & 0xffffu), x0, x1);
        sm89_moe_fp8x2_to_f32x2((u16)(p >> 16), x2, x3);
    }
}

__device__ __forceinline__ float sm89_moe_dot_dp4a_s32_q8x3(i32 w4, int4 qx) {
    i32 hm = sm89_moe_dp4a_s32(w4, qx.y, sm89_moe_dp4a_s32(w4, qx.x, 0) * 256);
    i32 lo = sm89_moe_dp4a_s32(w4, qx.z, 0);
    return __int_as_float(qx.w) * fmaf((float)hm, 256.0f, (float)lo);
}

__device__ __forceinline__ float sm89_moe_dot_dp4a_u32_q8x3(u32 u4, int4 qx) {
    i32 hm = sm89_moe_dp4a_u32_s32(u4, qx.y, sm89_moe_dp4a_u32_s32(u4, qx.x, 0) * 256);
    i32 lo = sm89_moe_dp4a_u32_s32(u4, qx.z, 0);
    return __int_as_float(qx.w) * fmaf((float)hm, 256.0f, (float)lo);
}

template <int X_DTYPE, bool NEED_XSUM>
__device__ __forceinline__ void sm89_moe_stage_q8x3_row_128(
    const void* x_row,
    u32 k0,
    u32 k,
    bool pair_aligned,
    int4* s_qxi,
    float* s_xsum
) {
    u32 tid = threadIdx.x;
    u32 col = k0 + (tid << 1);
    float x0 = 0.0f;
    float x1 = 0.0f;
    if (col + 1u < k) {
        sm89_moe_read_act_pair_t<X_DTYPE>(x_row, col, pair_aligned, x0, x1);
    } else if (col < k) {
        x0 = sm89_moe_read_elem_t<X_DTYPE>(x_row, col);
    }

    float amax = fmaxf(fabsf(x0), fabsf(x1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float dx = amax * (1.0f / 8323071.0f);
    float inv_dx = (amax > 0.0f) ? (8323071.0f / amax) : 0.0f;

    i32 q0 = __float2int_rn(x0 * inv_dx);
    i32 q1 = __float2int_rn(x1 * inv_dx);
    i32 lo0 = (i32)((i8)(q0 & 0xff));
    i32 t0 = (q0 - lo0) >> 8;
    i32 mid0 = (i32)((i8)(t0 & 0xff));
    i32 hi0 = (t0 - mid0) >> 8;
    i32 lo1 = (i32)((i8)(q1 & 0xff));
    i32 t1 = (q1 - lo1) >> 8;
    i32 mid1 = (i32)((i8)(t1 & 0xff));
    i32 hi1 = (t1 - mid1) >> 8;

    u32 pack_hi16 = ((u32)(hi0 & 0xff)) | (((u32)(hi1 & 0xff)) << 8);
    u32 pack_mid16 = ((u32)(mid0 & 0xff)) | (((u32)(mid1 & 0xff)) << 8);
    u32 pack_lo16 = ((u32)(lo0 & 0xff)) | (((u32)(lo1 & 0xff)) << 8);
    u32 peer_hi16 = __shfl_down_sync(0xffffffffu, pack_hi16, 1);
    u32 peer_mid16 = __shfl_down_sync(0xffffffffu, pack_mid16, 1);
    u32 peer_lo16 = __shfl_down_sync(0xffffffffu, pack_lo16, 1);
    if ((tid & 1u) == 0u) {
        s_qxi[tid >> 1] = make_int4(
            (i32)(pack_hi16 | (peer_hi16 << 16)),
            (i32)(pack_mid16 | (peer_mid16 << 16)),
            (i32)(pack_lo16 | (peer_lo16 << 16)),
            __float_as_int(dx)
        );
    }

    if constexpr (NEED_XSUM) {
        float s = x0 + x1;
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if ((tid & 15u) == 0u) {
            s_xsum[tid >> 4] = s;
        }
    }
}

__device__ __forceinline__ void sm89_moe_unpack_q6_k_quads(
    u32 ql4,
    u32 qh4,
    u32 sub_half,
    i32& s8_0,
    i32& s8_1
) {
    u32 sh0 = sub_half * 2u;
    u32 u6_0 = (ql4 & 0x0f0f0f0fu) | (((qh4 >> sh0) & 0x03030303u) << 4);
    u32 u6_1 = ((ql4 >> 4) & 0x0f0f0f0fu) | (((qh4 >> (sh0 + 4u)) & 0x03030303u) << 4);
    u32 t0 = u6_0 ^ 0x20202020u;
    u32 t1 = u6_1 ^ 0x20202020u;
    s8_0 = (i32)(t0 | ((t0 & 0x20202020u) * 6u));
    s8_1 = (i32)(t1 | ((t1 & 0x20202020u) * 6u));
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

template <bool IS_BF16, int X_DTYPE>
__device__ __forceinline__ void sm89_moe_gate_up_swiglu_half_t(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size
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
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes_t<X_DTYPE>());
    u64 row_bytes = (u64)hidden_size * 2ull;
    const u8* wg_bytes = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_bytes = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (((hidden_size & 7u) == 0u) && ((((u64)wg_bytes | (u64)wu_bytes) & 15ull) == 0ull)) {
        const u16* wg_row = (const u16*)wg_bytes;
        const u16* wu_row = (const u16*)wu_bytes;
        bool x_al = sm89_moe_act_quad_aligned<X_DTYPE>(x_tok);
        for (u32 col = lane * 8u; col < hidden_size; col += 256u) {
            uint4 wgv = *(const uint4*)(wg_row + col);
            uint4 wuv = *(const uint4*)(wu_row + col);
            float x0, x1, x2, x3, x4, x5, x6, x7;
            sm89_moe_read_act_quad_t<X_DTYPE>(x_tok, col, x_al, x0, x1, x2, x3);
            sm89_moe_read_act_quad_t<X_DTYPE>(x_tok, col + 4u, x_al, x4, x5, x6, x7);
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
            float xv = sm89_moe_read_elem_t<X_DTYPE>(x_tok, col);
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
    if (x_dtype == 0u) {
        sm89_moe_gate_up_swiglu_half_t<IS_BF16, 0>(
            x, expert_ptrs, top_ids, inter_out, up_offset_bytes,
            num_tokens, top_k, num_experts, hidden_size, ff_size
        );
    } else if (x_dtype == 1u) {
        sm89_moe_gate_up_swiglu_half_t<IS_BF16, 1>(
            x, expert_ptrs, top_ids, inter_out, up_offset_bytes,
            num_tokens, top_k, num_experts, hidden_size, ff_size
        );
    } else if (x_dtype == 2u) {
        sm89_moe_gate_up_swiglu_half_t<IS_BF16, 2>(
            x, expert_ptrs, top_ids, inter_out, up_offset_bytes,
            num_tokens, top_k, num_experts, hidden_size, ff_size
        );
    } else {
        sm89_moe_gate_up_swiglu_half_t<IS_BF16, 3>(
            x, expert_ptrs, top_ids, inter_out, up_offset_bytes,
            num_tokens, top_k, num_experts, hidden_size, ff_size
        );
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

template <int X_DTYPE>
__device__ __forceinline__ void sm89_moe_gate_up_swiglu_q8_0_t(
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
    int4* s_qxi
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
    bool row_valid = (row < ff_size);

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes_t<X_DTYPE>());
    bool x_pair_al = sm89_moe_act_pair_aligned<X_DTYPE>(x_tok);
    u32 n_blocks = hidden_size >> 5;
    u64 row_bytes = (u64)n_blocks * 34ull;
    const u8* wg_base = (const u8*)eptr;
    const u8* wu_base = (const u8*)eptr + up_offset_bytes;
    const u8* wg_row = row_valid ? (wg_base + (u64)row * row_bytes) : wg_base;
    const u8* wu_row = row_valid ? (wu_base + (u64)row * row_bytes) : wu_base;
    bool wg_al2 = (((u64)wg_base) & 1ull) == 0ull;
    bool wu_al2 = (((u64)wu_base) & 1ull) == 0ull;

    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 b0 = 0u; b0 < n_blocks; b0 += 8u) {
        sm89_moe_stage_q8x3_row_128<X_DTYPE, false>(x_tok, b0 << 5, hidden_size, x_pair_al, s_qxi, nullptr);
        __syncthreads();

        if (row_valid) {
#pragma unroll
            for (u32 step = 0u; step < 2u; ++step) {
                u32 b_rel = step * 4u + sub;
                u32 b = b0 + b_rel;
                bool valid = (b < n_blocks);
                u64 off = (u64)b * 34ull;
                u32 d_pair = 0u;
                if (valid && in_sub == 0u) {
                    u16 dg_b = wg_al2 ? *(const u16*)(wg_row + off) : sm89_moe_load_u16_unaligned(wg_row + off);
                    u16 du_b = wu_al2 ? *(const u16*)(wu_row + off) : sm89_moe_load_u16_unaligned(wu_row + off);
                    d_pair = (u32)dg_b | ((u32)du_b << 16);
                }
                d_pair = __shfl_sync(0xffffffffu, d_pair, lane & 24u);

                if (valid) {
                    float dg = f16_to_f32((u16)(d_pair & 0xffffu));
                    float du = f16_to_f32((u16)(d_pair >> 16));
                    i32 wg4 = (i32)sm89_moe_load_u32_align2(wg_row + off + 2u + (in_sub << 2), wg_al2);
                    i32 wu4 = (i32)sm89_moe_load_u32_align2(wu_row + off + 2u + (in_sub << 2), wu_al2);
                    int4 qx = s_qxi[(b_rel << 3) + in_sub];
                    acc_g = fmaf(dg, sm89_moe_dot_dp4a_s32_q8x3(wg4, qx), acc_g);
                    acc_u = fmaf(du, sm89_moe_dot_dp4a_s32_q8x3(wu4, qx), acc_u);
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        float g = warp_reduce_sum(acc_g);
        float u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
        }
    }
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
    __shared__ int4 s_qxi[64];
    if (x_dtype == 0u) {
        sm89_moe_gate_up_swiglu_q8_0_t<0>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi);
    } else if (x_dtype == 1u) {
        sm89_moe_gate_up_swiglu_q8_0_t<1>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi);
    } else if (x_dtype == 2u) {
        sm89_moe_gate_up_swiglu_q8_0_t<2>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi);
    } else {
        sm89_moe_gate_up_swiglu_q8_0_t<3>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_moe_gate_up_swiglu_q4_k_t(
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
    int4* s_qxi,
    float* s_xsum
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
    bool row_valid = (row < ff_size);

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes_t<X_DTYPE>());
    bool x_pair_al = sm89_moe_act_pair_aligned<X_DTYPE>(x_tok);
    u32 n_sb = hidden_size >> 8;
    u64 row_bytes = (u64)n_sb * 144ull;
    const u8* wg_base = (const u8*)eptr;
    const u8* wu_base = (const u8*)eptr + up_offset_bytes;
    const u8* wg_row = row_valid ? (wg_base + (u64)row * row_bytes) : wg_base;
    const u8* wu_row = row_valid ? (wu_base + (u64)row * row_bytes) : wu_base;
    bool wg_al4 = (((u64)wg_base) & 3ull) == 0ull;
    bool wu_al4 = (((u64)wu_base) & 3ull) == 0ull;

    u32 chunk = lane >> 3;
    u32 in_chunk = lane & 7u;
    u32 q_lo = chunk * 16u + in_chunk;
    u32 q_hi = q_lo + 8u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        sm89_moe_stage_q8x3_row_128<X_DTYPE, true>(x_tok, sb << 8, hidden_size, x_pair_al, s_qxi, s_xsum);
        __syncthreads();

        if (row_valid) {
            u64 off = (u64)sb * 144ull;
            const u8* blkg = wg_row + off;
            const u8* blku = wu_row + off;
            float dg = 0.0f, dming = 0.0f, du = 0.0f, dminu = 0.0f;
            if (lane == 0u) {
                u32 dmg = wg_al4 ? *(const u32*)blkg : sm89_moe_load_u32_inbounds(blkg);
                u32 dmu = wu_al4 ? *(const u32*)blku : sm89_moe_load_u32_inbounds(blku);
                dg = f16_to_f32((u16)(dmg & 0xffffu));
                dming = f16_to_f32((u16)(dmg >> 16));
                du = f16_to_f32((u16)(dmu & 0xffffu));
                dminu = f16_to_f32((u16)(dmu >> 16));
            }
            dg = __shfl_sync(0xffffffffu, dg, 0);
            dming = __shfl_sync(0xffffffffu, dming, 0);
            du = __shfl_sync(0xffffffffu, du, 0);
            dminu = __shfl_sync(0xffffffffu, dminu, 0);

            float dscg_l = 0.0f, dscu_l = 0.0f;
            if (lane < 8u) {
                u32 scg = 0u, mg = 0u, scu = 0u, mu = 0u;
                sm89_moe_get_scale_min_k4(lane, blkg + 4u, scg, mg);
                sm89_moe_get_scale_min_k4(lane, blku + 4u, scu, mu);
                dscg_l = dg * (float)scg;
                dscu_l = du * (float)scu;
                float xs = s_xsum[lane];
                acc_g = fmaf(-dming * (float)mg, xs, acc_g);
                acc_u = fmaf(-dminu * (float)mu, xs, acc_u);
            }
            float dscg0 = __shfl_sync(0xffffffffu, dscg_l, chunk * 2u);
            float dscg1 = __shfl_sync(0xffffffffu, dscg_l, chunk * 2u + 1u);
            float dscu0 = __shfl_sync(0xffffffffu, dscu_l, chunk * 2u);
            float dscu1 = __shfl_sync(0xffffffffu, dscu_l, chunk * 2u + 1u);

            u32 q4g = wg_al4 ? *(const u32*)(blkg + 16u + lane * 4u) : sm89_moe_load_u32_inbounds(blkg + 16u + lane * 4u);
            u32 q4u = wu_al4 ? *(const u32*)(blku + 16u + lane * 4u) : sm89_moe_load_u32_inbounds(blku + 16u + lane * 4u);

            int4 qxl = s_qxi[q_lo];
            int4 qxh = s_qxi[q_hi];

            acc_g = fmaf(dscg0, sm89_moe_dot_dp4a_u32_q8x3(q4g & 0x0f0f0f0fu, qxl), acc_g);
            acc_g = fmaf(dscg1, sm89_moe_dot_dp4a_u32_q8x3((q4g >> 4) & 0x0f0f0f0fu, qxh), acc_g);
            acc_u = fmaf(dscu0, sm89_moe_dot_dp4a_u32_q8x3(q4u & 0x0f0f0f0fu, qxl), acc_u);
            acc_u = fmaf(dscu1, sm89_moe_dot_dp4a_u32_q8x3((q4u >> 4) & 0x0f0f0f0fu, qxh), acc_u);
        }
        __syncthreads();
    }

    if (row_valid) {
        float g = warp_reduce_sum(acc_g);
        float u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
        }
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
    __shared__ int4 s_qxi[64];
    __shared__ float s_xsum[8];
    if (x_dtype == 0u) {
        sm89_moe_gate_up_swiglu_q4_k_t<0>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi, s_xsum);
    } else if (x_dtype == 1u) {
        sm89_moe_gate_up_swiglu_q4_k_t<1>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi, s_xsum);
    } else if (x_dtype == 2u) {
        sm89_moe_gate_up_swiglu_q4_k_t<2>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi, s_xsum);
    } else {
        sm89_moe_gate_up_swiglu_q4_k_t<3>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi, s_xsum);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_moe_gate_up_swiglu_q5_k_t(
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
    int4* s_qxi,
    float* s_xsum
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
    bool row_valid = (row < ff_size);

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes_t<X_DTYPE>());
    bool x_pair_al = sm89_moe_act_pair_aligned<X_DTYPE>(x_tok);
    u32 n_sb = hidden_size >> 8;
    u64 row_bytes = (u64)n_sb * 176ull;
    const u8* wg_base = (const u8*)eptr;
    const u8* wu_base = (const u8*)eptr + up_offset_bytes;
    const u8* wg_row = row_valid ? (wg_base + (u64)row * row_bytes) : wg_base;
    const u8* wu_row = row_valid ? (wu_base + (u64)row * row_bytes) : wu_base;
    bool wg_al4 = (((u64)wg_base) & 3ull) == 0ull;
    bool wu_al4 = (((u64)wu_base) & 3ull) == 0ull;

    u32 chunk = lane >> 3;
    u32 in_chunk = lane & 7u;
    u32 q_lo = chunk * 16u + in_chunk;
    u32 q_hi = q_lo + 8u;
    u32 sh_lo = chunk * 2u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        sm89_moe_stage_q8x3_row_128<X_DTYPE, true>(x_tok, sb << 8, hidden_size, x_pair_al, s_qxi, s_xsum);
        __syncthreads();

        if (row_valid) {
            u64 off = (u64)sb * 176ull;
            const u8* blkg = wg_row + off;
            const u8* blku = wu_row + off;
            float dg = 0.0f, dming = 0.0f, du = 0.0f, dminu = 0.0f;
            if (lane == 0u) {
                u32 dmg = wg_al4 ? *(const u32*)blkg : sm89_moe_load_u32_inbounds(blkg);
                u32 dmu = wu_al4 ? *(const u32*)blku : sm89_moe_load_u32_inbounds(blku);
                dg = f16_to_f32((u16)(dmg & 0xffffu));
                dming = f16_to_f32((u16)(dmg >> 16));
                du = f16_to_f32((u16)(dmu & 0xffffu));
                dminu = f16_to_f32((u16)(dmu >> 16));
            }
            dg = __shfl_sync(0xffffffffu, dg, 0);
            dming = __shfl_sync(0xffffffffu, dming, 0);
            du = __shfl_sync(0xffffffffu, du, 0);
            dminu = __shfl_sync(0xffffffffu, dminu, 0);

            float dscg_l = 0.0f, dscu_l = 0.0f;
            u32 hbg = 0u, hbu = 0u;
            if (lane < 8u) {
                u32 scg = 0u, mg = 0u, scu = 0u, mu = 0u;
                sm89_moe_get_scale_min_k4(lane, blkg + 4u, scg, mg);
                sm89_moe_get_scale_min_k4(lane, blku + 4u, scu, mu);
                dscg_l = dg * (float)scg;
                dscu_l = du * (float)scu;
                float xs = s_xsum[lane];
                acc_g = fmaf(-dming * (float)mg, xs, acc_g);
                acc_u = fmaf(-dminu * (float)mu, xs, acc_u);
                hbg = wg_al4 ? *(const u32*)(blkg + 16u + lane * 4u) : sm89_moe_load_u32_inbounds(blkg + 16u + lane * 4u);
                hbu = wu_al4 ? *(const u32*)(blku + 16u + lane * 4u) : sm89_moe_load_u32_inbounds(blku + 16u + lane * 4u);
            }
            float dscg0 = __shfl_sync(0xffffffffu, dscg_l, chunk * 2u);
            float dscg1 = __shfl_sync(0xffffffffu, dscg_l, chunk * 2u + 1u);
            float dscu0 = __shfl_sync(0xffffffffu, dscu_l, chunk * 2u);
            float dscu1 = __shfl_sync(0xffffffffu, dscu_l, chunk * 2u + 1u);
            hbg = __shfl_sync(0xffffffffu, hbg, in_chunk);
            hbu = __shfl_sync(0xffffffffu, hbu, in_chunk);

            u32 q4g = wg_al4 ? *(const u32*)(blkg + 48u + lane * 4u) : sm89_moe_load_u32_inbounds(blkg + 48u + lane * 4u);
            u32 q4u = wu_al4 ? *(const u32*)(blku + 48u + lane * 4u) : sm89_moe_load_u32_inbounds(blku + 48u + lane * 4u);

            int4 qxl = s_qxi[q_lo];
            int4 qxh = s_qxi[q_hi];

            u32 qlg = (q4g & 0x0f0f0f0fu) | (((hbg >> sh_lo) & 0x01010101u) << 4);
            u32 qhg = ((q4g >> 4) & 0x0f0f0f0fu) | (((hbg >> (sh_lo + 1u)) & 0x01010101u) << 4);
            acc_g = fmaf(dscg0, sm89_moe_dot_dp4a_u32_q8x3(qlg, qxl), acc_g);
            acc_g = fmaf(dscg1, sm89_moe_dot_dp4a_u32_q8x3(qhg, qxh), acc_g);

            u32 qlu = (q4u & 0x0f0f0f0fu) | (((hbu >> sh_lo) & 0x01010101u) << 4);
            u32 qhu = ((q4u >> 4) & 0x0f0f0f0fu) | (((hbu >> (sh_lo + 1u)) & 0x01010101u) << 4);
            acc_u = fmaf(dscu0, sm89_moe_dot_dp4a_u32_q8x3(qlu, qxl), acc_u);
            acc_u = fmaf(dscu1, sm89_moe_dot_dp4a_u32_q8x3(qhu, qxh), acc_u);
        }
        __syncthreads();
    }

    if (row_valid) {
        float g = warp_reduce_sum(acc_g);
        float u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
        }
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
    __shared__ int4 s_qxi[64];
    __shared__ float s_xsum[8];
    if (x_dtype == 0u) {
        sm89_moe_gate_up_swiglu_q5_k_t<0>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi, s_xsum);
    } else if (x_dtype == 1u) {
        sm89_moe_gate_up_swiglu_q5_k_t<1>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi, s_xsum);
    } else if (x_dtype == 2u) {
        sm89_moe_gate_up_swiglu_q5_k_t<2>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi, s_xsum);
    } else {
        sm89_moe_gate_up_swiglu_q5_k_t<3>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi, s_xsum);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_moe_gate_up_swiglu_q6_k_t(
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
    int4* s_qxi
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
    bool row_valid = (row < ff_size);

    u32 tok = task / top_k;
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes_t<X_DTYPE>());
    bool x_pair_al = sm89_moe_act_pair_aligned<X_DTYPE>(x_tok);
    u32 n_sb = hidden_size >> 8;
    u64 row_bytes = (u64)n_sb * 210ull;
    const u8* wg_base = (const u8*)eptr;
    const u8* wu_base = (const u8*)eptr + up_offset_bytes;
    const u8* wg_row = row_valid ? (wg_base + (u64)row * row_bytes) : wg_base;
    const u8* wu_row = row_valid ? (wu_base + (u64)row * row_bytes) : wu_base;
    bool wg_al2 = (((u64)wg_base) & 1ull) == 0ull;
    bool wu_al2 = (((u64)wu_base) & 1ull) == 0ull;

    u32 half = lane >> 4;
    u32 sub_half = (lane >> 3) & 1u;
    u32 in_sub = lane & 7u;
    u32 l4 = in_sub << 2;
    u32 is = in_sub >> 2;
    u32 sc_idx0 = half * 8u + sub_half * 2u + is;
    u32 q_idx0 = half * 32u + sub_half * 8u + in_sub;
    u32 q_idx1 = q_idx0 + 16u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        sm89_moe_stage_q8x3_row_128<X_DTYPE, false>(x_tok, sb << 8, hidden_size, x_pair_al, s_qxi, nullptr);
        __syncthreads();

        if (row_valid) {
            u64 off = (u64)sb * 210ull;
            const u8* blkg = wg_row + off;
            const u8* blku = wu_row + off;
            u32 d_pair = 0u;
            if (lane == 0u) {
                u16 dg_b = wg_al2 ? *(const u16*)(blkg + 208u) : sm89_moe_load_u16_unaligned(blkg + 208u);
                u16 du_b = wu_al2 ? *(const u16*)(blku + 208u) : sm89_moe_load_u16_unaligned(blku + 208u);
                d_pair = (u32)dg_b | ((u32)du_b << 16);
            }
            d_pair = __shfl_sync(0xffffffffu, d_pair, 0);
            float dg = f16_to_f32((u16)(d_pair & 0xffffu));
            float du = f16_to_f32((u16)(d_pair >> 16));

            float dscg_l = (lane < 16u) ? (dg * (float)(((const i8*)(blkg + 192u))[lane])) : 0.0f;
            float dscu_l = (lane < 16u) ? (du * (float)(((const i8*)(blku + 192u))[lane])) : 0.0f;
            float dscg0 = __shfl_sync(0xffffffffu, dscg_l, sc_idx0);
            float dscg1 = __shfl_sync(0xffffffffu, dscg_l, sc_idx0 + 4u);
            float dscu0 = __shfl_sync(0xffffffffu, dscu_l, sc_idx0);
            float dscu1 = __shfl_sync(0xffffffffu, dscu_l, sc_idx0 + 4u);

            u32 qlg = sm89_moe_load_u32_align2(blkg + lane * 4u, wg_al2);
            u32 qhg = (sub_half == 0u) ? sm89_moe_load_u32_align2(blkg + 128u + half * 32u + l4, wg_al2) : 0u;
            qhg = __shfl_sync(0xffffffffu, qhg, lane & 23u);

            u32 qlu = sm89_moe_load_u32_align2(blku + lane * 4u, wu_al2);
            u32 qhu = (sub_half == 0u) ? sm89_moe_load_u32_align2(blku + 128u + half * 32u + l4, wu_al2) : 0u;
            qhu = __shfl_sync(0xffffffffu, qhu, lane & 23u);

            i32 s8g0, s8g1, s8u0, s8u1;
            sm89_moe_unpack_q6_k_quads(qlg, qhg, sub_half, s8g0, s8g1);
            sm89_moe_unpack_q6_k_quads(qlu, qhu, sub_half, s8u0, s8u1);

            int4 qx0 = s_qxi[q_idx0];
            int4 qx1 = s_qxi[q_idx1];

            acc_g = fmaf(dscg0, sm89_moe_dot_dp4a_s32_q8x3(s8g0, qx0), acc_g);
            acc_g = fmaf(dscg1, sm89_moe_dot_dp4a_s32_q8x3(s8g1, qx1), acc_g);
            acc_u = fmaf(dscu0, sm89_moe_dot_dp4a_s32_q8x3(s8u0, qx0), acc_u);
            acc_u = fmaf(dscu1, sm89_moe_dot_dp4a_s32_q8x3(s8u1, qx1), acc_u);
        }
        __syncthreads();
    }

    if (row_valid) {
        float g = warp_reduce_sum(acc_g);
        float u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            inter_out[(u64)task * (u64)ff_size + (u64)row] = sm89_moe_silu(g) * u;
        }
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
    __shared__ int4 s_qxi[64];
    if (x_dtype == 0u) {
        sm89_moe_gate_up_swiglu_q6_k_t<0>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi);
    } else if (x_dtype == 1u) {
        sm89_moe_gate_up_swiglu_q6_k_t<1>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi);
    } else if (x_dtype == 2u) {
        sm89_moe_gate_up_swiglu_q6_k_t<2>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi);
    } else {
        sm89_moe_gate_up_swiglu_q6_k_t<3>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, s_qxi);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_moe_gate_up_swiglu_mxfp4_t(
    const void* __restrict__ x,
    const u64* __restrict__ expert_ptrs,
    const u32* __restrict__ top_ids,
    float* __restrict__ inter_out,
    u64 up_offset_bytes,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 hidden_size,
    u32 ff_size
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
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes_t<X_DTYPE>());
    bool x_al = sm89_moe_act_quad_aligned<X_DTYPE>(x_tok);
    u32 n_blocks = hidden_size >> 5;
    u64 row_bytes = (u64)n_blocks * 17ull;
    const u8* wg_row = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_row = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;

    u32 sub = lane >> 2;
    u32 in_sub = lane & 3u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 b_base = 0u; b_base < n_blocks; b_base += 8u) {
        u32 b = b_base + sub;
        bool valid = (b < n_blocks);
        u64 off = (u64)b * 17ull;
        float sc_g = 0.0f;
        float sc_u = 0.0f;
        if (valid && in_sub == 0u) {
            sc_g = ue8m0_to_f32(wg_row[off]);
            sc_u = ue8m0_to_f32(wu_row[off]);
        }
        sc_g = __shfl_sync(0xffffffffu, sc_g, lane & 28u);
        sc_u = __shfl_sync(0xffffffffu, sc_u, lane & 28u);
        if (valid) {
            u32 c_lo = (b << 5) + (in_sub << 2);
            float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
            sm89_moe_read_act_quad_t<X_DTYPE>(x_tok, c_lo, x_al, xl0, xl1, xl2, xl3);
            sm89_moe_read_act_quad_t<X_DTYPE>(x_tok, c_lo + 16u, x_al, xh0, xh1, xh2, xh3);

            u32 pg = sm89_moe_load_u32_inbounds(wg_row + off + 1u + in_sub * 4u);
            float l0, h0, l1, h1, l2, h2, l3, h3;
            sm89_moe_e2m1x8_unpack(pg, l0, h0, l1, h1, l2, h2, l3, h3);
            acc_g = fmaf(sc_g, fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3))))))), acc_g);

            u32 pu = sm89_moe_load_u32_inbounds(wu_row + off + 1u + in_sub * 4u);
            sm89_moe_e2m1x8_unpack(pu, l0, h0, l1, h1, l2, h2, l3, h3);
            acc_u = fmaf(sc_u, fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3))))))), acc_u);
        }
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
    if (x_dtype == 0u) {
        sm89_moe_gate_up_swiglu_mxfp4_t<0>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size);
    } else if (x_dtype == 1u) {
        sm89_moe_gate_up_swiglu_mxfp4_t<1>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size);
    } else if (x_dtype == 2u) {
        sm89_moe_gate_up_swiglu_mxfp4_t<2>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size);
    } else {
        sm89_moe_gate_up_swiglu_mxfp4_t<3>(x, expert_ptrs, top_ids, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_moe_gate_up_swiglu_nvfp4_t(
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
    const void* x_tok = (const void*)((const u8*)x + (u64)tok * (u64)hidden_size * sm89_moe_dtype_bytes_t<X_DTYPE>());
    bool x_al = sm89_moe_act_quad_aligned<X_DTYPE>(x_tok);
    u64 row_bytes = (u64)(hidden_size >> 4) * 9ull;
    const u8* wg_row = (const u8*)eptr + (u64)row * row_bytes;
    const u8* wu_row = (const u8*)eptr + up_offset_bytes + (u64)row * row_bytes;
    float mult_g = expert_gate_scales ? (gate_scale * expert_gate_scales[eid]) : gate_scale;
    float mult_u = expert_up_scales ? (up_scale * expert_up_scales[eid]) : up_scale;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (ggml_interleaved) {
        bool wg_al4 = (((u64)wg_row) & 3ull) == 0ull;
        bool wu_al4 = (((u64)wu_row) & 3ull) == 0ull;
        u32 n_c64 = hidden_size >> 6;
        u32 grp = lane >> 3;
        u32 in_c64 = lane & 7u;
        u32 s = in_c64 >> 1;
        u32 half = in_c64 & 1u;

        for (u32 c64_base = 0u; c64_base < n_c64; c64_base += 4u) {
            u32 c64 = c64_base + grp;
            bool valid = (c64 < n_c64);
            u64 off = (u64)c64 * 36ull;
            u32 sbg4 = 0u, sbu4 = 0u;
            if (valid && in_c64 == 0u) {
                sbg4 = wg_al4 ? *(const u32*)(wg_row + off) : sm89_moe_load_u32_inbounds(wg_row + off);
                sbu4 = wu_al4 ? *(const u32*)(wu_row + off) : sm89_moe_load_u32_inbounds(wu_row + off);
            }
            sbg4 = __shfl_sync(0xffffffffu, sbg4, lane & 24u);
            sbu4 = __shfl_sync(0xffffffffu, sbu4, lane & 24u);

            if (valid) {
                u16 sb_pair = (u16)((sbg4 >> (s * 8u)) & 0xffu) | ((u16)(((sbu4 >> (s * 8u)) & 0xffu) << 8));
                float sc_g, sc_u;
                sm89_moe_ue4m3x2_to_f32x2(sb_pair, sc_g, sc_u);
                sc_g *= mult_g;
                sc_u *= mult_u;

                u32 c_lo = (c64 << 6) + (s << 4) + (half << 2);
                float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
                sm89_moe_read_act_quad_t<X_DTYPE>(x_tok, c_lo, x_al, xl0, xl1, xl2, xl3);
                sm89_moe_read_act_quad_t<X_DTYPE>(x_tok, c_lo + 8u, x_al, xh0, xh1, xh2, xh3);

                const u8* ppg = wg_row + off + 4u + in_c64 * 4u;
                u32 pg = wg_al4 ? *(const u32*)ppg : sm89_moe_load_u32_inbounds(ppg);
                float l0, h0, l1, h1, l2, h2, l3, h3;
                sm89_moe_e2m1x8_unpack(pg, l0, h0, l1, h1, l2, h2, l3, h3);
                acc_g = fmaf(sc_g, fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                    fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3))))))), acc_g);

                const u8* ppu = wu_row + off + 4u + in_c64 * 4u;
                u32 pu = wu_al4 ? *(const u32*)ppu : sm89_moe_load_u32_inbounds(ppu);
                sm89_moe_e2m1x8_unpack(pu, l0, h0, l1, h1, l2, h2, l3, h3);
                acc_u = fmaf(sc_u, fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                    fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3))))))), acc_u);
            }
        }
    } else {
        u32 n_g16 = hidden_size >> 4;
        u32 pair_id = lane >> 1;
        u32 half = lane & 1u;

        for (u32 g16_base = 0u; g16_base < n_g16; g16_base += 16u) {
            u32 g16 = g16_base + pair_id;
            bool valid = (g16 < n_g16);
            u64 off = (u64)g16 * 9ull;
            float sc_g = 0.0f, sc_u = 0.0f;
            if (valid && half == 0u) {
                u16 sb_pair = (u16)wg_row[off] | ((u16)wu_row[off] << 8);
                sm89_moe_ue4m3x2_to_f32x2(sb_pair, sc_g, sc_u);
                sc_g *= mult_g;
                sc_u *= mult_u;
            }
            sc_g = __shfl_sync(0xffffffffu, sc_g, lane & 30u);
            sc_u = __shfl_sync(0xffffffffu, sc_u, lane & 30u);

            if (valid) {
                u32 col = (g16 << 4) + (half << 3);
                float x0, x1, x2, x3, x4, x5, x6, x7;
                sm89_moe_read_act_quad_t<X_DTYPE>(x_tok, col, x_al, x0, x1, x2, x3);
                sm89_moe_read_act_quad_t<X_DTYPE>(x_tok, col + 4u, x_al, x4, x5, x6, x7);

                u32 pg = sm89_moe_load_u32_inbounds(wg_row + off + 1u + half * 4u);
                float e0, e1, e2, e3, e4, e5, e6, e7;
                sm89_moe_e2m1x8_unpack(pg, e0, e1, e2, e3, e4, e5, e6, e7);
                acc_g = fmaf(sc_g, fmaf(e0, x0, fmaf(e1, x1, fmaf(e2, x2, fmaf(e3, x3,
                    fmaf(e4, x4, fmaf(e5, x5, fmaf(e6, x6, e7 * x7))))))), acc_g);

                u32 pu = sm89_moe_load_u32_inbounds(wu_row + off + 1u + half * 4u);
                sm89_moe_e2m1x8_unpack(pu, e0, e1, e2, e3, e4, e5, e6, e7);
                acc_u = fmaf(sc_u, fmaf(e0, x0, fmaf(e1, x1, fmaf(e2, x2, fmaf(e3, x3,
                    fmaf(e4, x4, fmaf(e5, x5, fmaf(e6, x6, e7 * x7))))))), acc_u);
            }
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
    if (x_dtype == 0u) {
        sm89_moe_gate_up_swiglu_nvfp4_t<0>(x, expert_ptrs, top_ids, expert_gate_scales, expert_up_scales, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, ggml_interleaved, gate_scale, up_scale);
    } else if (x_dtype == 1u) {
        sm89_moe_gate_up_swiglu_nvfp4_t<1>(x, expert_ptrs, top_ids, expert_gate_scales, expert_up_scales, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, ggml_interleaved, gate_scale, up_scale);
    } else if (x_dtype == 2u) {
        sm89_moe_gate_up_swiglu_nvfp4_t<2>(x, expert_ptrs, top_ids, expert_gate_scales, expert_up_scales, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, ggml_interleaved, gate_scale, up_scale);
    } else {
        sm89_moe_gate_up_swiglu_nvfp4_t<3>(x, expert_ptrs, top_ids, expert_gate_scales, expert_up_scales, inter_out, up_offset_bytes, num_tokens, top_k, num_experts, hidden_size, ff_size, ggml_interleaved, gate_scale, up_scale);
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
    __shared__ int4 s_qxi[64];

    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    bool row_valid = (row < hidden_size);

    u32 n_blocks = ff_size >> 5;
    u64 row_bytes = (u64)n_blocks * 34ull;
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    float total = (row_valid && accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        u64 eptr = (eid < num_experts) ? expert_ptrs[eid] : 0ull;
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_pair_al = sm89_moe_act_pair_aligned<0>(iv);
        const u8* wd_base = (const u8*)eptr + down_offset_bytes;
        const u8* wd_row = row_valid ? (wd_base + (u64)row * row_bytes) : wd_base;
        bool wd_al2 = (((u64)wd_base) & 1ull) == 0ull;
        float acc = 0.0f;

        for (u32 b0 = 0u; b0 < n_blocks; b0 += 8u) {
            sm89_moe_stage_q8x3_row_128<0, false>(iv, b0 << 5, ff_size, iv_pair_al, s_qxi, nullptr);
            __syncthreads();

            if (row_valid) {
#pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 b_rel = step * 4u + sub;
                    u32 b = b0 + b_rel;
                    bool valid = (b < n_blocks);
                    const u8* blk = wd_row + (u64)b * 34ull;
                    float d = 0.0f;
                    if (valid && in_sub == 0u) {
                        u16 d_bits = wd_al2 ? *(const u16*)blk : sm89_moe_load_u16_unaligned(blk);
                        d = f16_to_f32(d_bits);
                    }
                    d = __shfl_sync(0xffffffffu, d, lane & 24u);
                    if (valid) {
                        i32 w4 = (i32)sm89_moe_load_u32_align2(blk + 2u + (in_sub << 2), wd_al2);
                        acc = fmaf(d, sm89_moe_dot_dp4a_s32_q8x3(w4, s_qxi[(b_rel << 3) + in_sub]), acc);
                    }
                }
            }
            __syncthreads();
        }
        if (row_valid) {
            float sum = warp_reduce_sum(acc);
            if (lane == 0u) {
                total = fmaf(wk, sum, total);
            }
        }
    }

    if (row_valid && lane == 0u) {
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
    __shared__ int4 s_qxi[64];
    __shared__ float s_xsum[8];

    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    bool row_valid = (row < hidden_size);

    u32 n_sb = ff_size >> 8;
    u64 row_bytes = (u64)n_sb * 144ull;
    u32 chunk = lane >> 3;
    u32 in_chunk = lane & 7u;
    u32 q_lo = chunk * 16u + in_chunk;
    u32 q_hi = q_lo + 8u;
    float total = (row_valid && accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        u64 eptr = (eid < num_experts) ? expert_ptrs[eid] : 0ull;
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_pair_al = sm89_moe_act_pair_aligned<0>(iv);
        const u8* wd_base = (const u8*)eptr + down_offset_bytes;
        const u8* wd_row = row_valid ? (wd_base + (u64)row * row_bytes) : wd_base;
        bool wd_al4 = (((u64)wd_base) & 3ull) == 0ull;
        float acc = 0.0f;

        for (u32 sb = 0u; sb < n_sb; ++sb) {
            sm89_moe_stage_q8x3_row_128<0, true>(iv, sb << 8, ff_size, iv_pair_al, s_qxi, s_xsum);
            __syncthreads();

            if (row_valid) {
                const u8* blk = wd_row + (u64)sb * 144ull;
                float d = 0.0f, dmin = 0.0f;
                if (lane == 0u) {
                    u32 dm = wd_al4 ? *(const u32*)blk : sm89_moe_load_u32_inbounds(blk);
                    d = f16_to_f32((u16)(dm & 0xffffu));
                    dmin = f16_to_f32((u16)(dm >> 16));
                }
                d = __shfl_sync(0xffffffffu, d, 0);
                dmin = __shfl_sync(0xffffffffu, dmin, 0);

                float dsc_l = 0.0f;
                if (lane < 8u) {
                    u32 sc_j = 0u, m_j = 0u;
                    sm89_moe_get_scale_min_k4(lane, blk + 4u, sc_j, m_j);
                    dsc_l = d * (float)sc_j;
                    acc = fmaf(-dmin * (float)m_j, s_xsum[lane], acc);
                }
                float dsc0 = __shfl_sync(0xffffffffu, dsc_l, chunk * 2u);
                float dsc1 = __shfl_sync(0xffffffffu, dsc_l, chunk * 2u + 1u);

                u32 q4 = wd_al4 ? *(const u32*)(blk + 16u + lane * 4u) : sm89_moe_load_u32_inbounds(blk + 16u + lane * 4u);
                acc = fmaf(dsc0, sm89_moe_dot_dp4a_u32_q8x3(q4 & 0x0f0f0f0fu, s_qxi[q_lo]), acc);
                acc = fmaf(dsc1, sm89_moe_dot_dp4a_u32_q8x3((q4 >> 4) & 0x0f0f0f0fu, s_qxi[q_hi]), acc);
            }
            __syncthreads();
        }
        if (row_valid) {
            float sum = warp_reduce_sum(acc);
            if (lane == 0u) {
                total = fmaf(wk, sum, total);
            }
        }
    }

    if (row_valid && lane == 0u) {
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
    __shared__ int4 s_qxi[64];
    __shared__ float s_xsum[8];

    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    bool row_valid = (row < hidden_size);

    u32 n_sb = ff_size >> 8;
    u64 row_bytes = (u64)n_sb * 176ull;
    u32 chunk = lane >> 3;
    u32 in_chunk = lane & 7u;
    u32 q_lo = chunk * 16u + in_chunk;
    u32 q_hi = q_lo + 8u;
    u32 sh_lo = chunk * 2u;
    float total = (row_valid && accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        u64 eptr = (eid < num_experts) ? expert_ptrs[eid] : 0ull;
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_pair_al = sm89_moe_act_pair_aligned<0>(iv);
        const u8* wd_base = (const u8*)eptr + down_offset_bytes;
        const u8* wd_row = row_valid ? (wd_base + (u64)row * row_bytes) : wd_base;
        bool wd_al4 = (((u64)wd_base) & 3ull) == 0ull;
        float acc = 0.0f;

        for (u32 sb = 0u; sb < n_sb; ++sb) {
            sm89_moe_stage_q8x3_row_128<0, true>(iv, sb << 8, ff_size, iv_pair_al, s_qxi, s_xsum);
            __syncthreads();

            if (row_valid) {
                const u8* blk = wd_row + (u64)sb * 176ull;
                float d = 0.0f, dmin = 0.0f;
                if (lane == 0u) {
                    u32 dm = wd_al4 ? *(const u32*)blk : sm89_moe_load_u32_inbounds(blk);
                    d = f16_to_f32((u16)(dm & 0xffffu));
                    dmin = f16_to_f32((u16)(dm >> 16));
                }
                d = __shfl_sync(0xffffffffu, d, 0);
                dmin = __shfl_sync(0xffffffffu, dmin, 0);

                float dsc_l = 0.0f;
                u32 hb4 = 0u;
                if (lane < 8u) {
                    u32 sc_j = 0u, m_j = 0u;
                    sm89_moe_get_scale_min_k4(lane, blk + 4u, sc_j, m_j);
                    dsc_l = d * (float)sc_j;
                    acc = fmaf(-dmin * (float)m_j, s_xsum[lane], acc);
                    hb4 = wd_al4 ? *(const u32*)(blk + 16u + lane * 4u) : sm89_moe_load_u32_inbounds(blk + 16u + lane * 4u);
                }
                float dsc0 = __shfl_sync(0xffffffffu, dsc_l, chunk * 2u);
                float dsc1 = __shfl_sync(0xffffffffu, dsc_l, chunk * 2u + 1u);
                hb4 = __shfl_sync(0xffffffffu, hb4, in_chunk);

                u32 q4 = wd_al4 ? *(const u32*)(blk + 48u + lane * 4u) : sm89_moe_load_u32_inbounds(blk + 48u + lane * 4u);
                u32 ql = (q4 & 0x0f0f0f0fu) | (((hb4 >> sh_lo) & 0x01010101u) << 4);
                u32 qh = ((q4 >> 4) & 0x0f0f0f0fu) | (((hb4 >> (sh_lo + 1u)) & 0x01010101u) << 4);
                acc = fmaf(dsc0, sm89_moe_dot_dp4a_u32_q8x3(ql, s_qxi[q_lo]), acc);
                acc = fmaf(dsc1, sm89_moe_dot_dp4a_u32_q8x3(qh, s_qxi[q_hi]), acc);
            }
            __syncthreads();
        }
        if (row_valid) {
            float sum = warp_reduce_sum(acc);
            if (lane == 0u) {
                total = fmaf(wk, sum, total);
            }
        }
    }

    if (row_valid && lane == 0u) {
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
    __shared__ int4 s_qxi[64];

    u32 row_blocks = (hidden_size + 3u) >> 2;
    u32 tok = blockIdx.x / row_blocks;
    u32 row_blk = blockIdx.x - tok * row_blocks;
    if (tok >= num_tokens) return;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = row_blk * 4u + warp_id;
    bool row_valid = (row < hidden_size);

    u32 n_sb = ff_size >> 8;
    u64 row_bytes = (u64)n_sb * 210ull;
    u32 half = lane >> 4;
    u32 sub_half = (lane >> 3) & 1u;
    u32 in_sub = lane & 7u;
    u32 l4 = in_sub << 2;
    u32 is = in_sub >> 2;
    u32 sc_idx0 = half * 8u + sub_half * 2u + is;
    u32 q_idx0 = half * 32u + sub_half * 8u + in_sub;
    u32 q_idx1 = q_idx0 + 16u;
    float total = (row_valid && accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        u64 eptr = (eid < num_experts) ? expert_ptrs[eid] : 0ull;
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_pair_al = sm89_moe_act_pair_aligned<0>(iv);
        const u8* wd_base = (const u8*)eptr + down_offset_bytes;
        const u8* wd_row = row_valid ? (wd_base + (u64)row * row_bytes) : wd_base;
        bool wd_al2 = (((u64)wd_base) & 1ull) == 0ull;
        float acc = 0.0f;

        for (u32 sb = 0u; sb < n_sb; ++sb) {
            sm89_moe_stage_q8x3_row_128<0, false>(iv, sb << 8, ff_size, iv_pair_al, s_qxi, nullptr);
            __syncthreads();

            if (row_valid) {
                const u8* blk = wd_row + (u64)sb * 210ull;
                float d = 0.0f;
                if (lane == 0u) {
                    u16 d_b = wd_al2 ? *(const u16*)(blk + 208u) : sm89_moe_load_u16_unaligned(blk + 208u);
                    d = f16_to_f32(d_b);
                }
                d = __shfl_sync(0xffffffffu, d, 0);

                float dsc_l = (lane < 16u) ? (d * (float)(((const i8*)(blk + 192u))[lane])) : 0.0f;
                float dsc0 = __shfl_sync(0xffffffffu, dsc_l, sc_idx0);
                float dsc1 = __shfl_sync(0xffffffffu, dsc_l, sc_idx0 + 4u);

                u32 ql4 = sm89_moe_load_u32_align2(blk + lane * 4u, wd_al2);
                u32 qh4 = (sub_half == 0u) ? sm89_moe_load_u32_align2(blk + 128u + half * 32u + l4, wd_al2) : 0u;
                qh4 = __shfl_sync(0xffffffffu, qh4, lane & 23u);

                i32 s8_0, s8_1;
                sm89_moe_unpack_q6_k_quads(ql4, qh4, sub_half, s8_0, s8_1);
                acc = fmaf(dsc0, sm89_moe_dot_dp4a_s32_q8x3(s8_0, s_qxi[q_idx0]), acc);
                acc = fmaf(dsc1, sm89_moe_dot_dp4a_s32_q8x3(s8_1, s_qxi[q_idx1]), acc);
            }
            __syncthreads();
        }
        if (row_valid) {
            float sum = warp_reduce_sum(acc);
            if (lane == 0u) {
                total = fmaf(wk, sum, total);
            }
        }
    }

    if (row_valid && lane == 0u) {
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
    u32 sub = lane >> 2;
    u32 in_sub = lane & 3u;
    float total = (accumulate && lane == 0u) ? out[(u64)tok * (u64)hidden_size + (u64)row] : 0.0f;

    for (u32 ks = 0u; ks < top_k; ++ks) {
        u32 task = tok * top_k + ks;
        u32 eid = top_ids[task];
        if (eid >= num_experts) continue;
        u64 eptr = expert_ptrs[eid];
        if (eptr == 0ull) continue;

        float wk = top_weights[task];
        const float* iv = inter + (u64)task * (u64)ff_size;
        bool iv_al = sm89_moe_act_quad_aligned<0>(iv);
        const u8* wd_row = (const u8*)eptr + down_offset_bytes + (u64)row * row_bytes;
        float acc = 0.0f;

        for (u32 b_base = 0u; b_base < n_blocks; b_base += 8u) {
            u32 b = b_base + sub;
            bool valid = (b < n_blocks);
            const u8* blk = wd_row + (u64)b * 17ull;
            float sc = (valid && in_sub == 0u) ? ue8m0_to_f32(blk[0]) : 0.0f;
            sc = __shfl_sync(0xffffffffu, sc, lane & 28u);
            if (valid) {
                u32 c_lo = (b << 5) + (in_sub << 2);
                float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
                sm89_moe_read_act_quad_t<0>(iv, c_lo, iv_al, xl0, xl1, xl2, xl3);
                sm89_moe_read_act_quad_t<0>(iv, c_lo + 16u, iv_al, xh0, xh1, xh2, xh3);
                u32 p4 = sm89_moe_load_u32_inbounds(blk + 1u + in_sub * 4u);
                float l0, h0, l1, h1, l2, h2, l3, h3;
                sm89_moe_e2m1x8_unpack(p4, l0, h0, l1, h1, l2, h2, l3, h3);
                float dot8 = fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                    fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3)))))));
                acc = fmaf(sc, dot8, acc);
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
        bool iv_al = sm89_moe_act_quad_aligned<0>(iv);
        const u8* wd_row = (const u8*)eptr + down_offset_bytes + (u64)row * row_bytes;
        float mult_d = expert_down_scales ? (down_scale * expert_down_scales[eid]) : down_scale;
        float acc = 0.0f;

        if (ggml_interleaved) {
            bool wd_al4 = (((u64)wd_row) & 3ull) == 0ull;
            u32 n_c64 = ff_size >> 6;
            u32 grp = lane >> 3;
            u32 in_c64 = lane & 7u;
            u32 s = in_c64 >> 1;
            u32 half = in_c64 & 1u;

            for (u32 c64_base = 0u; c64_base < n_c64; c64_base += 4u) {
                u32 c64 = c64_base + grp;
                bool valid = (c64 < n_c64);
                const u8* blk64 = wd_row + (u64)c64 * 36ull;
                u32 sb4 = 0u;
                if (valid && in_c64 == 0u) {
                    sb4 = wd_al4 ? *(const u32*)blk64 : sm89_moe_load_u32_inbounds(blk64);
                }
                sb4 = __shfl_sync(0xffffffffu, sb4, lane & 24u);
                if (valid) {
                    float sc = sm89_moe_ue4m3_to_f32((u8)((sb4 >> (s * 8u)) & 0xffu)) * mult_d;
                    const u8* pp = blk64 + 4u + in_c64 * 4u;
                    u32 p4 = wd_al4 ? *(const u32*)pp : sm89_moe_load_u32_inbounds(pp);
                    float l0, h0, l1, h1, l2, h2, l3, h3;
                    sm89_moe_e2m1x8_unpack(p4, l0, h0, l1, h1, l2, h2, l3, h3);
                    u32 c_lo = (c64 << 6) + (s << 4) + (half << 2);
                    float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
                    sm89_moe_read_act_quad_t<0>(iv, c_lo, iv_al, xl0, xl1, xl2, xl3);
                    sm89_moe_read_act_quad_t<0>(iv, c_lo + 8u, iv_al, xh0, xh1, xh2, xh3);
                    acc = fmaf(sc, fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                        fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3))))))), acc);
                }
            }
        } else {
            u32 n_g16 = ff_size >> 4;
            u32 pair_id = lane >> 1;
            u32 half = lane & 1u;

            for (u32 g16_base = 0u; g16_base < n_g16; g16_base += 16u) {
                u32 g16 = g16_base + pair_id;
                bool valid = (g16 < n_g16);
                const u8* blk16 = wd_row + (u64)g16 * 9ull;
                float sc = (valid && half == 0u) ? (sm89_moe_ue4m3_to_f32(blk16[0]) * mult_d) : 0.0f;
                sc = __shfl_sync(0xffffffffu, sc, lane & 30u);
                if (valid) {
                    u32 p4 = sm89_moe_load_u32_inbounds(blk16 + 1u + half * 4u);
                    float e0, e1, e2, e3, e4, e5, e6, e7;
                    sm89_moe_e2m1x8_unpack(p4, e0, e1, e2, e3, e4, e5, e6, e7);
                    u32 col = (g16 << 4) + (half << 3);
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    sm89_moe_read_act_quad_t<0>(iv, col, iv_al, x0, x1, x2, x3);
                    sm89_moe_read_act_quad_t<0>(iv, col + 4u, iv_al, x4, x5, x6, x7);
                    acc = fmaf(sc, fmaf(e0, x0, fmaf(e1, x1, fmaf(e2, x2, fmaf(e3, x3,
                        fmaf(e4, x4, fmaf(e5, x5, fmaf(e6, x6, e7 * x7))))))), acc);
                }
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
    __shared__ float s_part_vp[4][128];
    __shared__ float s_part_o[4][128];
    __shared__ float s_wred_q[4];
    __shared__ float s_wred_k[4];
    __shared__ float s_wred_o[4];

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
        s_part_vp[r_grp][col] = part_vp;
        __syncthreads();

        float v_pred = s_part_vp[0][col] + s_part_vp[1][col] + s_part_vp[2][col] + s_part_vp[3][col];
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
        s_part_o[r_grp][col] = part_o;
        __syncthreads();

        if (r_grp == 0u) {
            float o_col = (col < d_v)
                ? (s_part_o[0][col] + s_part_o[1][col] + s_part_o[2][col] + s_part_o[3][col])
                : 0.0f;
            float sq_o = warp_reduce_sum(o_col * o_col);
            if (lane == 0u) {
                s_wred_o[warp_in_grp] = sq_o;
            }
        }
        __syncthreads();

        if (r_grp == 0u && col < d_v && out) {
            float o_col = s_part_o[0][col] + s_part_o[1][col] + s_part_o[2][col] + s_part_o[3][col];
            float inv_rms = 1.0f;
            float nw = 1.0f;
            if (ssm_norm_w) {
                float ss_o = s_wred_o[0] + s_wred_o[1] + s_wred_o[2] + s_wred_o[3];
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
    float rope_theta,
    u32 idx_mode
) {
    __shared__ float s_vec[256];
    __shared__ float s_warp[8];

    u32 tok = blockIdx.x;
    u32 job_y = blockIdx.y;
    u32 d = threadIdx.x;
    u32 total_qk_v = num_q_heads + 2u * num_kv_heads;

    if (idx_mode == 2u) {
        if (!idx_k_in || !idx_k_tail || block_size == 0u || idx_dim == 0u || idx_dim > 256u) {
            return;
        }
        u32 end_pos = start_pos + num_tokens;
        u32 end_blk_pos0 = (end_pos / block_size) * block_size;
        u32 tail_len = end_pos - end_blk_pos0;
        if (tok < tail_len && d < idx_dim) {
            u32 src_t = num_tokens - tail_len + tok;
            idx_k_tail[(u64)tok * (u64)idx_dim + (u64)d] =
                sm89_moe_read_elem(idx_k_in, (u64)src_t * (u64)idx_k_stride + (u64)d, in_dtype);
        }
        return;
    }

    if (job_y == total_qk_v) {
        if (!idx_k_in || !idx_pooled_k || block_size == 0u || idx_dim == 0u || idx_dim > 256u) {
            return;
        }
        if (idx_mode == 1u || idx_mode == 3u) {
            if (tok >= num_tokens) return;
            u32 pos = start_pos + tok;
            u32 slot = pos % block_size;
            if (idx_mode == 3u && idx_k_tail && d < idx_dim) {
                u32 end_pos = start_pos + num_tokens;
                u32 end_blk_pos0 = (end_pos / block_size) * block_size;
                if (pos >= end_blk_pos0) {
                    idx_k_tail[(u64)(pos - end_blk_pos0) * (u64)idx_dim + (u64)d] =
                        sm89_moe_read_elem(idx_k_in, (u64)tok * (u64)idx_k_stride + (u64)d, in_dtype);
                }
            }
            if (slot + 1u < block_size) {
                return;
            }
            u32 blk = pos / block_size;
            u32 blk_pos0 = blk * block_size;
            float sum_k = 0.0f;
            if (d < idx_dim) {
                for (u32 s = 0u; s < block_size; ++s) {
                    u32 p_s = blk_pos0 + s;
                    if (p_s >= start_pos) {
                        sum_k += sm89_moe_read_elem(
                            idx_k_in,
                            (u64)(p_s - start_pos) * (u64)idx_k_stride + (u64)d,
                            in_dtype
                        );
                    } else if (idx_k_tail) {
                        sum_k += idx_k_tail[(u64)s * (u64)idx_dim + (u64)d];
                    }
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
            u32 half_rot = rotary_dim >> 1;
            if (d < rotary_dim && rotary_dim <= idx_dim) {
                u32 pair = (d < half_rot) ? d : (d - half_rot);
                u32 axis = sm89_moe_mrope_axis(pair, mrope_s0, mrope_s1, mrope_s2, mrope_interleaved);
                i32 rpos;
                if (!mrope_pos3) {
                    rpos = (i32)blk_pos0;
                } else if (blk_pos0 >= start_pos && (blk_pos0 - start_pos) < num_tokens) {
                    rpos = mrope_pos3[(u64)(blk_pos0 - start_pos) * 3ull + (u64)axis];
                } else {
                    rpos = mrope_pos3[(u64)tok * 3ull + (u64)axis] - (i32)(pos - blk_pos0);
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
            return;
        }

        if (tok != 0u) {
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
    __shared__ u32 s_rem_k;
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
        if (rem_cells == 0u) {
            u32 cnt = (tail_cnt <= max_sel) ? tail_cnt : max_sel;
            for (u32 c = tid; c < cnt; c += 256u) {
                dst[c] = tail_start + c;
            }
            if (tid == 0u) {
                selected_counts[q_idx] = cnt;
            }
            return;
        }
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

    if (n_bid > 4096u && !scores_scratch) {
        if (tid == 0u) {
            selected_counts[q_idx] = 0u;
        }
        return;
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
        s_rem_k = need_blocks;
    }
    __syncthreads();

    for (i32 shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        u32 pref = s_prefix;
        u32 rem_k = s_rem_k;
        u32 mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (u32 b = tid; b < n_bid; b += 256u) {
            u32 ord = sm89_moe_float_to_ord(sc_buf[b]);
            if ((ord & mask) == pref) {
                u32 bucket = (ord >> shift) & 0xffu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        u32 bk = 255u - tid;
        u32 c = s_hist[bk];
        u32 inc = c;
#pragma unroll
        for (u32 dist = 1u; dist < 32u; dist <<= 1) {
            u32 n = __shfl_up_sync(0xffffffffu, inc, dist);
            if (lane >= dist) inc += n;
        }
        if (lane == 31u) {
            s_wsum[warp] = inc;
        }
        __syncthreads();

        u32 wpref = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            if (w < warp) wpref += s_wsum[w];
        }
        u32 tot_inc = wpref + inc;
        u32 tot_excl = tot_inc - c;
        if (tot_excl < rem_k && tot_inc >= rem_k) {
            u32 new_pref = pref | (bk << shift);
            s_prefix = new_pref;
            s_rem_k = rem_k - tot_excl;
            if (shift == 0) {
                s_thresh_ord = new_pref;
            }
        } else if (tid == 255u && tot_inc < rem_k && shift == 0) {
            s_thresh_ord = pref;
        }
        __syncthreads();
    }

    u32 thresh = s_thresh_ord;
    u32 my_gt = 0u;
    for (u32 b = tid; b < n_bid; b += 256u) {
        if (sm89_moe_float_to_ord(sc_buf[b]) > thresh) {
            my_gt += 1u;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_gt += __shfl_xor_sync(0xffffffffu, my_gt, off);
    }
    if (lane == 0u) {
        s_wsum[warp] = my_gt;
    }
    __syncthreads();

    if (tid == 0u) {
        u32 strict_cnt = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            strict_cnt += s_wsum[w];
        }
        s_rem_eq = need_blocks - strict_cnt;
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

extern "C" __global__ __launch_bounds__(256, 2) void sm89_qsa_indexed_attn_f32(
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
    u32 q_idx = blockIdx.y;
    if (q_idx >= num_queries || num_kv_heads == 0u || num_q_heads == 0u || head_dim == 0u || head_dim > 256u) {
        return;
    }

    u32 gqa_ratio = num_q_heads / num_kv_heads;
    if (gqa_ratio == 0u) return;
    u32 groups_per_kv = (gqa_ratio + 3u) >> 2;
    u32 grp_lin = blockIdx.x;
    u32 kvh = grp_lin / groups_per_kv;
    u32 grp_in_kv = grp_lin - kvh * groups_per_kv;
    if (kvh >= num_kv_heads) return;
    u32 qh_rel0 = grp_in_kv * 4u;
    if (qh_rel0 >= gqa_ratio) return;
    u32 g_cnt = gqa_ratio - qh_rel0;
    if (g_cnt > 4u) g_cnt = 4u;
    u32 qh_base = kvh * gqa_ratio + qh_rel0;

    __shared__ __align__(16) float sm_q[4][256];
    __shared__ float sm_o[8][256];
    __shared__ float sm_m[4][8];
    __shared__ float sm_l[4][8];

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

#pragma unroll
    for (u32 g = 0u; g < 4u; ++g) {
        float qv = 0.0f;
        if (g < g_cnt && tid < head_dim) {
            u64 qb = ((u64)q_idx * (u64)num_q_heads + (u64)(qh_base + g)) * (u64)head_dim;
            qv = sm89_moe_read_elem(q, qb + (u64)tid, q_dtype);
        }
        sm_q[g][tid] = qv;
    }
    __syncthreads();

    float o_acc[4][8];
    float m_w[4];
    float l_w[4];
#pragma unroll
    for (u32 g = 0u; g < 4u; ++g) {
        m_w[g] = SM89_MOE_NEG_INF;
        l_w[g] = 0.0f;
#pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            o_acc[g][r] = 0.0f;
        }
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
    bool bf16_vec4 = (!kv_is_q8_0) && ((head_dim & 3u) == 0u)
        && ((((u64)k_cache | (u64)v_cache) & 7ull) == 0ull);
    bool q8_al2 = kv_is_q8_0 && ((((u64)k_cache | (u64)v_cache) & 1ull) == 0ull);
    bool use_vec4_layout = bf16_vec4 || (kv_is_q8_0 != 0u);
    float scale_log2e = scale * 1.4426950408889634f;
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;

    for (u32 idx = warp_id; idx < n_cand; idx += 8u) {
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

        float k_val[8];
        float v_val[8];
#pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            k_val[r] = 0.0f;
            v_val[r] = 0.0f;
        }

        if (bf16_vec4) {
            const u16* kp = (const u16*)k_cache + slot_idx * (u64)head_dim;
            const u16* vp = (const u16*)v_cache + slot_idx * (u64)head_dim;
#pragma unroll
            for (u32 j = 0u; j < 2u; ++j) {
                u32 d0 = j * 128u + lane * 4u;
                if (d0 < head_dim) {
                    uint2 kv2 = *(const uint2*)(kp + d0);
                    sm89_moe_bf16x2_to_f32x2(kv2.x, k_val[j * 4u], k_val[j * 4u + 1u]);
                    sm89_moe_bf16x2_to_f32x2(kv2.y, k_val[j * 4u + 2u], k_val[j * 4u + 3u]);
                    uint2 vv2 = *(const uint2*)(vp + d0);
                    sm89_moe_bf16x2_to_f32x2(vv2.x, v_val[j * 4u], v_val[j * 4u + 1u]);
                    sm89_moe_bf16x2_to_f32x2(vv2.y, v_val[j * 4u + 2u], v_val[j * 4u + 3u]);
                }
            }
        } else if (kv_is_q8_0) {
            const u8* k_base = (const u8*)k_cache + slot_idx * (u64)n_q8_blocks * 34ull;
            const u8* v_base = (const u8*)v_cache + slot_idx * (u64)n_q8_blocks * 34ull;
            float kd_lane = 0.0f;
            float vd_lane = 0.0f;
            if (lane < n_q8_blocks) {
                const u8* kb_l = k_base + (u64)lane * 34ull;
                const u8* vb_l = v_base + (u64)lane * 34ull;
                kd_lane = f16_to_f32(q8_al2 ? *(const u16*)kb_l : sm89_moe_load_u16_unaligned(kb_l));
                vd_lane = f16_to_f32(q8_al2 ? *(const u16*)vb_l : sm89_moe_load_u16_unaligned(vb_l));
            }
#pragma unroll
            for (u32 j = 0u; j < 2u; ++j) {
                u32 b = j * 4u + sub;
                float kd = __shfl_sync(0xffffffffu, kd_lane, b);
                float vd = __shfl_sync(0xffffffffu, vd_lane, b);
                if (b < n_q8_blocks) {
                    u32 kq4 = sm89_moe_load_u32_align2(k_base + (u64)b * 34ull + 2u + (in_sub << 2), q8_al2);
                    u32 vq4 = sm89_moe_load_u32_align2(v_base + (u64)b * 34ull + 2u + (in_sub << 2), q8_al2);
                    k_val[j * 4u] = kd * (float)((i8)(kq4 & 0xffu));
                    k_val[j * 4u + 1u] = kd * (float)((i8)((kq4 >> 8) & 0xffu));
                    k_val[j * 4u + 2u] = kd * (float)((i8)((kq4 >> 16) & 0xffu));
                    k_val[j * 4u + 3u] = kd * (float)((i8)(kq4 >> 24));
                    v_val[j * 4u] = vd * (float)((i8)(vq4 & 0xffu));
                    v_val[j * 4u + 1u] = vd * (float)((i8)((vq4 >> 8) & 0xffu));
                    v_val[j * 4u + 2u] = vd * (float)((i8)((vq4 >> 16) & 0xffu));
                    v_val[j * 4u + 3u] = vd * (float)((i8)(vq4 >> 24));
                }
            }
        } else {
            const u16* kp = (const u16*)k_cache + slot_idx * (u64)head_dim;
            const u16* vp = (const u16*)v_cache + slot_idx * (u64)head_dim;
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) {
                    k_val[j] = bf16_to_f32(kp[d]);
                    v_val[j] = bf16_to_f32(vp[d]);
                }
            }
        }

#pragma unroll
        for (u32 g = 0u; g < 4u; ++g) {
            if (g < g_cnt) {
                float dot = 0.0f;
                if (use_vec4_layout) {
#pragma unroll
                    for (u32 j = 0u; j < 2u; ++j) {
                        u32 d0 = j * 128u + lane * 4u;
                        if (d0 < head_dim) {
                            float4 qv = *(const float4*)(&sm_q[g][d0]);
                            dot = fmaf(qv.x, k_val[j * 4u], dot);
                            dot = fmaf(qv.y, k_val[j * 4u + 1u], dot);
                            dot = fmaf(qv.z, k_val[j * 4u + 2u], dot);
                            dot = fmaf(qv.w, k_val[j * 4u + 3u], dot);
                        }
                    }
                } else {
#pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {
                        u32 d = lane + j * 32u;
                        if (d < head_dim) {
                            dot = fmaf(sm_q[g][d], k_val[j], dot);
                        }
                    }
                }

                float score_log2 = warp_reduce_sum(dot) * scale_log2e;
                float m_new = fmaxf(m_w[g], score_log2);
                float alpha = (l_w[g] > 0.0f) ? exp2f(m_w[g] - m_new) : 0.0f;
                float p = exp2f(score_log2 - m_new);
                l_w[g] = fmaf(l_w[g], alpha, p);
#pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    o_acc[g][r] = fmaf(p, v_val[r], o_acc[g][r] * alpha);
                }
                m_w[g] = m_new;
            }
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (u32 g = 0u; g < 4u; ++g) {
            sm_m[g][warp_id] = m_w[g];
            sm_l[g][warp_id] = l_w[g];
        }
    }

#pragma unroll
    for (u32 g = 0u; g < 4u; ++g) {
        if (g < g_cnt) {
            if (use_vec4_layout) {
#pragma unroll
                for (u32 j = 0u; j < 2u; ++j) {
                    u32 d0 = j * 128u + lane * 4u;
                    sm_o[warp_id][d0] = o_acc[g][j * 4u];
                    sm_o[warp_id][d0 + 1u] = o_acc[g][j * 4u + 1u];
                    sm_o[warp_id][d0 + 2u] = o_acc[g][j * 4u + 2u];
                    sm_o[warp_id][d0 + 3u] = o_acc[g][j * 4u + 3u];
                }
            } else {
#pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    sm_o[warp_id][lane + j * 32u] = o_acc[g][j];
                }
            }
            __syncthreads();

            if (tid < head_dim) {
                float m_glob = SM89_MOE_NEG_INF;
#pragma unroll
                for (u32 w = 0u; w < 8u; ++w) {
                    if (sm_l[g][w] > 0.0f) m_glob = fmaxf(m_glob, sm_m[g][w]);
                }
                float l_glob = 0.0f;
                float o_glob = 0.0f;
#pragma unroll
                for (u32 w = 0u; w < 8u; ++w) {
                    float lw = sm_l[g][w];
                    if (lw > 0.0f) {
                        float cw = exp2f(sm_m[g][w] - m_glob);
                        l_glob = fmaf(lw, cw, l_glob);
                        o_glob = fmaf(sm_o[w][tid], cw, o_glob);
                    }
                }
                float val = (l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f;
                u64 out_base = ((u64)q_idx * (u64)num_q_heads + (u64)(qh_base + g)) * (u64)head_dim;
                if (gate) {
                    float gv = sm89_moe_read_elem(gate, out_base + (u64)tid, gate_dtype);
                    val *= sm89_moe_sigmoid(gv);
                }
                sm89_moe_write_elem(out, out_base + (u64)tid, val, out_dtype);
            }
            __syncthreads();
        }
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

extern "C" __global__ __launch_bounds__(256, 2) void sm89_ple_gate_conv_f32(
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

    __shared__ float s_gate[512];
    __shared__ float s_ic[512];
    __shared__ float s_hist[12][256];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u64 hc_dim = (u64)hc_count * (u64)hidden_size;
    u64 w_off = (u64)stream_c * (u64)hidden_size;
    float inv_h = 1.0f / (float)hidden_size;
    float inv_sqrt_d = rsqrtf((float)hidden_size);
    u32 hist_len = (conv_kernel - 1u) * conv_dilation;
    bool fast_reg_hist = (conv_kernel <= 4u) && (hist_len <= 12u);

    for (u32 t0 = 0u; t0 < num_tokens; t0 += 512u) {
        u32 tile_m = (num_tokens - t0 < 512u) ? (num_tokens - t0) : 512u;

        for (u32 t_rel = warp; t_rel < tile_m; t_rel += 8u) {
            u32 tok = t0 + t_rel;
            u64 base = (u64)tok * hc_dim + w_off;
            u64 v_base = (u64)tok * (u64)hidden_size;

            float sq_k = 0.0f;
            float sq_q = 0.0f;
            for (u32 d = lane; d < hidden_size; d += 32u) {
                float kv = ple_key_proj[base + (u64)d];
                float qv = r_streams[base + (u64)d];
                sq_k = fmaf(kv, kv, sq_k);
                sq_q = fmaf(qv, qv, sq_q);
            }
            float ik = rsqrtf(warp_reduce_sum(sq_k) * inv_h + eps);
            float iq = rsqrtf(warp_reduce_sum(sq_q) * inv_h + eps);

            float dot_kq = 0.0f;
            float sq_v = 0.0f;
            for (u32 d = lane; d < hidden_size; d += 32u) {
                float nkw = sm89_moe_read_elem(norm_key_w, w_off + (u64)d, norm_w_dtype);
                float nqw = sm89_moe_read_elem(norm_query_w, w_off + (u64)d, norm_w_dtype);
                float kn = ple_key_proj[base + (u64)d] * ik * nkw;
                float qn = r_streams[base + (u64)d] * iq * nqw;
                dot_kq = fmaf(kn, qn, dot_kq);
                float vv = ple_val_proj[v_base + (u64)d];
                sq_v = fmaf(vv, vv, sq_v);
            }
            float tot_dot = warp_reduce_sum(dot_kq);
            float tot_v = warp_reduce_sum(sq_v);
            if (lane == 0u) {
                float s = tot_dot * inv_sqrt_d;
                float mag = sqrtf(fmaxf(fabsf(s), eps));
                float signed_sqrt = (s < 0.0f) ? (-mag) : mag;
                float g = sm89_moe_sigmoid(signed_sqrt);
                s_gate[t_rel] = g;
                s_ic[t_rel] = rsqrtf((tot_v * (g * g)) * inv_h + eps);
            }
        }
        __syncthreads();

        for (u32 d = tid; d < hidden_size; d += 256u) {
            u64 ch = w_off + (u64)d;
            float ncw = sm89_moe_read_elem(norm_conv_w, ch, norm_w_dtype);
            u64 cw_base = ch * (u64)conv_kernel;

            if (fast_reg_hist) {
                float cw0 = (conv_kernel >= 1u) ? sm89_moe_read_elem(conv_w, cw_base, conv_w_dtype) : 0.0f;
                float cw1 = (conv_kernel >= 2u) ? sm89_moe_read_elem(conv_w, cw_base + 1ull, conv_w_dtype) : 0.0f;
                float cw2 = (conv_kernel >= 3u) ? sm89_moe_read_elem(conv_w, cw_base + 2ull, conv_w_dtype) : 0.0f;
                float cw3 = (conv_kernel >= 4u) ? sm89_moe_read_elem(conv_w, cw_base + 3ull, conv_w_dtype) : 0.0f;
                float cw_last = (conv_kernel == 4u) ? cw3 : ((conv_kernel == 3u) ? cw2 : ((conv_kernel == 2u) ? cw1 : cw0));

                float* hcol = (ple_hist && hist_len > 0u) ? (ple_hist + ch * (u64)hist_len) : nullptr;
                if (hcol) {
                    for (u32 i = 0u; i < hist_len; ++i) {
                        s_hist[i][tid] = hcol[i];
                    }
                }
                u32 head = 0u;

                for (u32 t_rel = 0u; t_rel < tile_m; ++t_rel) {
                    u32 tok = t0 + t_rel;
                    float g = s_gate[t_rel];
                    float ic = s_ic[t_rel];
                    float gv = ple_val_proj[(u64)tok * (u64)hidden_size + (u64)d] * g;
                    float nv = gv * ic * ncw;
                    float cv = nv * cw_last;

                    if (hcol) {
                        if (conv_kernel >= 2u) {
                            cv = fmaf(s_hist[head][tid], cw0, cv);
                        }
                        if (conv_kernel >= 3u) {
                            u32 idx1 = head + conv_dilation;
                            if (idx1 >= hist_len) idx1 -= hist_len;
                            cv = fmaf(s_hist[idx1][tid], cw1, cv);
                        }
                        if (conv_kernel >= 4u) {
                            u32 idx2 = head + 2u * conv_dilation;
                            if (idx2 >= hist_len) idx2 -= hist_len;
                            if (idx2 >= hist_len) idx2 -= hist_len;
                            cv = fmaf(s_hist[idx2][tid], cw2, cv);
                        }
                        s_hist[head][tid] = nv;
                        head += 1u;
                        if (head == hist_len) head = 0u;
                    }
                    r_streams[(u64)tok * hc_dim + ch] += gv + sm89_moe_silu(cv);
                }

                if (hcol) {
                    for (u32 i = 0u; i < hist_len; ++i) {
                        u32 idx = head + i;
                        if (idx >= hist_len) idx -= hist_len;
                        hcol[i] = s_hist[idx][tid];
                    }
                }
            } else {
                float cw_last = sm89_moe_read_elem(conv_w, cw_base + (u64)(conv_kernel - 1u), conv_w_dtype);
                float* hcol = (ple_hist && hist_len > 0u) ? (ple_hist + ch * (u64)hist_len) : nullptr;
                for (u32 t_rel = 0u; t_rel < tile_m; ++t_rel) {
                    u32 tok = t0 + t_rel;
                    float gv = ple_val_proj[(u64)tok * (u64)hidden_size + (u64)d] * s_gate[t_rel];
                    float nv = gv * s_ic[t_rel] * ncw;
                    float cv = nv * cw_last;
                    if (hcol) {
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
                    r_streams[(u64)tok * hc_dim + ch] += gv + sm89_moe_silu(cv);
                }
            }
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
