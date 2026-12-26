pub const SM89_KERNELS_SRC: &str = r#"#include <caldera/ptx_common.cuh>
#include <caldera/fp_cvt.cuh>
#include <caldera/reduce.cuh>
#include <caldera/rope_math.cuh>

__device__ __forceinline__ u16 load_u16_unaligned(const u8* p) {
    if ((((u64)p) & 1ull) == 0ull) {
        return *(const u16*)p;
    }
    return (u16)p[0] | ((u16)p[1] << 8);
}

__device__ __forceinline__ u32 load_u32_inbounds(const u8* p) {
    u32 mis = (u32)(((u64)p) & 3ull);
    if (mis == 0u) {
        return *(const u32*)p;
    }
    if (mis == 2u) {
        return (u32)(*(const u16*)p) | ((u32)(*(const u16*)(p + 2u)) << 16);
    }
    return (u32)p[0] | ((u32)(*(const u16*)(p + 1u)) << 8) | ((u32)p[3] << 24);
}

__device__ __forceinline__ i32 dp4a_s32_sm89(i32 a, i32 b, i32 c) {
    i32 res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ i32 dp4a_u32_s32_sm89(u32 a, i32 b, i32 c) {
    i32 res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ void bf16x2_to_f32x2(u32 packed, float& f0, float& f1) {
    f0 = __uint_as_float(packed << 16);
    f1 = __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ void f16x2_to_f32x2(u32 packed, float& f0, float& f1) {
    f0 = f16_to_f32((u16)(packed & 0xffffu));
    f1 = f16_to_f32((u16)(packed >> 16));
}

__device__ __forceinline__ void fp8x2_to_f32x2_sm89(u16 h, float& f0, float& f1) {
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

__device__ __forceinline__ void ue4m3x2_to_f32x2_sm89(u16 h, float& f0, float& f1) {
    u32 x = (u32)h;
    u32 flags = ((x & 0x7f7fu) + 0x0101u) & 0x8080u;
    u16 clean = (u16)(x & ~((flags >> 7) * 0xffu));
    fp8x2_to_f32x2_sm89(clean, f0, f1);
}

__device__ __forceinline__ float ue4m3_to_f32_sm89(u8 b) {
    float f0, f1;
    ue4m3x2_to_f32x2_sm89((u16)b, f0, f1);
    return f0;
}

__device__ __forceinline__ float e2m1_to_f32_sm89(u32 nib) {
    u32 sel = (nib & 7u) << 4;
    u32 f16_bits;
    asm("prmt.b32 %0, 0x3e3c3800, 0x46444240, %1;" : "=r"(f16_bits) : "r"(sel));
    return f16_to_f32((u16)(f16_bits | ((nib & 8u) << 12)));
}

__device__ __forceinline__ void e2m1x2_to_f32x2_sm89(u32 byte_val, float& lo_f, float& hi_f) {
    u32 sel = ((byte_val & 0x07u) << 4) | ((byte_val & 0x70u) << 8);
    u32 f16x2;
    asm("prmt.b32 %0, 0x3e3c3800, 0x46444240, %1;" : "=r"(f16x2) : "r"(sel));
    f16x2 |= ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
    lo_f = f16_to_f32((u16)(f16x2 & 0xffffu));
    hi_f = f16_to_f32((u16)(f16x2 >> 16));
}

__device__ __forceinline__ void e2m1x8_unpack_sm89(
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
    e2m1x2_to_f32x2_sm89(p4 & 0xffu, l0, h0);
    e2m1x2_to_f32x2_sm89((p4 >> 8) & 0xffu, l1, h1);
    e2m1x2_to_f32x2_sm89((p4 >> 16) & 0xffu, l2, h2);
    e2m1x2_to_f32x2_sm89(p4 >> 24, l3, h3);
}

__device__ __forceinline__ void get_scale_min_k4_sm89(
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

__device__ __forceinline__ float read_act_elem(const void* ptr, u64 idx, u32 dtype) {
    if (dtype == 0u) return ((const float*)ptr)[idx];
    if (dtype == 1u) return bf16_to_f32(((const u16*)ptr)[idx]);
    if (dtype == 2u) return f16_to_f32(((const u16*)ptr)[idx]);
    return fp8_e4m3_to_f32(((const u8*)ptr)[idx]);
}

template <int X_DTYPE>
__device__ __forceinline__ u64 act_dtype_bytes_sm89() {
    if constexpr (X_DTYPE == 0) return 4ull;
    if constexpr (X_DTYPE == 1 || X_DTYPE == 2) return 2ull;
    return 1ull;
}

template <int X_DTYPE>
__device__ __forceinline__ float read_act_elem_t(const void* ptr, u64 idx) {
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
__device__ __forceinline__ bool act_row_quad_aligned_sm89(const void* x_row) {
    if constexpr (X_DTYPE == 0) return (((u64)x_row) & 15ull) == 0ull;
    if constexpr (X_DTYPE == 1 || X_DTYPE == 2) return (((u64)x_row) & 7ull) == 0ull;
    return (((u64)x_row) & 3ull) == 0ull;
}

template <int X_DTYPE>
__device__ __forceinline__ bool act_row_pair_aligned_sm89(const void* x_row) {
    if constexpr (X_DTYPE == 0) return (((u64)x_row) & 7ull) == 0ull;
    if constexpr (X_DTYPE == 1 || X_DTYPE == 2) return (((u64)x_row) & 3ull) == 0ull;
    return (((u64)x_row) & 1ull) == 0ull;
}

template <int X_DTYPE>
__device__ __forceinline__ void read_act_pair_t(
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
            bf16x2_to_f32x2(p, x0, x1);
        } else {
            x0 = bf16_to_f32(((const u16*)x_row)[col]);
            x1 = bf16_to_f32(((const u16*)x_row)[col + 1u]);
        }
    } else if constexpr (X_DTYPE == 2) {
        if (row_aligned) {
            u32 p = *(const u32*)((const u16*)x_row + col);
            f16x2_to_f32x2(p, x0, x1);
        } else {
            x0 = f16_to_f32(((const u16*)x_row)[col]);
            x1 = f16_to_f32(((const u16*)x_row)[col + 1u]);
        }
    } else {
        const u8* xp = (const u8*)x_row + col;
        u16 p = row_aligned ? *(const u16*)xp : ((u16)xp[0] | ((u16)xp[1] << 8));
        fp8x2_to_f32x2_sm89(p, x0, x1);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void read_act_quad_t(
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
            bf16x2_to_f32x2(p.x, x0, x1);
            bf16x2_to_f32x2(p.y, x2, x3);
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
            f16x2_to_f32x2(p.x, x0, x1);
            f16x2_to_f32x2(p.y, x2, x3);
        } else {
            const u16* xp = (const u16*)x_row + col;
            x0 = f16_to_f32(xp[0]);
            x1 = f16_to_f32(xp[1]);
            x2 = f16_to_f32(xp[2]);
            x3 = f16_to_f32(xp[3]);
        }
    } else {
        const u8* xp = (const u8*)x_row + col;
        u32 p = row_aligned ? *(const u32*)xp : load_u32_inbounds(xp);
        fp8x2_to_f32x2_sm89((u16)(p & 0xffffu), x0, x1);
        fp8x2_to_f32x2_sm89((u16)(p >> 16), x2, x3);
    }
}

__device__ __forceinline__ float dot_dp4a_s32_q8x3_sm89(i32 w4, int4 qx) {
    i32 hm = dp4a_s32_sm89(w4, qx.y, dp4a_s32_sm89(w4, qx.x, 0) * 256);
    i32 lo = dp4a_s32_sm89(w4, qx.z, 0);
    return __int_as_float(qx.w) * fmaf((float)hm, 256.0f, (float)lo);
}

__device__ __forceinline__ float dot_dp4a_u32_q8x3_sm89(u32 u4, int4 qx) {
    i32 hm = dp4a_u32_s32_sm89(u4, qx.y, dp4a_u32_s32_sm89(u4, qx.x, 0) * 256);
    i32 lo = dp4a_u32_s32_sm89(u4, qx.z, 0);
    return __int_as_float(qx.w) * fmaf((float)hm, 256.0f, (float)lo);
}

template <int X_DTYPE, bool NEED_XSUM>
__device__ __forceinline__ void stage_q8x3_row_128_sm89(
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
        read_act_pair_t<X_DTYPE>(x_row, col, pair_aligned, x0, x1);
    } else if (col < k) {
        x0 = read_act_elem_t<X_DTYPE>(x_row, col);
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

__device__ __forceinline__ void write_out_elem(
    void* ptr,
    u64 idx,
    float val,
    u32 dtype,
    float out_scale
) {
    if (dtype == 0u) {
        ((float*)ptr)[idx] = val;
    } else if (dtype == 1u) {
        ((u16*)ptr)[idx] = f32_to_bf16(val);
    } else if (dtype == 2u) {
        ((u16*)ptr)[idx] = f32_to_f16(val);
    } else {
        ((u8*)ptr)[idx] = f32_to_fp8_e4m3(val * out_scale);
    }
}

__device__ __forceinline__ void write_out_pair_sm89(
    void* d_ptr,
    u64 idx,
    float v0,
    float v1,
    u32 d_dtype,
    float d_sc
) {
    if (d_dtype == 0u) {
        *(float2*)((float*)d_ptr + idx) = make_float2(v0, v1);
    } else if (d_dtype == 1u) {
        *(u32*)((u16*)d_ptr + idx) = f32x2_to_bf16x2(v0, v1);
    } else if (d_dtype == 2u) {
        *(u32*)((u16*)d_ptr + idx) = f32x2_to_f16x2(v0, v1);
    } else {
        u8* p = (u8*)d_ptr + idx;
        p[0] = f32_to_fp8_e4m3(v0 * d_sc);
        p[1] = f32_to_fp8_e4m3(v1 * d_sc);
    }
}

__device__ __forceinline__ u32 sm89_sw64_byte(u32 row, u32 col_byte) {
    return (row << 6) | (col_byte ^ ((row & 3u) << 4));
}

__device__ __forceinline__ void sm89_tile_swizzle(
    u32 lin,
    u32 m_tiles,
    u32 n_tiles,
    u32& tm,
    u32& tn
) {
    const u32 G = 8u;
    u32 grp_span = G * n_tiles;
    u32 grp = lin / grp_span;
    u32 m0 = grp * G;
    u32 gm = (m_tiles - m0 < G) ? (m_tiles - m0) : G;
    u32 in = lin - grp * grp_span;
    tm = m0 + (in % gm);
    tn = in / gm;
}

__device__ __forceinline__ void sm89_mma_bf16_16816(
    float (&c)[4],
    const u32 (&a)[4],
    u32 b0,
    u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sm89_mma_f16_16816(
    float (&c)[4],
    const u32 (&a)[4],
    u32 b0,
    u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sm89_mma_fp8_16832(
    float (&c)[4],
    const u32 (&a)[4],
    u32 b0,
    u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool IS_BF16>
__device__ __forceinline__ void sm89_hmma_gemm_64(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    u32 M,
    u32 N,
    u32 K,
    u32 c_dtype,
    u32 d_dtype,
    u32 trans_a,
    u32 trans_b,
    float alpha,
    float beta
) {
    constexpr u32 BM = 64u;
    constexpr u32 BN = 64u;
    constexpr u32 BK = 32u;
    __shared__ __align__(128) u8 smem[BM * BK * 2u + BN * BK * 2u];
    u8* sA = smem;
    u8* sB = smem + BM * BK * 2u;

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    if (blockIdx.x >= m_tiles * n_tiles) return;

    u32 tm = 0u;
    u32 tn = 0u;
    sm89_tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
    u32 m0 = tm * BM;
    u32 n0 = tn * BN;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wm = warp >> 1;
    u32 wn = warp & 1u;

    u32 a_row_off = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 a_col_byte = ((lane >> 4) & 1u) << 4;

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                acc[i][j][l] = 0.0f;
            }
        }
    }

    u32 nkt = (K + BK - 1u) / BK;
    bool fast_nt = (!trans_a) && (trans_b != 0u) && ((K & 7u) == 0u)
        && ((((u64)A | (u64)B) & 15ull) == 0ull);

    for (u32 kt = 0u; kt < nkt; ++kt) {
        u32 k0 = kt * BK;
        if (fast_nt) {
#pragma unroll
            for (u32 step = 0u; step < 2u; ++step) {
                u32 idx = tid + step * 128u;
                u32 r = idx >> 2;
                u32 seg = idx & 3u;
                u32 gm = m0 + r;
                u32 gn = n0 + r;
                u32 gk = k0 + (seg << 3);
                u8* da = sA + sm89_sw64_byte(r, seg << 4);
                u8* db = sB + sm89_sw64_byte(r, seg << 4);
                *(uint4*)da = (gm < M && gk < K)
                    ? *(const uint4*)(A + (u64)gm * K + gk)
                    : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)db = (gn < N && gk < K)
                    ? *(const uint4*)(B + (u64)gn * K + gk)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
#pragma unroll 4
            for (u32 step = 0u; step < 16u; ++step) {
                u32 idx = tid + step * 128u;
                u32 r = idx >> 5;
                u32 kc = idx & 31u;
                u32 gk = k0 + kc;
                u32 gm = m0 + r;
                u32 gn = n0 + r;
                u16 va = 0u;
                if (gm < M && gk < K) {
                    va = trans_a ? A[(u64)gk * M + gm] : A[(u64)gm * K + gk];
                }
                u16 vb = 0u;
                if (gn < N && gk < K) {
                    vb = trans_b ? B[(u64)gn * K + gk] : B[(u64)gk * N + gn];
                }
                *(u16*)(sA + sm89_sw64_byte(r, kc << 1)) = va;
                *(u16*)(sB + sm89_sw64_byte(r, kc << 1)) = vb;
            }
        }
        __syncthreads();

#pragma unroll
        for (u32 ks = 0u; ks < 2u; ++ks) {
            u32 kb = ks << 5;
            u32 af[2][4];
            u32 bf[4][2];
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
                u32 rr = wm * 32u + mi * 16u + a_row_off;
                ldmatrix_x4(
                    af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                    smem_u32(sA + sm89_sw64_byte(rr, kb + a_col_byte))
                );
            }
#pragma unroll
            for (u32 ni2 = 0u; ni2 < 2u; ++ni2) {
                u32 rr = wn * 32u + ni2 * 16u + a_row_off;
                ldmatrix_x4(
                    bf[ni2 * 2u][0], bf[ni2 * 2u + 1u][0],
                    bf[ni2 * 2u][1], bf[ni2 * 2u + 1u][1],
                    smem_u32(sB + sm89_sw64_byte(rr, kb + a_col_byte))
                );
            }
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ++ni) {
                    if constexpr (IS_BF16) {
                        sm89_mma_bf16_16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
                    } else {
                        sm89_mma_f16_16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    u32 g = lane >> 2;
    u32 q = lane & 3u;
    bool has_beta = (beta != 0.0f) && (C != 0);

#pragma unroll
    for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (u32 h = 0u; h < 2u; ++h) {
            u32 row = m0 + wm * 32u + mi * 16u + g + h * 8u;
            if (row < M) {
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ++ni) {
                    u32 col = n0 + wn * 32u + ni * 8u + (q << 1);
                    if (col < N) {
                        u64 idx0 = (u64)row * N + col;
                        float v0 = alpha * acc[mi][ni][h * 2u];
                        if (has_beta) v0 += beta * read_act_elem(C, idx0, c_dtype);
                        write_out_elem(D, idx0, v0, d_dtype, 1.0f);
                    }
                    if (col + 1u < N) {
                        u64 idx1 = (u64)row * N + col + 1u;
                        float v1 = alpha * acc[mi][ni][h * 2u + 1u];
                        if (has_beta) v1 += beta * read_act_elem(C, idx1, c_dtype);
                        write_out_elem(D, idx1, v1, d_dtype, 1.0f);
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm89_gemm_bf16_mma(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    u32 M,
    u32 N,
    u32 K,
    u32 c_dtype,
    u32 d_dtype,
    u32 trans_a,
    u32 trans_b,
    float alpha,
    float beta
) {
    sm89_hmma_gemm_64<true>(A, B, C, D, M, N, K, c_dtype, d_dtype, trans_a, trans_b, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm89_gemm_f16_mma(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    u32 M,
    u32 N,
    u32 K,
    u32 c_dtype,
    u32 d_dtype,
    u32 trans_a,
    u32 trans_b,
    float alpha,
    float beta
) {
    sm89_hmma_gemm_64<false>(A, B, C, D, M, N, K, c_dtype, d_dtype, trans_a, trans_b, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128, 2) void sm89_gemm_fp8_mma(
    const u8* __restrict__ A,
    const u8* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const float* __restrict__ d_scale,
    u32 M,
    u32 N,
    u32 K,
    u32 c_dtype,
    u32 d_dtype,
    u32 trans_a,
    u32 trans_b,
    float alpha,
    float beta
) {
    constexpr u32 BM = 64u;
    constexpr u32 BN = 64u;
    constexpr u32 BK = 64u;
    __shared__ __align__(128) u8 smem[BM * BK + BN * BK];
    u8* sA = smem;
    u8* sB = smem + BM * BK;

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    if (blockIdx.x >= m_tiles * n_tiles) return;

    u32 tm = 0u;
    u32 tn = 0u;
    sm89_tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
    u32 m0 = tm * BM;
    u32 n0 = tn * BN;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wm = warp >> 1;
    u32 wn = warp & 1u;

    u32 a_row_off = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 a_col_byte = ((lane >> 4) & 1u) << 4;

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                acc[i][j][l] = 0.0f;
            }
        }
    }

    u32 nkt = (K + BK - 1u) / BK;
    bool fast_nt = (!trans_a) && (trans_b != 0u) && ((K & 15u) == 0u)
        && ((((u64)A | (u64)B) & 15ull) == 0ull);

    for (u32 kt = 0u; kt < nkt; ++kt) {
        u32 k0 = kt * BK;
        if (fast_nt) {
#pragma unroll
            for (u32 step = 0u; step < 2u; ++step) {
                u32 idx = tid + step * 128u;
                u32 r = idx >> 2;
                u32 seg = idx & 3u;
                u32 gm = m0 + r;
                u32 gn = n0 + r;
                u32 gk = k0 + (seg << 4);
                u8* da = sA + sm89_sw64_byte(r, seg << 4);
                u8* db = sB + sm89_sw64_byte(r, seg << 4);
                *(uint4*)da = (gm < M && gk < K)
                    ? *(const uint4*)(A + (u64)gm * K + gk)
                    : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)db = (gn < N && gk < K)
                    ? *(const uint4*)(B + (u64)gn * K + gk)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
#pragma unroll 4
            for (u32 step = 0u; step < 32u; ++step) {
                u32 idx = tid + step * 128u;
                u32 r = idx >> 6;
                u32 kc = idx & 63u;
                u32 gk = k0 + kc;
                u32 gm = m0 + r;
                u32 gn = n0 + r;
                u8 va = 0u;
                if (gm < M && gk < K) {
                    va = trans_a ? A[(u64)gk * M + gm] : A[(u64)gm * K + gk];
                }
                u8 vb = 0u;
                if (gn < N && gk < K) {
                    vb = trans_b ? B[(u64)gn * K + gk] : B[(u64)gk * N + gn];
                }
                sA[sm89_sw64_byte(r, kc)] = va;
                sB[sm89_sw64_byte(r, kc)] = vb;
            }
        }
        __syncthreads();

#pragma unroll
        for (u32 ks = 0u; ks < 2u; ++ks) {
            u32 kb = ks << 5;
            u32 af[2][4];
            u32 bf[4][2];
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
                u32 rr = wm * 32u + mi * 16u + a_row_off;
                ldmatrix_x4(
                    af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                    smem_u32(sA + sm89_sw64_byte(rr, kb + a_col_byte))
                );
            }
#pragma unroll
            for (u32 ni2 = 0u; ni2 < 2u; ++ni2) {
                u32 rr = wn * 32u + ni2 * 16u + a_row_off;
                ldmatrix_x4(
                    bf[ni2 * 2u][0], bf[ni2 * 2u + 1u][0],
                    bf[ni2 * 2u][1], bf[ni2 * 2u + 1u][1],
                    smem_u32(sB + sm89_sw64_byte(rr, kb + a_col_byte))
                );
            }
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ++ni) {
                    sm89_mma_fp8_16832(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
                }
            }
        }
        __syncthreads();
    }

    float sa = a_scale ? *a_scale : 1.0f;
    float sb = b_scale ? *b_scale : 1.0f;
    float sd = d_scale ? *d_scale : 1.0f;
    float ab_scale = alpha * sa * sb;
    bool has_beta = (beta != 0.0f) && (C != 0);

    u32 g = lane >> 2;
    u32 q = lane & 3u;
#pragma unroll
    for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (u32 h = 0u; h < 2u; ++h) {
            u32 row = m0 + wm * 32u + mi * 16u + g + h * 8u;
            if (row < M) {
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ++ni) {
                    u32 col = n0 + wn * 32u + ni * 8u + (q << 1);
                    if (col < N) {
                        u64 idx0 = (u64)row * N + col;
                        float v0 = ab_scale * acc[mi][ni][h * 2u];
                        if (has_beta) v0 += beta * read_act_elem(C, idx0, c_dtype);
                        write_out_elem(D, idx0, v0, d_dtype, sd);
                    }
                    if (col + 1u < N) {
                        u64 idx1 = (u64)row * N + col + 1u;
                        float v1 = ab_scale * acc[mi][ni][h * 2u + 1u];
                        if (has_beta) v1 += beta * read_act_elem(C, idx1, c_dtype);
                        write_out_elem(D, idx1, v1, d_dtype, sd);
                    }
                }
            }
        }
    }
}

template <bool IS_BF16>
__device__ __forceinline__ float dot_half_pair(u32 w_pair, float x0, float x1, float acc) {
    float w0, w1;
    if constexpr (IS_BF16) {
        bf16x2_to_f32x2(w_pair, w0, w1);
    } else {
        f16x2_to_f32x2(w_pair, w0, w1);
    }
    acc = fmaf(w0, x0, acc);
    return fmaf(w1, x1, acc);
}

template <bool IS_BF16, int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_half_t(
    const void* __restrict__ x,
    const u16* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 y_dtype
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    const u16* w_row = w + (u64)row * k;
    u64 x_row_bytes = (u64)k * act_dtype_bytes_sm89<X_DTYPE>();

    if (((k & 7u) == 0u) && (((u64)w_row & 15ull) == 0ull)) {
        if (m == 1u) {
            bool x_al = act_row_quad_aligned_sm89<X_DTYPE>(x);
            float acc0 = 0.0f;
            for (u32 col = lane * 8u; col < k; col += 256u) {
                uint4 wv = *(const uint4*)(w_row + col);
                float x0, x1, x2, x3, x4, x5, x6, x7;
                read_act_quad_t<X_DTYPE>(x, col, x_al, x0, x1, x2, x3);
                read_act_quad_t<X_DTYPE>(x, col + 4u, x_al, x4, x5, x6, x7);
                acc0 = dot_half_pair<IS_BF16>(wv.x, x0, x1, acc0);
                acc0 = dot_half_pair<IS_BF16>(wv.y, x2, x3, acc0);
                acc0 = dot_half_pair<IS_BF16>(wv.z, x4, x5, acc0);
                acc0 = dot_half_pair<IS_BF16>(wv.w, x6, x7, acc0);
            }
            float sum = warp_reduce_sum(acc0);
            if (lane == 0u) {
                write_out_elem(y, row, sum, y_dtype, 1.0f);
            }
            return;
        }

        float acc[8];
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

        for (u32 col = lane * 8u; col < k; col += 256u) {
            uint4 wv = *(const uint4*)(w_row + col);
#pragma unroll
            for (u32 mi = 0u; mi < 8u; ++mi) {
                if (mi < m) {
                    const void* xm = (const void*)((const u8*)x + (u64)mi * x_row_bytes);
                    bool xm_al = act_row_quad_aligned_sm89<X_DTYPE>(xm);
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    read_act_quad_t<X_DTYPE>(xm, col, xm_al, x0, x1, x2, x3);
                    read_act_quad_t<X_DTYPE>(xm, col + 4u, xm_al, x4, x5, x6, x7);
                    acc[mi] = dot_half_pair<IS_BF16>(wv.x, x0, x1, acc[mi]);
                    acc[mi] = dot_half_pair<IS_BF16>(wv.y, x2, x3, acc[mi]);
                    acc[mi] = dot_half_pair<IS_BF16>(wv.z, x4, x5, acc[mi]);
                    acc[mi] = dot_half_pair<IS_BF16>(wv.w, x6, x7, acc[mi]);
                }
            }
        }
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float sum = warp_reduce_sum(acc[mi]);
                if (lane == 0u) {
                    write_out_elem(y, (u64)mi * n + row, sum, y_dtype, 1.0f);
                }
            }
        }
        return;
    }

    float acc[8];
#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    for (u32 col = lane; col < k; col += 32u) {
        u16 w_bits = w_row[col];
        float fw = IS_BF16 ? bf16_to_f32(w_bits) : f16_to_f32(w_bits);
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float xv = read_act_elem_t<X_DTYPE>(x, (u64)mi * k + col);
                acc[mi] = fmaf(fw, xv, acc[mi]);
            }
        }
    }

#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) {
        if (mi < m) {
            float sum = warp_reduce_sum(acc[mi]);
            if (lane == 0u) {
                write_out_elem(y, (u64)mi * n + row, sum, y_dtype, 1.0f);
            }
        }
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void sm89_gemv_half_impl(
    const void* __restrict__ x,
    const u16* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 y_dtype
) {
    if (x_dtype == 0u) {
        sm89_gemv_half_t<IS_BF16, 0>(x, w, y, m, n, k, y_dtype);
    } else if (x_dtype == 1u) {
        sm89_gemv_half_t<IS_BF16, 1>(x, w, y, m, n, k, y_dtype);
    } else if (x_dtype == 2u) {
        sm89_gemv_half_t<IS_BF16, 2>(x, w, y, m, n, k, y_dtype);
    } else {
        sm89_gemv_half_t<IS_BF16, 3>(x, w, y, m, n, k, y_dtype);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_bf16(
    const void* __restrict__ x,
    const u16* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 y_dtype
) {
    sm89_gemv_half_impl<true>(x, w, y, m, n, k, x_dtype, y_dtype);
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_f16(
    const void* __restrict__ x,
    const u16* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 y_dtype
) {
    sm89_gemv_half_impl<false>(x, w, y, m, n, k, x_dtype, y_dtype);
}

template <bool IS_BF16, int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_gate_up_swiglu_half_t(
    const void* __restrict__ x,
    const u16* __restrict__ w_gate,
    const u16* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    const u16* wg_row = w_gate + (u64)row * k;
    const u16* wu_row = w_up + (u64)row * k;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (((k & 7u) == 0u) && ((((u64)wg_row | (u64)wu_row) & 15ull) == 0ull)) {
        bool x_al = act_row_quad_aligned_sm89<X_DTYPE>(x);
        for (u32 col = lane * 8u; col < k; col += 256u) {
            uint4 wgv = *(const uint4*)(wg_row + col);
            uint4 wuv = *(const uint4*)(wu_row + col);
            float x0, x1, x2, x3, x4, x5, x6, x7;
            read_act_quad_t<X_DTYPE>(x, col, x_al, x0, x1, x2, x3);
            read_act_quad_t<X_DTYPE>(x, col + 4u, x_al, x4, x5, x6, x7);
            acc_g = dot_half_pair<IS_BF16>(wgv.x, x0, x1, acc_g);
            acc_g = dot_half_pair<IS_BF16>(wgv.y, x2, x3, acc_g);
            acc_g = dot_half_pair<IS_BF16>(wgv.z, x4, x5, acc_g);
            acc_g = dot_half_pair<IS_BF16>(wgv.w, x6, x7, acc_g);
            acc_u = dot_half_pair<IS_BF16>(wuv.x, x0, x1, acc_u);
            acc_u = dot_half_pair<IS_BF16>(wuv.y, x2, x3, acc_u);
            acc_u = dot_half_pair<IS_BF16>(wuv.z, x4, x5, acc_u);
            acc_u = dot_half_pair<IS_BF16>(wuv.w, x6, x7, acc_u);
        }
    } else {
        for (u32 col = lane; col < k; col += 32u) {
            float xv = read_act_elem_t<X_DTYPE>(x, col);
            u16 gb = wg_row[col];
            u16 ub = wu_row[col];
            float fg = IS_BF16 ? bf16_to_f32(gb) : f16_to_f32(gb);
            float fu = IS_BF16 ? bf16_to_f32(ub) : f16_to_f32(ub);
            acc_g = fmaf(fg, xv, acc_g);
            acc_u = fmaf(fu, xv, acc_u);
        }
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = g / (1.0f + expf(-g));
        out[row] = f32_to_bf16(silu * u);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void sm89_gemv_gate_up_swiglu_half_impl(
    const void* __restrict__ x,
    const u16* __restrict__ w_gate,
    const u16* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    if (x_dtype == 0u) {
        sm89_gemv_gate_up_swiglu_half_t<IS_BF16, 0>(x, w_gate, w_up, out, n, k);
    } else if (x_dtype == 1u) {
        sm89_gemv_gate_up_swiglu_half_t<IS_BF16, 1>(x, w_gate, w_up, out, n, k);
    } else if (x_dtype == 2u) {
        sm89_gemv_gate_up_swiglu_half_t<IS_BF16, 2>(x, w_gate, w_up, out, n, k);
    } else {
        sm89_gemv_gate_up_swiglu_half_t<IS_BF16, 3>(x, w_gate, w_up, out, n, k);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_bf16(
    const void* __restrict__ x,
    const u16* __restrict__ w_gate,
    const u16* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    sm89_gemv_gate_up_swiglu_half_impl<true>(x, w_gate, w_up, out, n, k, x_dtype);
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_f16(
    const void* __restrict__ x,
    const u16* __restrict__ w_gate,
    const u16* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    sm89_gemv_gate_up_swiglu_half_impl<false>(x, w_gate, w_up, out, n, k, x_dtype);
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_q8_0_t(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 y_dtype,
    int4 (*s_qxi)[64]
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    bool row_valid = (row < n);

    u32 n_blocks = k >> 5;
    u64 w_row_bytes = (u64)n_blocks * 34ull;
    const u8* w_row = row_valid ? (w + (u64)row * w_row_bytes) : w;
    bool w_aligned2 = (((u64)w) & 1ull) == 0ull;
    u64 x_row_bytes = (u64)k * act_dtype_bytes_sm89<X_DTYPE>();
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;

    float acc[8];
#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    for (u32 b0 = 0u; b0 < n_blocks; b0 += 8u) {
        u32 k0 = b0 << 5;
        for (u32 mi = 0u; mi < m; ++mi) {
            const void* xm = (const void*)((const u8*)x + (u64)mi * x_row_bytes);
            stage_q8x3_row_128_sm89<X_DTYPE, false>(
                xm, k0, k, act_row_pair_aligned_sm89<X_DTYPE>(xm),
                s_qxi[mi], nullptr
            );
        }
        __syncthreads();

        if (row_valid) {
#pragma unroll
            for (u32 step = 0u; step < 2u; ++step) {
                u32 b_rel = step * 4u + sub;
                u32 b = b0 + b_rel;
                bool valid = (b < n_blocks);
                const u8* blk = w_row + (u64)b * 34ull;
                float d = 0.0f;
                if (valid && in_sub == 0u) {
                    u16 d_bits = w_aligned2 ? *(const u16*)blk : load_u16_unaligned(blk);
                    d = f16_to_f32(d_bits);
                }
                d = __shfl_sync(0xffffffffu, d, lane & 24u);

                if (valid) {
                    const u8* qp = blk + 2u + (in_sub << 2);
                    u32 u4 = w_aligned2
                        ? ((u32)(*(const u16*)qp) | ((u32)(*(const u16*)(qp + 2u)) << 16))
                        : load_u32_inbounds(qp);
                    i32 w4 = (i32)u4;
                    u32 q_idx = (b_rel << 3) + in_sub;
                    if (m == 1u) {
                        acc[0] = fmaf(d, dot_dp4a_s32_q8x3_sm89(w4, s_qxi[0][q_idx]), acc[0]);
                    } else {
#pragma unroll
                        for (u32 mi = 0u; mi < 8u; ++mi) {
                            if (mi < m) {
                                acc[mi] = fmaf(d, dot_dp4a_s32_q8x3_sm89(w4, s_qxi[mi][q_idx]), acc[mi]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float sum = warp_reduce_sum(acc[mi]);
                if (lane == 0u) {
                    write_out_elem(y, (u64)mi * n + row, sum, y_dtype, 1.0f);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_q8_0(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 y_dtype
) {
    __shared__ int4 s_qxi[8][64];
    if (x_dtype == 0u) {
        sm89_gemv_q8_0_t<0>(x, w, y, m, n, k, y_dtype, s_qxi);
    } else if (x_dtype == 1u) {
        sm89_gemv_q8_0_t<1>(x, w, y, m, n, k, y_dtype, s_qxi);
    } else if (x_dtype == 2u) {
        sm89_gemv_q8_0_t<2>(x, w, y, m, n, k, y_dtype, s_qxi);
    } else {
        sm89_gemv_q8_0_t<3>(x, w, y, m, n, k, y_dtype, s_qxi);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_gate_up_swiglu_q8_0_t(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    int4* s_qxi
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    bool row_valid = (row < n);

    u32 n_blocks = k >> 5;
    u64 row_bytes = (u64)n_blocks * 34ull;
    const u8* wg_row = row_valid ? (w_gate + (u64)row * row_bytes) : w_gate;
    const u8* wu_row = row_valid ? (w_up + (u64)row * row_bytes) : w_up;
    bool wg_aligned2 = (((u64)w_gate) & 1ull) == 0ull;
    bool wu_aligned2 = (((u64)w_up) & 1ull) == 0ull;
    bool x_pair_al = act_row_pair_aligned_sm89<X_DTYPE>(x);
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 b0 = 0u; b0 < n_blocks; b0 += 8u) {
        stage_q8x3_row_128_sm89<X_DTYPE, false>(x, b0 << 5, k, x_pair_al, s_qxi, nullptr);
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
                    u16 dg_bits = wg_aligned2 ? *(const u16*)(wg_row + off) : load_u16_unaligned(wg_row + off);
                    u16 du_bits = wu_aligned2 ? *(const u16*)(wu_row + off) : load_u16_unaligned(wu_row + off);
                    d_pair = (u32)dg_bits | ((u32)du_bits << 16);
                }
                d_pair = __shfl_sync(0xffffffffu, d_pair, lane & 24u);

                if (valid) {
                    float dg = f16_to_f32((u16)(d_pair & 0xffffu));
                    float du = f16_to_f32((u16)(d_pair >> 16));
                    const u8* qpg = wg_row + off + 2u + (in_sub << 2);
                    const u8* qpu = wu_row + off + 2u + (in_sub << 2);
                    i32 wg4 = (i32)(wg_aligned2
                        ? ((u32)(*(const u16*)qpg) | ((u32)(*(const u16*)(qpg + 2u)) << 16))
                        : load_u32_inbounds(qpg));
                    i32 wu4 = (i32)(wu_aligned2
                        ? ((u32)(*(const u16*)qpu) | ((u32)(*(const u16*)(qpu + 2u)) << 16))
                        : load_u32_inbounds(qpu));
                    int4 qx = s_qxi[(b_rel << 3) + in_sub];
                    acc_g = fmaf(dg, dot_dp4a_s32_q8x3_sm89(wg4, qx), acc_g);
                    acc_u = fmaf(du, dot_dp4a_s32_q8x3_sm89(wu4, qx), acc_u);
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        float g = warp_reduce_sum(acc_g);
        float u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            float silu = g / (1.0f + expf(-g));
            out[row] = f32_to_bf16(silu * u);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_q8_0(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    __shared__ int4 s_qxi[64];
    if (x_dtype == 0u) {
        sm89_gemv_gate_up_swiglu_q8_0_t<0>(x, w_gate, w_up, out, n, k, s_qxi);
    } else if (x_dtype == 1u) {
        sm89_gemv_gate_up_swiglu_q8_0_t<1>(x, w_gate, w_up, out, n, k, s_qxi);
    } else if (x_dtype == 2u) {
        sm89_gemv_gate_up_swiglu_q8_0_t<2>(x, w_gate, w_up, out, n, k, s_qxi);
    } else {
        sm89_gemv_gate_up_swiglu_q8_0_t<3>(x, w_gate, w_up, out, n, k, s_qxi);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_dequant_q8_0_to_bf16(
    const u8* __restrict__ w,
    u16* __restrict__ dst,
    u32 row_start,
    u32 num_rows,
    u32 k,
    u32 dst_f16
) {
    u64 total = (u64)num_rows * (u64)k;
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx >= total) return;

    u32 r_local = (u32)(idx / (u64)k);
    u32 col = (u32)(idx - (u64)r_local * (u64)k);
    u32 n_blocks = k >> 5;
    u32 b = col >> 5;
    u32 l = col & 31u;
    const u8* blk = w + (((u64)(row_start + r_local) * (u64)n_blocks) + (u64)b) * 34ull;
    float d = f16_to_f32(load_u16_unaligned(blk));
    float val = d * (float)((i8)blk[2u + l]);
    dst[idx] = dst_f16 ? f32_to_f16(val) : f32_to_bf16(val);
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_q4_k_t(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 y_dtype,
    int4 (*s_qxi)[64],
    float (*s_xsum)[8]
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    bool row_valid = (row < n);

    u32 n_sb = k >> 8;
    const u8* w_row = row_valid ? (w + (u64)row * (u64)n_sb * 144ull) : w;
    bool w_aligned4 = (((u64)w) & 3ull) == 0ull;
    u64 x_row_bytes = (u64)k * act_dtype_bytes_sm89<X_DTYPE>();
    u32 chunk = lane >> 3;
    u32 in_chunk = lane & 7u;
    u32 q_lo = chunk * 16u + in_chunk;
    u32 q_hi = q_lo + 8u;

    float acc[8];
#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 k0 = sb << 8;
        for (u32 mi = 0u; mi < m; ++mi) {
            const void* xm = (const void*)((const u8*)x + (u64)mi * x_row_bytes);
            stage_q8x3_row_128_sm89<X_DTYPE, true>(
                xm, k0, k, act_row_pair_aligned_sm89<X_DTYPE>(xm),
                s_qxi[mi], s_xsum[mi]
            );
        }
        __syncthreads();

        if (row_valid) {
            const u8* blk = w_row + (u64)sb * 144ull;
            float d = 0.0f;
            float dmin = 0.0f;
            if (lane == 0u) {
                u32 dm = w_aligned4 ? *(const u32*)blk : load_u32_inbounds(blk);
                d = f16_to_f32((u16)(dm & 0xffffu));
                dmin = f16_to_f32((u16)(dm >> 16));
            }
            d = __shfl_sync(0xffffffffu, d, 0);
            dmin = __shfl_sync(0xffffffffu, dmin, 0);

            float d_sc_lane = 0.0f;
            float min_lane = 0.0f;
            if (lane < 8u) {
                u32 sc_j = 0u, m_j = 0u;
                get_scale_min_k4_sm89(lane, blk + 4u, sc_j, m_j);
                d_sc_lane = d * (float)sc_j;
                min_lane = -dmin * (float)m_j;
            }
            float dsc0 = __shfl_sync(0xffffffffu, d_sc_lane, chunk * 2u);
            float dsc1 = __shfl_sync(0xffffffffu, d_sc_lane, chunk * 2u + 1u);

            const u8* q_ptr = blk + 16u + lane * 4u;
            u32 q4 = w_aligned4 ? *(const u32*)q_ptr : load_u32_inbounds(q_ptr);
            u32 ql_pack = q4 & 0x0f0f0f0fu;
            u32 qh_pack = (q4 >> 4) & 0x0f0f0f0fu;

            if (m == 1u) {
                if (lane < 8u) {
                    acc[0] = fmaf(min_lane, s_xsum[0][lane], acc[0]);
                }
                acc[0] = fmaf(dsc0, dot_dp4a_u32_q8x3_sm89(ql_pack, s_qxi[0][q_lo]), acc[0]);
                acc[0] = fmaf(dsc1, dot_dp4a_u32_q8x3_sm89(qh_pack, s_qxi[0][q_hi]), acc[0]);
            } else {
#pragma unroll
                for (u32 mi = 0u; mi < 8u; ++mi) {
                    if (mi < m) {
                        if (lane < 8u) {
                            acc[mi] = fmaf(min_lane, s_xsum[mi][lane], acc[mi]);
                        }
                        acc[mi] = fmaf(dsc0, dot_dp4a_u32_q8x3_sm89(ql_pack, s_qxi[mi][q_lo]), acc[mi]);
                        acc[mi] = fmaf(dsc1, dot_dp4a_u32_q8x3_sm89(qh_pack, s_qxi[mi][q_hi]), acc[mi]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float sum = warp_reduce_sum(acc[mi]);
                if (lane == 0u) {
                    write_out_elem(y, (u64)mi * n + row, sum, y_dtype, 1.0f);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_q4_k(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 y_dtype
) {
    __shared__ int4 s_qxi[8][64];
    __shared__ float s_xsum[8][8];
    if (x_dtype == 0u) {
        sm89_gemv_q4_k_t<0>(x, w, y, m, n, k, y_dtype, s_qxi, s_xsum);
    } else if (x_dtype == 1u) {
        sm89_gemv_q4_k_t<1>(x, w, y, m, n, k, y_dtype, s_qxi, s_xsum);
    } else if (x_dtype == 2u) {
        sm89_gemv_q4_k_t<2>(x, w, y, m, n, k, y_dtype, s_qxi, s_xsum);
    } else {
        sm89_gemv_q4_k_t<3>(x, w, y, m, n, k, y_dtype, s_qxi, s_xsum);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_gate_up_swiglu_q4_k_t(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    int4* s_qxi,
    float* s_xsum
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    bool row_valid = (row < n);

    u32 n_sb = k >> 8;
    u64 row_bytes = (u64)n_sb * 144ull;
    const u8* wg_row = row_valid ? (w_gate + (u64)row * row_bytes) : w_gate;
    const u8* wu_row = row_valid ? (w_up + (u64)row * row_bytes) : w_up;
    bool wg_aligned4 = (((u64)w_gate) & 3ull) == 0ull;
    bool wu_aligned4 = (((u64)w_up) & 3ull) == 0ull;
    bool x_pair_al = act_row_pair_aligned_sm89<X_DTYPE>(x);
    u32 chunk = lane >> 3;
    u32 in_chunk = lane & 7u;
    u32 q_lo = chunk * 16u + in_chunk;
    u32 q_hi = q_lo + 8u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        stage_q8x3_row_128_sm89<X_DTYPE, true>(x, sb << 8, k, x_pair_al, s_qxi, s_xsum);
        __syncthreads();

        if (row_valid) {
            u64 off = (u64)sb * 144ull;
            const u8* blkg = wg_row + off;
            const u8* blku = wu_row + off;
            float dg = 0.0f, dming = 0.0f, du = 0.0f, dminu = 0.0f;
            if (lane == 0u) {
                u32 dmg = wg_aligned4 ? *(const u32*)blkg : load_u32_inbounds(blkg);
                u32 dmu = wu_aligned4 ? *(const u32*)blku : load_u32_inbounds(blku);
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
                get_scale_min_k4_sm89(lane, blkg + 4u, scg, mg);
                get_scale_min_k4_sm89(lane, blku + 4u, scu, mu);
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

            u32 q4g = wg_aligned4 ? *(const u32*)(blkg + 16u + lane * 4u) : load_u32_inbounds(blkg + 16u + lane * 4u);
            u32 q4u = wu_aligned4 ? *(const u32*)(blku + 16u + lane * 4u) : load_u32_inbounds(blku + 16u + lane * 4u);

            int4 qxl = s_qxi[q_lo];
            int4 qxh = s_qxi[q_hi];

            acc_g = fmaf(dscg0, dot_dp4a_u32_q8x3_sm89(q4g & 0x0f0f0f0fu, qxl), acc_g);
            acc_g = fmaf(dscg1, dot_dp4a_u32_q8x3_sm89((q4g >> 4) & 0x0f0f0f0fu, qxh), acc_g);
            acc_u = fmaf(dscu0, dot_dp4a_u32_q8x3_sm89(q4u & 0x0f0f0f0fu, qxl), acc_u);
            acc_u = fmaf(dscu1, dot_dp4a_u32_q8x3_sm89((q4u >> 4) & 0x0f0f0f0fu, qxh), acc_u);
        }
        __syncthreads();
    }

    if (row_valid) {
        float g = warp_reduce_sum(acc_g);
        float u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            float silu = g / (1.0f + expf(-g));
            out[row] = f32_to_bf16(silu * u);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_q4_k(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    __shared__ int4 s_qxi[64];
    __shared__ float s_xsum[8];
    if (x_dtype == 0u) {
        sm89_gemv_gate_up_swiglu_q4_k_t<0>(x, w_gate, w_up, out, n, k, s_qxi, s_xsum);
    } else if (x_dtype == 1u) {
        sm89_gemv_gate_up_swiglu_q4_k_t<1>(x, w_gate, w_up, out, n, k, s_qxi, s_xsum);
    } else if (x_dtype == 2u) {
        sm89_gemv_gate_up_swiglu_q4_k_t<2>(x, w_gate, w_up, out, n, k, s_qxi, s_xsum);
    } else {
        sm89_gemv_gate_up_swiglu_q4_k_t<3>(x, w_gate, w_up, out, n, k, s_qxi, s_xsum);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_dequant_q4_k_to_bf16(
    const u8* __restrict__ w,
    u16* __restrict__ dst,
    u32 row_start,
    u32 num_rows,
    u32 k,
    u32 dst_f16
) {
    u64 total = (u64)num_rows * (u64)k;
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx >= total) return;

    u32 r_local = (u32)(idx / (u64)k);
    u32 col = (u32)(idx - (u64)r_local * (u64)k);
    u32 n_sb = k >> 8;
    u32 sb = col >> 8;
    u32 in_sb = col & 255u;
    u32 chunk = in_sb >> 6;
    u32 in_chunk = in_sb & 63u;
    u32 hi = in_chunk >> 5;
    u32 l = in_chunk & 31u;

    const u8* blk = w + (((u64)(row_start + r_local) * (u64)n_sb) + (u64)sb) * 144ull;
    float d = f16_to_f32(load_u16_unaligned(blk));
    float dmin = f16_to_f32(load_u16_unaligned(blk + 2));
    u32 sc = 0u, m = 0u;
    get_scale_min_k4_sm89(chunk * 2u + hi, blk + 4, sc, m);
    u8 qb = blk[16u + chunk * 32u + l];
    u32 q = hi ? (u32)(qb >> 4) : (u32)(qb & 0x0fu);
    float val = fmaf(d * (float)sc, (float)q, -(dmin * (float)m));
    dst[idx] = dst_f16 ? f32_to_f16(val) : f32_to_bf16(val);
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_q5_k_t(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 y_dtype,
    int4 (*s_qxi)[64],
    float (*s_xsum)[8]
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    bool row_valid = (row < n);

    u32 n_sb = k >> 8;
    const u8* w_row = row_valid ? (w + (u64)row * (u64)n_sb * 176ull) : w;
    bool w_aligned4 = (((u64)w) & 3ull) == 0ull;
    u64 x_row_bytes = (u64)k * act_dtype_bytes_sm89<X_DTYPE>();
    u32 chunk = lane >> 3;
    u32 in_chunk = lane & 7u;
    u32 q_lo = chunk * 16u + in_chunk;
    u32 q_hi = q_lo + 8u;
    u32 sh_lo = chunk * 2u;

    float acc[8];
#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 k0 = sb << 8;
        for (u32 mi = 0u; mi < m; ++mi) {
            const void* xm = (const void*)((const u8*)x + (u64)mi * x_row_bytes);
            stage_q8x3_row_128_sm89<X_DTYPE, true>(
                xm, k0, k, act_row_pair_aligned_sm89<X_DTYPE>(xm),
                s_qxi[mi], s_xsum[mi]
            );
        }
        __syncthreads();

        if (row_valid) {
            const u8* blk = w_row + (u64)sb * 176ull;
            float d = 0.0f;
            float dmin = 0.0f;
            if (lane == 0u) {
                u32 dm = w_aligned4 ? *(const u32*)blk : load_u32_inbounds(blk);
                d = f16_to_f32((u16)(dm & 0xffffu));
                dmin = f16_to_f32((u16)(dm >> 16));
            }
            d = __shfl_sync(0xffffffffu, d, 0);
            dmin = __shfl_sync(0xffffffffu, dmin, 0);

            float d_sc_lane = 0.0f;
            float min_lane = 0.0f;
            u32 hb4 = 0u;
            if (lane < 8u) {
                u32 sc_j = 0u, m_j = 0u;
                get_scale_min_k4_sm89(lane, blk + 4u, sc_j, m_j);
                d_sc_lane = d * (float)sc_j;
                min_lane = -dmin * (float)m_j;
                const u8* h_ptr = blk + 16u + lane * 4u;
                hb4 = w_aligned4 ? *(const u32*)h_ptr : load_u32_inbounds(h_ptr);
            }
            float dsc0 = __shfl_sync(0xffffffffu, d_sc_lane, chunk * 2u);
            float dsc1 = __shfl_sync(0xffffffffu, d_sc_lane, chunk * 2u + 1u);
            hb4 = __shfl_sync(0xffffffffu, hb4, in_chunk);

            const u8* q_ptr = blk + 48u + lane * 4u;
            u32 q4 = w_aligned4 ? *(const u32*)q_ptr : load_u32_inbounds(q_ptr);
            u32 ql_pack = (q4 & 0x0f0f0f0fu) | (((hb4 >> sh_lo) & 0x01010101u) << 4);
            u32 qh_pack = ((q4 >> 4) & 0x0f0f0f0fu) | (((hb4 >> (sh_lo + 1u)) & 0x01010101u) << 4);

            if (m == 1u) {
                if (lane < 8u) {
                    acc[0] = fmaf(min_lane, s_xsum[0][lane], acc[0]);
                }
                acc[0] = fmaf(dsc0, dot_dp4a_u32_q8x3_sm89(ql_pack, s_qxi[0][q_lo]), acc[0]);
                acc[0] = fmaf(dsc1, dot_dp4a_u32_q8x3_sm89(qh_pack, s_qxi[0][q_hi]), acc[0]);
            } else {
#pragma unroll
                for (u32 mi = 0u; mi < 8u; ++mi) {
                    if (mi < m) {
                        if (lane < 8u) {
                            acc[mi] = fmaf(min_lane, s_xsum[mi][lane], acc[mi]);
                        }
                        acc[mi] = fmaf(dsc0, dot_dp4a_u32_q8x3_sm89(ql_pack, s_qxi[mi][q_lo]), acc[mi]);
                        acc[mi] = fmaf(dsc1, dot_dp4a_u32_q8x3_sm89(qh_pack, s_qxi[mi][q_hi]), acc[mi]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float sum = warp_reduce_sum(acc[mi]);
                if (lane == 0u) {
                    write_out_elem(y, (u64)mi * n + row, sum, y_dtype, 1.0f);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_q5_k(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 y_dtype
) {
    __shared__ int4 s_qxi[8][64];
    __shared__ float s_xsum[8][8];
    if (x_dtype == 0u) {
        sm89_gemv_q5_k_t<0>(x, w, y, m, n, k, y_dtype, s_qxi, s_xsum);
    } else if (x_dtype == 1u) {
        sm89_gemv_q5_k_t<1>(x, w, y, m, n, k, y_dtype, s_qxi, s_xsum);
    } else if (x_dtype == 2u) {
        sm89_gemv_q5_k_t<2>(x, w, y, m, n, k, y_dtype, s_qxi, s_xsum);
    } else {
        sm89_gemv_q5_k_t<3>(x, w, y, m, n, k, y_dtype, s_qxi, s_xsum);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_gate_up_swiglu_q5_k_t(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    int4* s_qxi,
    float* s_xsum
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    bool row_valid = (row < n);

    u32 n_sb = k >> 8;
    u64 row_bytes = (u64)n_sb * 176ull;
    const u8* wg_row = row_valid ? (w_gate + (u64)row * row_bytes) : w_gate;
    const u8* wu_row = row_valid ? (w_up + (u64)row * row_bytes) : w_up;
    bool wg_aligned4 = (((u64)w_gate) & 3ull) == 0ull;
    bool wu_aligned4 = (((u64)w_up) & 3ull) == 0ull;
    bool x_pair_al = act_row_pair_aligned_sm89<X_DTYPE>(x);
    u32 chunk = lane >> 3;
    u32 in_chunk = lane & 7u;
    u32 q_lo = chunk * 16u + in_chunk;
    u32 q_hi = q_lo + 8u;
    u32 sh_lo = chunk * 2u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        stage_q8x3_row_128_sm89<X_DTYPE, true>(x, sb << 8, k, x_pair_al, s_qxi, s_xsum);
        __syncthreads();

        if (row_valid) {
            u64 off = (u64)sb * 176ull;
            const u8* blkg = wg_row + off;
            const u8* blku = wu_row + off;
            float dg = 0.0f, dming = 0.0f, du = 0.0f, dminu = 0.0f;
            if (lane == 0u) {
                u32 dmg = wg_aligned4 ? *(const u32*)blkg : load_u32_inbounds(blkg);
                u32 dmu = wu_aligned4 ? *(const u32*)blku : load_u32_inbounds(blku);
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
                get_scale_min_k4_sm89(lane, blkg + 4u, scg, mg);
                get_scale_min_k4_sm89(lane, blku + 4u, scu, mu);
                dscg_l = dg * (float)scg;
                dscu_l = du * (float)scu;
                float xs = s_xsum[lane];
                acc_g = fmaf(-dming * (float)mg, xs, acc_g);
                acc_u = fmaf(-dminu * (float)mu, xs, acc_u);
                hbg = wg_aligned4 ? *(const u32*)(blkg + 16u + lane * 4u) : load_u32_inbounds(blkg + 16u + lane * 4u);
                hbu = wu_aligned4 ? *(const u32*)(blku + 16u + lane * 4u) : load_u32_inbounds(blku + 16u + lane * 4u);
            }
            float dscg0 = __shfl_sync(0xffffffffu, dscg_l, chunk * 2u);
            float dscg1 = __shfl_sync(0xffffffffu, dscg_l, chunk * 2u + 1u);
            float dscu0 = __shfl_sync(0xffffffffu, dscu_l, chunk * 2u);
            float dscu1 = __shfl_sync(0xffffffffu, dscu_l, chunk * 2u + 1u);
            hbg = __shfl_sync(0xffffffffu, hbg, in_chunk);
            hbu = __shfl_sync(0xffffffffu, hbu, in_chunk);

            u32 q4g = wg_aligned4 ? *(const u32*)(blkg + 48u + lane * 4u) : load_u32_inbounds(blkg + 48u + lane * 4u);
            u32 q4u = wu_aligned4 ? *(const u32*)(blku + 48u + lane * 4u) : load_u32_inbounds(blku + 48u + lane * 4u);

            int4 qxl = s_qxi[q_lo];
            int4 qxh = s_qxi[q_hi];

            u32 qlg = (q4g & 0x0f0f0f0fu) | (((hbg >> sh_lo) & 0x01010101u) << 4);
            u32 qhg = ((q4g >> 4) & 0x0f0f0f0fu) | (((hbg >> (sh_lo + 1u)) & 0x01010101u) << 4);
            acc_g = fmaf(dscg0, dot_dp4a_u32_q8x3_sm89(qlg, qxl), acc_g);
            acc_g = fmaf(dscg1, dot_dp4a_u32_q8x3_sm89(qhg, qxh), acc_g);

            u32 qlu = (q4u & 0x0f0f0f0fu) | (((hbu >> sh_lo) & 0x01010101u) << 4);
            u32 qhu = ((q4u >> 4) & 0x0f0f0f0fu) | (((hbu >> (sh_lo + 1u)) & 0x01010101u) << 4);
            acc_u = fmaf(dscu0, dot_dp4a_u32_q8x3_sm89(qlu, qxl), acc_u);
            acc_u = fmaf(dscu1, dot_dp4a_u32_q8x3_sm89(qhu, qxh), acc_u);
        }
        __syncthreads();
    }

    if (row_valid) {
        float g = warp_reduce_sum(acc_g);
        float u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            float silu = g / (1.0f + expf(-g));
            out[row] = f32_to_bf16(silu * u);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_q5_k(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    __shared__ int4 s_qxi[64];
    __shared__ float s_xsum[8];
    if (x_dtype == 0u) {
        sm89_gemv_gate_up_swiglu_q5_k_t<0>(x, w_gate, w_up, out, n, k, s_qxi, s_xsum);
    } else if (x_dtype == 1u) {
        sm89_gemv_gate_up_swiglu_q5_k_t<1>(x, w_gate, w_up, out, n, k, s_qxi, s_xsum);
    } else if (x_dtype == 2u) {
        sm89_gemv_gate_up_swiglu_q5_k_t<2>(x, w_gate, w_up, out, n, k, s_qxi, s_xsum);
    } else {
        sm89_gemv_gate_up_swiglu_q5_k_t<3>(x, w_gate, w_up, out, n, k, s_qxi, s_xsum);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_dequant_q5_k_to_bf16(
    const u8* __restrict__ w,
    u16* __restrict__ dst,
    u32 row_start,
    u32 num_rows,
    u32 k,
    u32 dst_f16
) {
    u64 total = (u64)num_rows * (u64)k;
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx >= total) return;

    u32 r_local = (u32)(idx / (u64)k);
    u32 col = (u32)(idx - (u64)r_local * (u64)k);
    u32 n_sb = k >> 8;
    u32 sb = col >> 8;
    u32 in_sb = col & 255u;
    u32 chunk = in_sb >> 6;
    u32 in_chunk = in_sb & 63u;
    u32 hi = in_chunk >> 5;
    u32 l = in_chunk & 31u;

    const u8* blk = w + (((u64)(row_start + r_local) * (u64)n_sb) + (u64)sb) * 176ull;
    float d = f16_to_f32(load_u16_unaligned(blk));
    float dmin = f16_to_f32(load_u16_unaligned(blk + 2));
    u32 sc = 0u, m = 0u;
    get_scale_min_k4_sm89(chunk * 2u + hi, blk + 4, sc, m);
    u8 hb = blk[16u + l];
    u8 qb = blk[48u + chunk * 32u + l];
    u32 low4 = hi ? (u32)(qb >> 4) : (u32)(qb & 0x0fu);
    u32 high1 = (((u32)hb >> (chunk * 2u + hi)) & 1u) << 4;
    float val = fmaf(d * (float)sc, (float)(low4 | high1), -(dmin * (float)m));
    dst[idx] = dst_f16 ? f32_to_f16(val) : f32_to_bf16(val);
}

__device__ __forceinline__ u32 load_u32_align2_sm89(const u8* p, bool aligned2) {
    if (aligned2) {
        return (u32)(*(const u16*)p) | ((u32)(*(const u16*)(p + 2u)) << 16);
    }
    return load_u32_inbounds(p);
}

__device__ __forceinline__ void unpack_q6_k_quads_sm89(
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

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_q6_k_t(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 y_dtype,
    int4 (*s_qxi)[64]
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    bool row_valid = (row < n);

    u32 n_sb = k >> 8;
    const u8* w_row = row_valid ? (w + (u64)row * (u64)n_sb * 210ull) : w;
    bool w_aligned2 = (((u64)w) & 1ull) == 0ull;
    u64 x_row_bytes = (u64)k * act_dtype_bytes_sm89<X_DTYPE>();

    u32 half = lane >> 4;
    u32 sub_half = (lane >> 3) & 1u;
    u32 in_sub = lane & 7u;
    u32 l4 = in_sub << 2;
    u32 is = in_sub >> 2;
    u32 sc_idx0 = half * 8u + sub_half * 2u + is;
    u32 q_idx0 = half * 32u + sub_half * 8u + in_sub;
    u32 q_idx1 = q_idx0 + 16u;

    float acc[8];
#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 k0 = sb << 8;
        for (u32 mi = 0u; mi < m; ++mi) {
            const void* xm = (const void*)((const u8*)x + (u64)mi * x_row_bytes);
            stage_q8x3_row_128_sm89<X_DTYPE, false>(
                xm, k0, k, act_row_pair_aligned_sm89<X_DTYPE>(xm),
                s_qxi[mi], nullptr
            );
        }
        __syncthreads();

        if (row_valid) {
            const u8* blk = w_row + (u64)sb * 210ull;
            float d = 0.0f;
            if (lane == 0u) {
                u16 d_bits = w_aligned2 ? *(const u16*)(blk + 208u) : load_u16_unaligned(blk + 208u);
                d = f16_to_f32(d_bits);
            }
            d = __shfl_sync(0xffffffffu, d, 0);

            float dsc_lane = (lane < 16u) ? (d * (float)(((const i8*)(blk + 192u))[lane])) : 0.0f;
            float dsc0 = __shfl_sync(0xffffffffu, dsc_lane, sc_idx0);
            float dsc1 = __shfl_sync(0xffffffffu, dsc_lane, sc_idx0 + 4u);

            u32 ql4 = load_u32_align2_sm89(blk + lane * 4u, w_aligned2);
            u32 qh4 = (sub_half == 0u)
                ? load_u32_align2_sm89(blk + 128u + half * 32u + l4, w_aligned2)
                : 0u;
            qh4 = __shfl_sync(0xffffffffu, qh4, lane & 23u);

            i32 s8_0, s8_1;
            unpack_q6_k_quads_sm89(ql4, qh4, sub_half, s8_0, s8_1);

            if (m == 1u) {
                acc[0] = fmaf(dsc0, dot_dp4a_s32_q8x3_sm89(s8_0, s_qxi[0][q_idx0]), acc[0]);
                acc[0] = fmaf(dsc1, dot_dp4a_s32_q8x3_sm89(s8_1, s_qxi[0][q_idx1]), acc[0]);
            } else {
#pragma unroll
                for (u32 mi = 0u; mi < 8u; ++mi) {
                    if (mi < m) {
                        acc[mi] = fmaf(dsc0, dot_dp4a_s32_q8x3_sm89(s8_0, s_qxi[mi][q_idx0]), acc[mi]);
                        acc[mi] = fmaf(dsc1, dot_dp4a_s32_q8x3_sm89(s8_1, s_qxi[mi][q_idx1]), acc[mi]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float sum = warp_reduce_sum(acc[mi]);
                if (lane == 0u) {
                    write_out_elem(y, (u64)mi * n + row, sum, y_dtype, 1.0f);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_q6_k(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 y_dtype
) {
    __shared__ int4 s_qxi[8][64];
    if (x_dtype == 0u) {
        sm89_gemv_q6_k_t<0>(x, w, y, m, n, k, y_dtype, s_qxi);
    } else if (x_dtype == 1u) {
        sm89_gemv_q6_k_t<1>(x, w, y, m, n, k, y_dtype, s_qxi);
    } else if (x_dtype == 2u) {
        sm89_gemv_q6_k_t<2>(x, w, y, m, n, k, y_dtype, s_qxi);
    } else {
        sm89_gemv_q6_k_t<3>(x, w, y, m, n, k, y_dtype, s_qxi);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_gate_up_swiglu_q6_k_t(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    int4* s_qxi
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    bool row_valid = (row < n);

    u32 n_sb = k >> 8;
    u64 row_bytes = (u64)n_sb * 210ull;
    const u8* wg_row = row_valid ? (w_gate + (u64)row * row_bytes) : w_gate;
    const u8* wu_row = row_valid ? (w_up + (u64)row * row_bytes) : w_up;
    bool wg_aligned2 = (((u64)w_gate) & 1ull) == 0ull;
    bool wu_aligned2 = (((u64)w_up) & 1ull) == 0ull;
    bool x_pair_al = act_row_pair_aligned_sm89<X_DTYPE>(x);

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
        stage_q8x3_row_128_sm89<X_DTYPE, false>(x, sb << 8, k, x_pair_al, s_qxi, nullptr);
        __syncthreads();

        if (row_valid) {
            u64 off = (u64)sb * 210ull;
            const u8* blkg = wg_row + off;
            const u8* blku = wu_row + off;
            u32 d_pair = 0u;
            if (lane == 0u) {
                u16 dg_b = wg_aligned2 ? *(const u16*)(blkg + 208u) : load_u16_unaligned(blkg + 208u);
                u16 du_b = wu_aligned2 ? *(const u16*)(blku + 208u) : load_u16_unaligned(blku + 208u);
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

            u32 qlg = load_u32_align2_sm89(blkg + lane * 4u, wg_aligned2);
            u32 qhg = (sub_half == 0u) ? load_u32_align2_sm89(blkg + 128u + half * 32u + l4, wg_aligned2) : 0u;
            qhg = __shfl_sync(0xffffffffu, qhg, lane & 23u);

            u32 qlu = load_u32_align2_sm89(blku + lane * 4u, wu_aligned2);
            u32 qhu = (sub_half == 0u) ? load_u32_align2_sm89(blku + 128u + half * 32u + l4, wu_aligned2) : 0u;
            qhu = __shfl_sync(0xffffffffu, qhu, lane & 23u);

            i32 s8g0, s8g1, s8u0, s8u1;
            unpack_q6_k_quads_sm89(qlg, qhg, sub_half, s8g0, s8g1);
            unpack_q6_k_quads_sm89(qlu, qhu, sub_half, s8u0, s8u1);

            int4 qx0 = s_qxi[q_idx0];
            int4 qx1 = s_qxi[q_idx1];

            acc_g = fmaf(dscg0, dot_dp4a_s32_q8x3_sm89(s8g0, qx0), acc_g);
            acc_g = fmaf(dscg1, dot_dp4a_s32_q8x3_sm89(s8g1, qx1), acc_g);
            acc_u = fmaf(dscu0, dot_dp4a_s32_q8x3_sm89(s8u0, qx0), acc_u);
            acc_u = fmaf(dscu1, dot_dp4a_s32_q8x3_sm89(s8u1, qx1), acc_u);
        }
        __syncthreads();
    }

    if (row_valid) {
        float g = warp_reduce_sum(acc_g);
        float u = warp_reduce_sum(acc_u);
        if (lane == 0u) {
            float silu = g / (1.0f + expf(-g));
            out[row] = f32_to_bf16(silu * u);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_q6_k(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    __shared__ int4 s_qxi[64];
    if (x_dtype == 0u) {
        sm89_gemv_gate_up_swiglu_q6_k_t<0>(x, w_gate, w_up, out, n, k, s_qxi);
    } else if (x_dtype == 1u) {
        sm89_gemv_gate_up_swiglu_q6_k_t<1>(x, w_gate, w_up, out, n, k, s_qxi);
    } else if (x_dtype == 2u) {
        sm89_gemv_gate_up_swiglu_q6_k_t<2>(x, w_gate, w_up, out, n, k, s_qxi);
    } else {
        sm89_gemv_gate_up_swiglu_q6_k_t<3>(x, w_gate, w_up, out, n, k, s_qxi);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_dequant_q6_k_to_bf16(
    const u8* __restrict__ w,
    u16* __restrict__ dst,
    u32 row_start,
    u32 num_rows,
    u32 k,
    u32 dst_f16
) {
    u64 total = (u64)num_rows * (u64)k;
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx >= total) return;

    u32 r_local = (u32)(idx / (u64)k);
    u32 col = (u32)(idx - (u64)r_local * (u64)k);
    u32 n_sb = k >> 8;
    u32 sb = col >> 8;
    u32 in_sb = col & 255u;
    u32 half = in_sb >> 7;
    u32 in_half = in_sb & 127u;
    u32 quarter = in_half >> 5;
    u32 l = in_half & 31u;
    u32 is = l >> 4;

    const u8* blk = w + (((u64)(row_start + r_local) * (u64)n_sb) + (u64)sb) * 210ull;
    float d = f16_to_f32(load_u16_unaligned(blk + 208));
    const u8* ql_h = blk + half * 64u;
    const u8* qh_h = blk + 128u + half * 32u;
    const i8* sc_h = (const i8*)(blk + 192u + half * 8u);

    u8 qlb = ql_h[(quarter & 1u) * 32u + l];
    u32 low4 = (quarter >= 2u) ? (u32)(qlb >> 4) : (u32)(qlb & 0x0fu);
    u32 high2 = (((u32)qh_h[l] >> (quarter * 2u)) & 3u) << 4;
    i32 q = (i32)(low4 | high2) - 32;
    float val = d * (float)sc_h[is + quarter * 2u] * (float)q;
    dst[idx] = dst_f16 ? f32_to_f16(val) : f32_to_bf16(val);
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_mxfp4_t(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 y_dtype
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_blocks = k >> 5;
    const u8* w_row = w + (u64)row * (u64)n_blocks * 17ull;
    u64 x_row_bytes = (u64)k * act_dtype_bytes_sm89<X_DTYPE>();
    u32 sub = lane >> 2;
    u32 in_sub = lane & 3u;

    if (m == 1u) {
        bool x_al = act_row_quad_aligned_sm89<X_DTYPE>(x);
        float acc0 = 0.0f;
        for (u32 b_base = 0u; b_base < n_blocks; b_base += 8u) {
            u32 b = b_base + sub;
            bool valid = (b < n_blocks);
            const u8* blk = w_row + (u64)b * 17ull;
            float sc = (valid && in_sub == 0u) ? ue8m0_to_f32(blk[0]) : 0.0f;
            sc = __shfl_sync(0xffffffffu, sc, lane & 28u);
            if (valid) {
                u32 p4 = load_u32_inbounds(blk + 1u + in_sub * 4u);
                float l0, h0, l1, h1, l2, h2, l3, h3;
                e2m1x8_unpack_sm89(p4, l0, h0, l1, h1, l2, h2, l3, h3);
                u32 c_lo = (b << 5) + (in_sub << 2);
                float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
                read_act_quad_t<X_DTYPE>(x, c_lo, x_al, xl0, xl1, xl2, xl3);
                read_act_quad_t<X_DTYPE>(x, c_lo + 16u, x_al, xh0, xh1, xh2, xh3);
                float dot8 = fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                    fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3)))))));
                acc0 = fmaf(sc, dot8, acc0);
            }
        }
        float sum = warp_reduce_sum(acc0);
        if (lane == 0u) {
            write_out_elem(y, row, sum, y_dtype, 1.0f);
        }
        return;
    }

    float acc[8];
#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    for (u32 b_base = 0u; b_base < n_blocks; b_base += 8u) {
        u32 b = b_base + sub;
        bool valid = (b < n_blocks);
        const u8* blk = w_row + (u64)b * 17ull;
        float sc = (valid && in_sub == 0u) ? ue8m0_to_f32(blk[0]) : 0.0f;
        sc = __shfl_sync(0xffffffffu, sc, lane & 28u);
        if (valid) {
            u32 p4 = load_u32_inbounds(blk + 1u + in_sub * 4u);
            float l0, h0, l1, h1, l2, h2, l3, h3;
            e2m1x8_unpack_sm89(p4, l0, h0, l1, h1, l2, h2, l3, h3);
            u32 c_lo = (b << 5) + (in_sub << 2);
#pragma unroll
            for (u32 mi = 0u; mi < 8u; ++mi) {
                if (mi < m) {
                    const void* xm = (const void*)((const u8*)x + (u64)mi * x_row_bytes);
                    bool xm_al = act_row_quad_aligned_sm89<X_DTYPE>(xm);
                    float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
                    read_act_quad_t<X_DTYPE>(xm, c_lo, xm_al, xl0, xl1, xl2, xl3);
                    read_act_quad_t<X_DTYPE>(xm, c_lo + 16u, xm_al, xh0, xh1, xh2, xh3);
                    float dot8 = fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                        fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3)))))));
                    acc[mi] = fmaf(sc, dot8, acc[mi]);
                }
            }
        }
    }

#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) {
        if (mi < m) {
            float sum = warp_reduce_sum(acc[mi]);
            if (lane == 0u) {
                write_out_elem(y, (u64)mi * n + row, sum, y_dtype, 1.0f);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_mxfp4(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 y_dtype
) {
    if (x_dtype == 0u) {
        sm89_gemv_mxfp4_t<0>(x, w, y, m, n, k, y_dtype);
    } else if (x_dtype == 1u) {
        sm89_gemv_mxfp4_t<1>(x, w, y, m, n, k, y_dtype);
    } else if (x_dtype == 2u) {
        sm89_gemv_mxfp4_t<2>(x, w, y, m, n, k, y_dtype);
    } else {
        sm89_gemv_mxfp4_t<3>(x, w, y, m, n, k, y_dtype);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_gate_up_swiglu_mxfp4_t(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_blocks = k >> 5;
    u64 row_bytes = (u64)n_blocks * 17ull;
    const u8* wg_row = w_gate + (u64)row * row_bytes;
    const u8* wu_row = w_up + (u64)row * row_bytes;
    u32 sub = lane >> 2;
    u32 in_sub = lane & 3u;
    bool x_al = act_row_quad_aligned_sm89<X_DTYPE>(x);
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
            read_act_quad_t<X_DTYPE>(x, c_lo, x_al, xl0, xl1, xl2, xl3);
            read_act_quad_t<X_DTYPE>(x, c_lo + 16u, x_al, xh0, xh1, xh2, xh3);

            u32 pg = load_u32_inbounds(wg_row + off + 1u + in_sub * 4u);
            float l0, h0, l1, h1, l2, h2, l3, h3;
            e2m1x8_unpack_sm89(pg, l0, h0, l1, h1, l2, h2, l3, h3);
            acc_g = fmaf(sc_g, fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3))))))), acc_g);

            u32 pu = load_u32_inbounds(wu_row + off + 1u + in_sub * 4u);
            e2m1x8_unpack_sm89(pu, l0, h0, l1, h1, l2, h2, l3, h3);
            acc_u = fmaf(sc_u, fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3))))))), acc_u);
        }
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = g / (1.0f + expf(-g));
        out[row] = f32_to_bf16(silu * u);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_mxfp4(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    if (x_dtype == 0u) {
        sm89_gemv_gate_up_swiglu_mxfp4_t<0>(x, w_gate, w_up, out, n, k);
    } else if (x_dtype == 1u) {
        sm89_gemv_gate_up_swiglu_mxfp4_t<1>(x, w_gate, w_up, out, n, k);
    } else if (x_dtype == 2u) {
        sm89_gemv_gate_up_swiglu_mxfp4_t<2>(x, w_gate, w_up, out, n, k);
    } else {
        sm89_gemv_gate_up_swiglu_mxfp4_t<3>(x, w_gate, w_up, out, n, k);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_dequant_mxfp4_to_bf16(
    const u8* __restrict__ w,
    u16* __restrict__ dst,
    u32 row_start,
    u32 num_rows,
    u32 k,
    u32 dst_f16
) {
    u64 total = (u64)num_rows * (u64)k;
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx >= total) return;

    u32 r_local = (u32)(idx / (u64)k);
    u32 col = (u32)(idx - (u64)r_local * (u64)k);
    u32 n_blocks = k >> 5;
    u32 b = col >> 5;
    u32 l = col & 31u;
    const u8* blk = w + (((u64)(row_start + r_local) * (u64)n_blocks) + (u64)b) * 17ull;
    float sc = ue8m0_to_f32(blk[0]);
    u8 packed = blk[1u + (l & 15u)];
    u32 nib = (l < 16u) ? (u32)(packed & 0x0fu) : (u32)(packed >> 4);
    float val = sc * e2m1_to_f32_sm89(nib);
    dst[idx] = dst_f16 ? f32_to_f16(val) : f32_to_bf16(val);
}

__device__ __forceinline__ float decode_nvfp4_elem(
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
    return (ue4m3_to_f32_sm89(sb) * w_scale) * e2m1_to_f32_sm89(nib);
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_nvfp4_t(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 y_dtype,
    u32 ggml_interleaved,
    float w_scale
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u64 row_bytes = (u64)(k >> 4) * 9ull;
    const u8* w_row = w + (u64)row * row_bytes;
    u64 x_row_bytes = (u64)k * act_dtype_bytes_sm89<X_DTYPE>();

    float acc[8];
#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) acc[mi] = 0.0f;

    if (ggml_interleaved) {
        bool w_aligned4 = (((u64)w_row) & 3ull) == 0ull;
        u32 n_c64 = k >> 6;
        u32 grp = lane >> 3;
        u32 in_c64 = lane & 7u;
        u32 s = in_c64 >> 1;
        u32 half = in_c64 & 1u;

        for (u32 c64_base = 0u; c64_base < n_c64; c64_base += 4u) {
            u32 c64 = c64_base + grp;
            bool valid = (c64 < n_c64);
            const u8* blk64 = w_row + (u64)c64 * 36ull;
            u32 sb4 = 0u;
            if (valid && in_c64 == 0u) {
                sb4 = w_aligned4 ? *(const u32*)blk64 : load_u32_inbounds(blk64);
            }
            sb4 = __shfl_sync(0xffffffffu, sb4, lane & 24u);

            if (valid) {
                u8 sb = (u8)((sb4 >> (s * 8u)) & 0xffu);
                float sc = ue4m3_to_f32_sm89(sb) * w_scale;
                const u8* pp = blk64 + 4u + in_c64 * 4u;
                u32 p4 = w_aligned4 ? *(const u32*)pp : load_u32_inbounds(pp);
                float l0, h0, l1, h1, l2, h2, l3, h3;
                e2m1x8_unpack_sm89(p4, l0, h0, l1, h1, l2, h2, l3, h3);
                u32 c_lo = (c64 << 6) + (s << 4) + (half << 2);
                if (m == 1u) {
                    bool x_al = act_row_quad_aligned_sm89<X_DTYPE>(x);
                    float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
                    read_act_quad_t<X_DTYPE>(x, c_lo, x_al, xl0, xl1, xl2, xl3);
                    read_act_quad_t<X_DTYPE>(x, c_lo + 8u, x_al, xh0, xh1, xh2, xh3);
                    float dot8 = fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                        fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3)))))));
                    acc[0] = fmaf(sc, dot8, acc[0]);
                } else {
#pragma unroll
                    for (u32 mi = 0u; mi < 8u; ++mi) {
                        if (mi < m) {
                            const void* xm = (const void*)((const u8*)x + (u64)mi * x_row_bytes);
                            bool xm_al = act_row_quad_aligned_sm89<X_DTYPE>(xm);
                            float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
                            read_act_quad_t<X_DTYPE>(xm, c_lo, xm_al, xl0, xl1, xl2, xl3);
                            read_act_quad_t<X_DTYPE>(xm, c_lo + 8u, xm_al, xh0, xh1, xh2, xh3);
                            float dot8 = fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                                fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3)))))));
                            acc[mi] = fmaf(sc, dot8, acc[mi]);
                        }
                    }
                }
            }
        }
    } else {
        u32 n_g16 = k >> 4;
        u32 pair_id = lane >> 1;
        u32 half = lane & 1u;

        for (u32 g16_base = 0u; g16_base < n_g16; g16_base += 16u) {
            u32 g16 = g16_base + pair_id;
            bool valid = (g16 < n_g16);
            const u8* blk16 = w_row + (u64)g16 * 9ull;
            float sc = (valid && half == 0u) ? (ue4m3_to_f32_sm89(blk16[0]) * w_scale) : 0.0f;
            sc = __shfl_sync(0xffffffffu, sc, lane & 30u);

            if (valid) {
                u32 p4 = load_u32_inbounds(blk16 + 1u + half * 4u);
                float e0, e1, e2, e3, e4, e5, e6, e7;
                e2m1x8_unpack_sm89(p4, e0, e1, e2, e3, e4, e5, e6, e7);
                u32 col = (g16 << 4) + (half << 3);
                if (m == 1u) {
                    bool x_al = act_row_quad_aligned_sm89<X_DTYPE>(x);
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    read_act_quad_t<X_DTYPE>(x, col, x_al, x0, x1, x2, x3);
                    read_act_quad_t<X_DTYPE>(x, col + 4u, x_al, x4, x5, x6, x7);
                    float dot8 = fmaf(e0, x0, fmaf(e1, x1, fmaf(e2, x2, fmaf(e3, x3,
                        fmaf(e4, x4, fmaf(e5, x5, fmaf(e6, x6, e7 * x7)))))));
                    acc[0] = fmaf(sc, dot8, acc[0]);
                } else {
#pragma unroll
                    for (u32 mi = 0u; mi < 8u; ++mi) {
                        if (mi < m) {
                            const void* xm = (const void*)((const u8*)x + (u64)mi * x_row_bytes);
                            bool xm_al = act_row_quad_aligned_sm89<X_DTYPE>(xm);
                            float x0, x1, x2, x3, x4, x5, x6, x7;
                            read_act_quad_t<X_DTYPE>(xm, col, xm_al, x0, x1, x2, x3);
                            read_act_quad_t<X_DTYPE>(xm, col + 4u, xm_al, x4, x5, x6, x7);
                            float dot8 = fmaf(e0, x0, fmaf(e1, x1, fmaf(e2, x2, fmaf(e3, x3,
                                fmaf(e4, x4, fmaf(e5, x5, fmaf(e6, x6, e7 * x7)))))));
                            acc[mi] = fmaf(sc, dot8, acc[mi]);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (u32 mi = 0u; mi < 8u; ++mi) {
        if (mi < m) {
            float sum = warp_reduce_sum(acc[mi]);
            if (lane == 0u) {
                write_out_elem(y, (u64)mi * n + row, sum, y_dtype, 1.0f);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_nvfp4(
    const void* __restrict__ x,
    const u8* __restrict__ w,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 y_dtype,
    u32 ggml_interleaved,
    float w_scale
) {
    if (x_dtype == 0u) {
        sm89_gemv_nvfp4_t<0>(x, w, y, m, n, k, y_dtype, ggml_interleaved, w_scale);
    } else if (x_dtype == 1u) {
        sm89_gemv_nvfp4_t<1>(x, w, y, m, n, k, y_dtype, ggml_interleaved, w_scale);
    } else if (x_dtype == 2u) {
        sm89_gemv_nvfp4_t<2>(x, w, y, m, n, k, y_dtype, ggml_interleaved, w_scale);
    } else {
        sm89_gemv_nvfp4_t<3>(x, w, y, m, n, k, y_dtype, ggml_interleaved, w_scale);
    }
}

template <int X_DTYPE>
__device__ __forceinline__ void sm89_gemv_gate_up_swiglu_nvfp4_t(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 ggml_interleaved,
    float w_scale
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u64 row_bytes = (u64)(k >> 4) * 9ull;
    const u8* wg_row = w_gate + (u64)row * row_bytes;
    const u8* wu_row = w_up + (u64)row * row_bytes;
    bool x_al = act_row_quad_aligned_sm89<X_DTYPE>(x);
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (ggml_interleaved) {
        bool wg_al4 = (((u64)wg_row) & 3ull) == 0ull;
        bool wu_al4 = (((u64)wu_row) & 3ull) == 0ull;
        u32 n_c64 = k >> 6;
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
                sbg4 = wg_al4 ? *(const u32*)(wg_row + off) : load_u32_inbounds(wg_row + off);
                sbu4 = wu_al4 ? *(const u32*)(wu_row + off) : load_u32_inbounds(wu_row + off);
            }
            sbg4 = __shfl_sync(0xffffffffu, sbg4, lane & 24u);
            sbu4 = __shfl_sync(0xffffffffu, sbu4, lane & 24u);

            if (valid) {
                u16 sb_pair = (u16)((sbg4 >> (s * 8u)) & 0xffu) | ((u16)(((sbu4 >> (s * 8u)) & 0xffu) << 8));
                float sc_g, sc_u;
                ue4m3x2_to_f32x2_sm89(sb_pair, sc_g, sc_u);
                sc_g *= w_scale;
                sc_u *= w_scale;

                u32 c_lo = (c64 << 6) + (s << 4) + (half << 2);
                float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
                read_act_quad_t<X_DTYPE>(x, c_lo, x_al, xl0, xl1, xl2, xl3);
                read_act_quad_t<X_DTYPE>(x, c_lo + 8u, x_al, xh0, xh1, xh2, xh3);

                const u8* ppg = wg_row + off + 4u + in_c64 * 4u;
                u32 pg = wg_al4 ? *(const u32*)ppg : load_u32_inbounds(ppg);
                float l0, h0, l1, h1, l2, h2, l3, h3;
                e2m1x8_unpack_sm89(pg, l0, h0, l1, h1, l2, h2, l3, h3);
                acc_g = fmaf(sc_g, fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                    fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3))))))), acc_g);

                const u8* ppu = wu_row + off + 4u + in_c64 * 4u;
                u32 pu = wu_al4 ? *(const u32*)ppu : load_u32_inbounds(ppu);
                e2m1x8_unpack_sm89(pu, l0, h0, l1, h1, l2, h2, l3, h3);
                acc_u = fmaf(sc_u, fmaf(l0, xl0, fmaf(l1, xl1, fmaf(l2, xl2, fmaf(l3, xl3,
                    fmaf(h0, xh0, fmaf(h1, xh1, fmaf(h2, xh2, h3 * xh3))))))), acc_u);
            }
        }
    } else {
        u32 n_g16 = k >> 4;
        u32 pair_id = lane >> 1;
        u32 half = lane & 1u;

        for (u32 g16_base = 0u; g16_base < n_g16; g16_base += 16u) {
            u32 g16 = g16_base + pair_id;
            bool valid = (g16 < n_g16);
            u64 off = (u64)g16 * 9ull;
            float sc_g = 0.0f, sc_u = 0.0f;
            if (valid && half == 0u) {
                u16 sb_pair = (u16)wg_row[off] | ((u16)wu_row[off] << 8);
                ue4m3x2_to_f32x2_sm89(sb_pair, sc_g, sc_u);
                sc_g *= w_scale;
                sc_u *= w_scale;
            }
            sc_g = __shfl_sync(0xffffffffu, sc_g, lane & 30u);
            sc_u = __shfl_sync(0xffffffffu, sc_u, lane & 30u);

            if (valid) {
                u32 col = (g16 << 4) + (half << 3);
                float x0, x1, x2, x3, x4, x5, x6, x7;
                read_act_quad_t<X_DTYPE>(x, col, x_al, x0, x1, x2, x3);
                read_act_quad_t<X_DTYPE>(x, col + 4u, x_al, x4, x5, x6, x7);

                u32 pg = load_u32_inbounds(wg_row + off + 1u + half * 4u);
                float e0, e1, e2, e3, e4, e5, e6, e7;
                e2m1x8_unpack_sm89(pg, e0, e1, e2, e3, e4, e5, e6, e7);
                acc_g = fmaf(sc_g, fmaf(e0, x0, fmaf(e1, x1, fmaf(e2, x2, fmaf(e3, x3,
                    fmaf(e4, x4, fmaf(e5, x5, fmaf(e6, x6, e7 * x7))))))), acc_g);

                u32 pu = load_u32_inbounds(wu_row + off + 1u + half * 4u);
                e2m1x8_unpack_sm89(pu, e0, e1, e2, e3, e4, e5, e6, e7);
                acc_u = fmaf(sc_u, fmaf(e0, x0, fmaf(e1, x1, fmaf(e2, x2, fmaf(e3, x3,
                    fmaf(e4, x4, fmaf(e5, x5, fmaf(e6, x6, e7 * x7))))))), acc_u);
            }
        }
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = g / (1.0f + expf(-g));
        out[row] = f32_to_bf16(silu * u);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_nvfp4(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype,
    u32 ggml_interleaved,
    float w_scale
) {
    if (x_dtype == 0u) {
        sm89_gemv_gate_up_swiglu_nvfp4_t<0>(x, w_gate, w_up, out, n, k, ggml_interleaved, w_scale);
    } else if (x_dtype == 1u) {
        sm89_gemv_gate_up_swiglu_nvfp4_t<1>(x, w_gate, w_up, out, n, k, ggml_interleaved, w_scale);
    } else if (x_dtype == 2u) {
        sm89_gemv_gate_up_swiglu_nvfp4_t<2>(x, w_gate, w_up, out, n, k, ggml_interleaved, w_scale);
    } else {
        sm89_gemv_gate_up_swiglu_nvfp4_t<3>(x, w_gate, w_up, out, n, k, ggml_interleaved, w_scale);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_dequant_nvfp4_to_bf16(
    const u8* __restrict__ w,
    u16* __restrict__ dst,
    u32 row_start,
    u32 num_rows,
    u32 k,
    u32 dst_f16,
    u32 ggml_interleaved,
    float w_scale
) {
    u64 total = (u64)num_rows * (u64)k;
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx >= total) return;

    u32 r_local = (u32)(idx / (u64)k);
    u32 col = (u32)(idx - (u64)r_local * (u64)k);
    u64 row_bytes = (u64)(k >> 4) * 9ull;
    const u8* w_row = w + (u64)(row_start + r_local) * row_bytes;
    float val = decode_nvfp4_elem(w_row, col, ggml_interleaved, w_scale);
    dst[idx] = dst_f16 ? f32_to_f16(val) : f32_to_bf16(val);
}

extern "C" __global__ __launch_bounds__(256) void sm89_rmsnorm_f32_bf16(
    const void* __restrict__ x,
    const void* __restrict__ weight,
    u16* __restrict__ out,
    u32 rows,
    u32 hidden_size,
    u32 x_is_bf16,
    u32 w_is_bf16,
    float eps
) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];

    float sq = 0.0f;
    u64 row_off = (u64)row * hidden_size;
    for (u32 i = tid; i < hidden_size; i += 256u) {
        float xv = x_is_bf16
            ? bf16_to_f32(((const u16*)x)[row_off + i])
            : ((const float*)x)[row_off + i];
        sq = fmaf(xv, xv, sq);
    }
    sq = block_reduce_sum_256(sq, s_warp);
    float inv_rms = rsqrtf(sq / (float)hidden_size + eps);

    u16* out_row = out + row_off;
    for (u32 i = tid; i < hidden_size; i += 256u) {
        float xv = x_is_bf16
            ? bf16_to_f32(((const u16*)x)[row_off + i])
            : ((const float*)x)[row_off + i];
        float wv = w_is_bf16
            ? bf16_to_f32(((const u16*)weight)[i])
            : ((const float*)weight)[i];
        out_row[i] = f32_to_bf16((xv * inv_rms) * wv);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_add_rmsnorm_bf16(
    u16* __restrict__ residual_out,
    const u16* __restrict__ residual_in,
    const u16* __restrict__ delta,
    const void* __restrict__ weight,
    u16* __restrict__ norm_out,
    u32 rows,
    u32 hidden_size,
    u32 w_is_bf16,
    float eps
) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    __shared__ u16 s_x[8192];

    float sq = 0.0f;
    u64 row_off = (u64)row * hidden_size;
    const u16* rin = residual_in + row_off;
    const u16* dlt = delta + row_off;
    u16* rout = residual_out + row_off;
    bool use_smem = (hidden_size <= 8192u);

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float r_sum = bf16_to_f32(rin[i]) + bf16_to_f32(dlt[i]);
        u16 rb = f32_to_bf16(r_sum);
        rout[i] = rb;
        if (use_smem) {
            s_x[i] = rb;
        }
        float xv = bf16_to_f32(rb);
        sq = fmaf(xv, xv, sq);
    }
    sq = block_reduce_sum_256(sq, s_warp);
    float inv_rms = rsqrtf(sq / (float)hidden_size + eps);

    u16* out_row = norm_out + row_off;
    for (u32 i = tid; i < hidden_size; i += 256u) {
        u16 rb = use_smem ? s_x[i] : rout[i];
        float xv = bf16_to_f32(rb);
        float wv = w_is_bf16
            ? bf16_to_f32(((const u16*)weight)[i])
            : ((const float*)weight)[i];
        out_row[i] = f32_to_bf16((xv * inv_rms) * wv);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_rmsnorm_per_head_bf16(
    u16* __restrict__ x,
    const void* __restrict__ weight,
    u32 num_tokens,
    u32 num_heads,
    u32 head_dim,
    u32 w_is_bf16,
    float eps
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u64 item = (u64)blockIdx.x * 4ull + (u64)warp_id;
    u64 total_items = (u64)num_tokens * (u64)num_heads;
    if (item >= total_items) return;

    u16* vec = x + item * (u64)head_dim;
    float sq = 0.0f;
    for (u32 d = lane; d < head_dim; d += 32u) {
        float v = bf16_to_f32(vec[d]);
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    float inv_rms = rsqrtf(sq / (float)head_dim + eps);

    for (u32 d = lane; d < head_dim; d += 32u) {
        float v = bf16_to_f32(vec[d]);
        float wv = w_is_bf16
            ? bf16_to_f32(((const u16*)weight)[d])
            : ((const float*)weight)[d];
        vec[d] = f32_to_bf16((v * inv_rms) * wv);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_rope_bf16(
    u16* __restrict__ q,
    u16* __restrict__ k,
    const i32* __restrict__ positions,
    const u32* __restrict__ step_meta,
    u32 num_tokens,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 rotary_dim,
    i32 pos_offset,
    float rope_theta,
    u32 interleaved
) {
    u32 tok = blockIdx.x;
    u32 h = blockIdx.y;
    if (tok >= num_tokens) return;

    u16* vec = 0;
    if (h < num_q_heads) {
        vec = q + ((u64)tok * num_q_heads + h) * head_dim;
    } else if (k && (h - num_q_heads) < num_kv_heads) {
        u32 kh = h - num_q_heads;
        vec = k + ((u64)tok * num_kv_heads + kh) * head_dim;
    } else {
        return;
    }

    i32 base_pos = step_meta ? (i32)step_meta[1] : pos_offset;
    i32 pos = positions ? positions[tok] : (base_pos + (i32)tok);
    u32 half = rotary_dim >> 1;
    for (u32 pair = threadIdx.x; pair < half; pair += blockDim.x) {
        u32 idx0 = interleaved ? (2u * pair) : pair;
        u32 idx1 = interleaved ? (2u * pair + 1u) : (pair + half);
        float s_val = 0.0f;
        float c_val = 1.0f;
        rope_sincos(pos, pair, rotary_dim, rope_theta, s_val, c_val);
        float x0 = bf16_to_f32(vec[idx0]);
        float x1 = bf16_to_f32(vec[idx1]);
        float y0 = 0.0f;
        float y1 = 0.0f;
        rope_rotate_pair(x0, x1, s_val, c_val, y0, y1);
        vec[idx0] = f32_to_bf16(y0);
        vec[idx1] = f32_to_bf16(y1);
    }
}

template <bool IS_FP8_KV>
__device__ __forceinline__ void sm89_qk_norm_rope_kv_append_impl(
    u16* __restrict__ q_io,
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    const u16* __restrict__ q_bias,
    const u16* __restrict__ k_bias,
    const u16* __restrict__ v_bias,
    const void* __restrict__ q_norm,
    const void* __restrict__ k_norm,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    const u32* __restrict__ step_meta,
    u32 num_tokens,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 rotary_dim,
    u32 page_size,
    u32 start_pos,
    u32 norm_w_is_bf16,
    u32 interleaved,
    float eps,
    float rope_theta,
    float k_inv_scale,
    float v_inv_scale
) {
    u32 tok = blockIdx.x;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 head_idx = blockIdx.y * 4u + warp_id;
    u32 total_heads = num_q_heads + 2u * num_kv_heads;
    if (tok >= num_tokens || head_idx >= total_heads || head_dim > 256u) return;

    u32 base_pos = step_meta ? step_meta[1] : start_pos;
    u32 pos_u = base_pos + tok;

    if (head_idx >= num_q_heads + num_kv_heads) {
        u32 vh = head_idx - (num_q_heads + num_kv_heads);
        u64 src_base = ((u64)tok * num_kv_heads + vh) * head_dim;
        u64 dst_base;
        if (block_table && page_size > 0u) {
            u32 page_id = block_table[pos_u / page_size];
            u32 page_off = pos_u % page_size;
            dst_base = (((u64)page_id * num_kv_heads + vh) * page_size + page_off) * head_dim;
        } else {
            dst_base = ((u64)pos_u * num_kv_heads + vh) * head_dim;
        }
        u32 bias_off = vh * head_dim;
        for (u32 d = lane; d < head_dim; d += 32u) {
            float val = bf16_to_f32(v_in[src_base + d]);
            if (v_bias) {
                val = bf16_to_f32(f32_to_bf16(val + bf16_to_f32(v_bias[bias_off + d])));
            }
            if constexpr (IS_FP8_KV) {
                ((u8*)v_cache)[dst_base + d] = f32_to_fp8_e4m3(val * v_inv_scale);
            } else {
                ((u16*)v_cache)[dst_base + d] = f32_to_bf16(val);
            }
        }
        return;
    }

    __shared__ float s_head[4][256];
    float* sh = s_head[warp_id];
    bool is_k = (head_idx >= num_q_heads);
    u32 h_local = is_k ? (head_idx - num_q_heads) : head_idx;
    u32 n_heads = is_k ? num_kv_heads : num_q_heads;
    const u16* src_vec = (is_k ? k_in : q_io) + ((u64)tok * n_heads + h_local) * head_dim;
    const u16* bias = is_k ? k_bias : q_bias;
    const void* norm_w = is_k ? k_norm : q_norm;

    float sq = 0.0f;
    u32 bias_off = h_local * head_dim;
    for (u32 d = lane; d < head_dim; d += 32u) {
        float v = bf16_to_f32(src_vec[d]);
        if (bias) {
            v = bf16_to_f32(f32_to_bf16(v + bf16_to_f32(bias[bias_off + d])));
        }
        sh[d] = v;
        sq = fmaf(v, v, sq);
    }

    if (norm_w) {
        sq = warp_reduce_sum(sq);
        float inv_rms = rsqrtf(sq / (float)head_dim + eps);
        for (u32 d = lane; d < head_dim; d += 32u) {
            float wv = norm_w_is_bf16
                ? bf16_to_f32(((const u16*)norm_w)[d])
                : ((const float*)norm_w)[d];
            sh[d] = bf16_to_f32(f32_to_bf16((sh[d] * inv_rms) * wv));
        }
    }
    __syncwarp();

    i32 pos = (i32)pos_u;
    u32 half = rotary_dim >> 1;
    for (u32 pair = lane; pair < half; pair += 32u) {
        u32 idx0 = interleaved ? (2u * pair) : pair;
        u32 idx1 = interleaved ? (2u * pair + 1u) : (pair + half);
        float s_val = 0.0f;
        float c_val = 1.0f;
        rope_sincos(pos, pair, rotary_dim, rope_theta, s_val, c_val);
        float x0 = sh[idx0];
        float x1 = sh[idx1];
        float y0 = 0.0f;
        float y1 = 0.0f;
        rope_rotate_pair(x0, x1, s_val, c_val, y0, y1);
        sh[idx0] = bf16_to_f32(f32_to_bf16(y0));
        sh[idx1] = bf16_to_f32(f32_to_bf16(y1));
    }
    __syncwarp();

    if (!is_k) {
        u16* dst_q = q_io + ((u64)tok * num_q_heads + h_local) * head_dim;
        for (u32 d = lane; d < head_dim; d += 32u) {
            dst_q[d] = f32_to_bf16(sh[d]);
        }
    } else {
        u64 dst_base;
        if (block_table && page_size > 0u) {
            u32 page_id = block_table[pos_u / page_size];
            u32 page_off = pos_u % page_size;
            dst_base = (((u64)page_id * num_kv_heads + h_local) * page_size + page_off) * head_dim;
        } else {
            dst_base = ((u64)pos_u * num_kv_heads + h_local) * head_dim;
        }
        for (u32 d = lane; d < head_dim; d += 32u) {
            if constexpr (IS_FP8_KV) {
                ((u8*)k_cache)[dst_base + d] = f32_to_fp8_e4m3(sh[d] * k_inv_scale);
            } else {
                ((u16*)k_cache)[dst_base + d] = f32_to_bf16(sh[d]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_qk_norm_rope_kv_append_bf16(
    u16* __restrict__ q_io,
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    const u16* __restrict__ q_bias,
    const u16* __restrict__ k_bias,
    const u16* __restrict__ v_bias,
    const void* __restrict__ q_norm,
    const void* __restrict__ k_norm,
    u16* __restrict__ k_cache,
    u16* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    const u32* __restrict__ step_meta,
    u32 num_tokens,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 rotary_dim,
    u32 page_size,
    u32 start_pos,
    u32 norm_w_is_bf16,
    u32 interleaved,
    float eps,
    float rope_theta
) {
    sm89_qk_norm_rope_kv_append_impl<false>(
        q_io, k_in, v_in, q_bias, k_bias, v_bias, q_norm, k_norm,
        k_cache, v_cache, block_table, step_meta,
        num_tokens, num_q_heads, num_kv_heads, head_dim, rotary_dim,
        page_size, start_pos, norm_w_is_bf16, interleaved, eps, rope_theta,
        1.0f, 1.0f
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_qk_norm_rope_kv_append_fp8(
    u16* __restrict__ q_io,
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    const u16* __restrict__ q_bias,
    const u16* __restrict__ k_bias,
    const u16* __restrict__ v_bias,
    const void* __restrict__ q_norm,
    const void* __restrict__ k_norm,
    u8* __restrict__ k_cache,
    u8* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    const u32* __restrict__ step_meta,
    u32 num_tokens,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 rotary_dim,
    u32 page_size,
    u32 start_pos,
    u32 norm_w_is_bf16,
    u32 interleaved,
    float eps,
    float rope_theta,
    float k_inv_scale,
    float v_inv_scale
) {
    sm89_qk_norm_rope_kv_append_impl<true>(
        q_io, k_in, v_in, q_bias, k_bias, v_bias, q_norm, k_norm,
        k_cache, v_cache, block_table, step_meta,
        num_tokens, num_q_heads, num_kv_heads, head_dim, rotary_dim,
        page_size, start_pos, norm_w_is_bf16, interleaved, eps, rope_theta,
        k_inv_scale, v_inv_scale
    );
}

extern "C" __global__ __launch_bounds__(256) void sm89_swiglu_bf16(
    const u16* __restrict__ gate,
    const u16* __restrict__ up,
    u16* __restrict__ out,
    u32 n
) {
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx >= (u64)n) return;
    float g = bf16_to_f32(gate[idx]);
    float u = bf16_to_f32(up[idx]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = f32_to_bf16(silu * u);
}

extern "C" __global__ __launch_bounds__(256) void sm89_add_residual_bf16(
    u16* __restrict__ dst,
    const u16* __restrict__ a,
    const u16* __restrict__ b,
    float alpha,
    u32 n
) {
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx >= (u64)n) return;
    float va = bf16_to_f32(a[idx]);
    float vb = bf16_to_f32(b[idx]);
    dst[idx] = f32_to_bf16(fmaf(alpha, vb, va));
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_kv_append_bf16(
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    u16* __restrict__ k_cache,
    u16* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    const u32* __restrict__ step_meta,
    u32 num_tokens,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    u32 start_pos
) {
    u32 tok = blockIdx.x;
    u32 kh = blockIdx.y;
    if (tok >= num_tokens || kh >= num_kv_heads) return;
    u32 base_pos = step_meta ? step_meta[1] : start_pos;
    u32 pos = base_pos + tok;
    u64 src_base = ((u64)tok * num_kv_heads + kh) * head_dim;
    u64 dst_base;
    if (block_table && page_size > 0u) {
        u32 page_id = block_table[pos / page_size];
        u32 page_off = pos % page_size;
        dst_base = (((u64)page_id * num_kv_heads + kh) * page_size + page_off) * head_dim;
    } else {
        dst_base = ((u64)pos * num_kv_heads + kh) * head_dim;
    }
    for (u32 d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_cache[dst_base + d] = k_in[src_base + d];
        v_cache[dst_base + d] = v_in[src_base + d];
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_kv_append_fp8(
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    u8* __restrict__ k_cache,
    u8* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    const u32* __restrict__ step_meta,
    u32 num_tokens,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    u32 start_pos,
    float k_inv_scale,
    float v_inv_scale
) {
    u32 tok = blockIdx.x;
    u32 kh = blockIdx.y;
    if (tok >= num_tokens || kh >= num_kv_heads) return;
    u32 base_pos = step_meta ? step_meta[1] : start_pos;
    u32 pos = base_pos + tok;
    u64 src_base = ((u64)tok * num_kv_heads + kh) * head_dim;
    u64 dst_base;
    if (block_table && page_size > 0u) {
        u32 page_id = block_table[pos / page_size];
        u32 page_off = pos % page_size;
        dst_base = (((u64)page_id * num_kv_heads + kh) * page_size + page_off) * head_dim;
    } else {
        dst_base = ((u64)pos * num_kv_heads + kh) * head_dim;
    }
    for (u32 d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float kv = bf16_to_f32(k_in[src_base + d]) * k_inv_scale;
        float vv = bf16_to_f32(v_in[src_base + d]) * v_inv_scale;
        k_cache[dst_base + d] = f32_to_fp8_e4m3(kv);
        v_cache[dst_base + d] = f32_to_fp8_e4m3(vv);
    }
}

extern "C" __global__ __launch_bounds__(256) void sm89_embed_lookup_bf16(
    const u16* __restrict__ table,
    const u32* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    u32 col = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_size) return;
    u32 id = token_ids[tok];
    out[(u64)tok * hidden_size + col] =
        (id < vocab_size) ? table[(u64)id * hidden_size + col] : 0u;
}

extern "C" __global__ __launch_bounds__(256) void sm89_embed_lookup_f16(
    const u16* __restrict__ table,
    const u32* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    u32 col = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_size) return;
    u32 id = token_ids[tok];
    u16 res = 0u;
    if (id < vocab_size) {
        res = f32_to_bf16(f16_to_f32(table[(u64)id * hidden_size + col]));
    }
    out[(u64)tok * hidden_size + col] = res;
}

extern "C" __global__ __launch_bounds__(256) void sm89_embed_lookup_q8_0(
    const u8* __restrict__ table,
    const u32* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    u32 col = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_size) return;
    u32 id = token_ids[tok];
    u16 res = 0u;
    if (id < vocab_size) {
        u32 n_blocks = hidden_size >> 5;
        u32 b = col >> 5;
        u32 l = col & 31u;
        const u8* blk = table + (((u64)id * (u64)n_blocks) + (u64)b) * 34ull;
        float d = f16_to_f32(load_u16_unaligned(blk));
        res = f32_to_bf16(d * (float)((i8)blk[2u + l]));
    }
    out[(u64)tok * hidden_size + col] = res;
}

extern "C" __global__ __launch_bounds__(256) void sm89_embed_lookup_q4_k(
    const u8* __restrict__ table,
    const u32* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    u32 col = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_size) return;
    u32 id = token_ids[tok];
    u16 res = 0u;
    if (id < vocab_size) {
        u32 n_sb = hidden_size >> 8;
        u32 sb = col >> 8;
        u32 in_sb = col & 255u;
        u32 chunk = in_sb >> 6;
        u32 in_chunk = in_sb & 63u;
        u32 hi = in_chunk >> 5;
        u32 l = in_chunk & 31u;
        const u8* blk = table + (((u64)id * (u64)n_sb) + (u64)sb) * 144ull;
        float d = f16_to_f32(load_u16_unaligned(blk));
        float dmin = f16_to_f32(load_u16_unaligned(blk + 2u));
        u32 sc = 0u, m = 0u;
        get_scale_min_k4_sm89(chunk * 2u + hi, blk + 4u, sc, m);
        u8 qb = blk[16u + chunk * 32u + l];
        u32 q = hi ? (u32)(qb >> 4) : (u32)(qb & 0x0fu);
        res = f32_to_bf16(fmaf(d * (float)sc, (float)q, -(dmin * (float)m)));
    }
    out[(u64)tok * hidden_size + col] = res;
}

extern "C" __global__ __launch_bounds__(256) void sm89_embed_lookup_q5_k(
    const u8* __restrict__ table,
    const u32* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    u32 col = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_size) return;
    u32 id = token_ids[tok];
    u16 res = 0u;
    if (id < vocab_size) {
        u32 n_sb = hidden_size >> 8;
        u32 sb = col >> 8;
        u32 in_sb = col & 255u;
        u32 chunk = in_sb >> 6;
        u32 in_chunk = in_sb & 63u;
        u32 hi = in_chunk >> 5;
        u32 l = in_chunk & 31u;
        const u8* blk = table + (((u64)id * (u64)n_sb) + (u64)sb) * 176ull;
        float d = f16_to_f32(load_u16_unaligned(blk));
        float dmin = f16_to_f32(load_u16_unaligned(blk + 2u));
        u32 sc = 0u, m = 0u;
        get_scale_min_k4_sm89(chunk * 2u + hi, blk + 4u, sc, m);
        u8 hb = blk[16u + l];
        u8 qb = blk[48u + chunk * 32u + l];
        u32 low4 = hi ? (u32)(qb >> 4) : (u32)(qb & 0x0fu);
        u32 high1 = (((u32)hb >> (chunk * 2u + hi)) & 1u) << 4;
        res = f32_to_bf16(fmaf(d * (float)sc, (float)(low4 | high1), -(dmin * (float)m)));
    }
    out[(u64)tok * hidden_size + col] = res;
}

extern "C" __global__ __launch_bounds__(256) void sm89_embed_lookup_q6_k(
    const u8* __restrict__ table,
    const u32* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    u32 col = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_size) return;
    u32 id = token_ids[tok];
    u16 res = 0u;
    if (id < vocab_size) {
        u32 n_sb = hidden_size >> 8;
        u32 sb = col >> 8;
        u32 in_sb = col & 255u;
        u32 half = in_sb >> 7;
        u32 in_half = in_sb & 127u;
        u32 quarter = in_half >> 5;
        u32 l = in_half & 31u;
        u32 is = l >> 4;
        const u8* blk = table + (((u64)id * (u64)n_sb) + (u64)sb) * 210ull;
        float d = f16_to_f32(load_u16_unaligned(blk + 208u));
        const u8* ql_h = blk + half * 64u;
        const u8* qh_h = blk + 128u + half * 32u;
        const i8* sc_h = (const i8*)(blk + 192u + half * 8u);
        u8 qlb = ql_h[(quarter & 1u) * 32u + l];
        u32 low4 = (quarter >= 2u) ? (u32)(qlb >> 4) : (u32)(qlb & 0x0fu);
        u32 high2 = (((u32)qh_h[l] >> (quarter * 2u)) & 3u) << 4;
        i32 q = (i32)(low4 | high2) - 32;
        res = f32_to_bf16(d * (float)sc_h[is + quarter * 2u] * (float)q);
    }
    out[(u64)tok * hidden_size + col] = res;
}

extern "C" __global__ __launch_bounds__(256) void sm89_embed_lookup_mxfp4(
    const u8* __restrict__ table,
    const u32* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    u32 col = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_size) return;
    u32 id = token_ids[tok];
    u16 res = 0u;
    if (id < vocab_size) {
        u32 n_blocks = hidden_size >> 5;
        u32 b = col >> 5;
        u32 l = col & 31u;
        const u8* blk = table + (((u64)id * (u64)n_blocks) + (u64)b) * 17ull;
        float sc = ue8m0_to_f32(blk[0]);
        u8 packed = blk[1u + (l & 15u)];
        u32 nib = (l < 16u) ? (u32)(packed & 0x0fu) : (u32)(packed >> 4);
        res = f32_to_bf16(sc * e2m1_to_f32_sm89(nib));
    }
    out[(u64)tok * hidden_size + col] = res;
}

extern "C" __global__ __launch_bounds__(256) void sm89_embed_lookup_nvfp4(
    const u8* __restrict__ table,
    const u32* __restrict__ token_ids,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size,
    u32 ggml_interleaved,
    float w_scale
) {
    u32 tok = blockIdx.x;
    u32 col = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= hidden_size) return;
    u32 id = token_ids[tok];
    u16 res = 0u;
    if (id < vocab_size) {
        u64 row_bytes = (u64)(hidden_size >> 4) * 9ull;
        const u8* w_row = table + (u64)id * row_bytes;
        res = f32_to_bf16(decode_nvfp4_elem(w_row, col, ggml_interleaved, w_scale));
    }
    out[(u64)tok * hidden_size + col] = res;
}

extern "C" __global__ __launch_bounds__(256) void sm89_cvt_bf16_to_f16(
    const u16* __restrict__ src,
    u16* __restrict__ dst,
    u32 n
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    u32 pair_idx = idx << 1;
    if (pair_idx + 1u < n && ((((u64)src | (u64)dst) & 3ull) == 0ull)) {
        u32 p = *(const u32*)(src + pair_idx);
        float f0, f1;
        bf16x2_to_f32x2(p, f0, f1);
        *(u32*)(dst + pair_idx) = f32x2_to_f16x2(f0, f1);
    } else if (pair_idx < n) {
        dst[pair_idx] = f32_to_f16(bf16_to_f32(src[pair_idx]));
        if (pair_idx + 1u < n) {
            dst[pair_idx + 1u] = f32_to_f16(bf16_to_f32(src[pair_idx + 1u]));
        }
    }
}

extern "C" __global__ __launch_bounds__(1024, 1) void sm89_argmax_pmax_f32(
    const float* __restrict__ logits,
    u32* __restrict__ out_token,
    float* __restrict__ out_pmax,
    u32 vocab_size
) {
    __shared__ float s_val[32];
    __shared__ u32 s_idx[32];
    __shared__ double s_sum[32];

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    float best_v = -3.402823466e+38f;
    u32 best_i = 0u;
    bool has_any = false;
    for (u32 i = tid; i < vocab_size; i += 1024u) {
        float v = logits[i];
        if (isnan(v)) {
            continue;
        }
        if (!has_any || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
            has_any = true;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        u32 oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        u32 oh = __shfl_xor_sync(0xffffffffu, (u32)has_any, off);
        if (oh) {
            if (!has_any || ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
                has_any = true;
            }
        }
    }
    if (lane == 0u) {
        s_val[warp_id] = has_any ? best_v : -3.402823466e+38f;
        s_idx[warp_id] = has_any ? best_i : 0xffffffffu;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float wv = s_val[lane];
        u32 wi = s_idx[lane];
        bool wh = (wi != 0xffffffffu);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            u32 oi = __shfl_xor_sync(0xffffffffu, wi, off);
            u32 oh = __shfl_xor_sync(0xffffffffu, (u32)wh, off);
            if (oh) {
                if (!wh || ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                    wh = true;
                }
            }
        }
        if (lane == 0u) {
            s_val[0] = wh ? wv : __int_as_float(0x7fc00000);
            s_idx[0] = wh ? wi : 0u;
        }
    }
    __syncthreads();

    float g_max = s_val[0];
    u32 g_idx = s_idx[0];

    double local_sum = 0.0;
    if (vocab_size > 0u && isfinite(g_max)) {
        for (u32 i = tid; i < vocab_size; i += 1024u) {
            float v = logits[i];
            if (isfinite(v)) {
                local_sum += (double)expf(v - g_max);
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        u32 lo = __double2loint(local_sum);
        u32 hi = __double2hiint(local_sum);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        local_sum += __hiloint2double(hi, lo);
    }
    if (lane == 0u) {
        s_sum[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0u) {
        double ws = s_sum[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            u32 lo = __double2loint(ws);
            u32 hi = __double2hiint(ws);
            lo = __shfl_xor_sync(0xffffffffu, lo, off);
            hi = __shfl_xor_sync(0xffffffffu, hi, off);
            ws += __hiloint2double(hi, lo);
        }
        if (lane == 0u) {
            *out_token = g_idx;
            *out_pmax = (ws > 0.0) ? (float)(1.0 / ws) : 0.0f;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_flash_attn_prefill_bf16(
    const u16* __restrict__ q,
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    u16* __restrict__ out,
    u32 q_len,
    u32 past_len,
    u32 total_kv_len,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    float scale,
    u32 causal,
    u32 sliding_window
) {
    u32 qh = blockIdx.x;
    u32 tq_base = blockIdx.y * 4u;
    if (qh >= num_q_heads || tq_base >= q_len || head_dim > 256u || num_kv_heads == 0u) return;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 tq = tq_base + warp_id;
    bool valid_q = (tq < q_len);
    u32 gqa_ratio = num_q_heads / num_kv_heads;
    u32 kvh = qh / gqa_ratio;

    const u16* q_ptr = valid_q ? (q + ((u64)tq * num_q_heads + qh) * head_dim) : q;
    float q_reg[8];
    float o_acc[8];
#pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        q_reg[j] = (valid_q && d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        o_acc[j] = 0.0f;
    }

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    u32 max_tq_in_cta = (tq_base + 3u < q_len) ? (tq_base + 3u) : (q_len - 1u);
    u32 cta_kv_end = causal ? (past_len + max_tq_in_cta + 1u) : total_kv_len;
    if (cta_kv_end > total_kv_len) cta_kv_end = total_kv_len;

    u32 min_q_kv_end = causal ? (past_len + tq_base + 1u) : total_kv_len;
    if (min_q_kv_end > total_kv_len) min_q_kv_end = total_kv_len;
    u32 cta_kv_start = (sliding_window > 0u && min_q_kv_end > sliding_window)
        ? (min_q_kv_end - sliding_window) : 0u;

    u32 q_kv_end = causal ? (past_len + tq + 1u) : total_kv_len;
    if (q_kv_end > total_kv_len) q_kv_end = total_kv_len;
    u32 q_kv_start = (sliding_window > 0u && q_kv_end > sliding_window)
        ? (q_kv_end - sliding_window) : 0u;

    __shared__ u16 s_k[16][264];
    __shared__ u16 s_v[16][264];

    for (u32 t0 = cta_kv_start; t0 < cta_kv_end; t0 += 16u) {
        u32 tile_len = (cta_kv_end - t0 < 16u) ? (cta_kv_end - t0) : 16u;
        u32 total_elems = tile_len * head_dim;
        for (u32 idx = tid; idx < total_elems; idx += 128u) {
            u32 s = idx / head_dim;
            u32 d = idx - s * head_dim;
            u32 t = t0 + s;
            u64 kv_base;
            if (block_table && page_size > 0u) {
                u32 page_id = block_table[t / page_size];
                u32 page_off = t % page_size;
                kv_base = (((u64)page_id * num_kv_heads + kvh) * page_size + page_off) * head_dim;
            } else {
                kv_base = ((u64)t * num_kv_heads + kvh) * head_dim;
            }
            s_k[s][d] = k_cache[kv_base + d];
            s_v[s][d] = v_cache[kv_base + d];
        }
        __syncthreads();

        if (valid_q) {
            for (u32 s = 0u; s < tile_len; ++s) {
                u32 kt = t0 + s;
                if (kt < q_kv_start) continue;
                if (kt >= q_kv_end) break;
                float dot = 0.0f;
#pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 d = lane + j * 32u;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[j], bf16_to_f32(s_k[s][d]), dot);
                    }
                }
                float score = warp_reduce_sum(dot) * scale;
                float m_new = fmaxf(m_i, score);
                float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                float p = expf(score - m_new);
                l_i = fmaf(l_i, alpha, p);
#pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 d = lane + j * 32u;
                    if (d < head_dim) {
                        o_acc[j] = fmaf(p, bf16_to_f32(s_v[s][d]), o_acc[j] * alpha);
                    }
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        u16* out_ptr = out + ((u64)tq * num_q_heads + qh) * head_dim;
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                out_ptr[d] = f32_to_bf16(o_acc[j] * inv_l);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_flash_attn_prefill_fp8(
    const u16* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    u16* __restrict__ out,
    u32 q_len,
    u32 past_len,
    u32 total_kv_len,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    float scale,
    float k_scale,
    float v_scale,
    u32 causal,
    u32 sliding_window
) {
    u32 qh = blockIdx.x;
    u32 tq_base = blockIdx.y * 4u;
    if (qh >= num_q_heads || tq_base >= q_len || head_dim > 256u || num_kv_heads == 0u) return;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 tq = tq_base + warp_id;
    bool valid_q = (tq < q_len);
    u32 gqa_ratio = num_q_heads / num_kv_heads;
    u32 kvh = qh / gqa_ratio;

    const u16* q_ptr = valid_q ? (q + ((u64)tq * num_q_heads + qh) * head_dim) : q;
    float eff_scale = scale * k_scale;
    float q_reg[8];
    float o_acc[8];
    bool vec4_ok = ((head_dim & 3u) == 0u);
    if (vec4_ok) {
#pragma unroll
        for (u32 j = 0u; j < 2u; ++j) {
            u32 d0 = j * 128u + lane * 4u;
            if (valid_q && d0 < head_dim) {
                q_reg[j * 4u] = bf16_to_f32(q_ptr[d0]);
                q_reg[j * 4u + 1u] = bf16_to_f32(q_ptr[d0 + 1u]);
                q_reg[j * 4u + 2u] = bf16_to_f32(q_ptr[d0 + 2u]);
                q_reg[j * 4u + 3u] = bf16_to_f32(q_ptr[d0 + 3u]);
            } else {
                q_reg[j * 4u] = 0.0f;
                q_reg[j * 4u + 1u] = 0.0f;
                q_reg[j * 4u + 2u] = 0.0f;
                q_reg[j * 4u + 3u] = 0.0f;
            }
            o_acc[j * 4u] = 0.0f;
            o_acc[j * 4u + 1u] = 0.0f;
            o_acc[j * 4u + 2u] = 0.0f;
            o_acc[j * 4u + 3u] = 0.0f;
        }
    } else {
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            q_reg[j] = (valid_q && d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
            o_acc[j] = 0.0f;
        }
    }

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    u32 max_tq_in_cta = (tq_base + 3u < q_len) ? (tq_base + 3u) : (q_len - 1u);
    u32 cta_kv_end = causal ? (past_len + max_tq_in_cta + 1u) : total_kv_len;
    if (cta_kv_end > total_kv_len) cta_kv_end = total_kv_len;

    u32 min_q_kv_end = causal ? (past_len + tq_base + 1u) : total_kv_len;
    if (min_q_kv_end > total_kv_len) min_q_kv_end = total_kv_len;
    u32 cta_kv_start = (sliding_window > 0u && min_q_kv_end > sliding_window)
        ? (min_q_kv_end - sliding_window) : 0u;

    u32 q_kv_end = causal ? (past_len + tq + 1u) : total_kv_len;
    if (q_kv_end > total_kv_len) q_kv_end = total_kv_len;
    u32 q_kv_start = (sliding_window > 0u && q_kv_end > sliding_window)
        ? (q_kv_end - sliding_window) : 0u;

    __shared__ __align__(16) u8 s_k[16][272];
    __shared__ __align__(16) u8 s_v[16][272];
    bool kv_g_vec4 = vec4_ok && ((((u64)k_cache | (u64)v_cache) & 3ull) == 0ull);

    for (u32 t0 = cta_kv_start; t0 < cta_kv_end; t0 += 16u) {
        u32 tile_len = (cta_kv_end - t0 < 16u) ? (cta_kv_end - t0) : 16u;
        if (kv_g_vec4) {
            u32 quads_per_row = head_dim >> 2;
            u32 total_quads = tile_len * quads_per_row;
            for (u32 qidx = tid; qidx < total_quads; qidx += 128u) {
                u32 s = qidx / quads_per_row;
                u32 d0 = (qidx - s * quads_per_row) << 2;
                u32 t = t0 + s;
                u64 kv_base;
                if (block_table && page_size > 0u) {
                    u32 page_id = block_table[t / page_size];
                    u32 page_off = t % page_size;
                    kv_base = (((u64)page_id * num_kv_heads + kvh) * page_size + page_off) * head_dim;
                } else {
                    kv_base = ((u64)t * num_kv_heads + kvh) * head_dim;
                }
                *(u32*)(&s_k[s][d0]) = *(const u32*)(k_cache + kv_base + d0);
                *(u32*)(&s_v[s][d0]) = *(const u32*)(v_cache + kv_base + d0);
            }
        } else {
            u32 total_elems = tile_len * head_dim;
            for (u32 idx = tid; idx < total_elems; idx += 128u) {
                u32 s = idx / head_dim;
                u32 d = idx - s * head_dim;
                u32 t = t0 + s;
                u64 kv_base;
                if (block_table && page_size > 0u) {
                    u32 page_id = block_table[t / page_size];
                    u32 page_off = t % page_size;
                    kv_base = (((u64)page_id * num_kv_heads + kvh) * page_size + page_off) * head_dim;
                } else {
                    kv_base = ((u64)t * num_kv_heads + kvh) * head_dim;
                }
                s_k[s][d] = k_cache[kv_base + d];
                s_v[s][d] = v_cache[kv_base + d];
            }
        }
        __syncthreads();

        if (valid_q) {
            for (u32 s = 0u; s < tile_len; ++s) {
                u32 kt = t0 + s;
                if (kt < q_kv_start) continue;
                if (kt >= q_kv_end) break;
                float dot = 0.0f;
                if (vec4_ok) {
#pragma unroll
                    for (u32 j = 0u; j < 2u; ++j) {
                        u32 d0 = j * 128u + lane * 4u;
                        if (d0 < head_dim) {
                            u32 kp = *(const u32*)(&s_k[s][d0]);
                            float k0, k1, k2, k3;
                            fp8x2_to_f32x2_sm89((u16)(kp & 0xffffu), k0, k1);
                            fp8x2_to_f32x2_sm89((u16)(kp >> 16), k2, k3);
                            dot = fmaf(q_reg[j * 4u], k0, dot);
                            dot = fmaf(q_reg[j * 4u + 1u], k1, dot);
                            dot = fmaf(q_reg[j * 4u + 2u], k2, dot);
                            dot = fmaf(q_reg[j * 4u + 3u], k3, dot);
                        }
                    }
                } else {
#pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {
                        u32 d = lane + j * 32u;
                        if (d < head_dim) {
                            float kv0, kv1;
                            fp8x2_to_f32x2_sm89((u16)s_k[s][d], kv0, kv1);
                            dot = fmaf(q_reg[j], kv0, dot);
                        }
                    }
                }
                float score = warp_reduce_sum(dot) * eff_scale;
                float m_new = fmaxf(m_i, score);
                float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                float p = expf(score - m_new);
                l_i = fmaf(l_i, alpha, p);
                if (vec4_ok) {
#pragma unroll
                    for (u32 j = 0u; j < 2u; ++j) {
                        u32 d0 = j * 128u + lane * 4u;
                        if (d0 < head_dim) {
                            u32 vp = *(const u32*)(&s_v[s][d0]);
                            float v0, v1, v2, v3;
                            fp8x2_to_f32x2_sm89((u16)(vp & 0xffffu), v0, v1);
                            fp8x2_to_f32x2_sm89((u16)(vp >> 16), v2, v3);
                            o_acc[j * 4u] = fmaf(p, v0, o_acc[j * 4u] * alpha);
                            o_acc[j * 4u + 1u] = fmaf(p, v1, o_acc[j * 4u + 1u] * alpha);
                            o_acc[j * 4u + 2u] = fmaf(p, v2, o_acc[j * 4u + 2u] * alpha);
                            o_acc[j * 4u + 3u] = fmaf(p, v3, o_acc[j * 4u + 3u] * alpha);
                        }
                    }
                } else {
#pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {
                        u32 d = lane + j * 32u;
                        if (d < head_dim) {
                            float vv0, vv1;
                            fp8x2_to_f32x2_sm89((u16)s_v[s][d], vv0, vv1);
                            o_acc[j] = fmaf(p, vv0, o_acc[j] * alpha);
                        }
                    }
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        u16* out_ptr = out + ((u64)tq * num_q_heads + qh) * head_dim;
        float norm_v = (l_i > 0.0f) ? (v_scale / l_i) : 0.0f;
        if (vec4_ok) {
#pragma unroll
            for (u32 j = 0u; j < 2u; ++j) {
                u32 d0 = j * 128u + lane * 4u;
                if (d0 < head_dim) {
                    out_ptr[d0] = f32_to_bf16(o_acc[j * 4u] * norm_v);
                    out_ptr[d0 + 1u] = f32_to_bf16(o_acc[j * 4u + 1u] * norm_v);
                    out_ptr[d0 + 2u] = f32_to_bf16(o_acc[j * 4u + 2u] * norm_v);
                    out_ptr[d0 + 3u] = f32_to_bf16(o_acc[j * 4u + 3u] * norm_v);
                }
            }
        } else {
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) {
                    out_ptr[d] = f32_to_bf16(o_acc[j] * norm_v);
                }
            }
        }
    }
}

template <bool IS_FP8_KV>
__device__ __forceinline__ void sm89_flash_attn_decode_core(
    const u16* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    const u32* __restrict__ step_meta,
    float* __restrict__ partial_ml,
    float* __restrict__ partial_o,
    u16* __restrict__ out,
    u32 q_len,
    u32 past_len,
    u32 total_kv_len,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    float scale,
    float k_scale,
    float v_scale,
    u32 causal,
    u32 sliding_window
) {
    u32 qh = blockIdx.x;
    u32 tq = blockIdx.y;
    u32 split_idx = blockIdx.z;
    u32 num_splits = gridDim.z;
    if (qh >= num_q_heads || tq >= q_len || head_dim > 256u || num_kv_heads == 0u) return;

    u32 eff_past = step_meta ? step_meta[1] : past_len;
    u32 eff_total = step_meta ? step_meta[2] : total_kv_len;
    u32 kv_end = causal ? (eff_past + tq + 1u) : eff_total;
    if (kv_end > eff_total) kv_end = eff_total;
    u32 kv_start = (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;
    u32 kv_span = kv_end - kv_start;

    u32 chunk = (kv_span + num_splits - 1u) / num_splits;
    u32 t_start = kv_start + split_idx * chunk;
    u32 t_end = (t_start < kv_end)
        ? ((kv_end - t_start < chunk) ? kv_end : (t_start + chunk))
        : kv_end;

    u32 tid = threadIdx.x;
    if (num_splits > 1u && partial_ml && partial_o && t_start >= t_end) {
        if (tid == 0u) {
            u64 slot = ((u64)tq * num_q_heads + qh) * num_splits + split_idx;
            partial_ml[slot * 2u] = -3.402823466e+38f;
            partial_ml[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    u32 gqa_ratio = num_q_heads / num_kv_heads;
    u32 kvh = qh / gqa_ratio;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    float eff_scale = IS_FP8_KV ? (scale * k_scale) : scale;

    const u16* q_ptr = q + ((u64)tq * num_q_heads + qh) * head_dim;
    float q_reg[8];
    float o_acc[8];

    bool vec4_ok = ((head_dim & 3u) == 0u)
        && (IS_FP8_KV
            ? ((((u64)k_cache | (u64)v_cache) & 3ull) == 0ull)
            : ((((u64)k_cache | (u64)v_cache) & 7ull) == 0ull));

    if (vec4_ok) {
#pragma unroll
        for (u32 j = 0u; j < 2u; ++j) {
            u32 d0 = j * 128u + lane * 4u;
            if (d0 < head_dim) {
                q_reg[j * 4u] = bf16_to_f32(q_ptr[d0]);
                q_reg[j * 4u + 1u] = bf16_to_f32(q_ptr[d0 + 1u]);
                q_reg[j * 4u + 2u] = bf16_to_f32(q_ptr[d0 + 2u]);
                q_reg[j * 4u + 3u] = bf16_to_f32(q_ptr[d0 + 3u]);
            } else {
                q_reg[j * 4u] = 0.0f;
                q_reg[j * 4u + 1u] = 0.0f;
                q_reg[j * 4u + 2u] = 0.0f;
                q_reg[j * 4u + 3u] = 0.0f;
            }
            o_acc[j * 4u] = 0.0f;
            o_acc[j * 4u + 1u] = 0.0f;
            o_acc[j * 4u + 2u] = 0.0f;
            o_acc[j * 4u + 3u] = 0.0f;
        }
    } else {
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
            o_acc[j] = 0.0f;
        }
    }

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;

    for (u32 t = t_start + warp_id; t < t_end; t += 4u) {
        u64 kv_base;
        if (block_table && page_size > 0u) {
            u32 page_id = block_table[t / page_size];
            u32 page_off = t % page_size;
            kv_base = (((u64)page_id * num_kv_heads + kvh) * page_size + page_off) * head_dim;
        } else {
            kv_base = ((u64)t * num_kv_heads + kvh) * head_dim;
        }
        float dot = 0.0f;
        if (vec4_ok) {
#pragma unroll
            for (u32 j = 0u; j < 2u; ++j) {
                u32 d0 = j * 128u + lane * 4u;
                if (d0 < head_dim) {
                    float k0, k1, k2, k3;
                    if constexpr (IS_FP8_KV) {
                        u32 kp = *(const u32*)((const u8*)k_cache + kv_base + d0);
                        fp8x2_to_f32x2_sm89((u16)(kp & 0xffffu), k0, k1);
                        fp8x2_to_f32x2_sm89((u16)(kp >> 16), k2, k3);
                    } else {
                        uint2 kp = *(const uint2*)((const u16*)k_cache + kv_base + d0);
                        bf16x2_to_f32x2(kp.x, k0, k1);
                        bf16x2_to_f32x2(kp.y, k2, k3);
                    }
                    dot = fmaf(q_reg[j * 4u], k0, dot);
                    dot = fmaf(q_reg[j * 4u + 1u], k1, dot);
                    dot = fmaf(q_reg[j * 4u + 2u], k2, dot);
                    dot = fmaf(q_reg[j * 4u + 3u], k3, dot);
                }
            }
        } else {
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) {
                    float kv_val = IS_FP8_KV
                        ? fp8_e4m3_to_f32(((const u8*)k_cache)[kv_base + d])
                        : bf16_to_f32(((const u16*)k_cache)[kv_base + d]);
                    dot = fmaf(q_reg[j], kv_val, dot);
                }
            }
        }

        float score = warp_reduce_sum(dot) * eff_scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = fmaf(l_w, alpha, p);

        if (vec4_ok) {
#pragma unroll
            for (u32 j = 0u; j < 2u; ++j) {
                u32 d0 = j * 128u + lane * 4u;
                if (d0 < head_dim) {
                    float v0, v1, v2, v3;
                    if constexpr (IS_FP8_KV) {
                        u32 vp = *(const u32*)((const u8*)v_cache + kv_base + d0);
                        fp8x2_to_f32x2_sm89((u16)(vp & 0xffffu), v0, v1);
                        fp8x2_to_f32x2_sm89((u16)(vp >> 16), v2, v3);
                    } else {
                        uint2 vp = *(const uint2*)((const u16*)v_cache + kv_base + d0);
                        bf16x2_to_f32x2(vp.x, v0, v1);
                        bf16x2_to_f32x2(vp.y, v2, v3);
                    }
                    o_acc[j * 4u] = fmaf(p, v0, o_acc[j * 4u] * alpha);
                    o_acc[j * 4u + 1u] = fmaf(p, v1, o_acc[j * 4u + 1u] * alpha);
                    o_acc[j * 4u + 2u] = fmaf(p, v2, o_acc[j * 4u + 2u] * alpha);
                    o_acc[j * 4u + 3u] = fmaf(p, v3, o_acc[j * 4u + 3u] * alpha);
                }
            }
        } else {
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) {
                    float vv = IS_FP8_KV
                        ? fp8_e4m3_to_f32(((const u8*)v_cache)[kv_base + d])
                        : bf16_to_f32(((const u16*)v_cache)[kv_base + d]);
                    o_acc[j] = fmaf(p, vv, o_acc[j] * alpha);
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
    if (vec4_ok) {
#pragma unroll
        for (u32 j = 0u; j < 2u; ++j) {
            u32 d0 = j * 128u + lane * 4u;
            if (d0 < head_dim) {
                sm_o[warp_id][d0] = o_acc[j * 4u];
                sm_o[warp_id][d0 + 1u] = o_acc[j * 4u + 1u];
                sm_o[warp_id][d0 + 2u] = o_acc[j * 4u + 2u];
                sm_o[warp_id][d0 + 3u] = o_acc[j * 4u + 3u];
            }
        }
    } else {
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                sm_o[warp_id][d] = o_acc[j];
            }
        }
    }
    __syncthreads();

    float m_glob = -3.402823466e+38f;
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

    float v_mult = IS_FP8_KV ? v_scale : 1.0f;
    if (num_splits > 1u && partial_ml && partial_o) {
        u64 slot = ((u64)tq * num_q_heads + qh) * num_splits + split_idx;
        if (tid == 0u) {
            partial_ml[slot * 2u] = m_glob;
            partial_ml[slot * 2u + 1u] = l_glob;
        }
        if (l_glob > 0.0f) {
            float* dst_o = partial_o + slot * head_dim;
            for (u32 d = tid; d < head_dim; d += 128u) {
                float o_glob = 0.0f;
#pragma unroll
                for (u32 w = 0u; w < 4u; ++w) {
                    if (c_w[w] > 0.0f) {
                        o_glob = fmaf(sm_o[w][d], c_w[w], o_glob);
                    }
                }
                dst_o[d] = o_glob * v_mult;
            }
        }
    } else {
        u16* out_ptr = out + ((u64)tq * num_q_heads + qh) * head_dim;
        float inv_l = (l_glob > 0.0f) ? (v_mult / l_glob) : 0.0f;
        for (u32 d = tid; d < head_dim; d += 128u) {
            float o_glob = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 4u; ++w) {
                if (c_w[w] > 0.0f) {
                    o_glob = fmaf(sm_o[w][d], c_w[w], o_glob);
                }
            }
            out_ptr[d] = f32_to_bf16(o_glob * inv_l);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void sm89_flash_attn_decode_bf16(
    const u16* __restrict__ q,
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    const u32* __restrict__ step_meta,
    float* __restrict__ partial_ml,
    float* __restrict__ partial_o,
    u16* __restrict__ out,
    u32 q_len,
    u32 past_len,
    u32 total_kv_len,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    float scale,
    u32 causal,
    u32 sliding_window
) {
    sm89_flash_attn_decode_core<false>(
        q, k_cache, v_cache, block_table, step_meta, partial_ml, partial_o, out,
        q_len, past_len, total_kv_len, num_q_heads, num_kv_heads, head_dim,
        page_size, scale, 1.0f, 1.0f, causal, sliding_window
    );
}

extern "C" __global__ __launch_bounds__(128, 2) void sm89_flash_attn_decode_fp8(
    const u16* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ block_table,
    const u32* __restrict__ step_meta,
    float* __restrict__ partial_ml,
    float* __restrict__ partial_o,
    u16* __restrict__ out,
    u32 q_len,
    u32 past_len,
    u32 total_kv_len,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    float scale,
    float k_scale,
    float v_scale,
    u32 causal,
    u32 sliding_window
) {
    sm89_flash_attn_decode_core<true>(
        q, k_cache, v_cache, block_table, step_meta, partial_ml, partial_o, out,
        q_len, past_len, total_kv_len, num_q_heads, num_kv_heads, head_dim,
        page_size, scale, k_scale, v_scale, causal, sliding_window
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void sm89_flash_attn_splitk_reduce(
    const float* __restrict__ partial_ml,
    const float* __restrict__ partial_o,
    u16* __restrict__ out,
    u32 q_len,
    u32 num_q_heads,
    u32 head_dim,
    u32 num_splits
) {
    u32 qh = blockIdx.x;
    u32 tq = blockIdx.y;
    if (qh >= num_q_heads || tq >= q_len || num_splits == 0u) return;

    u64 base_slot = ((u64)tq * num_q_heads + qh) * num_splits;
    float m_glob = -3.402823466e+38f;
    for (u32 s = 0u; s < num_splits; ++s) {
        float l_s = partial_ml[(base_slot + s) * 2u + 1u];
        if (l_s > 0.0f) {
            float m_s = partial_ml[(base_slot + s) * 2u];
            m_glob = fmaxf(m_glob, m_s);
        }
    }

    float l_glob = 0.0f;
    for (u32 s = 0u; s < num_splits; ++s) {
        float l_s = partial_ml[(base_slot + s) * 2u + 1u];
        if (l_s > 0.0f) {
            float m_s = partial_ml[(base_slot + s) * 2u];
            l_glob = fmaf(l_s, expf(m_s - m_glob), l_glob);
        }
    }

    u16* out_ptr = out + ((u64)tq * num_q_heads + qh) * head_dim;
    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    for (u32 d = threadIdx.x; d < head_dim; d += 128u) {
        float o_glob = 0.0f;
        if (l_glob > 0.0f) {
            for (u32 s = 0u; s < num_splits; ++s) {
                float l_s = partial_ml[(base_slot + s) * 2u + 1u];
                if (l_s > 0.0f) {
                    float m_s = partial_ml[(base_slot + s) * 2u];
                    float c = expf(m_s - m_glob);
                    o_glob = fmaf(partial_o[(base_slot + s) * head_dim + d], c, o_glob);
                }
            }
        }
        out_ptr[d] = f32_to_bf16(o_glob * inv_l);
    }
}
"#;
