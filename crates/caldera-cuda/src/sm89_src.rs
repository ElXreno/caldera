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

__device__ __forceinline__ u32 load_u32_maybe_unaligned(const u8* p) {
    if ((((u64)p) & 3ull) == 0ull) {
        return *(const u32*)p;
    }
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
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

__device__ __forceinline__ float e2m1_to_f32_sm89(u32 nib) {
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

__device__ __forceinline__ float ue4m3_to_f32_sm89(u8 b) {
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

__device__ __forceinline__ void get_scale_min_k4_sm89(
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

__device__ __forceinline__ float read_act_elem(const void* ptr, u64 idx, u32 dtype) {
    if (dtype == 0u) return ((const float*)ptr)[idx];
    if (dtype == 1u) return bf16_to_f32(((const u16*)ptr)[idx]);
    if (dtype == 2u) return f16_to_f32(((const u16*)ptr)[idx]);
    return fp8_e4m3_to_f32(((const u8*)ptr)[idx]);
}

__device__ __forceinline__ void read_act_quad_m1(
    const void* x,
    u32 col,
    u32 x_dtype,
    bool x_aligned8,
    float& x0,
    float& x1,
    float& x2,
    float& x3
) {
    if (x_dtype == 1u && x_aligned8) {
        uint2 p = *(const uint2*)((const u16*)x + col);
        bf16x2_to_f32x2(p.x, x0, x1);
        bf16x2_to_f32x2(p.y, x2, x3);
    } else if (x_dtype == 0u && (((u64)x & 15ull) == 0ull) && ((col & 3u) == 0u)) {
        float4 p = *(const float4*)((const float*)x + col);
        x0 = p.x;
        x1 = p.y;
        x2 = p.z;
        x3 = p.w;
    } else {
        x0 = read_act_elem(x, col, x_dtype);
        x1 = read_act_elem(x, col + 1u, x_dtype);
        x2 = read_act_elem(x, col + 2u, x_dtype);
        x3 = read_act_elem(x, col + 3u, x_dtype);
    }
}

__device__ __forceinline__ void read_act_pair_m1(
    const void* x,
    u32 col,
    u32 x_dtype,
    bool x_aligned4,
    float& x0,
    float& x1
) {
    if (x_dtype == 1u && x_aligned4) {
        u32 p = *(const u32*)((const u16*)x + col);
        bf16x2_to_f32x2(p, x0, x1);
    } else {
        x0 = read_act_elem(x, col, x_dtype);
        x1 = read_act_elem(x, col + 1u, x_dtype);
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
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    const u16* w_row = w + (u64)row * k;
    if (m == 1u && ((k & 7u) == 0u) && (((u64)w_row & 15ull) == 0ull)) {
        float acc0 = 0.0f;
        bool x_bf16_vec = (x_dtype == 1u) && (((u64)x & 15ull) == 0ull);
        if (x_bf16_vec) {
            for (u32 col = lane * 8u; col < k; col += 256u) {
                uint4 wv = *(const uint4*)(w_row + col);
                uint4 xv = *(const uint4*)((const u16*)x + col);
                float x0, x1, x2, x3, x4, x5, x6, x7;
                bf16x2_to_f32x2(xv.x, x0, x1);
                bf16x2_to_f32x2(xv.y, x2, x3);
                bf16x2_to_f32x2(xv.z, x4, x5);
                bf16x2_to_f32x2(xv.w, x6, x7);
                acc0 = dot_half_pair<IS_BF16>(wv.x, x0, x1, acc0);
                acc0 = dot_half_pair<IS_BF16>(wv.y, x2, x3, acc0);
                acc0 = dot_half_pair<IS_BF16>(wv.z, x4, x5, acc0);
                acc0 = dot_half_pair<IS_BF16>(wv.w, x6, x7, acc0);
            }
        } else {
            for (u32 col = lane * 8u; col < k; col += 256u) {
                uint4 wv = *(const uint4*)(w_row + col);
                acc0 = dot_half_pair<IS_BF16>(
                    wv.x,
                    read_act_elem(x, col, x_dtype),
                    read_act_elem(x, col + 1u, x_dtype),
                    acc0
                );
                acc0 = dot_half_pair<IS_BF16>(
                    wv.y,
                    read_act_elem(x, col + 2u, x_dtype),
                    read_act_elem(x, col + 3u, x_dtype),
                    acc0
                );
                acc0 = dot_half_pair<IS_BF16>(
                    wv.z,
                    read_act_elem(x, col + 4u, x_dtype),
                    read_act_elem(x, col + 5u, x_dtype),
                    acc0
                );
                acc0 = dot_half_pair<IS_BF16>(
                    wv.w,
                    read_act_elem(x, col + 6u, x_dtype),
                    read_act_elem(x, col + 7u, x_dtype),
                    acc0
                );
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

    for (u32 col = lane; col < k; col += 32u) {
        u16 w_bits = w_row[col];
        float fw = IS_BF16 ? bf16_to_f32(w_bits) : f16_to_f32(w_bits);
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float xv = read_act_elem(x, (u64)mi * k + col, x_dtype);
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
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    const u16* wg_row = w_gate + (u64)row * k;
    const u16* wu_row = w_up + (u64)row * k;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (((k & 7u) == 0u) && ((((u64)wg_row | (u64)wu_row) & 15ull) == 0ull)) {
        bool x_bf16_vec = (x_dtype == 1u) && (((u64)x & 15ull) == 0ull);
        for (u32 col = lane * 8u; col < k; col += 256u) {
            uint4 wgv = *(const uint4*)(wg_row + col);
            uint4 wuv = *(const uint4*)(wu_row + col);
            float x0, x1, x2, x3, x4, x5, x6, x7;
            if (x_bf16_vec) {
                uint4 xv = *(const uint4*)((const u16*)x + col);
                bf16x2_to_f32x2(xv.x, x0, x1);
                bf16x2_to_f32x2(xv.y, x2, x3);
                bf16x2_to_f32x2(xv.z, x4, x5);
                bf16x2_to_f32x2(xv.w, x6, x7);
            } else {
                x0 = read_act_elem(x, col, x_dtype);
                x1 = read_act_elem(x, col + 1u, x_dtype);
                x2 = read_act_elem(x, col + 2u, x_dtype);
                x3 = read_act_elem(x, col + 3u, x_dtype);
                x4 = read_act_elem(x, col + 4u, x_dtype);
                x5 = read_act_elem(x, col + 5u, x_dtype);
                x6 = read_act_elem(x, col + 6u, x_dtype);
                x7 = read_act_elem(x, col + 7u, x_dtype);
            }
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
            float xv = read_act_elem(x, col, x_dtype);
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

__device__ __forceinline__ float dot_q8_0_sub4(
    const u8* blk,
    u32 in_sub,
    float x0,
    float x1,
    float x2,
    float x3,
    float acc
) {
    float d = f16_to_f32(load_u16_unaligned(blk));
    const u8* qp = blk + 2u + (in_sub << 2);
    u16 lo16 = load_u16_unaligned(qp);
    u16 hi16 = load_u16_unaligned(qp + 2u);
    float q0 = (float)((i8)(lo16 & 0xffu));
    float q1 = (float)((i8)(lo16 >> 8));
    float q2 = (float)((i8)(hi16 & 0xffu));
    float q3 = (float)((i8)(hi16 >> 8));
    float sub_dot = fmaf(q0, x0, fmaf(q1, x1, fmaf(q2, x2, q3 * x3)));
    return fmaf(d, sub_dot, acc);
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
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_blocks = k >> 5;
    const u8* w_row = w + (u64)row * (u64)n_blocks * 34ull;
    if (m == 1u) {
        u32 sub = lane >> 3;
        u32 in_sub = lane & 7u;
        bool x_aligned8 = (((u64)x) & 7ull) == 0ull;
        float acc0 = 0.0f;
        for (u32 b_base = 0u; b_base < n_blocks; b_base += 4u) {
            u32 b = b_base + sub;
            if (b < n_blocks) {
                u32 col = (b << 5) + (in_sub << 2);
                float x0, x1, x2, x3;
                read_act_quad_m1(x, col, x_dtype, x_aligned8, x0, x1, x2, x3);
                acc0 = dot_q8_0_sub4(w_row + (u64)b * 34ull, in_sub, x0, x1, x2, x3, acc0);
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

    for (u32 b = 0u; b < n_blocks; ++b) {
        const u8* blk = w_row + (u64)b * 34ull;
        float d = 0.0f;
        if (lane == 0u) {
            d = f16_to_f32(load_u16_unaligned(blk));
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        float fw = d * (float)((i8)blk[2u + lane]);
        u32 col = (b << 5) + lane;
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float xv = read_act_elem(x, (u64)mi * k + col, x_dtype);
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

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_q8_0(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_blocks = k >> 5;
    u64 row_bytes = (u64)n_blocks * 34ull;
    const u8* wg_row = w_gate + (u64)row * row_bytes;
    const u8* wu_row = w_up + (u64)row * row_bytes;
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    bool x_aligned8 = (((u64)x) & 7ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 b_base = 0u; b_base < n_blocks; b_base += 4u) {
        u32 b = b_base + sub;
        if (b < n_blocks) {
            u32 col = (b << 5) + (in_sub << 2);
            float x0, x1, x2, x3;
            read_act_quad_m1(x, col, x_dtype, x_aligned8, x0, x1, x2, x3);
            u64 off = (u64)b * 34ull;
            acc_g = dot_q8_0_sub4(wg_row + off, in_sub, x0, x1, x2, x3, acc_g);
            acc_u = dot_q8_0_sub4(wu_row + off, in_sub, x0, x1, x2, x3, acc_u);
        }
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = g / (1.0f + expf(-g));
        out[row] = f32_to_bf16(silu * u);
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

__device__ __forceinline__ float dot_q4_k_lane(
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
    float d = f16_to_f32(load_u16_unaligned(blk));
    float dmin = f16_to_f32(load_u16_unaligned(blk + 2u));
    u32 sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
    get_scale_min_k4_sm89(chunk * 2u, blk + 4u, sc0, m0);
    get_scale_min_k4_sm89(chunk * 2u + 1u, blk + 4u, sc1, m1);
    u32 q4 = load_u32_maybe_unaligned(blk + 16u + lane * 4u);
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
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_sb = k >> 8;
    const u8* w_row = w + (u64)row * (u64)n_sb * 144ull;
    if (m == 1u) {
        u32 chunk = lane >> 3;
        u32 l_base = (lane & 7u) << 2;
        bool x_aligned8 = (((u64)x) & 7ull) == 0ull;
        float acc0 = 0.0f;
        for (u32 sb = 0u; sb < n_sb; ++sb) {
            u32 c_lo = (sb << 8) + chunk * 64u + l_base;
            u32 c_hi = c_lo + 32u;
            float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
            read_act_quad_m1(x, c_lo, x_dtype, x_aligned8, xl0, xl1, xl2, xl3);
            read_act_quad_m1(x, c_hi, x_dtype, x_aligned8, xh0, xh1, xh2, xh3);
            float xl_sum = (xl0 + xl1) + (xl2 + xl3);
            float xh_sum = (xh0 + xh1) + (xh2 + xh3);
            acc0 = dot_q4_k_lane(
                w_row + (u64)sb * 144ull,
                lane,
                chunk,
                xl0, xl1, xl2, xl3, xl_sum,
                xh0, xh1, xh2, xh3, xh_sum,
                acc0
            );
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

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        const u8* blk = w_row + (u64)sb * 144ull;
        float d = f16_to_f32(load_u16_unaligned(blk));
        float dmin = f16_to_f32(load_u16_unaligned(blk + 2));
        const u8* sc_bytes = blk + 4;
        const u8* qs = blk + 16;
        u32 base_col = sb << 8;

#pragma unroll
        for (u32 chunk = 0u; chunk < 4u; ++chunk) {
            u32 sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
            get_scale_min_k4_sm89(chunk * 2u, sc_bytes, sc0, m0);
            get_scale_min_k4_sm89(chunk * 2u + 1u, sc_bytes, sc1, m1);
            float d0 = d * (float)sc0;
            float min0 = dmin * (float)m0;
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            u8 qb = qs[chunk * 32u + lane];
            float w_lo = fmaf(d0, (float)(qb & 0x0fu), -min0);
            float w_hi = fmaf(d1, (float)(qb >> 4), -min1);
            u32 c_lo = base_col + chunk * 64u + lane;
            u32 c_hi = c_lo + 32u;
#pragma unroll
            for (u32 mi = 0u; mi < 8u; ++mi) {
                if (mi < m) {
                    u64 x_row = (u64)mi * k;
                    acc[mi] = fmaf(w_lo, read_act_elem(x, x_row + c_lo, x_dtype), acc[mi]);
                    acc[mi] = fmaf(w_hi, read_act_elem(x, x_row + c_hi, x_dtype), acc[mi]);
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

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_q4_k(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_sb = k >> 8;
    u64 row_bytes = (u64)n_sb * 144ull;
    const u8* wg_row = w_gate + (u64)row * row_bytes;
    const u8* wu_row = w_up + (u64)row * row_bytes;
    u32 chunk = lane >> 3;
    u32 l_base = (lane & 7u) << 2;
    bool x_aligned8 = (((u64)x) & 7ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 c_lo = (sb << 8) + chunk * 64u + l_base;
        u32 c_hi = c_lo + 32u;
        float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
        read_act_quad_m1(x, c_lo, x_dtype, x_aligned8, xl0, xl1, xl2, xl3);
        read_act_quad_m1(x, c_hi, x_dtype, x_aligned8, xh0, xh1, xh2, xh3);
        float xl_sum = (xl0 + xl1) + (xl2 + xl3);
        float xh_sum = (xh0 + xh1) + (xh2 + xh3);
        u64 off = (u64)sb * 144ull;
        acc_g = dot_q4_k_lane(
            wg_row + off, lane, chunk,
            xl0, xl1, xl2, xl3, xl_sum,
            xh0, xh1, xh2, xh3, xh_sum,
            acc_g
        );
        acc_u = dot_q4_k_lane(
            wu_row + off, lane, chunk,
            xl0, xl1, xl2, xl3, xl_sum,
            xh0, xh1, xh2, xh3, xh_sum,
            acc_u
        );
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = g / (1.0f + expf(-g));
        out[row] = f32_to_bf16(silu * u);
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

__device__ __forceinline__ float dot_q5_k_lane(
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
    float d = f16_to_f32(load_u16_unaligned(blk));
    float dmin = f16_to_f32(load_u16_unaligned(blk + 2u));
    u32 sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
    get_scale_min_k4_sm89(chunk * 2u, blk + 4u, sc0, m0);
    get_scale_min_k4_sm89(chunk * 2u + 1u, blk + 4u, sc1, m1);
    u32 hb4 = load_u32_maybe_unaligned(blk + 16u + l_base);
    u32 q4 = load_u32_maybe_unaligned(blk + 48u + lane * 4u);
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
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_sb = k >> 8;
    const u8* w_row = w + (u64)row * (u64)n_sb * 176ull;
    if (m == 1u) {
        u32 chunk = lane >> 3;
        u32 l_base = (lane & 7u) << 2;
        bool x_aligned8 = (((u64)x) & 7ull) == 0ull;
        float acc0 = 0.0f;
        for (u32 sb = 0u; sb < n_sb; ++sb) {
            u32 c_lo = (sb << 8) + chunk * 64u + l_base;
            u32 c_hi = c_lo + 32u;
            float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
            read_act_quad_m1(x, c_lo, x_dtype, x_aligned8, xl0, xl1, xl2, xl3);
            read_act_quad_m1(x, c_hi, x_dtype, x_aligned8, xh0, xh1, xh2, xh3);
            float xl_sum = (xl0 + xl1) + (xl2 + xl3);
            float xh_sum = (xh0 + xh1) + (xh2 + xh3);
            acc0 = dot_q5_k_lane(
                w_row + (u64)sb * 176ull,
                lane,
                chunk,
                l_base,
                xl0, xl1, xl2, xl3, xl_sum,
                xh0, xh1, xh2, xh3, xh_sum,
                acc0
            );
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

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        const u8* blk = w_row + (u64)sb * 176ull;
        float d = f16_to_f32(load_u16_unaligned(blk));
        float dmin = f16_to_f32(load_u16_unaligned(blk + 2));
        const u8* sc_bytes = blk + 4;
        u8 hb = blk[16u + lane];
        const u8* qs = blk + 48;
        u32 base_col = sb << 8;

#pragma unroll
        for (u32 chunk = 0u; chunk < 4u; ++chunk) {
            u32 sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
            get_scale_min_k4_sm89(chunk * 2u, sc_bytes, sc0, m0);
            get_scale_min_k4_sm89(chunk * 2u + 1u, sc_bytes, sc1, m1);
            float d0 = d * (float)sc0;
            float min0 = dmin * (float)m0;
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            u8 qb = qs[chunk * 32u + lane];
            u32 q_lo = (u32)(qb & 0x0fu) | ((((u32)hb >> (chunk * 2u)) & 1u) << 4);
            u32 q_hi = (u32)(qb >> 4) | ((((u32)hb >> (chunk * 2u + 1u)) & 1u) << 4);
            float w_lo = fmaf(d0, (float)q_lo, -min0);
            float w_hi = fmaf(d1, (float)q_hi, -min1);
            u32 c_lo = base_col + chunk * 64u + lane;
            u32 c_hi = c_lo + 32u;
#pragma unroll
            for (u32 mi = 0u; mi < 8u; ++mi) {
                if (mi < m) {
                    u64 x_row = (u64)mi * k;
                    acc[mi] = fmaf(w_lo, read_act_elem(x, x_row + c_lo, x_dtype), acc[mi]);
                    acc[mi] = fmaf(w_hi, read_act_elem(x, x_row + c_hi, x_dtype), acc[mi]);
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

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_q5_k(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_sb = k >> 8;
    u64 row_bytes = (u64)n_sb * 176ull;
    const u8* wg_row = w_gate + (u64)row * row_bytes;
    const u8* wu_row = w_up + (u64)row * row_bytes;
    u32 chunk = lane >> 3;
    u32 l_base = (lane & 7u) << 2;
    bool x_aligned8 = (((u64)x) & 7ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 c_lo = (sb << 8) + chunk * 64u + l_base;
        u32 c_hi = c_lo + 32u;
        float xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3;
        read_act_quad_m1(x, c_lo, x_dtype, x_aligned8, xl0, xl1, xl2, xl3);
        read_act_quad_m1(x, c_hi, x_dtype, x_aligned8, xh0, xh1, xh2, xh3);
        float xl_sum = (xl0 + xl1) + (xl2 + xl3);
        float xh_sum = (xh0 + xh1) + (xh2 + xh3);
        u64 off = (u64)sb * 176ull;
        acc_g = dot_q5_k_lane(
            wg_row + off, lane, chunk, l_base,
            xl0, xl1, xl2, xl3, xl_sum,
            xh0, xh1, xh2, xh3, xh_sum,
            acc_g
        );
        acc_u = dot_q5_k_lane(
            wu_row + off, lane, chunk, l_base,
            xl0, xl1, xl2, xl3, xl_sum,
            xh0, xh1, xh2, xh3, xh_sum,
            acc_u
        );
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = g / (1.0f + expf(-g));
        out[row] = f32_to_bf16(silu * u);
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

__device__ __forceinline__ float dot_q6_k_lane(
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
    float d = f16_to_f32(load_u16_unaligned(blk + 208u));
    const u8* ql_h = blk + half * 64u;
    const u8* qh_h = blk + 128u + half * 32u;
    const i8* sc_h = (const i8*)(blk + 192u + half * 8u);

    u16 ql0_p = load_u16_unaligned(ql_h + lh);
    u16 ql1_p = load_u16_unaligned(ql_h + 32u + lh);
    u16 qh_p = load_u16_unaligned(qh_h + lh);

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
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_sb = k >> 8;
    const u8* w_row = w + (u64)row * (u64)n_sb * 210ull;
    if (m == 1u) {
        u32 half = lane >> 4;
        u32 lh = (lane & 15u) << 1;
        u32 is = (lane & 15u) >> 3;
        bool x_aligned4 = (((u64)x) & 3ull) == 0ull;
        float acc0 = 0.0f;
        for (u32 sb = 0u; sb < n_sb; ++sb) {
            u32 c0 = (sb << 8) + half * 128u + lh;
            float x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1;
            read_act_pair_m1(x, c0, x_dtype, x_aligned4, x1_0, x1_1);
            read_act_pair_m1(x, c0 + 32u, x_dtype, x_aligned4, x2_0, x2_1);
            read_act_pair_m1(x, c0 + 64u, x_dtype, x_aligned4, x3_0, x3_1);
            read_act_pair_m1(x, c0 + 96u, x_dtype, x_aligned4, x4_0, x4_1);
            acc0 = dot_q6_k_lane(
                w_row + (u64)sb * 210ull,
                half, lh, is,
                x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1,
                acc0
            );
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

    u32 is = lane >> 4;
    for (u32 sb = 0u; sb < n_sb; ++sb) {
        const u8* blk = w_row + (u64)sb * 210ull;
        float d = f16_to_f32(load_u16_unaligned(blk + 208));
        u32 base_col = sb << 8;

#pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            const u8* ql_h = blk + half * 64u;
            const u8* qh_h = blk + 128u + half * 32u;
            const i8* sc_h = (const i8*)(blk + 192u + half * 8u);

            u8 ql0 = ql_h[lane];
            u8 ql1 = ql_h[32u + lane];
            u8 qhb = qh_h[lane];

            i32 q1 = (i32)((ql0 & 0x0fu) | ((qhb & 3u) << 4)) - 32;
            i32 q2 = (i32)((ql1 & 0x0fu) | (((qhb >> 2) & 3u) << 4)) - 32;
            i32 q3 = (i32)((ql0 >> 4) | (((qhb >> 4) & 3u) << 4)) - 32;
            i32 q4 = (i32)((ql1 >> 4) | (((qhb >> 6) & 3u) << 4)) - 32;

            float w1 = d * (float)sc_h[is] * (float)q1;
            float w2 = d * (float)sc_h[is + 2u] * (float)q2;
            float w3 = d * (float)sc_h[is + 4u] * (float)q3;
            float w4 = d * (float)sc_h[is + 6u] * (float)q4;

            u32 c0 = base_col + half * 128u + lane;
#pragma unroll
            for (u32 mi = 0u; mi < 8u; ++mi) {
                if (mi < m) {
                    u64 x_row = (u64)mi * k;
                    acc[mi] = fmaf(w1, read_act_elem(x, x_row + c0, x_dtype), acc[mi]);
                    acc[mi] = fmaf(w2, read_act_elem(x, x_row + c0 + 32u, x_dtype), acc[mi]);
                    acc[mi] = fmaf(w3, read_act_elem(x, x_row + c0 + 64u, x_dtype), acc[mi]);
                    acc[mi] = fmaf(w4, read_act_elem(x, x_row + c0 + 96u, x_dtype), acc[mi]);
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

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_q6_k(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_sb = k >> 8;
    u64 row_bytes = (u64)n_sb * 210ull;
    const u8* wg_row = w_gate + (u64)row * row_bytes;
    const u8* wu_row = w_up + (u64)row * row_bytes;
    u32 half = lane >> 4;
    u32 lh = (lane & 15u) << 1;
    u32 is = (lane & 15u) >> 3;
    bool x_aligned4 = (((u64)x) & 3ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 c0 = (sb << 8) + half * 128u + lh;
        float x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1;
        read_act_pair_m1(x, c0, x_dtype, x_aligned4, x1_0, x1_1);
        read_act_pair_m1(x, c0 + 32u, x_dtype, x_aligned4, x2_0, x2_1);
        read_act_pair_m1(x, c0 + 64u, x_dtype, x_aligned4, x3_0, x3_1);
        read_act_pair_m1(x, c0 + 96u, x_dtype, x_aligned4, x4_0, x4_1);
        u64 off = (u64)sb * 210ull;
        acc_g = dot_q6_k_lane(
            wg_row + off, half, lh, is,
            x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1,
            acc_g
        );
        acc_u = dot_q6_k_lane(
            wu_row + off, half, lh, is,
            x1_0, x1_1, x2_0, x2_1, x3_0, x3_1, x4_0, x4_1,
            acc_u
        );
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = g / (1.0f + expf(-g));
        out[row] = f32_to_bf16(silu * u);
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

__device__ __forceinline__ float dot_mxfp4_sub(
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
    float sub_dot = fmaf(e2m1_to_f32_sm89(p0 & 0x0fu), xl0, 0.0f);
    sub_dot = fmaf(e2m1_to_f32_sm89(p1 & 0x0fu), xl1, sub_dot);
    sub_dot = fmaf(e2m1_to_f32_sm89(p0 >> 4), xh0, sub_dot);
    sub_dot = fmaf(e2m1_to_f32_sm89(p1 >> 4), xh1, sub_dot);
    return fmaf(sc, sub_dot, acc);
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
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_blocks = k >> 5;
    const u8* w_row = w + (u64)row * (u64)n_blocks * 17ull;
    if (m == 1u) {
        u32 sub = lane >> 3;
        u32 in_sub = lane & 7u;
        bool x_aligned4 = (((u64)x) & 3ull) == 0ull;
        float acc0 = 0.0f;
        for (u32 b_base = 0u; b_base < n_blocks; b_base += 4u) {
            u32 b = b_base + sub;
            if (b < n_blocks) {
                u32 c_lo = (b << 5) + (in_sub << 1);
                float xl0, xl1, xh0, xh1;
                read_act_pair_m1(x, c_lo, x_dtype, x_aligned4, xl0, xl1);
                read_act_pair_m1(x, c_lo + 16u, x_dtype, x_aligned4, xh0, xh1);
                acc0 = dot_mxfp4_sub(w_row + (u64)b * 17ull, in_sub, xl0, xl1, xh0, xh1, acc0);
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

    for (u32 b = 0u; b < n_blocks; ++b) {
        const u8* blk = w_row + (u64)b * 17ull;
        float sc = ue8m0_to_f32(blk[0]);
        u8 packed = blk[1u + (lane & 15u)];
        u32 nib = (lane < 16u) ? (u32)(packed & 0x0fu) : (u32)(packed >> 4);
        float fw = sc * e2m1_to_f32_sm89(nib);
        u32 col = (b << 5) + lane;
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float xv = read_act_elem(x, (u64)mi * k + col, x_dtype);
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

extern "C" __global__ __launch_bounds__(128, 4) void sm89_gemv_gate_up_swiglu_mxfp4(
    const void* __restrict__ x,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    u16* __restrict__ out,
    u32 n,
    u32 k,
    u32 x_dtype
) {
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_blocks = k >> 5;
    u64 row_bytes = (u64)n_blocks * 17ull;
    const u8* wg_row = w_gate + (u64)row * row_bytes;
    const u8* wu_row = w_up + (u64)row * row_bytes;
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    bool x_aligned4 = (((u64)x) & 3ull) == 0ull;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 b_base = 0u; b_base < n_blocks; b_base += 4u) {
        u32 b = b_base + sub;
        if (b < n_blocks) {
            u32 c_lo = (b << 5) + (in_sub << 1);
            float xl0, xl1, xh0, xh1;
            read_act_pair_m1(x, c_lo, x_dtype, x_aligned4, xl0, xl1);
            read_act_pair_m1(x, c_lo + 16u, x_dtype, x_aligned4, xh0, xh1);
            u64 off = (u64)b * 17ull;
            acc_g = dot_mxfp4_sub(wg_row + off, in_sub, xl0, xl1, xh0, xh1, acc_g);
            acc_u = dot_mxfp4_sub(wu_row + off, in_sub, xl0, xl1, xh0, xh1, acc_u);
        }
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = g / (1.0f + expf(-g));
        out[row] = f32_to_bf16(silu * u);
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
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u64 row_bytes = (u64)(k >> 4) * 9ull;
    const u8* w_row = w + (u64)row * row_bytes;
    if (m == 1u) {
        float acc0 = 0.0f;
        for (u32 col = lane; col < k; col += 32u) {
            float fw = decode_nvfp4_elem(w_row, col, ggml_interleaved, w_scale);
            acc0 = fmaf(fw, read_act_elem(x, col, x_dtype), acc0);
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

    for (u32 col = lane; col < k; col += 32u) {
        float fw = decode_nvfp4_elem(w_row, col, ggml_interleaved, w_scale);
#pragma unroll
        for (u32 mi = 0u; mi < 8u; ++mi) {
            if (mi < m) {
                float xv = read_act_elem(x, (u64)mi * k + col, x_dtype);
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
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u64 row_bytes = (u64)(k >> 4) * 9ull;
    const u8* wg_row = w_gate + (u64)row * row_bytes;
    const u8* wu_row = w_up + (u64)row * row_bytes;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (u32 col = lane; col < k; col += 32u) {
        float xv = read_act_elem(x, col, x_dtype);
        acc_g = fmaf(decode_nvfp4_elem(wg_row, col, ggml_interleaved, w_scale), xv, acc_g);
        acc_u = fmaf(decode_nvfp4_elem(wu_row, col, ggml_interleaved, w_scale), xv, acc_u);
    }

    float g = warp_reduce_sum(acc_g);
    float u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu = g / (1.0f + expf(-g));
        out[row] = f32_to_bf16(silu * u);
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

    __shared__ u8 s_k[16][264];
    __shared__ u8 s_v[16][264];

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
                        dot = fmaf(q_reg[j], fp8_e4m3_to_f32(s_k[s][d]), dot);
                    }
                }
                float score = warp_reduce_sum(dot) * eff_scale;
                float m_new = fmaxf(m_i, score);
                float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                float p = expf(score - m_new);
                l_i = fmaf(l_i, alpha, p);
#pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 d = lane + j * 32u;
                    if (d < head_dim) {
                        o_acc[j] = fmaf(p, fp8_e4m3_to_f32(s_v[s][d]), o_acc[j] * alpha);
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
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                out_ptr[d] = f32_to_bf16(o_acc[j] * norm_v);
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
