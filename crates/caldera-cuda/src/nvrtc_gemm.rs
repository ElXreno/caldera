use crate::{
    CuDevicePtr, CuFunction, CuModule, CuStream, CudaError, CudaRuntime, CudaRuntimeRef,
    GemmBackend, GemmExOp, GemmOp, NvrtcApi, cu_ok,
};
use caldera_hal::DType;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::sync::Arc;

const NVRTC_GEMM_SRC: &str = r#"
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

__device__ __forceinline__ u32 smem_u32(const void* ptr) {
    return (u32)__cvta_generic_to_shared(ptr);
}

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    return __uint_as_float(((u32)x) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16(float x) {
    u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ u32 f32x2_to_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float f16_to_f32(u16 x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ u16 f32_to_f16(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ u32 f32x2_to_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(u8 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u16 h = (u16)b;
    u32 f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h));
    u16 f16_lo = (u16)(f16x2 & 0xffffu);
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(f16_lo));
    return out;
#else
    u32 sign = ((u32)(b & 0x80u)) << 24;
    u32 exp = (b >> 3) & 0x0fu;
    u32 mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = ((float)mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7fc00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
#endif
}

__device__ __forceinline__ u8 f32_to_fp8_e4m3(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u16 fp8x2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(fp8x2) : "f"(x));
    return (u8)(fp8x2 & 0xffu);
#else
    u32 bits = __float_as_uint(x);
    u8 sign = (u8)((bits >> 24) & 0x80u);
    u32 abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return (u8)(sign | 0x7fu);
    float ax = __uint_as_float(abs_bits);
    if (ax >= 448.0f) return (u8)(sign | 0x7eu);
    if (ax < (1.0f / 1024.0f)) return sign;
    if (ax < (1.0f / 64.0f)) {
        u32 m = (u32)__float2int_rn(ax * 512.0f);
        if (m >= 8u) return (u8)(sign | 0x08u);
        return (u8)(sign | (u8)m);
    }
    i32 exp = (i32)((abs_bits >> 23) & 0xffu) - 127;
    u32 mant23 = abs_bits & 0x007fffffu;
    u32 rounded = mant23 + 0x00080000u;
    if ((mant23 & 0x000fffffu) == 0x00080000u && ((mant23 >> 20) & 1u) == 0u) rounded = mant23;
    if (rounded >= 0x00800000u) {
        rounded = 0u;
        exp += 1;
    }
    i32 e4 = exp + 7;
    u32 m3 = (rounded >> 20) & 0x7u;
    if (e4 > 15 || (e4 == 15 && m3 == 7u)) return (u8)(sign | 0x7eu);
    return (u8)(sign | (u8)((e4 << 3) | m3));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(u32& r0, u32& r1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
#else
    (void)dst;
    (void)src;
#endif
}

__device__ __forceinline__ void cp_async16_zfill(void* dst, const void* src, i32 src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
#else
    (void)dst;
    (void)src;
    (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_bf16_16816(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_16816(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_16832(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
    const u32 unit = 0x7fu;
    const u16 z = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(unit), "h"(z), "h"(z), "r"(unit), "h"(z), "h"(z));
}

__device__ __forceinline__ u32 sw64_byte(u32 row, u32 col_byte) {
    return (row << 6) | (col_byte ^ ((row & 3u) << 4));
}

__device__ __forceinline__ float read_elem_c(const void* c_ptr, u64 idx, u32 c_dtype) {
    if (c_dtype == 0u) return ((const float*)c_ptr)[idx];
    if (c_dtype == 1u) return bf16_to_f32(((const u16*)c_ptr)[idx]);
    if (c_dtype == 2u) return f16_to_f32(((const u16*)c_ptr)[idx]);
    return fp8_e4m3_to_f32(((const u8*)c_ptr)[idx]);
}

__device__ __forceinline__ void write_elem_d(void* d_ptr, u64 idx, float val, u32 d_dtype, float d_sc) {
    if (d_dtype == 0u) {
        ((float*)d_ptr)[idx] = val;
    } else if (d_dtype == 1u) {
        ((u16*)d_ptr)[idx] = f32_to_bf16(val);
    } else if (d_dtype == 2u) {
        ((u16*)d_ptr)[idx] = f32_to_f16(val);
    } else {
        ((u8*)d_ptr)[idx] = f32_to_fp8_e4m3(val * d_sc);
    }
}

__device__ __forceinline__ void write_pair_d(
    void* d_ptr, u64 idx, float v0, float v1, u32 d_dtype, float d_sc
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

__device__ __forceinline__ void tile_swizzle(
    u32 lin, u32 m_tiles, u32 n_tiles, u32& tm, u32& tn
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

template <bool IS_BF16, bool FAST_NT>
__device__ __forceinline__ void hmma_gemm_impl(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    u32 M, u32 N, u32 K,
    u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b,
    float alpha, float beta
) {
    constexpr u32 BM = 128u;
    constexpr u32 BN = 128u;
    constexpr u32 BK = 32u;
    constexpr u32 NS = FAST_NT ? 3u : 2u;
    __shared__ __align__(128) u8 smem[NS * (BM * BK * 2u + BN * BK * 2u)];
    u8* sA_base = smem;
    u8* sB_base = smem + NS * BM * BK * 2u;

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    u32 tm, tn;
    tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
    u32 m0 = tm * BM;
    u32 n0 = tn * BN;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wm = warp >> 1;
    u32 wn = warp & 1u;

    u32 a_row_off = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 a_col_byte = ((lane >> 4) & 1u) << 4;

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.0f;

    u32 nkt = (K + BK - 1u) / BK;

    auto load_stage_fast = [&](u32 st, u32 kt) {
        u8* sA = sA_base + st * (BM * BK * 2u);
        u8* sB = sB_base + st * (BN * BK * 2u);
        u32 k0 = kt * BK;
#pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 idx = tid + step * 256u;
            u32 r = idx >> 2;
            u32 seg = idx & 3u;
            u32 gm = m0 + r;
            u32 gn = n0 + r;
            u32 gk = k0 + (seg << 3);
            u8* da = sA + sw64_byte(r, seg << 4);
            u8* db = sB + sw64_byte(r, seg << 4);
            i32 rem = (gk < K) ? (i32)(((K - gk) < 8u ? (K - gk) : 8u) << 1) : 0;
            if (gm < M && rem == 16) {
                cp_async16_cg(da, A + (u64)gm * K + gk);
            } else if (gm < M && rem > 0) {
                cp_async16_zfill(da, A + (u64)gm * K + gk, rem);
            } else {
                cp_async16_zfill(da, A, 0);
            }
            if (gn < N && rem == 16) {
                cp_async16_cg(db, B + (u64)gn * K + gk);
            } else if (gn < N && rem > 0) {
                cp_async16_zfill(db, B + (u64)gn * K + gk, rem);
            } else {
                cp_async16_zfill(db, B, 0);
            }
        }
        cp_commit();
    };

    auto load_stage_gen = [&](u32 st, u32 kt) {
        u8* sA = sA_base + st * (BM * BK * 2u);
        u8* sB = sB_base + st * (BN * BK * 2u);
        u32 k0 = kt * BK;
#pragma unroll
        for (u32 step = 0u; step < 16u; ++step) {
            u32 idx = tid + step * 256u;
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
            *(u16*)(sA + sw64_byte(r, kc << 1)) = va;
            *(u16*)(sB + sw64_byte(r, kc << 1)) = vb;
        }
    };

    if constexpr (FAST_NT) {
        if (nkt > 0u) load_stage_fast(0u, 0u);
        if (nkt > 1u) load_stage_fast(1u, 1u);
    } else {
        if (nkt > 0u) {
            load_stage_gen(0u, 0u);
            __syncthreads();
        }
    }

    for (u32 kt = 0u; kt < nkt; ++kt) {
        u32 st = FAST_NT ? (kt % NS) : (kt & 1u);
        if constexpr (FAST_NT) {
            if (kt + 1u < nkt) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            if (kt + 2u < nkt) load_stage_fast((kt + 2u) % NS, kt + 2u);
        }

        const u8* sA = sA_base + st * (BM * BK * 2u);
        const u8* sB = sB_base + st * (BN * BK * 2u);

        u32 af[2][2][4];
        u32 bf[2][8][2];

        auto ld_k = [&](u32 ks, u32 (&a_f)[2][4], u32 (&b_f)[8][2]) {
            u32 kb = ks << 5;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
                u32 rr = wm * 32u + mi * 16u + a_row_off;
                ldmatrix_x4(a_f[mi][0], a_f[mi][1], a_f[mi][2], a_f[mi][3],
                            smem_u32(sA + sw64_byte(rr, kb + a_col_byte)));
            }
#pragma unroll
            for (u32 ni2 = 0u; ni2 < 4u; ++ni2) {
                u32 rr = wn * 64u + ni2 * 16u + a_row_off;
                ldmatrix_x4(b_f[ni2 * 2u][0], b_f[ni2 * 2u + 1u][0],
                            b_f[ni2 * 2u][1], b_f[ni2 * 2u + 1u][1],
                            smem_u32(sB + sw64_byte(rr, kb + a_col_byte)));
            }
        };

        ld_k(0u, af[0], bf[0]);
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ++ks) {
            if (ks == 0u) ld_k(1u, af[1], bf[1]);
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (u32 ni = 0u; ni < 8u; ++ni) {
                    if constexpr (IS_BF16) {
                        mma_bf16_16816(acc[mi][ni], af[ks][mi], bf[ks][ni][0], bf[ks][ni][1]);
                    } else {
                        mma_f16_16816(acc[mi][ni], af[ks][mi], bf[ks][ni][0], bf[ks][ni][1]);
                    }
                }
            }
        }

        if constexpr (!FAST_NT) {
            if (kt + 1u < nkt) {
                load_stage_gen(st ^ 1u, kt + 1u);
                __syncthreads();
            }
        }
    }

    u32 g = lane >> 2;
    u32 q = lane & 3u;
    bool has_beta = (beta != 0.0f);

#pragma unroll
    for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (u32 h = 0u; h < 2u; ++h) {
            u32 row = m0 + wm * 32u + mi * 16u + g + h * 8u;
            if (row >= M) continue;
#pragma unroll
            for (u32 ni = 0u; ni < 8u; ++ni) {
                u32 col = n0 + wn * 64u + ni * 8u + (q << 1);
                if (col + 1u < N) {
                    float v0 = alpha * acc[mi][ni][h * 2u];
                    float v1 = alpha * acc[mi][ni][h * 2u + 1u];
                    u64 idx = (u64)row * N + col;
                    if (has_beta) {
                        v0 += beta * read_elem_c(C, idx, c_dtype);
                        v1 += beta * read_elem_c(C, idx + 1u, c_dtype);
                    }
                    if (((N & 1u) == 0u) && ((((u64)D) & 7ull) == 0ull)) {
                        write_pair_d(D, idx, v0, v1, d_dtype, 1.0f);
                    } else {
                        write_elem_d(D, idx, v0, d_dtype, 1.0f);
                        write_elem_d(D, idx + 1u, v1, d_dtype, 1.0f);
                    }
                } else if (col < N) {
                    float v0 = alpha * acc[mi][ni][h * 2u];
                    u64 idx = (u64)row * N + col;
                    if (has_beta) v0 += beta * read_elem_c(C, idx, c_dtype);
                    write_elem_d(D, idx, v0, d_dtype, 1.0f);
                }
            }
        }
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void hmma_gemm_64_impl(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    u32 M, u32 N, u32 K,
    u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    constexpr u32 BM = 64u;
    constexpr u32 BN = 64u;
    constexpr u32 BK = 32u;
    constexpr u32 NS = 3u;
    __shared__ __align__(128) u8 smem[NS * (BM * BK * 2u + BN * BK * 2u)];
    u8* sA_base = smem;
    u8* sB_base = smem + NS * BM * BK * 2u;

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    u32 tm, tn;
    tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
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
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.0f;

    u32 nkt = (K + BK - 1u) / BK;

    auto load_stage = [&](u32 st, u32 kt) {
        u8* sA = sA_base + st * (BM * BK * 2u);
        u8* sB = sB_base + st * (BN * BK * 2u);
        u32 k0 = kt * BK;
#pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 idx = tid + step * 128u;
            u32 r = idx >> 2;
            u32 seg = idx & 3u;
            u32 gm = m0 + r;
            u32 gn = n0 + r;
            u32 gk = k0 + (seg << 3);
            u8* da = sA + sw64_byte(r, seg << 4);
            u8* db = sB + sw64_byte(r, seg << 4);
            i32 rem = (gk < K) ? (i32)(((K - gk) < 8u ? (K - gk) : 8u) << 1) : 0;
            if (gm < M && rem == 16) {
                cp_async16_cg(da, A + (u64)gm * K + gk);
            } else if (gm < M && rem > 0) {
                cp_async16_zfill(da, A + (u64)gm * K + gk, rem);
            } else {
                cp_async16_zfill(da, A, 0);
            }
            if (gn < N && rem == 16) {
                cp_async16_cg(db, B + (u64)gn * K + gk);
            } else if (gn < N && rem > 0) {
                cp_async16_zfill(db, B + (u64)gn * K + gk, rem);
            } else {
                cp_async16_zfill(db, B, 0);
            }
        }
        cp_commit();
    };

    if (nkt > 0u) load_stage(0u, 0u);
    if (nkt > 1u) load_stage(1u, 1u);

    for (u32 kt = 0u; kt < nkt; ++kt) {
        u32 st = kt % NS;
        if (kt + 1u < nkt) {
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        if (kt + 2u < nkt) load_stage((kt + 2u) % NS, kt + 2u);

        const u8* sA = sA_base + st * (BM * BK * 2u);
        const u8* sB = sB_base + st * (BN * BK * 2u);

        u32 af[2][2][4];
        u32 bf[2][4][2];

        auto ld_k = [&](u32 ks, u32 (&a_f)[2][4], u32 (&b_f)[4][2]) {
            u32 kb = ks << 5;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
                u32 rr = wm * 32u + mi * 16u + a_row_off;
                ldmatrix_x4(a_f[mi][0], a_f[mi][1], a_f[mi][2], a_f[mi][3],
                            smem_u32(sA + sw64_byte(rr, kb + a_col_byte)));
            }
#pragma unroll
            for (u32 ni2 = 0u; ni2 < 2u; ++ni2) {
                u32 rr = wn * 32u + ni2 * 16u + a_row_off;
                ldmatrix_x4(b_f[ni2 * 2u][0], b_f[ni2 * 2u + 1u][0],
                            b_f[ni2 * 2u][1], b_f[ni2 * 2u + 1u][1],
                            smem_u32(sB + sw64_byte(rr, kb + a_col_byte)));
            }
        };

        ld_k(0u, af[0], bf[0]);
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ++ks) {
            if (ks == 0u) ld_k(1u, af[1], bf[1]);
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (u32 ni = 0u; ni < 4u; ++ni) {
                    if constexpr (IS_BF16) {
                        mma_bf16_16816(acc[mi][ni], af[ks][mi], bf[ks][ni][0], bf[ks][ni][1]);
                    } else {
                        mma_f16_16816(acc[mi][ni], af[ks][mi], bf[ks][ni][0], bf[ks][ni][1]);
                    }
                }
            }
        }
    }

    u32 g = lane >> 2;
    u32 q = lane & 3u;
    bool has_beta = (beta != 0.0f);

#pragma unroll
    for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (u32 h = 0u; h < 2u; ++h) {
            u32 row = m0 + wm * 32u + mi * 16u + g + h * 8u;
            if (row >= M) continue;
#pragma unroll
            for (u32 ni = 0u; ni < 4u; ++ni) {
                u32 col = n0 + wn * 32u + ni * 8u + (q << 1);
                if (col + 1u < N) {
                    float v0 = alpha * acc[mi][ni][h * 2u];
                    float v1 = alpha * acc[mi][ni][h * 2u + 1u];
                    u64 idx = (u64)row * N + col;
                    if (has_beta) {
                        v0 += beta * read_elem_c(C, idx, c_dtype);
                        v1 += beta * read_elem_c(C, idx + 1u, c_dtype);
                    }
                    if (((N & 1u) == 0u) && ((((u64)D) & 7ull) == 0ull)) {
                        write_pair_d(D, idx, v0, v1, d_dtype, 1.0f);
                    } else {
                        write_elem_d(D, idx, v0, d_dtype, 1.0f);
                        write_elem_d(D, idx + 1u, v1, d_dtype, 1.0f);
                    }
                } else if (col < N) {
                    float v0 = alpha * acc[mi][ni][h * 2u];
                    u64 idx = (u64)row * N + col;
                    if (has_beta) v0 += beta * read_elem_c(C, idx, c_dtype);
                    write_elem_d(D, idx, v0, d_dtype, 1.0f);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_bf16_nt(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    hmma_gemm_impl<true, true>(A, B, C, D, M, N, K, c_dtype, d_dtype, 0u, 1u, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128, 4) void nvrtc_gemm_bf16_nt_64(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    hmma_gemm_64_impl<true>(A, B, C, D, M, N, K, c_dtype, d_dtype, alpha, beta);
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_bf16_gen(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b, float alpha, float beta
) {
    hmma_gemm_impl<true, false>(A, B, C, D, M, N, K, c_dtype, d_dtype, trans_a, trans_b, alpha, beta);
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_f16_nt(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    hmma_gemm_impl<false, true>(A, B, C, D, M, N, K, c_dtype, d_dtype, 0u, 1u, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128, 4) void nvrtc_gemm_f16_nt_64(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    hmma_gemm_64_impl<false>(A, B, C, D, M, N, K, c_dtype, d_dtype, alpha, beta);
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_f16_gen(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b, float alpha, float beta
) {
    hmma_gemm_impl<false, false>(A, B, C, D, M, N, K, c_dtype, d_dtype, trans_a, trans_b, alpha, beta);
}

template <bool FAST_NT>
__device__ __forceinline__ void fp8_gemm_impl(
    const u8* __restrict__ A,
    const u8* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const float* __restrict__ d_scale,
    u32 M, u32 N, u32 K,
    u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b,
    float alpha, float beta
) {
    constexpr u32 BM = 128u;
    constexpr u32 BN = 128u;
    constexpr u32 BK = 64u;
    constexpr u32 NS = FAST_NT ? 3u : 2u;
    __shared__ __align__(128) u8 smem[NS * (BM * BK + BN * BK)];
    u8* sA_base = smem;
    u8* sB_base = smem + NS * BM * BK;

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    u32 tm, tn;
    tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
    u32 m0 = tm * BM;
    u32 n0 = tn * BN;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wm = warp >> 1;
    u32 wn = warp & 1u;

    u32 a_row_off = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 a_col_byte = ((lane >> 4) & 1u) << 4;

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.0f;

    u32 nkt = (K + BK - 1u) / BK;

    auto load_stage_fast = [&](u32 st, u32 kt) {
        u8* sA = sA_base + st * (BM * BK);
        u8* sB = sB_base + st * (BN * BK);
        u32 k0 = kt * BK;
#pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 idx = tid + step * 256u;
            u32 r = idx >> 2;
            u32 seg = idx & 3u;
            u32 gm = m0 + r;
            u32 gn = n0 + r;
            u32 gk = k0 + (seg << 4);
            u8* da = sA + sw64_byte(r, seg << 4);
            u8* db = sB + sw64_byte(r, seg << 4);
            i32 rem = (gk < K) ? (i32)((K - gk) < 16u ? (K - gk) : 16u) : 0;
            if (gm < M && rem == 16) {
                cp_async16_cg(da, A + (u64)gm * K + gk);
            } else if (gm < M && rem > 0) {
                cp_async16_zfill(da, A + (u64)gm * K + gk, rem);
            } else {
                cp_async16_zfill(da, A, 0);
            }
            if (gn < N && rem == 16) {
                cp_async16_cg(db, B + (u64)gn * K + gk);
            } else if (gn < N && rem > 0) {
                cp_async16_zfill(db, B + (u64)gn * K + gk, rem);
            } else {
                cp_async16_zfill(db, B, 0);
            }
        }
        cp_commit();
    };

    auto load_stage_gen = [&](u32 st, u32 kt) {
        u8* sA = sA_base + st * (BM * BK);
        u8* sB = sB_base + st * (BN * BK);
        u32 k0 = kt * BK;
#pragma unroll
        for (u32 step = 0u; step < 32u; ++step) {
            u32 idx = tid + step * 256u;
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
            sA[sw64_byte(r, kc)] = va;
            sB[sw64_byte(r, kc)] = vb;
        }
    };

    if constexpr (FAST_NT) {
        if (nkt > 0u) load_stage_fast(0u, 0u);
        if (nkt > 1u) load_stage_fast(1u, 1u);
    } else {
        if (nkt > 0u) {
            load_stage_gen(0u, 0u);
            __syncthreads();
        }
    }

    for (u32 kt = 0u; kt < nkt; ++kt) {
        u32 st = FAST_NT ? (kt % NS) : (kt & 1u);
        if constexpr (FAST_NT) {
            if (kt + 1u < nkt) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            if (kt + 2u < nkt) load_stage_fast((kt + 2u) % NS, kt + 2u);
        }

        const u8* sA = sA_base + st * (BM * BK);
        const u8* sB = sB_base + st * (BN * BK);

        u32 af[2][2][4];
        u32 bf[2][8][2];

        auto ld_k = [&](u32 ks, u32 (&a_f)[2][4], u32 (&b_f)[8][2]) {
            u32 kb = ks << 5;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
                u32 rr = wm * 32u + mi * 16u + a_row_off;
                ldmatrix_x4(a_f[mi][0], a_f[mi][1], a_f[mi][2], a_f[mi][3],
                            smem_u32(sA + sw64_byte(rr, kb + a_col_byte)));
            }
#pragma unroll
            for (u32 ni2 = 0u; ni2 < 4u; ++ni2) {
                u32 rr = wn * 64u + ni2 * 16u + a_row_off;
                ldmatrix_x4(b_f[ni2 * 2u][0], b_f[ni2 * 2u + 1u][0],
                            b_f[ni2 * 2u][1], b_f[ni2 * 2u + 1u][1],
                            smem_u32(sB + sw64_byte(rr, kb + a_col_byte)));
            }
        };

        ld_k(0u, af[0], bf[0]);
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ++ks) {
            if (ks == 0u) ld_k(1u, af[1], bf[1]);
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (u32 ni = 0u; ni < 8u; ++ni) {
                    mma_fp8_16832(acc[mi][ni], af[ks][mi], bf[ks][ni][0], bf[ks][ni][1]);
                }
            }
        }

        if constexpr (!FAST_NT) {
            if (kt + 1u < nkt) {
                load_stage_gen(st ^ 1u, kt + 1u);
                __syncthreads();
            }
        }
    }

    float sa = a_scale ? *a_scale : 1.0f;
    float sb = b_scale ? *b_scale : 1.0f;
    float sd = d_scale ? *d_scale : 1.0f;
    float ab_scale = alpha * sa * sb;
    bool has_beta = (beta != 0.0f);

    u32 g = lane >> 2;
    u32 q = lane & 3u;
#pragma unroll
    for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (u32 h = 0u; h < 2u; ++h) {
            u32 row = m0 + wm * 32u + mi * 16u + g + h * 8u;
            if (row >= M) continue;
#pragma unroll
            for (u32 ni = 0u; ni < 8u; ++ni) {
                u32 col = n0 + wn * 64u + ni * 8u + (q << 1);
                if (col + 1u < N) {
                    float v0 = ab_scale * acc[mi][ni][h * 2u];
                    float v1 = ab_scale * acc[mi][ni][h * 2u + 1u];
                    u64 idx = (u64)row * N + col;
                    if (has_beta) {
                        v0 += beta * read_elem_c(C, idx, c_dtype);
                        v1 += beta * read_elem_c(C, idx + 1u, c_dtype);
                    }
                    if (((N & 1u) == 0u) && ((((u64)D) & 7ull) == 0ull)) {
                        write_pair_d(D, idx, v0, v1, d_dtype, sd);
                    } else {
                        write_elem_d(D, idx, v0, d_dtype, sd);
                        write_elem_d(D, idx + 1u, v1, d_dtype, sd);
                    }
                } else if (col < N) {
                    float v0 = ab_scale * acc[mi][ni][h * 2u];
                    u64 idx = (u64)row * N + col;
                    if (has_beta) v0 += beta * read_elem_c(C, idx, c_dtype);
                    write_elem_d(D, idx, v0, d_dtype, sd);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_fp8_nt(
    const u8* __restrict__ A, const u8* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    const float* __restrict__ a_scale, const float* __restrict__ b_scale,
    const float* __restrict__ d_scale,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    fp8_gemm_impl<true>(A, B, C, D, a_scale, b_scale, d_scale, M, N, K, c_dtype, d_dtype, 0u, 1u, alpha, beta);
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_fp8_gen(
    const u8* __restrict__ A, const u8* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    const float* __restrict__ a_scale, const float* __restrict__ b_scale,
    const float* __restrict__ d_scale,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b, float alpha, float beta
) {
    fp8_gemm_impl<false>(A, B, C, D, a_scale, b_scale, d_scale, M, N, K, c_dtype, d_dtype, trans_a, trans_b, alpha, beta);
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    float* __restrict__ D,
    u32 M, u32 N, u32 K,
    u32 trans_a, u32 trans_b,
    float alpha, float beta
) {
    constexpr u32 BM = 64u;
    constexpr u32 BN = 64u;
    constexpr u32 BK = 16u;
    __shared__ float sA[2][BK][BM + 4u];
    __shared__ float sB[2][BK][BN + 4u];

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    u32 tm, tn;
    tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
    u32 m0 = tm * BM;
    u32 n0 = tn * BN;

    u32 tid = threadIdx.x;
    u32 ty = tid >> 4;
    u32 tx = tid & 15u;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    u32 nkt = (K + BK - 1u) / BK;

    auto load_tile = [&](u32 st, u32 kt) {
        u32 k0 = kt * BK;
#pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            u32 idx = tid + p * 256u;
            u32 r = idx >> 4;
            u32 kc = idx & 15u;
            u32 gk = k0 + kc;
            u32 gm = m0 + r;
            u32 gn = n0 + r;
            float va = 0.0f;
            if (gm < M && gk < K) {
                va = trans_a ? A[(u64)gk * M + gm] : A[(u64)gm * K + gk];
            }
            float vb = 0.0f;
            if (gn < N && gk < K) {
                vb = trans_b ? B[(u64)gn * K + gk] : B[(u64)gk * N + gn];
            }
            sA[st][kc][r] = va;
            sB[st][kc][r] = vb;
        }
    };

    if (nkt > 0u) {
        load_tile(0u, 0u);
        __syncthreads();
    }

    for (u32 kt = 0u; kt < nkt; ++kt) {
        u32 st = kt & 1u;
#pragma unroll
        for (u32 kk = 0u; kk < BK; ++kk) {
            float ra[4];
            float rb[4];
#pragma unroll
            for (u32 i = 0u; i < 4u; ++i) ra[i] = sA[st][kk][ty * 4u + i];
#pragma unroll
            for (u32 j = 0u; j < 4u; ++j) rb[j] = sB[st][kk][tx * 4u + j];
#pragma unroll
            for (u32 i = 0u; i < 4u; ++i)
#pragma unroll
                for (u32 j = 0u; j < 4u; ++j) acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
        }
        if (kt + 1u < nkt) {
            __syncthreads();
            load_tile(st ^ 1u, kt + 1u);
            __syncthreads();
        }
    }

    bool has_beta = (beta != 0.0f);
#pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32 row = m0 + ty * 4u + i;
        if (row >= M) continue;
#pragma unroll
        for (u32 j = 0u; j < 4u; ++j) {
            u32 col = n0 + tx * 4u + j;
            if (col >= N) continue;
            u64 idx = (u64)row * N + col;
            float v = alpha * acc[i][j];
            if (has_beta) v += beta * C[idx];
            D[idx] = v;
        }
    }
}
"#;

const NVRTC_GEMM_SM89_SRC: &str = r#"
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

__device__ __forceinline__ u32 smem_u32(const void* ptr) {
    return (u32)__cvta_generic_to_shared(ptr);
}

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    return __uint_as_float(((u32)x) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16(float x) {
    u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ u32 f32x2_to_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float f16_to_f32(u16 x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ u16 f32_to_f16(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ u32 f32x2_to_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(u8 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u16 h = (u16)b;
    u32 f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h));
    u16 f16_lo = (u16)(f16x2 & 0xffffu);
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(f16_lo));
    return out;
#else
    u32 sign = ((u32)(b & 0x80u)) << 24;
    u32 exp = (b >> 3) & 0x0fu;
    u32 mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = ((float)mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7fc00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
#endif
}

__device__ __forceinline__ u8 f32_to_fp8_e4m3(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u16 fp8x2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(fp8x2) : "f"(x));
    return (u8)(fp8x2 & 0xffu);
#else
    u32 bits = __float_as_uint(x);
    u8 sign = (u8)((bits >> 24) & 0x80u);
    u32 abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return (u8)(sign | 0x7fu);
    float ax = __uint_as_float(abs_bits);
    if (ax >= 448.0f) return (u8)(sign | 0x7eu);
    if (ax < (1.0f / 1024.0f)) return sign;
    if (ax < (1.0f / 64.0f)) {
        u32 m = (u32)__float2int_rn(ax * 512.0f);
        if (m >= 8u) return (u8)(sign | 0x08u);
        return (u8)(sign | (u8)m);
    }
    i32 exp = (i32)((abs_bits >> 23) & 0xffu) - 127;
    u32 mant23 = abs_bits & 0x007fffffu;
    u32 rounded = mant23 + 0x00080000u;
    if ((mant23 & 0x000fffffu) == 0x00080000u && ((mant23 >> 20) & 1u) == 0u) rounded = mant23;
    if (rounded >= 0x00800000u) {
        rounded = 0u;
        exp += 1;
    }
    i32 e4 = exp + 7;
    u32 m3 = (rounded >> 20) & 0x7u;
    if (e4 > 15 || (e4 == 15 && m3 == 7u)) return (u8)(sign | 0x7eu);
    return (u8)(sign | (u8)((e4 << 3) | m3));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
#else
    (void)dst;
    (void)src;
#endif
}

__device__ __forceinline__ void cp_async16_zfill(void* dst, const void* src, i32 src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
#else
    (void)dst;
    (void)src;
    (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_bf16_16816(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_16816(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_16832(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ u32 sw64_byte(u32 row, u32 col_byte) {
    return (row << 6) | (col_byte ^ ((row & 3u) << 4));
}

__device__ __forceinline__ float read_elem_c(const void* c_ptr, u64 idx, u32 c_dtype) {
    if (c_dtype == 0u) return ((const float*)c_ptr)[idx];
    if (c_dtype == 1u) return bf16_to_f32(((const u16*)c_ptr)[idx]);
    if (c_dtype == 2u) return f16_to_f32(((const u16*)c_ptr)[idx]);
    return fp8_e4m3_to_f32(((const u8*)c_ptr)[idx]);
}

__device__ __forceinline__ void write_elem_d(void* d_ptr, u64 idx, float val, u32 d_dtype, float d_sc) {
    if (d_dtype == 0u) {
        ((float*)d_ptr)[idx] = val;
    } else if (d_dtype == 1u) {
        ((u16*)d_ptr)[idx] = f32_to_bf16(val);
    } else if (d_dtype == 2u) {
        ((u16*)d_ptr)[idx] = f32_to_f16(val);
    } else {
        ((u8*)d_ptr)[idx] = f32_to_fp8_e4m3(val * d_sc);
    }
}

__device__ __forceinline__ void write_pair_d(
    void* d_ptr, u64 idx, float v0, float v1, u32 d_dtype, float d_sc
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

__device__ __forceinline__ void tile_swizzle(
    u32 lin, u32 m_tiles, u32 n_tiles, u32& tm, u32& tn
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

__device__ __forceinline__ void sm89_cp_load_hmma64(
    u8* sA_base,
    u8* sB_base,
    const u16* A,
    const u16* B,
    u32 M,
    u32 N,
    u32 K,
    u32 m0,
    u32 n0,
    u32 tid,
    u32 st,
    u32 kt
) {
    u8* sA = sA_base + st * (64u * 32u * 2u);
    u8* sB = sB_base + st * (64u * 32u * 2u);
    u32 k0 = kt * 32u;
#pragma unroll
    for (u32 step = 0u; step < 2u; ++step) {
        u32 idx = tid + step * 128u;
        u32 r = idx >> 2;
        u32 seg = idx & 3u;
        u32 gm = m0 + r;
        u32 gn = n0 + r;
        u32 gk = k0 + (seg << 3);
        u8* da = sA + sw64_byte(r, seg << 4);
        u8* db = sB + sw64_byte(r, seg << 4);
        if (gm < M && gk < K) {
            cp_async16_cg(da, A + (u64)gm * K + gk);
        } else {
            cp_async16_zfill(da, A, 0);
        }
        if (gn < N && gk < K) {
            cp_async16_cg(db, B + (u64)gn * K + gk);
        } else {
            cp_async16_zfill(db, B, 0);
        }
    }
    cp_commit();
}

template <bool IS_BF16, bool FAST_NT>
__device__ __forceinline__ void sm89_hmma_64_core(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    u32 M, u32 N, u32 K,
    u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b,
    float alpha, float beta
) {
    constexpr u32 BM = 64u;
    constexpr u32 BN = 64u;
    constexpr u32 BK = 32u;
    constexpr u32 NS = FAST_NT ? 3u : 1u;
    __shared__ __align__(128) u8 smem[NS * (BM * BK * 2u + BN * BK * 2u)];

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    if (blockIdx.x >= m_tiles * n_tiles) return;
    u32 tm, tn;
    tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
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
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.0f;

    u32 nkt = (K + BK - 1u) / BK;
    if constexpr (FAST_NT) {
        u8* sA_base = smem;
        u8* sB_base = smem + NS * BM * BK * 2u;
        if (nkt > 0u) sm89_cp_load_hmma64(sA_base, sB_base, A, B, M, N, K, m0, n0, tid, 0u, 0u);
        if (nkt > 1u) sm89_cp_load_hmma64(sA_base, sB_base, A, B, M, N, K, m0, n0, tid, 1u, 1u);

        for (u32 kt = 0u; kt < nkt; ++kt) {
            u32 st = kt % NS;
            if (kt + 1u < nkt) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            if (kt + 2u < nkt) {
                sm89_cp_load_hmma64(sA_base, sB_base, A, B, M, N, K, m0, n0, tid, (kt + 2u) % NS, kt + 2u);
            }

            const u8* sA = sA_base + st * (BM * BK * 2u);
            const u8* sB = sB_base + st * (BN * BK * 2u);
#pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                u32 kb = ks << 5;
                u32 af[2][4];
                u32 bf[4][2];
#pragma unroll
                for (u32 mi = 0u; mi < 2u; ++mi) {
                    u32 rr = wm * 32u + mi * 16u + a_row_off;
                    ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                smem_u32(sA + sw64_byte(rr, kb + a_col_byte)));
                }
#pragma unroll
                for (u32 ni2 = 0u; ni2 < 2u; ++ni2) {
                    u32 rr = wn * 32u + ni2 * 16u + a_row_off;
                    ldmatrix_x4(bf[ni2 * 2u][0], bf[ni2 * 2u + 1u][0],
                                bf[ni2 * 2u][1], bf[ni2 * 2u + 1u][1],
                                smem_u32(sB + sw64_byte(rr, kb + a_col_byte)));
                }
#pragma unroll
                for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ++ni) {
                        if constexpr (IS_BF16) {
                            mma_bf16_16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
                        } else {
                            mma_f16_16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
                        }
                    }
                }
            }
        }
    } else {
        u8* sA = smem;
        u8* sB = smem + BM * BK * 2u;
        for (u32 kt = 0u; kt < nkt; ++kt) {
            u32 k0 = kt * BK;
#pragma unroll 4
            for (u32 step = 0u; step < 16u; ++step) {
                u32 idx = tid + step * 128u;
                u32 r = idx >> 5;
                u32 kc = idx & 31u;
                u32 gk = k0 + kc;
                u32 gm = m0 + r;
                u32 gn = n0 + r;
                u16 va = (gm < M && gk < K) ? (trans_a ? A[(u64)gk * M + gm] : A[(u64)gm * K + gk]) : 0u;
                u16 vb = (gn < N && gk < K) ? (trans_b ? B[(u64)gn * K + gk] : B[(u64)gk * N + gn]) : 0u;
                *(u16*)(sA + sw64_byte(r, kc << 1)) = va;
                *(u16*)(sB + sw64_byte(r, kc << 1)) = vb;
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
                    ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                smem_u32(sA + sw64_byte(rr, kb + a_col_byte)));
                }
#pragma unroll
                for (u32 ni2 = 0u; ni2 < 2u; ++ni2) {
                    u32 rr = wn * 32u + ni2 * 16u + a_row_off;
                    ldmatrix_x4(bf[ni2 * 2u][0], bf[ni2 * 2u + 1u][0],
                                bf[ni2 * 2u][1], bf[ni2 * 2u + 1u][1],
                                smem_u32(sB + sw64_byte(rr, kb + a_col_byte)));
                }
#pragma unroll
                for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ++ni) {
                        if constexpr (IS_BF16) {
                            mma_bf16_16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
                        } else {
                            mma_f16_16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
                        }
                    }
                }
            }
            __syncthreads();
        }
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
                        if (has_beta) v0 += beta * read_elem_c(C, idx0, c_dtype);
                        write_elem_d(D, idx0, v0, d_dtype, 1.0f);
                    }
                    if (col + 1u < N) {
                        u64 idx1 = (u64)row * N + col + 1u;
                        float v1 = alpha * acc[mi][ni][h * 2u + 1u];
                        if (has_beta) v1 += beta * read_elem_c(C, idx1, c_dtype);
                        write_elem_d(D, idx1, v1, d_dtype, 1.0f);
                    }
                }
            }
        }
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void sm89_hmma_128_core(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    u32 M, u32 N, u32 K,
    u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    constexpr u32 BM = 128u;
    constexpr u32 BN = 128u;
    constexpr u32 BK = 32u;
    constexpr u32 NS = 2u;
    __shared__ __align__(128) u8 smem[NS * (BM * BK * 2u + BN * BK * 2u)];
    u8* sA_base = smem;
    u8* sB_base = smem + NS * BM * BK * 2u;

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    if (blockIdx.x >= m_tiles * n_tiles) return;
    u32 tm, tn;
    tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
    u32 m0 = tm * BM;
    u32 n0 = tn * BN;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wm = warp >> 1;
    u32 wn = warp & 1u;

    u32 a_row_off = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 a_col_byte = ((lane >> 4) & 1u) << 4;

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.0f;

    u32 nkt = (K + BK - 1u) / BK;
    auto load_stage = [&](u32 st, u32 kt) {
        u8* sA = sA_base + st * (BM * BK * 2u);
        u8* sB = sB_base + st * (BN * BK * 2u);
        u32 k0 = kt * BK;
#pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 idx = tid + step * 256u;
            u32 r = idx >> 2;
            u32 seg = idx & 3u;
            u32 gm = m0 + r;
            u32 gn = n0 + r;
            u32 gk = k0 + (seg << 3);
            u8* da = sA + sw64_byte(r, seg << 4);
            u8* db = sB + sw64_byte(r, seg << 4);
            i32 rem = (gk < K) ? (i32)(((K - gk) < 8u ? (K - gk) : 8u) << 1) : 0;
            if (gm < M && rem == 16) {
                cp_async16_cg(da, A + (u64)gm * K + gk);
            } else if (gm < M && rem > 0) {
                cp_async16_zfill(da, A + (u64)gm * K + gk, rem);
            } else {
                cp_async16_zfill(da, A, 0);
            }
            if (gn < N && rem == 16) {
                cp_async16_cg(db, B + (u64)gn * K + gk);
            } else if (gn < N && rem > 0) {
                cp_async16_zfill(db, B + (u64)gn * K + gk, rem);
            } else {
                cp_async16_zfill(db, B, 0);
            }
        }
        cp_commit();
    };

    if (nkt > 0u) load_stage(0u, 0u);

    for (u32 kt = 0u; kt < nkt; ++kt) {
        u32 st = kt & 1u;
        cp_wait<0>();
        __syncthreads();
        if (kt + 1u < nkt) load_stage(st ^ 1u, kt + 1u);

        const u8* sA = sA_base + st * (BM * BK * 2u);
        const u8* sB = sB_base + st * (BN * BK * 2u);
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ++ks) {
            u32 kb = ks << 5;
            u32 af[2][4];
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
                u32 rr = wm * 32u + mi * 16u + a_row_off;
                ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                            smem_u32(sA + sw64_byte(rr, kb + a_col_byte)));
            }
#pragma unroll
            for (u32 half = 0u; half < 2u; ++half) {
                u32 bf[4][2];
#pragma unroll
                for (u32 p = 0u; p < 2u; ++p) {
                    u32 ni2 = half * 2u + p;
                    u32 rr = wn * 64u + ni2 * 16u + a_row_off;
                    ldmatrix_x4(bf[p * 2u][0], bf[p * 2u + 1u][0],
                                bf[p * 2u][1], bf[p * 2u + 1u][1],
                                smem_u32(sB + sw64_byte(rr, kb + a_col_byte)));
                }
#pragma unroll
                for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ++ni) {
                        if constexpr (IS_BF16) {
                            mma_bf16_16816(acc[mi][half * 4u + ni], af[mi], bf[ni][0], bf[ni][1]);
                        } else {
                            mma_f16_16816(acc[mi][half * 4u + ni], af[mi], bf[ni][0], bf[ni][1]);
                        }
                    }
                }
            }
        }
    }

    u32 g = lane >> 2;
    u32 q = lane & 3u;
    bool has_beta = (beta != 0.0f) && (C != 0);
    bool vec_u16x4 = !has_beta
        && (d_dtype == 1u || d_dtype == 2u)
        && ((N & 3u) == 0u)
        && ((((u64)D) & 7ull) == 0ull);
    bool pair_aligned = ((N & 1u) == 0u) && ((((u64)D) & 7ull) == 0ull);

    if (vec_u16x4) {
        bool is_bf16_out = (d_dtype == 1u);
#pragma unroll
        for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
            for (u32 h = 0u; h < 2u; ++h) {
                u32 row = m0 + wm * 32u + mi * 16u + g + h * 8u;
#pragma unroll
                for (u32 ni = 0u; ni < 8u; ++ni) {
                    float v0 = alpha * acc[mi][ni][h * 2u];
                    float v1 = alpha * acc[mi][ni][h * 2u + 1u];
                    u32 p = is_bf16_out ? f32x2_to_bf16x2(v0, v1) : f32x2_to_f16x2(v0, v1);
                    u32 p_hi = __shfl_xor_sync(0xffffffffu, p, 1);
                    u32 col = n0 + wn * 64u + ni * 8u + (q << 1);
                    if (row < M && (q & 1u) == 0u && col + 3u < N) {
                        *(uint2*)((u16*)D + (u64)row * N + col) = make_uint2(p, p_hi);
                    }
                }
            }
        }
        return;
    }

#pragma unroll
    for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (u32 h = 0u; h < 2u; ++h) {
            u32 row = m0 + wm * 32u + mi * 16u + g + h * 8u;
            if (row >= M) continue;
#pragma unroll
            for (u32 ni = 0u; ni < 8u; ++ni) {
                u32 c_dt = c_dtype;
                u32 d_dt = d_dtype;
                asm("" : "+r"(c_dt), "+r"(d_dt));
                u32 col = n0 + wn * 64u + ni * 8u + (q << 1);
                if (col + 1u < N) {
                    float v0 = alpha * acc[mi][ni][h * 2u];
                    float v1 = alpha * acc[mi][ni][h * 2u + 1u];
                    u64 idx = (u64)row * N + col;
                    if (has_beta) {
                        v0 += beta * read_elem_c(C, idx, c_dt);
                        v1 += beta * read_elem_c(C, idx + 1u, c_dt);
                    }
                    if (pair_aligned) {
                        write_pair_d(D, idx, v0, v1, d_dt, 1.0f);
                    } else {
                        write_elem_d(D, idx, v0, d_dt, 1.0f);
                        write_elem_d(D, idx + 1u, v1, d_dt, 1.0f);
                    }
                } else if (col < N) {
                    float v0 = alpha * acc[mi][ni][h * 2u];
                    u64 idx = (u64)row * N + col;
                    if (has_beta) v0 += beta * read_elem_c(C, idx, c_dt);
                    write_elem_d(D, idx, v0, d_dt, 1.0f);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_bf16_nt(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    sm89_hmma_128_core<true>(A, B, C, D, M, N, K, c_dtype, d_dtype, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128, 2) void nvrtc_gemm_bf16_nt_64(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    sm89_hmma_64_core<true, true>(A, B, C, D, M, N, K, c_dtype, d_dtype, 0u, 1u, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128, 2) void nvrtc_gemm_bf16_gen(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b, float alpha, float beta
) {
    sm89_hmma_64_core<true, false>(A, B, C, D, M, N, K, c_dtype, d_dtype, trans_a, trans_b, alpha, beta);
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_f16_nt(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    sm89_hmma_128_core<false>(A, B, C, D, M, N, K, c_dtype, d_dtype, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128, 2) void nvrtc_gemm_f16_nt_64(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    sm89_hmma_64_core<false, true>(A, B, C, D, M, N, K, c_dtype, d_dtype, 0u, 1u, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128, 2) void nvrtc_gemm_f16_gen(
    const u16* __restrict__ A, const u16* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b, float alpha, float beta
) {
    sm89_hmma_64_core<false, false>(A, B, C, D, M, N, K, c_dtype, d_dtype, trans_a, trans_b, alpha, beta);
}

__device__ __forceinline__ void sm89_cp_load_fp8_64(
    u8* sA_base,
    u8* sB_base,
    const u8* A,
    const u8* B,
    u32 M,
    u32 N,
    u32 K,
    u32 m0,
    u32 n0,
    u32 tid,
    u32 st,
    u32 kt
) {
    u8* sA = sA_base + st * (64u * 64u);
    u8* sB = sB_base + st * (64u * 64u);
    u32 k0 = kt * 64u;
#pragma unroll
    for (u32 step = 0u; step < 2u; ++step) {
        u32 idx = tid + step * 128u;
        u32 r = idx >> 2;
        u32 seg = idx & 3u;
        u32 gm = m0 + r;
        u32 gn = n0 + r;
        u32 gk = k0 + (seg << 4);
        u8* da = sA + sw64_byte(r, seg << 4);
        u8* db = sB + sw64_byte(r, seg << 4);
        if (gm < M && gk < K) {
            cp_async16_cg(da, A + (u64)gm * K + gk);
        } else {
            cp_async16_zfill(da, A, 0);
        }
        if (gn < N && gk < K) {
            cp_async16_cg(db, B + (u64)gn * K + gk);
        } else {
            cp_async16_zfill(db, B, 0);
        }
    }
    cp_commit();
}

template <bool FAST_NT>
__device__ __forceinline__ void sm89_fp8_64_core(
    const u8* __restrict__ A,
    const u8* __restrict__ B,
    const void* __restrict__ C,
    void* __restrict__ D,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const float* __restrict__ d_scale,
    u32 M, u32 N, u32 K,
    u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b,
    float alpha, float beta
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 890)
    (void)A;
    (void)B;
    (void)C;
    (void)D;
    (void)a_scale;
    (void)b_scale;
    (void)d_scale;
    (void)M;
    (void)N;
    (void)K;
    (void)c_dtype;
    (void)d_dtype;
    (void)trans_a;
    (void)trans_b;
    (void)alpha;
    (void)beta;
    return;
#else
    constexpr u32 BM = 64u;
    constexpr u32 BN = 64u;
    constexpr u32 BK = 64u;
    constexpr u32 NS = FAST_NT ? 3u : 1u;
    __shared__ __align__(128) u8 smem[NS * (BM * BK + BN * BK)];

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    if (blockIdx.x >= m_tiles * n_tiles) return;
    u32 tm, tn;
    tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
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
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[i][j][l] = 0.0f;

    u32 nkt = (K + BK - 1u) / BK;
    if constexpr (FAST_NT) {
        u8* sA_base = smem;
        u8* sB_base = smem + NS * BM * BK;
        if (nkt > 0u) sm89_cp_load_fp8_64(sA_base, sB_base, A, B, M, N, K, m0, n0, tid, 0u, 0u);
        if (nkt > 1u) sm89_cp_load_fp8_64(sA_base, sB_base, A, B, M, N, K, m0, n0, tid, 1u, 1u);

        for (u32 kt = 0u; kt < nkt; ++kt) {
            u32 st = kt % NS;
            if (kt + 1u < nkt) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            if (kt + 2u < nkt) {
                sm89_cp_load_fp8_64(sA_base, sB_base, A, B, M, N, K, m0, n0, tid, (kt + 2u) % NS, kt + 2u);
            }

            const u8* sA = sA_base + st * (BM * BK);
            const u8* sB = sB_base + st * (BN * BK);
#pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                u32 kb = ks << 5;
                u32 af[2][4];
                u32 bf[4][2];
#pragma unroll
                for (u32 mi = 0u; mi < 2u; ++mi) {
                    u32 rr = wm * 32u + mi * 16u + a_row_off;
                    ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                smem_u32(sA + sw64_byte(rr, kb + a_col_byte)));
                }
#pragma unroll
                for (u32 ni2 = 0u; ni2 < 2u; ++ni2) {
                    u32 rr = wn * 32u + ni2 * 16u + a_row_off;
                    ldmatrix_x4(bf[ni2 * 2u][0], bf[ni2 * 2u + 1u][0],
                                bf[ni2 * 2u][1], bf[ni2 * 2u + 1u][1],
                                smem_u32(sB + sw64_byte(rr, kb + a_col_byte)));
                }
#pragma unroll
                for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ++ni) {
                        mma_fp8_16832(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
                    }
                }
            }
        }
    } else {
        u8* sA = smem;
        u8* sB = smem + BM * BK;
        for (u32 kt = 0u; kt < nkt; ++kt) {
            u32 k0 = kt * BK;
#pragma unroll 4
            for (u32 step = 0u; step < 32u; ++step) {
                u32 idx = tid + step * 128u;
                u32 r = idx >> 6;
                u32 kc = idx & 63u;
                u32 gk = k0 + kc;
                u32 gm = m0 + r;
                u32 gn = n0 + r;
                u8 va = (gm < M && gk < K) ? (trans_a ? A[(u64)gk * M + gm] : A[(u64)gm * K + gk]) : 0u;
                u8 vb = (gn < N && gk < K) ? (trans_b ? B[(u64)gn * K + gk] : B[(u64)gk * N + gn]) : 0u;
                sA[sw64_byte(r, kc)] = va;
                sB[sw64_byte(r, kc)] = vb;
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
                    ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                smem_u32(sA + sw64_byte(rr, kb + a_col_byte)));
                }
#pragma unroll
                for (u32 ni2 = 0u; ni2 < 2u; ++ni2) {
                    u32 rr = wn * 32u + ni2 * 16u + a_row_off;
                    ldmatrix_x4(bf[ni2 * 2u][0], bf[ni2 * 2u + 1u][0],
                                bf[ni2 * 2u][1], bf[ni2 * 2u + 1u][1],
                                smem_u32(sB + sw64_byte(rr, kb + a_col_byte)));
                }
#pragma unroll
                for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                    for (u32 ni = 0u; ni < 4u; ++ni) {
                        mma_fp8_16832(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
                    }
                }
            }
            __syncthreads();
        }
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
                        if (has_beta) v0 += beta * read_elem_c(C, idx0, c_dtype);
                        write_elem_d(D, idx0, v0, d_dtype, sd);
                    }
                    if (col + 1u < N) {
                        u64 idx1 = (u64)row * N + col + 1u;
                        float v1 = ab_scale * acc[mi][ni][h * 2u + 1u];
                        if (has_beta) v1 += beta * read_elem_c(C, idx1, c_dtype);
                        write_elem_d(D, idx1, v1, d_dtype, sd);
                    }
                }
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(128, 2) void nvrtc_gemm_fp8_nt(
    const u8* __restrict__ A, const u8* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    const float* __restrict__ a_scale, const float* __restrict__ b_scale,
    const float* __restrict__ d_scale,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    float alpha, float beta
) {
    sm89_fp8_64_core<true>(A, B, C, D, a_scale, b_scale, d_scale, M, N, K, c_dtype, d_dtype, 0u, 1u, alpha, beta);
}

extern "C" __global__ __launch_bounds__(128, 2) void nvrtc_gemm_fp8_gen(
    const u8* __restrict__ A, const u8* __restrict__ B,
    const void* __restrict__ C, void* __restrict__ D,
    const float* __restrict__ a_scale, const float* __restrict__ b_scale,
    const float* __restrict__ d_scale,
    u32 M, u32 N, u32 K, u32 c_dtype, u32 d_dtype,
    u32 trans_a, u32 trans_b, float alpha, float beta
) {
    sm89_fp8_64_core<false>(A, B, C, D, a_scale, b_scale, d_scale, M, N, K, c_dtype, d_dtype, trans_a, trans_b, alpha, beta);
}

extern "C" __global__ __launch_bounds__(256, 2) void nvrtc_gemm_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    float* __restrict__ D,
    u32 M, u32 N, u32 K,
    u32 trans_a, u32 trans_b,
    float alpha, float beta
) {
    constexpr u32 BM = 64u;
    constexpr u32 BN = 64u;
    constexpr u32 BK = 16u;
    __shared__ float sA[2][BK][BM + 4u];
    __shared__ float sB[2][BK][BN + 4u];

    u32 m_tiles = (M + BM - 1u) / BM;
    u32 n_tiles = (N + BN - 1u) / BN;
    u32 tm, tn;
    tile_swizzle(blockIdx.x, m_tiles, n_tiles, tm, tn);
    u32 m0 = tm * BM;
    u32 n0 = tn * BN;

    u32 tid = threadIdx.x;
    u32 ty = tid >> 4;
    u32 tx = tid & 15u;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    u32 nkt = (K + BK - 1u) / BK;

    auto load_tile = [&](u32 st, u32 kt) {
        u32 k0 = kt * BK;
#pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            u32 idx = tid + p * 256u;
            u32 r = idx >> 4;
            u32 kc = idx & 15u;
            u32 gk = k0 + kc;
            u32 gm = m0 + r;
            u32 gn = n0 + r;
            float va = 0.0f;
            if (gm < M && gk < K) {
                va = trans_a ? A[(u64)gk * M + gm] : A[(u64)gm * K + gk];
            }
            float vb = 0.0f;
            if (gn < N && gk < K) {
                vb = trans_b ? B[(u64)gn * K + gk] : B[(u64)gk * N + gn];
            }
            sA[st][kc][r] = va;
            sB[st][kc][r] = vb;
        }
    };

    if (nkt > 0u) {
        load_tile(0u, 0u);
        __syncthreads();
    }

    for (u32 kt = 0u; kt < nkt; ++kt) {
        u32 st = kt & 1u;
#pragma unroll
        for (u32 kk = 0u; kk < BK; ++kk) {
            float ra[4];
            float rb[4];
#pragma unroll
            for (u32 i = 0u; i < 4u; ++i) ra[i] = sA[st][kk][ty * 4u + i];
#pragma unroll
            for (u32 j = 0u; j < 4u; ++j) rb[j] = sB[st][kk][tx * 4u + j];
#pragma unroll
            for (u32 i = 0u; i < 4u; ++i)
#pragma unroll
                for (u32 j = 0u; j < 4u; ++j) acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
        }
        if (kt + 1u < nkt) {
            __syncthreads();
            load_tile(st ^ 1u, kt + 1u);
            __syncthreads();
        }
    }

    bool has_beta = (beta != 0.0f);
#pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32 row = m0 + ty * 4u + i;
        if (row >= M) continue;
#pragma unroll
        for (u32 j = 0u; j < 4u; ++j) {
            u32 col = n0 + tx * 4u + j;
            if (col >= N) continue;
            u64 idx = (u64)row * N + col;
            float v = alpha * acc[i][j];
            if (has_beta) v += beta * C[idx];
            D[idx] = v;
        }
    }
}
"#;

fn dtype_code(dt: DType) -> Result<u32, CudaError> {
    match dt {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        DType::Fp8E4m3 => Ok(3),
        other => Err(CudaError::Unsupported(format!(
            "NvrtcGemmBackend does not support {other:?}"
        ))),
    }
}

fn load_fn(rt: &CudaRuntime, module: CuModule, name: &str) -> Result<CuFunction, CudaError> {
    let cname = CString::new(name).unwrap();
    let mut f: CuFunction = std::ptr::null_mut();
    unsafe {
        cu_ok((rt.api.cu_module_get_function)(
            &mut f,
            module,
            cname.as_ptr(),
        ))?;
    }
    Ok(f)
}

pub struct NvrtcGemmBackend {
    rt: Arc<CudaRuntime>,
    module: CuModule,
    backend_name: &'static str,
    num_sms: u32,
    supports_fp8_tc: bool,
    bf16_nt: CuFunction,
    bf16_nt_64: CuFunction,
    bf16_gen: CuFunction,
    f16_nt: CuFunction,
    f16_nt_64: CuFunction,
    f16_gen: CuFunction,
    fp8_nt: CuFunction,
    fp8_gen: CuFunction,
    f32_fn: CuFunction,
    pub cache_hit: bool,
}

unsafe impl Send for NvrtcGemmBackend {}
unsafe impl Sync for NvrtcGemmBackend {}

impl NvrtcGemmBackend {
    pub fn new(rt: impl CudaRuntimeRef, cache_dir: Option<&Path>) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        let caps = rt.caps();
        let (src, arch, backend_name, supports_fp8_tc) = if caps.mxfp_block_tc {
            (
                NVRTC_GEMM_SRC,
                rt.info.arch_accelerated(),
                "nvrtc-sm120",
                true,
            )
        } else if caps.tc_sm80 {
            (
                NVRTC_GEMM_SM89_SRC,
                rt.info.arch_accelerated(),
                "nvrtc-sm89",
                caps.fp8_tc,
            )
        } else {
            (
                NVRTC_GEMM_SM89_SRC,
                "compute_80".to_string(),
                "nvrtc-sm89",
                false,
            )
        };
        Self::new_from_source(rt, src, &arch, backend_name, supports_fp8_tc, cache_dir)
    }

    pub fn new_sm89_ptx(
        rt: impl CudaRuntimeRef,
        cache_dir: Option<&Path>,
    ) -> Result<Self, CudaError> {
        Self::new_from_source(
            rt.into_runtime_arc(),
            NVRTC_GEMM_SM89_SRC,
            "compute_89",
            "nvrtc-sm89",
            true,
            cache_dir,
        )
    }

    pub fn new_sm80_ptx(
        rt: impl CudaRuntimeRef,
        cache_dir: Option<&Path>,
    ) -> Result<Self, CudaError> {
        Self::new_from_source(
            rt.into_runtime_arc(),
            NVRTC_GEMM_SM89_SRC,
            "compute_80",
            "nvrtc-sm89",
            false,
            cache_dir,
        )
    }

    pub fn compile_sm89_gemm_cubin(nvrtc: &NvrtcApi) -> Result<Vec<u8>, CudaError> {
        Self::compile_sm8x_gemm_cubin(nvrtc, "sm_89")
    }

    pub fn compile_sm86_gemm_cubin(nvrtc: &NvrtcApi) -> Result<Vec<u8>, CudaError> {
        Self::compile_sm8x_gemm_cubin(nvrtc, "sm_86")
    }

    pub fn compile_sm120_gemm_cubin(nvrtc: &NvrtcApi) -> Result<Vec<u8>, CudaError> {
        let cache_dir = crate::default_nvrtc_cache_dir();
        let prog =
            nvrtc.compile_cached_with_driver(NVRTC_GEMM_SRC, "sm_120a", 0, cache_dir.as_deref())?;
        if !prog.is_cubin {
            return Err(CudaError::Unsupported(
                "NVRTC failed to emit sm_120a CUBIN for NVRTC_GEMM_SRC".into(),
            ));
        }
        Ok(prog.image)
    }

    fn compile_sm8x_gemm_cubin(nvrtc: &NvrtcApi, arch: &str) -> Result<Vec<u8>, CudaError> {
        let cache_dir = crate::default_nvrtc_cache_dir();
        let prog =
            nvrtc.compile_cached_with_driver(NVRTC_GEMM_SM89_SRC, arch, 0, cache_dir.as_deref())?;
        if !prog.is_cubin {
            return Err(CudaError::Unsupported(format!(
                "NVRTC failed to emit {arch} CUBIN for NVRTC_GEMM_SM89_SRC"
            )));
        }
        Ok(prog.image)
    }

    fn new_from_source(
        rt: Arc<CudaRuntime>,
        src: &str,
        arch: &str,
        backend_name: &'static str,
        supports_fp8_tc: bool,
        cache_dir: Option<&Path>,
    ) -> Result<Self, CudaError> {
        rt.bind_current_thread()?;
        let nvrtc = NvrtcApi::load()?;
        let default_cache = if cache_dir.is_none() {
            crate::default_nvrtc_cache_dir()
        } else {
            None
        };
        let eff_cache = cache_dir.or(default_cache.as_deref());
        let prog =
            nvrtc.compile_cached_with_driver(src, arch, rt.info.driver_version, eff_cache)?;
        let (module, prog) =
            nvrtc.load_module_with_cache_fallback(&rt, prog, src, arch, eff_cache)?;
        let res = (|| -> Result<Self, CudaError> {
            let bf16_nt = load_fn(&rt, module, "nvrtc_gemm_bf16_nt")?;
            let bf16_nt_64 = load_fn(&rt, module, "nvrtc_gemm_bf16_nt_64")?;
            let bf16_gen = load_fn(&rt, module, "nvrtc_gemm_bf16_gen")?;
            let f16_nt = load_fn(&rt, module, "nvrtc_gemm_f16_nt")?;
            let f16_nt_64 = load_fn(&rt, module, "nvrtc_gemm_f16_nt_64")?;
            let f16_gen = load_fn(&rt, module, "nvrtc_gemm_f16_gen")?;
            let fp8_nt = load_fn(&rt, module, "nvrtc_gemm_fp8_nt")?;
            let fp8_gen = load_fn(&rt, module, "nvrtc_gemm_fp8_gen")?;
            let f32_fn = load_fn(&rt, module, "nvrtc_gemm_f32")?;
            for f in [bf16_nt, bf16_nt_64, f16_nt, f16_nt_64] {
                unsafe {
                    let _ = (rt.api.cu_func_set_attribute)(f, 9, 100);
                }
            }
            let num_sms = (rt.info.sm_count as u32).max(1);
            Ok(Self {
                rt: Arc::clone(&rt),
                module,
                backend_name,
                num_sms,
                supports_fp8_tc,
                bf16_nt,
                bf16_nt_64,
                bf16_gen,
                f16_nt,
                f16_nt_64,
                f16_gen,
                fp8_nt,
                fp8_gen,
                f32_fn,
                cache_hit: prog.cache_hit,
            })
        })();
        if res.is_err() {
            unsafe {
                let _ = (rt.api.cu_module_unload)(module);
            }
        }
        res
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn kernel_resource_stats(&self) -> Vec<(&'static str, i32, i32, i32)> {
        let funcs: [(&'static str, CuFunction); 9] = [
            ("nvrtc_gemm_bf16_nt", self.bf16_nt),
            ("nvrtc_gemm_bf16_nt_64", self.bf16_nt_64),
            ("nvrtc_gemm_bf16_gen", self.bf16_gen),
            ("nvrtc_gemm_f16_nt", self.f16_nt),
            ("nvrtc_gemm_f16_nt_64", self.f16_nt_64),
            ("nvrtc_gemm_f16_gen", self.f16_gen),
            ("nvrtc_gemm_fp8_nt", self.fp8_nt),
            ("nvrtc_gemm_fp8_gen", self.fp8_gen),
            ("nvrtc_gemm_f32", self.f32_fn),
        ];
        let mut out = Vec::with_capacity(funcs.len());
        for (name, f) in funcs {
            let mut regs = 0i32;
            let mut local = 0i32;
            let mut smem = 0i32;
            unsafe {
                let _ = (self.rt.api.cu_func_get_attribute)(&mut regs, 4, f);
                let _ = (self.rt.api.cu_func_get_attribute)(&mut local, 3, f);
                let _ = (self.rt.api.cu_func_get_attribute)(&mut smem, 1, f);
            }
            out.push((name, regs, local, smem));
        }
        out
    }

    pub fn matmul_nt(&self, stream: CuStream, op: GemmOp) -> Result<(), CudaError> {
        self.matmul_ex(
            stream,
            GemmExOp {
                m: op.m,
                n: op.n,
                k: op.k,
                a: op.a,
                b: op.b,
                c: op.c,
                d: op.c,
                a_dtype: op.dtype,
                b_dtype: op.dtype,
                c_dtype: op.dtype,
                d_dtype: op.dtype,
                trans_a: false,
                trans_b: true,
                alpha: 1.0,
                beta: 0.0,
                a_scale: None,
                b_scale: None,
                d_scale: None,
            },
        )
    }

    pub fn matmul_ex(&self, stream: CuStream, op: GemmExOp) -> Result<(), CudaError> {
        if op.m == 0 || op.n == 0 || op.k == 0 {
            return Ok(());
        }
        if op.a_dtype != op.b_dtype {
            return Err(CudaError::Unsupported(format!(
                "NvrtcGemmBackend mismatched input dtypes {:?} vs {:?}",
                op.a_dtype, op.b_dtype
            )));
        }
        let mut m = op.m as u32;
        let mut n = op.n as u32;
        let mut k = op.k as u32;
        let mut a = op.a;
        let mut b = op.b;
        let mut c = if op.beta == 0.0 { 0 } else { op.c };
        let mut d = op.d;
        let mut c_dt = dtype_code(op.c_dtype)?;
        let mut d_dt = dtype_code(op.d_dtype)?;
        let mut trans_a = u32::from(op.trans_a);
        let mut trans_b = u32::from(op.trans_b);
        let mut alpha = op.alpha;
        let mut beta = op.beta;

        match op.a_dtype {
            DType::F32 => {
                if op.c_dtype != DType::F32 || op.d_dtype != DType::F32 {
                    return Err(CudaError::Unsupported(format!(
                        "NvrtcGemmBackend F32 requires F32 output, got {:?}/{:?}",
                        op.c_dtype, op.d_dtype
                    )));
                }
                let grid_x = m.div_ceil(64) * n.div_ceil(64);
                let mut args: [*mut c_void; 11] = [
                    &mut a as *mut CuDevicePtr as *mut c_void,
                    &mut b as *mut CuDevicePtr as *mut c_void,
                    &mut c as *mut CuDevicePtr as *mut c_void,
                    &mut d as *mut CuDevicePtr as *mut c_void,
                    &mut m as *mut u32 as *mut c_void,
                    &mut n as *mut u32 as *mut c_void,
                    &mut k as *mut u32 as *mut c_void,
                    &mut trans_a as *mut u32 as *mut c_void,
                    &mut trans_b as *mut u32 as *mut c_void,
                    &mut alpha as *mut f32 as *mut c_void,
                    &mut beta as *mut f32 as *mut c_void,
                ];
                unsafe {
                    cu_ok((self.rt.api.cu_launch_kernel)(
                        self.f32_fn,
                        grid_x,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ))
                }
            }
            DType::Bf16 | DType::F16 => {
                let is_sm120_gemm = self.backend_name == "nvrtc-sm120";
                let is_bf16 = op.a_dtype == DType::Bf16;
                let fast_nt = !op.trans_a
                    && op.trans_b
                    && op.k.is_multiple_of(8)
                    && (op.a & 15) == 0
                    && (op.b & 15) == 0;
                if fast_nt {
                    let tiles_128 = m.div_ceil(128).saturating_mul(n.div_ceil(128));
                    let use_64 = if is_sm120_gemm {
                        op.n <= 768 || tiles_128 < 256
                    } else {
                        tiles_128 < 2u32.saturating_mul(self.num_sms)
                    };
                    let (func, grid_x, block_x) = if use_64 {
                        (
                            if is_bf16 {
                                self.bf16_nt_64
                            } else {
                                self.f16_nt_64
                            },
                            m.div_ceil(64) * n.div_ceil(64),
                            128u32,
                        )
                    } else {
                        (
                            if is_bf16 { self.bf16_nt } else { self.f16_nt },
                            tiles_128,
                            256u32,
                        )
                    };
                    let mut args: [*mut c_void; 11] = [
                        &mut a as *mut CuDevicePtr as *mut c_void,
                        &mut b as *mut CuDevicePtr as *mut c_void,
                        &mut c as *mut CuDevicePtr as *mut c_void,
                        &mut d as *mut CuDevicePtr as *mut c_void,
                        &mut m as *mut u32 as *mut c_void,
                        &mut n as *mut u32 as *mut c_void,
                        &mut k as *mut u32 as *mut c_void,
                        &mut c_dt as *mut u32 as *mut c_void,
                        &mut d_dt as *mut u32 as *mut c_void,
                        &mut alpha as *mut f32 as *mut c_void,
                        &mut beta as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        cu_ok((self.rt.api.cu_launch_kernel)(
                            func,
                            grid_x,
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            0,
                            stream,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))
                    }
                } else {
                    let (grid_x, block_x) = if is_sm120_gemm {
                        (m.div_ceil(128) * n.div_ceil(128), 256u32)
                    } else {
                        (m.div_ceil(64) * n.div_ceil(64), 128u32)
                    };
                    let func = if is_bf16 { self.bf16_gen } else { self.f16_gen };
                    let mut args: [*mut c_void; 13] = [
                        &mut a as *mut CuDevicePtr as *mut c_void,
                        &mut b as *mut CuDevicePtr as *mut c_void,
                        &mut c as *mut CuDevicePtr as *mut c_void,
                        &mut d as *mut CuDevicePtr as *mut c_void,
                        &mut m as *mut u32 as *mut c_void,
                        &mut n as *mut u32 as *mut c_void,
                        &mut k as *mut u32 as *mut c_void,
                        &mut c_dt as *mut u32 as *mut c_void,
                        &mut d_dt as *mut u32 as *mut c_void,
                        &mut trans_a as *mut u32 as *mut c_void,
                        &mut trans_b as *mut u32 as *mut c_void,
                        &mut alpha as *mut f32 as *mut c_void,
                        &mut beta as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        cu_ok((self.rt.api.cu_launch_kernel)(
                            func,
                            grid_x,
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            0,
                            stream,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))
                    }
                }
            }
            DType::Fp8E4m3 => {
                if !self.supports_fp8_tc {
                    return Err(CudaError::Unsupported(
                        "NvrtcGemmBackend Fp8E4m3 requires sm_89+ fp8_tc".to_string(),
                    ));
                }
                let is_sm120_gemm = self.backend_name == "nvrtc-sm120";
                let (grid_x, block_x) = if is_sm120_gemm {
                    (m.div_ceil(128) * n.div_ceil(128), 256u32)
                } else {
                    (m.div_ceil(64) * n.div_ceil(64), 128u32)
                };
                let mut a_sc = op.a_scale.unwrap_or(0);
                let mut b_sc = op.b_scale.unwrap_or(0);
                let mut d_sc = op.d_scale.unwrap_or(0);
                let fast_nt = !op.trans_a
                    && op.trans_b
                    && op.k.is_multiple_of(16)
                    && (op.a & 15) == 0
                    && (op.b & 15) == 0;
                if fast_nt {
                    let mut args: [*mut c_void; 14] = [
                        &mut a as *mut CuDevicePtr as *mut c_void,
                        &mut b as *mut CuDevicePtr as *mut c_void,
                        &mut c as *mut CuDevicePtr as *mut c_void,
                        &mut d as *mut CuDevicePtr as *mut c_void,
                        &mut a_sc as *mut CuDevicePtr as *mut c_void,
                        &mut b_sc as *mut CuDevicePtr as *mut c_void,
                        &mut d_sc as *mut CuDevicePtr as *mut c_void,
                        &mut m as *mut u32 as *mut c_void,
                        &mut n as *mut u32 as *mut c_void,
                        &mut k as *mut u32 as *mut c_void,
                        &mut c_dt as *mut u32 as *mut c_void,
                        &mut d_dt as *mut u32 as *mut c_void,
                        &mut alpha as *mut f32 as *mut c_void,
                        &mut beta as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        cu_ok((self.rt.api.cu_launch_kernel)(
                            self.fp8_nt,
                            grid_x,
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            0,
                            stream,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))
                    }
                } else {
                    let mut args: [*mut c_void; 16] = [
                        &mut a as *mut CuDevicePtr as *mut c_void,
                        &mut b as *mut CuDevicePtr as *mut c_void,
                        &mut c as *mut CuDevicePtr as *mut c_void,
                        &mut d as *mut CuDevicePtr as *mut c_void,
                        &mut a_sc as *mut CuDevicePtr as *mut c_void,
                        &mut b_sc as *mut CuDevicePtr as *mut c_void,
                        &mut d_sc as *mut CuDevicePtr as *mut c_void,
                        &mut m as *mut u32 as *mut c_void,
                        &mut n as *mut u32 as *mut c_void,
                        &mut k as *mut u32 as *mut c_void,
                        &mut c_dt as *mut u32 as *mut c_void,
                        &mut d_dt as *mut u32 as *mut c_void,
                        &mut trans_a as *mut u32 as *mut c_void,
                        &mut trans_b as *mut u32 as *mut c_void,
                        &mut alpha as *mut f32 as *mut c_void,
                        &mut beta as *mut f32 as *mut c_void,
                    ];
                    unsafe {
                        cu_ok((self.rt.api.cu_launch_kernel)(
                            self.fp8_gen,
                            grid_x,
                            1,
                            1,
                            block_x,
                            1,
                            1,
                            0,
                            stream,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ))
                    }
                }
            }
            other => Err(CudaError::Unsupported(format!(
                "NvrtcGemmBackend does not support {other:?}"
            ))),
        }
    }
}

impl GemmBackend for NvrtcGemmBackend {
    fn name(&self) -> &'static str {
        self.backend_name
    }

    fn matmul(&self, stream: CuStream, op: GemmOp) -> Result<(), CudaError> {
        self.matmul_ex(
            stream,
            GemmExOp {
                m: op.m,
                n: op.n,
                k: op.k,
                a: op.a,
                b: op.b,
                c: op.c,
                d: op.c,
                a_dtype: op.dtype,
                b_dtype: op.dtype,
                c_dtype: op.dtype,
                d_dtype: op.dtype,
                trans_a: false,
                trans_b: false,
                alpha: 1.0,
                beta: 0.0,
                a_scale: None,
                b_scale: None,
                d_scale: None,
            },
        )
    }
}

impl Drop for NvrtcGemmBackend {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ = self.rt.bind_current_thread();
            unsafe {
                let _ = (self.rt.api.cu_module_unload)(self.module);
            }
        }
    }
}
