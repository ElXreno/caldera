pub const SM120_NVFP4_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;

__device__ __forceinline__ void pdl_wait(u32 enable_pdl) {
    if (enable_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
}

__device__ __forceinline__ void pdl_launch_dependents(u32 enable_pdl) {
    if (enable_pdl) {
        asm volatile("griddepcontrol.launch_dependents;" :::);
    }
}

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

__device__ __forceinline__ u16 f32x2_to_e4m3x2(float lo, float hi) {
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ u8 f32_to_e4m3(float x) {
    return (u8)(f32x2_to_e4m3x2(x, 0.0f) & 0xffu);
}

__device__ __forceinline__ float e4m3_to_f32(u8 b) {
    u16 pair = (u16)b;
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    u16 h0 = (u16)(h2 & 0xffffu);
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h0));
    return out;
}

__device__ __forceinline__ u8 f32x2_to_e2m1x2(float lo, float hi) {
    u16 c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c) : "f"(lo), "f"(hi));
    return (u8)(c & 0xffu);
}

__device__ __forceinline__ void e2m1x2_to_f32x2(u8 code_byte, float& lo, float& hi) {
    u16 c = (u16)code_byte;
    u32 h2;
    asm("{ .reg .b8 t, pad; mov.b16 {t, pad}, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(h2) : "h"(c));
    u16 h0 = (u16)(h2 & 0xffffu);
    u16 h1 = (u16)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(h1));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ uint4 ld_nc16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ u32 ld_nc_u32(const void* p) {
    u32 v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void quad_transpose(u32 (&w)[4], i32 q) {
#pragma unroll
    for (i32 x = 2; x >= 1; x >>= 1) {
#pragma unroll
        for (i32 a = 0; a < 4; ++a) {
            if (a & x) continue;
            bool hi = (q & x) != 0;
            u32 got = __shfl_xor_sync(0xffffffffu, hi ? w[a] : w[a | x], x);
            if (hi) w[a] = got;
            else w[a | x] = got;
        }
    }
}

__device__ __forceinline__ void ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(u32& r0, u32& r1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void mma_nvf4_16864(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1, u32 sfa, u32 sfb
) {
    constexpr u16 kId = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

__device__ __forceinline__ void mbar_init(u64* b, u32 arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(arrivals) : "memory");
}

__device__ __forceinline__ void mbar_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbar_wait(u64* b, u32 phase) {
    const u32 ticks = 0x989680u;
    asm volatile(
        "{\n"
        ".reg .pred done;\n"
        "wait_loop_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
        "@done bra wait_done_%=;\n"
        "bra wait_loop_%=;\n"
        "wait_done_%=:\n"
        "}\n"
        :: "r"(smem_u32(b)), "r"(phase), "r"(ticks) : "memory");
}

__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(u64* b, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void fence_reads_before_refill() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

struct __align__(64) NvFp4TmaDesc {
    u64 w[16];
};

__device__ __forceinline__ void tma_load_2d(
    void* dst, const NvFp4TmaDesc* map, i32 c0, i32 c1, u64* bar
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ u64 nvfp4_plane_scale_off(u32 row, u32 k64, u32 n_k64) {
    return (((u64)(row >> 7) * (u64)n_k64 + (u64)k64) << 9)
         + (u64)((row & 31u) << 4)
         + (u64)(((row >> 5) & 3u) << 2);
}

extern "C" __global__ void nvfp4_blocks_to_planes(
    const u8* __restrict__ src_blocks,
    u8* __restrict__ dst_planes,
    u32 rows,
    u32 k,
    u32 ggml_interleaved,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 n_k64 = k >> 6;
    u64 total = (u64)rows * (u64)n_k64;
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx < total) {
        u32 r = (u32)(idx / (u64)n_k64);
        u32 c = (u32)(idx - (u64)r * (u64)n_k64);
        u8* dst_codes = dst_planes + (u64)r * (u64)(k >> 1) + (u64)c * 32ull;
        u8* dst_scales = dst_planes + (u64)rows * (u64)(k >> 1);
        u32 sc_pack = 0u;
        if (ggml_interleaved) {
            const u8* blk = src_blocks + idx * 36ull;
            sc_pack = (u32)blk[0] | ((u32)blk[1] << 8) | ((u32)blk[2] << 16) | ((u32)blk[3] << 24);
            const u8* qs = blk + 4;
#pragma unroll
            for (u32 s = 0u; s < 4u; ++s) {
#pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    u8 b0 = qs[s * 8u + 2u * j];
                    u8 b1 = qs[s * 8u + 2u * j + 1u];
                    dst_codes[s * 8u + j] = (b0 & 0x0fu) | ((b1 & 0x0fu) << 4);
                    dst_codes[s * 8u + 4u + j] = (b0 >> 4) | (b1 & 0xf0u);
                }
            }
        } else {
            const u8* blk16 = src_blocks + idx * 36ull;
            u8 s0 = blk16[0];
            u8 s1 = blk16[9];
            u8 s2 = blk16[18];
            u8 s3 = blk16[27];
            sc_pack = (u32)s0 | ((u32)s1 << 8) | ((u32)s2 << 16) | ((u32)s3 << 24);
#pragma unroll
            for (u32 s = 0u; s < 4u; ++s) {
                const u8* p = blk16 + s * 9u + 1u;
#pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    dst_codes[s * 8u + j] = p[j];
                }
            }
        }
        *(u32*)(dst_scales + nvfp4_plane_scale_off(r, c, n_k64)) = sc_pack;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void nvfp4_quantize_act_decode(
    const void* __restrict__ x,
    u8* __restrict__ out_codes,
    u32* __restrict__ out_scales,
    float* __restrict__ out_gs,
    u32 m,
    u32 k,
    u32 x_bf16,
    u32 num_terms,
    u32 pdl
) {
    pdl_wait(pdl);
    __shared__ float warp_max[8];
    __shared__ float row_g0;
    u32 row = blockIdx.x;
    if (row >= m) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    float local_max = 0.0f;
    if (x_bf16) {
        const u16* xr = (const u16*)x + (u64)row * (u64)k;
        u32 n8 = k >> 3;
        for (u32 i = tid; i < n8; i += 256u) {
            uint4 u = *(const uint4*)(xr + (i << 3));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.x & 0xffffu))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.x >> 16))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.y & 0xffffu))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.y >> 16))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.z & 0xffffu))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.z >> 16))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.w & 0xffffu))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.w >> 16))));
        }
    } else {
        const float* xr = (const float*)x + (u64)row * (u64)k;
        u32 n4 = k >> 2;
        for (u32 i = tid; i < n4; i += 256u) {
            float4 v = *(const float4*)(xr + (i << 2));
            local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(v.z), fabsf(v.w)));
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    }
    if (lane == 0u) warp_max[warp] = local_max;
    __syncthreads();
    if (tid == 0u) {
        float am = warp_max[0];
#pragma unroll
        for (u32 w = 1u; w < 8u; ++w) am = fmaxf(am, warp_max[w]);
        float g = am * (1.0f / (6.0f * 448.0f));
        row_g0 = g;
        out_gs[row] = g;
    }
    __syncthreads();

    float g0 = row_g0;
    u32 n_g16 = k >> 4;
    u32 n_k64 = k >> 6;
    u64 row_code_stride = (u64)(k >> 1);
    u32 q = tid & 3u;
    for (u32 g16 = tid; g16 < n_g16; g16 += 256u) {
        float r[16];
        if (x_bf16) {
            const u16* xp = (const u16*)x + (u64)row * (u64)k + ((u64)g16 << 4);
            uint4 u0 = *(const uint4*)xp;
            uint4 u1 = *(const uint4*)(xp + 8);
            r[0] = bf16_to_f32((u16)(u0.x & 0xffffu));
            r[1] = bf16_to_f32((u16)(u0.x >> 16));
            r[2] = bf16_to_f32((u16)(u0.y & 0xffffu));
            r[3] = bf16_to_f32((u16)(u0.y >> 16));
            r[4] = bf16_to_f32((u16)(u0.z & 0xffffu));
            r[5] = bf16_to_f32((u16)(u0.z >> 16));
            r[6] = bf16_to_f32((u16)(u0.w & 0xffffu));
            r[7] = bf16_to_f32((u16)(u0.w >> 16));
            r[8] = bf16_to_f32((u16)(u1.x & 0xffffu));
            r[9] = bf16_to_f32((u16)(u1.x >> 16));
            r[10] = bf16_to_f32((u16)(u1.y & 0xffffu));
            r[11] = bf16_to_f32((u16)(u1.y >> 16));
            r[12] = bf16_to_f32((u16)(u1.z & 0xffffu));
            r[13] = bf16_to_f32((u16)(u1.z >> 16));
            r[14] = bf16_to_f32((u16)(u1.w & 0xffffu));
            r[15] = bf16_to_f32((u16)(u1.w >> 16));
        } else {
            const float* xp = (const float*)x + (u64)row * (u64)k + ((u64)g16 << 4);
            float4 f0 = *(const float4*)xp;
            float4 f1 = *(const float4*)(xp + 4);
            float4 f2 = *(const float4*)(xp + 8);
            float4 f3 = *(const float4*)(xp + 12);
            r[0] = f0.x; r[1] = f0.y; r[2] = f0.z; r[3] = f0.w;
            r[4] = f1.x; r[5] = f1.y; r[6] = f1.z; r[7] = f1.w;
            r[8] = f2.x; r[9] = f2.y; r[10] = f2.z; r[11] = f2.w;
            r[12] = f3.x; r[13] = f3.y; r[14] = f3.z; r[15] = f3.w;
        }

        float gt = g0;
        u32 k64 = g16 >> 2;
        for (u32 term = 0u; term < num_terms; ++term) {
            float m_sub = 0.0f;
#pragma unroll
            for (i32 i = 0; i < 16; ++i) m_sub = fmaxf(m_sub, fabsf(r[i]));
            u8 sb = 0u;
            float sd = 0.0f;
            float inv = 0.0f;
            if (gt > 0.0f && m_sub > 0.0f) {
                float raw_ig = 1.0f / gt;
                float ig = isfinite(raw_ig) ? raw_ig : 0.0f;
                sb = f32_to_e4m3(m_sub * ig * (1.0f / 6.0f));
                sd = e4m3_to_f32(sb) * gt;
                float raw_inv = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
                inv = isfinite(raw_inv) ? raw_inv : 0.0f;
            }
            u32 w0 = 0u;
            u32 w1 = 0u;
#pragma unroll
            for (i32 j = 0; j < 4; ++j) {
                u8 c0 = f32x2_to_e2m1x2(r[2 * j] * inv, r[2 * j + 1] * inv);
                u8 c1 = f32x2_to_e2m1x2(r[8 + 2 * j] * inv, r[8 + 2 * j + 1] * inv);
                w0 |= ((u32)c0) << (8 * j);
                w1 |= ((u32)c1) << (8 * j);
                if (term + 1u < num_terms) {
                    float d0, d1, d2, d3;
                    e2m1x2_to_f32x2(c0, d0, d1);
                    e2m1x2_to_f32x2(c1, d2, d3);
                    r[2 * j] -= d0 * sd;
                    r[2 * j + 1] -= d1 * sd;
                    r[8 + 2 * j] -= d2 * sd;
                    r[8 + 2 * j + 1] -= d3 * sd;
                }
            }
            u64 slot = (u64)term * (u64)m + (u64)row;
            *(uint2*)(out_codes + slot * row_code_stride + ((u64)g16 << 3)) = make_uint2(w0, w1);
            u32 sp = ((u32)sb) << (8u * q);
            sp |= __shfl_xor_sync(0xffffffffu, sp, 1);
            sp |= __shfl_xor_sync(0xffffffffu, sp, 2);
            if (q == 0u) {
                out_scales[slot * (u64)n_k64 + (u64)k64] = sp;
            }
            gt *= 0.25f;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 4) void nvfp4_decode_gemv_m1_fused(
    const void* __restrict__ x,
    const u8* __restrict__ w0,
    const u8* __restrict__ w1,
    const float* __restrict__ w0_scale_ptr,
    const float* __restrict__ w1_scale_ptr,
    float w0_scale_val,
    float w1_scale_val,
    const void* __restrict__ residual,
    void* __restrict__ y,
    u32 n,
    u32 k,
    u32 num_terms,
    u32 x_bf16,
    u32 epi_mode,
    u32 res_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    extern __shared__ __align__(16) u8 smem_m1[];
    __shared__ float warp_max[8];
    __shared__ float s_g0;
    __shared__ float smem_part[8][16];

    u32 tid_all = threadIdx.x;
    u32 warp = tid_all >> 5;
    u32 lane = tid_all & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u32 mat_id = (epi_mode == 3u) ? blockIdx.y : 0u;
    const u8* w = (mat_id == 1u) ? w1 : w0;
    u32 n_tiles = (n + 15u) >> 4;
    if (blockIdx.x >= n_tiles) {
        return;
    }

    u32 n_k64 = k >> 6;
    u32 n_g16 = k >> 4;
    u64 row_code_bytes = (u64)(k >> 1);
    u8* s_codes = smem_m1;
    u32* s_scales = (u32*)(smem_m1 + (u64)num_terms * row_code_bytes);

    float local_max = 0.0f;
    if (x_bf16) {
        const u16* xr = (const u16*)x;
        u32 n8 = k >> 3;
        for (u32 i = tid_all; i < n8; i += 256u) {
            uint4 u = *(const uint4*)(xr + (i << 3));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.x & 0xffffu))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.x >> 16))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.y & 0xffffu))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.y >> 16))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.z & 0xffffu))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.z >> 16))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.w & 0xffffu))));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32((u16)(u.w >> 16))));
        }
    } else {
        const float* xr = (const float*)x;
        u32 n4 = k >> 2;
        for (u32 i = tid_all; i < n4; i += 256u) {
            float4 v = *(const float4*)(xr + (i << 2));
            local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(v.z), fabsf(v.w)));
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    }
    if (lane == 0u) warp_max[warp] = local_max;
    __syncthreads();
    if (tid_all == 0u) {
        float am = warp_max[0];
#pragma unroll
        for (u32 wi = 1u; wi < 8u; ++wi) am = fmaxf(am, warp_max[wi]);
        s_g0 = am * (1.0f / (6.0f * 448.0f));
    }
    __syncthreads();

    float g0 = s_g0;
    u32 q = tid_all & 3u;
    for (u32 g16 = tid_all; g16 < n_g16; g16 += 256u) {
        float r[16];
        if (x_bf16) {
            const u16* xp = (const u16*)x + ((u64)g16 << 4);
            uint4 u0 = *(const uint4*)xp;
            uint4 u1 = *(const uint4*)(xp + 8);
            r[0] = bf16_to_f32((u16)(u0.x & 0xffffu));
            r[1] = bf16_to_f32((u16)(u0.x >> 16));
            r[2] = bf16_to_f32((u16)(u0.y & 0xffffu));
            r[3] = bf16_to_f32((u16)(u0.y >> 16));
            r[4] = bf16_to_f32((u16)(u0.z & 0xffffu));
            r[5] = bf16_to_f32((u16)(u0.z >> 16));
            r[6] = bf16_to_f32((u16)(u0.w & 0xffffu));
            r[7] = bf16_to_f32((u16)(u0.w >> 16));
            r[8] = bf16_to_f32((u16)(u1.x & 0xffffu));
            r[9] = bf16_to_f32((u16)(u1.x >> 16));
            r[10] = bf16_to_f32((u16)(u1.y & 0xffffu));
            r[11] = bf16_to_f32((u16)(u1.y >> 16));
            r[12] = bf16_to_f32((u16)(u1.z & 0xffffu));
            r[13] = bf16_to_f32((u16)(u1.z >> 16));
            r[14] = bf16_to_f32((u16)(u1.w & 0xffffu));
            r[15] = bf16_to_f32((u16)(u1.w >> 16));
        } else {
            const float* xp = (const float*)x + ((u64)g16 << 4);
            float4 f0 = *(const float4*)xp;
            float4 f1 = *(const float4*)(xp + 4);
            float4 f2 = *(const float4*)(xp + 8);
            float4 f3 = *(const float4*)(xp + 12);
            r[0] = f0.x; r[1] = f0.y; r[2] = f0.z; r[3] = f0.w;
            r[4] = f1.x; r[5] = f1.y; r[6] = f1.z; r[7] = f1.w;
            r[8] = f2.x; r[9] = f2.y; r[10] = f2.z; r[11] = f2.w;
            r[12] = f3.x; r[13] = f3.y; r[14] = f3.z; r[15] = f3.w;
        }
        float gt = g0;
        u32 k64 = g16 >> 2;
        for (u32 term = 0u; term < num_terms; ++term) {
            float m_sub = 0.0f;
#pragma unroll
            for (i32 i = 0; i < 16; ++i) m_sub = fmaxf(m_sub, fabsf(r[i]));
            u8 sb = 0u;
            float sd = 0.0f;
            float inv = 0.0f;
            if (gt > 0.0f && m_sub > 0.0f) {
                float raw_ig = 1.0f / gt;
                float ig = isfinite(raw_ig) ? raw_ig : 0.0f;
                sb = f32_to_e4m3(m_sub * ig * (1.0f / 6.0f));
                sd = e4m3_to_f32(sb) * gt;
                float raw_inv = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
                inv = isfinite(raw_inv) ? raw_inv : 0.0f;
            }
            u32 w0_c = 0u, w1_c = 0u;
#pragma unroll
            for (i32 j = 0; j < 4; ++j) {
                u8 c0 = f32x2_to_e2m1x2(r[2 * j] * inv, r[2 * j + 1] * inv);
                u8 c1 = f32x2_to_e2m1x2(r[8 + 2 * j] * inv, r[8 + 2 * j + 1] * inv);
                w0_c |= ((u32)c0) << (8 * j);
                w1_c |= ((u32)c1) << (8 * j);
                if (term + 1u < num_terms) {
                    float d0, d1, d2, d3;
                    e2m1x2_to_f32x2(c0, d0, d1);
                    e2m1x2_to_f32x2(c1, d2, d3);
                    r[2 * j] -= d0 * sd;
                    r[2 * j + 1] -= d1 * sd;
                    r[8 + 2 * j] -= d2 * sd;
                    r[8 + 2 * j + 1] -= d3 * sd;
                }
            }
            *(uint2*)(s_codes + (u64)term * row_code_bytes + ((u64)g16 << 3)) = make_uint2(w0_c, w1_c);
            u32 sp = ((u32)sb) << (8u * q);
            sp |= __shfl_xor_sync(0xffffffffu, sp, 1);
            sp |= __shfl_xor_sync(0xffffffffu, sp, 2);
            if (q == 0u) {
                s_scales[(u64)term * (u64)n_k64 + (u64)k64] = sp;
            }
            gt *= 0.25f;
        }
    }
    __syncthreads();

    const u8* w_scales = w + (u64)n * row_code_bytes;
    float ws = (mat_id == 1u)
        ? (w1_scale_val * (w1_scale_ptr ? *w1_scale_ptr : 1.0f))
        : (w0_scale_val * (w0_scale_ptr ? *w0_scale_ptr : 1.0f));
    u32 ld_off16 = (tid & 1u) << 4;

    for (u32 n_tile = blockIdx.x; n_tile < n_tiles; n_tile += gridDim.x) {
        u32 n_base = n_tile << 4;
        u32 ld_row = n_base + group + ((tid >> 1) << 3);
        bool ld_valid = (ld_row < n);
        u32 ld_row_cl = ld_valid ? ld_row : (n - 1u);

        u32 sfa_row = n_base + (((lane & 1u) << 3) | group);
        bool sfa_valid = (sfa_row < n);
        u32 sfa_row_cl = sfa_valid ? sfa_row : (n - 1u);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
        u32 sfa_next = 0u;
        if (warp < n_k64) {
            if (ld_valid) {
                wv_next = ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)warp << 5) + ld_off16);
            }
            if (sfa_valid) {
                sfa_next = ld_nc_u32(w_scales + nvfp4_plane_scale_off(sfa_row_cl, warp, n_k64));
            }
        }

        for (u32 ch = warp; ch < n_k64; ch += 8u) {
            uint4 wv = wv_next;
            u32 sfa = sfa_next;
            u32 ch_next = ch + 8u;
            if (ch_next < n_k64) {
                if (ld_valid) {
                    wv_next = ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)ch_next << 5) + ld_off16);
                }
                if (sfa_valid) {
                    sfa_next = ld_nc_u32(w_scales + nvfp4_plane_scale_off(sfa_row_cl, ch_next, n_k64));
                }
            }
            u32 wf[4] = {wv.x, wv.y, wv.z, wv.w};
            quad_transpose(wf, (i32)tid);
            u32 af[4] = {wf[0], wf[2], wf[1], wf[3]};

            u32 b0 = 0u, b1 = 0u, sfb = 0u;
            if (group < num_terms) {
                const u8* qc = s_codes + (u64)group * row_code_bytes + ((u64)ch << 5);
                b0 = *(const u32*)(qc + (tid << 2));
                b1 = *(const u32*)(qc + 16u + (tid << 2));
                sfb = s_scales[(u64)group * (u64)n_k64 + (u64)ch];
            }
            mma_nvf4_16864(acc, af, b0, b1, sfa, sfb);
        }

        float w_c0 = (tid == 0u) ? 1.0f : ((tid == 1u && num_terms >= 3u) ? 0.0625f : 0.0f);
        float w_c1 = (tid == 0u && num_terms >= 2u) ? 0.25f : 0.0f;
        float r0 = acc[0] * w_c0 + acc[1] * w_c1;
        float r1 = acc[2] * w_c0 + acc[3] * w_c1;
        r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
        if (tid == 0u) {
            smem_part[warp][group] = r0;
            smem_part[warp][group + 8u] = r1;
        }
        __syncthreads();

        if (tid_all < 16u) {
            u32 rg = n_base + tid_all;
            if (rg < n) {
                float s = 0.0f;
#pragma unroll
                for (u32 wi = 0u; wi < 8u; ++wi) s += smem_part[wi][tid_all];
                float val = s * (g0 * ws);
                if (epi_mode == 3u) {
                    ((float*)y)[(u64)mat_id * (u64)n + (u64)rg] = val;
                } else {
                    if (epi_mode == 1u && residual) {
                        float rv = res_bf16
                            ? bf16_to_f32(((const u16*)residual)[rg])
                            : ((const float*)residual)[rg];
                        val += rv;
                    }
                    if (out_bf16) {
                        ((u16*)y)[rg] = f32_to_bf16(val);
                    } else {
                        ((float*)y)[rg] = val;
                    }
                }
            }
        }
        if (n_tile + gridDim.x < n_tiles) {
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void nvfp4_decode_gemv_m1_splitk(
    const u8* __restrict__ q_codes,
    const u32* __restrict__ q_scales,
    const float* __restrict__ q_gs,
    const u8* __restrict__ w0,
    const u8* __restrict__ w1,
    const float* __restrict__ w0_scale_ptr,
    const float* __restrict__ w1_scale_ptr,
    float w0_scale_val,
    float w1_scale_val,
    const void* __restrict__ residual,
    float* __restrict__ part_y,
    void* __restrict__ y,
    u32 n,
    u32 k,
    u32 num_terms,
    u32 split_k,
    u32 epi_mode,
    u32 res_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    __shared__ float smem_part[8][16];

    u32 tid_all = threadIdx.x;
    u32 warp = tid_all >> 5;
    u32 lane = tid_all & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u32 n_base = blockIdx.x << 4;
    u32 sk = blockIdx.y;
    u32 mat_id = (epi_mode == 3u) ? blockIdx.z : 0u;
    if (n_base >= n || sk >= split_k) {
        return;
    }

    const u8* w = (mat_id == 1u) ? w1 : w0;
    u32 n_k64 = k >> 6;
    u64 row_code_bytes = (u64)(k >> 1);
    const u8* w_scales = w + (u64)n * row_code_bytes;

    u32 ch_per_sk = (n_k64 + split_k - 1u) / split_k;
    u32 ch0 = sk * ch_per_sk;
    u32 ch1 = ch0 + ch_per_sk;
    if (ch1 > n_k64) ch1 = n_k64;

    u32 ld_row = n_base + group + ((tid >> 1) << 3);
    bool ld_valid = (ld_row < n);
    u32 ld_row_cl = ld_valid ? ld_row : (n - 1u);
    u32 ld_off16 = (tid & 1u) << 4;

    u32 sfa_row = n_base + (((lane & 1u) << 3) | group);
    bool sfa_valid = (sfa_row < n);
    u32 sfa_row_cl = sfa_valid ? sfa_row : (n - 1u);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
    u32 sfa_next = 0u;
    u32 ch_init = ch0 + warp;
    if (ch_init < ch1) {
        if (ld_valid) {
            wv_next = ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)ch_init << 5) + ld_off16);
        }
        if (sfa_valid) {
            sfa_next = ld_nc_u32(w_scales + nvfp4_plane_scale_off(sfa_row_cl, ch_init, n_k64));
        }
    }

    for (u32 ch = ch_init; ch < ch1; ch += 8u) {
        uint4 wv = wv_next;
        u32 sfa = sfa_next;
        u32 ch_next = ch + 8u;
        if (ch_next < ch1) {
            if (ld_valid) {
                wv_next = ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)ch_next << 5) + ld_off16);
            }
            if (sfa_valid) {
                sfa_next = ld_nc_u32(w_scales + nvfp4_plane_scale_off(sfa_row_cl, ch_next, n_k64));
            }
        }
        u32 wf[4] = {wv.x, wv.y, wv.z, wv.w};
        quad_transpose(wf, (i32)tid);
        u32 af[4] = {wf[0], wf[2], wf[1], wf[3]};

        u32 b0 = 0u, b1 = 0u, sfb = 0u;
        if (group < num_terms) {
            const u8* qc = q_codes + (u64)group * row_code_bytes + ((u64)ch << 5);
            b0 = ld_nc_u32(qc + (tid << 2));
            b1 = ld_nc_u32(qc + 16u + (tid << 2));
            sfb = ld_nc_u32(q_scales + (u64)group * (u64)n_k64 + (u64)ch);
        }
        mma_nvf4_16864(acc, af, b0, b1, sfa, sfb);
    }

    float w_c0 = (tid == 0u) ? 1.0f : ((tid == 1u && num_terms >= 3u) ? 0.0625f : 0.0f);
    float w_c1 = (tid == 0u && num_terms >= 2u) ? 0.25f : 0.0f;
    float r0 = acc[0] * w_c0 + acc[1] * w_c1;
    float r1 = acc[2] * w_c0 + acc[3] * w_c1;
    r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
    r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
    if (tid == 0u) {
        smem_part[warp][group] = r0;
        smem_part[warp][group + 8u] = r1;
    }
    __syncthreads();

    if (tid_all < 16u) {
        u32 rg = n_base + tid_all;
        if (rg < n) {
            float ws = (mat_id == 1u)
                ? (w1_scale_val * (w1_scale_ptr ? *w1_scale_ptr : 1.0f))
                : (w0_scale_val * (w0_scale_ptr ? *w0_scale_ptr : 1.0f));
            float s = 0.0f;
            if (ch0 < ch1) {
#pragma unroll
                for (u32 wi = 0u; wi < 8u; ++wi) s += smem_part[wi][tid_all];
            }
            float val = s * (q_gs[0] * ws);
            if (split_k > 1u) {
                part_y[((u64)mat_id * (u64)split_k + (u64)sk) * (u64)n + (u64)rg] = val;
            } else if (epi_mode == 3u) {
                ((float*)y)[(u64)mat_id * (u64)n + (u64)rg] = val;
            } else {
                if (epi_mode == 1u && residual) {
                    float rv = res_bf16
                        ? bf16_to_f32(((const u16*)residual)[rg])
                        : ((const float*)residual)[rg];
                    val += rv;
                }
                if (out_bf16) {
                    ((u16*)y)[rg] = f32_to_bf16(val);
                } else {
                    ((float*)y)[rg] = val;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nvfp4_decode_m1_splitk_reduce(
    const float* __restrict__ part_y,
    const void* __restrict__ residual,
    void* __restrict__ y,
    u32 n,
    u32 split_k,
    u32 epi_mode,
    u32 res_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (epi_mode == 3u) {
            float g = 0.0f;
            float u = 0.0f;
            for (u32 sk = 0u; sk < split_k; ++sk) {
                g += part_y[(u64)sk * (u64)n + (u64)idx];
                u += part_y[(u64)(split_k + sk) * (u64)n + (u64)idx];
            }
            float h = silu_f32(g) * u;
            if (out_bf16) {
                ((u16*)y)[idx] = f32_to_bf16(h);
            } else {
                ((float*)y)[idx] = h;
            }
        } else {
            float val = 0.0f;
            for (u32 sk = 0u; sk < split_k; ++sk) {
                val += part_y[(u64)sk * (u64)n + (u64)idx];
            }
            if (epi_mode == 1u && residual) {
                float rv = res_bf16
                    ? bf16_to_f32(((const u16*)residual)[idx])
                    : ((const float*)residual)[idx];
                val += rv;
            }
            if (out_bf16) {
                ((u16*)y)[idx] = f32_to_bf16(val);
            } else {
                ((float*)y)[idx] = val;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 4) void nvfp4_decode_gemv_kernel(
    const u8* __restrict__ q_codes,
    const u32* __restrict__ q_scales,
    const float* __restrict__ q_gs,
    const u8* __restrict__ w0,
    const u8* __restrict__ w1,
    const float* __restrict__ w0_scale_ptr,
    const float* __restrict__ w1_scale_ptr,
    float w0_scale_val,
    float w1_scale_val,
    const void* __restrict__ residual,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 num_terms,
    u32 epi_mode,
    u32 res_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    __shared__ float smem_part[8][16][16];
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u32 mat_id = (epi_mode == 3u) ? blockIdx.y : 0u;
    const u8* w = (mat_id == 1u) ? w1 : w0;
    u32 n_base = blockIdx.x * 16u;
    if (n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 n_k64 = k >> 6;
    u64 row_code_bytes = (u64)(k >> 1);
    const u8* w_scales = w + (u64)n * row_code_bytes;

    u32 ld_row = n_base + group + ((tid >> 1) << 3);
    u32 ld_row_cl = (ld_row < n) ? ld_row : (n - 1u);
    bool ld_valid = (ld_row < n);
    u32 ld_off16 = (tid & 1u) << 4;

    u32 sfa_row = n_base + (((lane & 1u) << 3) | group);
    u32 sfa_row_cl = (sfa_row < n) ? sfa_row : (n - 1u);
    bool sfa_valid = (sfa_row < n);

    u32 total_cols = m * num_terms;
    u32 n_btiles = (total_cols + 7u) >> 3;

    float acc[4][4];
#pragma unroll
    for (i32 bt = 0; bt < 4; ++bt) {
#pragma unroll
        for (i32 j = 0; j < 4; ++j) acc[bt][j] = 0.0f;
    }

    uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
    u32 sfa_next = 0u;
    if (warp < n_k64) {
        if (ld_valid) {
            wv_next = ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)warp << 5) + ld_off16);
        }
        if (sfa_valid) {
            sfa_next = ld_nc_u32(w_scales + nvfp4_plane_scale_off(sfa_row_cl, warp, n_k64));
        }
    }

    for (u32 ch = warp; ch < n_k64; ch += 8u) {
        uint4 wv = wv_next;
        u32 sfa = sfa_next;
        u32 ch_next = ch + 8u;
        if (ch_next < n_k64) {
            if (ld_valid) {
                wv_next = ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)ch_next << 5) + ld_off16);
            }
            if (sfa_valid) {
                sfa_next = ld_nc_u32(w_scales + nvfp4_plane_scale_off(sfa_row_cl, ch_next, n_k64));
            }
        }
        u32 wf[4] = {wv.x, wv.y, wv.z, wv.w};
        quad_transpose(wf, (i32)tid);
        u32 af[4] = {wf[0], wf[2], wf[1], wf[3]};

#pragma unroll
        for (u32 bt = 0u; bt < 4u; ++bt) {
            if (bt >= n_btiles) break;
            u32 col = (bt << 3) + group;
            u32 b0 = 0u;
            u32 b1 = 0u;
            u32 sfb = 0u;
            if (col < total_cols) {
                u32 mi = col / num_terms;
                u32 tm = col - mi * num_terms;
                u64 slot = (u64)tm * (u64)m + (u64)mi;
                const u8* qc = q_codes + slot * row_code_bytes + ((u64)ch << 5);
                b0 = ld_nc_u32(qc + (tid << 2));
                b1 = ld_nc_u32(qc + 16u + (tid << 2));
                sfb = ld_nc_u32(q_scales + slot * (u64)n_k64 + (u64)ch);
            }
            mma_nvf4_16864(acc[bt], af, b0, b1, sfa, sfb);
        }
    }

    float ws = (mat_id == 1u)
        ? (w1_scale_val * (w1_scale_ptr ? *w1_scale_ptr : 1.0f))
        : (w0_scale_val * (w0_scale_ptr ? *w0_scale_ptr : 1.0f));

    if (epi_mode == 3u) {
#pragma unroll
        for (u32 r_half = 0u; r_half < 2u; ++r_half) {
            u32 r_loc = group + (r_half << 3);
#pragma unroll
            for (u32 k_mi = 0u; k_mi < 4u; ++k_mi) {
                smem_part[warp][r_loc][tid + (k_mi << 2)] = 0.0f;
            }
        }
        __syncthreads();
#pragma unroll
        for (u32 bt = 0u; bt < 4u; ++bt) {
            if (bt >= n_btiles) break;
#pragma unroll
            for (u32 e = 0u; e < 2u; ++e) {
                u32 col = (bt << 3) + (tid << 1) + e;
                if (col < total_cols) {
                    u32 mi = col / num_terms;
                    u32 tm = col - mi * num_terms;
                    float tmult = (tm == 0u) ? 1.0f : ((tm == 1u) ? 0.25f : 0.0625f);
                    atomicAdd(&smem_part[warp][group][mi], acc[bt][e] * tmult);
                    atomicAdd(&smem_part[warp][group + 8u][mi], acc[bt][2u + e] * tmult);
                }
            }
        }
        __syncthreads();
        u32 total_out = 16u * m;
        for (u32 idx = threadIdx.x; idx < total_out; idx += 256u) {
            u32 r = idx & 15u;
            u32 mi = idx >> 4;
            u32 rg = n_base + r;
            if (rg < n) {
                float s = 0.0f;
#pragma unroll
                for (u32 w_i = 0u; w_i < 8u; ++w_i) s += smem_part[w_i][r][mi];
                float val = s * (q_gs[mi] * ws);
                ((float*)y)[((u64)mat_id * (u64)m + (u64)mi) * (u64)n + (u64)rg] = val;
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

#pragma unroll
    for (u32 r_half = 0u; r_half < 2u; ++r_half) {
        u32 r_loc = group + (r_half << 3);
#pragma unroll
        for (u32 k_mi = 0u; k_mi < 4u; ++k_mi) {
            smem_part[warp][r_loc][tid + (k_mi << 2)] = 0.0f;
        }
    }
    __syncthreads();

#pragma unroll
    for (u32 bt = 0u; bt < 4u; ++bt) {
        if (bt >= n_btiles) break;
#pragma unroll
        for (u32 e = 0u; e < 2u; ++e) {
            u32 col = (bt << 3) + (tid << 1) + e;
            if (col < total_cols) {
                u32 mi = col / num_terms;
                u32 tm = col - mi * num_terms;
                float tmult = (tm == 0u) ? 1.0f : ((tm == 1u) ? 0.25f : 0.0625f);
                atomicAdd(&smem_part[warp][group][mi], acc[bt][e] * tmult);
                atomicAdd(&smem_part[warp][group + 8u][mi], acc[bt][2u + e] * tmult);
            }
        }
    }
    __syncthreads();

    u32 total_out = 16u * m;
    for (u32 idx = threadIdx.x; idx < total_out; idx += 256u) {
        u32 r = idx & 15u;
        u32 mi = idx >> 4;
        u32 rg = n_base + r;
        if (rg < n) {
            float s = 0.0f;
#pragma unroll
            for (u32 w_i = 0u; w_i < 8u; ++w_i) s += smem_part[w_i][r][mi];
            float val = s * (q_gs[mi] * ws);
            u64 out_idx = (u64)mi * (u64)n + (u64)rg;
            if (epi_mode == 1u && residual) {
                float rv = res_bf16
                    ? bf16_to_f32(((const u16*)residual)[out_idx])
                    : ((const float*)residual)[out_idx];
                val += rv;
            }
            if (out_bf16) {
                ((u16*)y)[out_idx] = f32_to_bf16(val);
            } else {
                ((float*)y)[out_idx] = val;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void nvfp4_swiglu_finish(
    const float* __restrict__ gu,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    u64 total = (u64)m * (u64)n;
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx < total) {
        float g = gu[idx];
        float u = gu[total + idx];
        float h = silu_f32(g) * u;
        if (out_bf16) {
            ((u16*)y)[idx] = f32_to_bf16(h);
        } else {
            ((float*)y)[idx] = h;
        }
    }
    pdl_launch_dependents(pdl);
}

struct NvFp4Abl4HeaderDev {
    u32 hidden_size;
    u32 num_layers;
    u32 max_rank;
    float scale;
};

extern "C" __global__ __launch_bounds__(256) void nvfp4_abl4_residual_epilogue(
    const float* __restrict__ proj_f32,
    const void* __restrict__ residual,
    const u8* __restrict__ abl_slot,
    void* __restrict__ y_out,
    u32 layer_index,
    u32 site,
    u32 rows,
    u32 hidden_size,
    float scale_override,
    u32 res_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    __shared__ float s_part[8][64];
    __shared__ float s_t[64];

    const float* y_row = proj_f32 + (u64)row * (u64)hidden_size;
    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    u32 kl = 0u;
    u32 kmax = 0u;
    float scale = 0.0f;
    const float* mat = nullptr;
    const float* basis = nullptr;

    if (abl_slot) {
        const NvFp4Abl4HeaderDev* hdr = (const NvFp4Abl4HeaderDev*)abl_slot;
        scale = hdr->scale * scale_override;
        if (layer_index < hdr->num_layers && scale != 0.0f && hdr->hidden_size == hidden_size) {
            kmax = hdr->max_rank;
            u64 layer_stride = 4ull + (2ull * (u64)kmax * (u64)kmax + (u64)hidden_size * (u64)kmax) * 4ull;
            const u8* layer_ptr = abl_slot + 16ull + (u64)layer_index * layer_stride;
            u32 raw_kl = *(const u32*)layer_ptr;
            if (raw_kl > 0u && raw_kl <= kmax && kmax <= 64u) {
                kl = raw_kl;
                const float* attn_mat = (const float*)(layer_ptr + 4ull);
                const float* mlp_mat = attn_mat + (u64)kmax * (u64)kmax;
                mat = (site == 0u) ? attn_mat : mlp_mat;
                basis = mlp_mat + (u64)kmax * (u64)kmax;
            }
        }
    }

    if (kl > 0u) {
        for (u32 q = 0u; q < kl; ++q) {
            float dot = 0.0f;
            for (u32 i = tid; i < hidden_size; i += 256u) {
                dot = fmaf(y_row[i], __ldg(basis + (u64)i * (u64)kmax + q), dot);
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0u) s_part[warp_id][q] = dot;
        }
        __syncthreads();
        if (warp_id == 0u) {
            for (u32 q = lane; q < kl; q += 32u) {
                float sum = 0.0f;
#pragma unroll
                for (u32 w = 0u; w < 8u; ++w) sum += s_part[w][q];
                s_part[0][q] = sum;
            }
            __syncwarp();
            for (u32 r = lane; r < kl; r += 32u) {
                float t = 0.0f;
                for (u32 q = 0u; q < kl; ++q) {
                    t = fmaf(mat[(u64)r * (u64)kmax + q] * scale, s_part[0][q], t);
                }
                s_t[r] = t;
            }
        }
        __syncthreads();
    }

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float v = y_row[i];
        if (kl > 0u) {
            float sub = 0.0f;
            for (u32 j = 0u; j < kl; ++j) {
                sub = fmaf(s_t[j], __ldg(basis + (u64)i * (u64)kmax + j), sub);
            }
            v -= sub;
        }
        u64 out_idx = (u64)row * (u64)hidden_size + (u64)i;
        if (residual) {
            float rv = res_bf16
                ? bf16_to_f32(((const u16*)residual)[out_idx])
                : ((const float*)residual)[out_idx];
            v += rv;
        }
        if (out_bf16) {
            ((u16*)y_out)[out_idx] = f32_to_bf16(v);
        } else {
            ((float*)y_out)[out_idx] = v;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128) void nvfp4_quantize_act_prefill(
    const void* __restrict__ x,
    u8* __restrict__ out_codes0,
    u8* __restrict__ out_codes1,
    u8* __restrict__ out_scales0,
    u8* __restrict__ out_scales1,
    float* __restrict__ out_gs,
    u32 rows,
    u32 padded_rows,
    u32 cols,
    u32 ld_x,
    u32 x_bf16,
    u32 two_term,
    u32 tile_bt,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 r = blockIdx.x * 4u + warp;
    if (r >= padded_rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 nb = cols >> 4;
    u32 ktiles = cols >> 8;
    u32 scale_tile_bytes = tile_bt * 16u;
    u64 tile_base = (u64)(r / tile_bt) * (u64)ktiles;
    u32 row_in_tile = r % tile_bt;

    if (r >= rows) {
        for (u32 kt = lane; kt < ktiles; kt += 32u) {
            u64 off = (tile_base + (u64)kt) * (u64)scale_tile_bytes + (u64)row_in_tile * 16ull;
            *(uint4*)(out_scales0 + off) = make_uint4(0u, 0u, 0u, 0u);
            if (two_term && out_scales1) {
                *(uint4*)(out_scales1 + off) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane == 0u && r < padded_rows) out_gs[r] = 0.0f;
        pdl_launch_dependents(pdl);
        return;
    }

    float amax = 0.0f;
    for (u32 b = lane; b < nb; b += 32u) {
        u32 c = b << 4;
        if (x_bf16) {
            const u16* xp = (const u16*)x + (u64)r * (u64)ld_x + (u64)c;
            uint4 u0 = *(const uint4*)xp;
            uint4 u1 = *(const uint4*)(xp + 8);
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u0.x & 0xffffu))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u0.x >> 16))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u0.y & 0xffffu))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u0.y >> 16))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u0.z & 0xffffu))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u0.z >> 16))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u0.w & 0xffffu))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u0.w >> 16))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u1.x & 0xffffu))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u1.x >> 16))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u1.y & 0xffffu))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u1.y >> 16))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u1.z & 0xffffu))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u1.z >> 16))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u1.w & 0xffffu))));
            amax = fmaxf(amax, fabsf(bf16_to_f32((u16)(u1.w >> 16))));
        } else {
            const float* xp = (const float*)x + (u64)r * (u64)ld_x + (u64)c;
            float4 f0 = *(const float4*)xp;
            float4 f1 = *(const float4*)(xp + 4);
            float4 f2 = *(const float4*)(xp + 8);
            float4 f3 = *(const float4*)(xp + 12);
            amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f0.z), fabsf(f0.w)));
            amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f1.z), fabsf(f1.w)));
            amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f2.z), fabsf(f2.w)));
            amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f3.z), fabsf(f3.w)));
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    float g0 = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0u) out_gs[r] = g0;
    float raw_ig0 = (g0 > 0.0f) ? (1.0f / g0) : 0.0f;
    float ig0 = isfinite(raw_ig0) ? raw_ig0 : 0.0f;
    u64 code_row_off = (u64)r * (u64)(cols >> 1);

    for (u32 b = lane; b < nb; b += 32u) {
        u32 c = b << 4;
        float v[16];
        if (x_bf16) {
            const u16* xp = (const u16*)x + (u64)r * (u64)ld_x + (u64)c;
            uint4 u0 = *(const uint4*)xp;
            uint4 u1 = *(const uint4*)(xp + 8);
            v[0] = bf16_to_f32((u16)(u0.x & 0xffffu));
            v[1] = bf16_to_f32((u16)(u0.x >> 16));
            v[2] = bf16_to_f32((u16)(u0.y & 0xffffu));
            v[3] = bf16_to_f32((u16)(u0.y >> 16));
            v[4] = bf16_to_f32((u16)(u0.z & 0xffffu));
            v[5] = bf16_to_f32((u16)(u0.z >> 16));
            v[6] = bf16_to_f32((u16)(u0.w & 0xffffu));
            v[7] = bf16_to_f32((u16)(u0.w >> 16));
            v[8] = bf16_to_f32((u16)(u1.x & 0xffffu));
            v[9] = bf16_to_f32((u16)(u1.x >> 16));
            v[10] = bf16_to_f32((u16)(u1.y & 0xffffu));
            v[11] = bf16_to_f32((u16)(u1.y >> 16));
            v[12] = bf16_to_f32((u16)(u1.z & 0xffffu));
            v[13] = bf16_to_f32((u16)(u1.z >> 16));
            v[14] = bf16_to_f32((u16)(u1.w & 0xffffu));
            v[15] = bf16_to_f32((u16)(u1.w >> 16));
        } else {
            const float* xp = (const float*)x + (u64)r * (u64)ld_x + (u64)c;
            float4 f0 = *(const float4*)xp;
            float4 f1 = *(const float4*)(xp + 4);
            float4 f2 = *(const float4*)(xp + 8);
            float4 f3 = *(const float4*)(xp + 12);
            v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
            v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
            v[8] = f2.x; v[9] = f2.y; v[10] = f2.z; v[11] = f2.w;
            v[12] = f3.x; v[13] = f3.y; v[14] = f3.z; v[15] = f3.w;
        }

        float m0 = 0.0f;
#pragma unroll
        for (i32 i = 0; i < 16; ++i) m0 = fmaxf(m0, fabsf(v[i]));
        u8 sb0 = (g0 > 0.0f && m0 > 0.0f) ? f32_to_e4m3(m0 * ig0 * (1.0f / 6.0f)) : 0u;
        float sd0 = e4m3_to_f32(sb0) * g0;
        float raw_inv0 = (sd0 > 0.0f) ? (1.0f / sd0) : 0.0f;
        float inv0 = isfinite(raw_inv0) ? raw_inv0 : 0.0f;

        u32 w0_a = 0u, w0_b = 0u;
#pragma unroll
        for (i32 j = 0; j < 4; ++j) {
            u8 c0 = f32x2_to_e2m1x2(v[2 * j] * inv0, v[2 * j + 1] * inv0);
            u8 c1 = f32x2_to_e2m1x2(v[8 + 2 * j] * inv0, v[8 + 2 * j + 1] * inv0);
            w0_a |= ((u32)c0) << (8 * j);
            w0_b |= ((u32)c1) << (8 * j);
            if (two_term) {
                float d0, d1, d2, d3;
                e2m1x2_to_f32x2(c0, d0, d1);
                e2m1x2_to_f32x2(c1, d2, d3);
                v[2 * j] -= d0 * sd0;
                v[2 * j + 1] -= d1 * sd0;
                v[8 + 2 * j] -= d2 * sd0;
                v[8 + 2 * j + 1] -= d3 * sd0;
            }
        }
        *(uint2*)(out_codes0 + code_row_off + ((u64)b << 3)) = make_uint2(w0_a, w0_b);
        u64 sc_off = (tile_base + (u64)(b >> 4)) * (u64)scale_tile_bytes + (u64)row_in_tile * 16ull + (u64)(b & 15u);
        out_scales0[sc_off] = sb0;

        if (two_term && out_codes1 && out_scales1) {
            float g1 = g0 * 0.25f;
            float ig1 = ig0 * 4.0f;
            float m1 = 0.0f;
#pragma unroll
            for (i32 i = 0; i < 16; ++i) m1 = fmaxf(m1, fabsf(v[i]));
            u8 sb1 = (g1 > 0.0f && m1 > 0.0f) ? f32_to_e4m3(m1 * ig1 * (1.0f / 6.0f)) : 0u;
            float sd1 = e4m3_to_f32(sb1) * g1;
            float raw_inv1 = (sd1 > 0.0f) ? (1.0f / sd1) : 0.0f;
            float inv1 = isfinite(raw_inv1) ? raw_inv1 : 0.0f;

            u32 w1_a = 0u, w1_b = 0u;
#pragma unroll
            for (i32 j = 0; j < 4; ++j) {
                u8 c0 = f32x2_to_e2m1x2(v[2 * j] * inv1, v[2 * j + 1] * inv1);
                u8 c1 = f32x2_to_e2m1x2(v[8 + 2 * j] * inv1, v[8 + 2 * j + 1] * inv1);
                w1_a |= ((u32)c0) << (8 * j);
                w1_b |= ((u32)c1) << (8 * j);
            }
            *(uint2*)(out_codes1 + code_row_off + ((u64)b << 3)) = make_uint2(w1_a, w1_b);
            out_scales1[sc_off] = sb1;
        }
    }
    pdl_launch_dependents(pdl);
}

struct __align__(64) NvFp4DenseTmaArgs {
    NvFp4TmaDesc a_codes0;
    NvFp4TmaDesc a_codes1;
    NvFp4TmaDesc a_scales0;
    NvFp4TmaDesc a_scales1;
    NvFp4TmaDesc b_codes;
    NvFp4TmaDesc b_scales;
    const float* gs;
    const float* w_scale_ptr;
    const void* residual;
    void* dst;
    u64 ld_dst;
    float w_scale_val;
    i32 tokens;
    i32 n_rows;
    i32 k_cols;
    i32 tok_tiles;
    u32 add_residual;
    u32 res_bf16;
    u32 out_bf16;
    u32 pdl;
    u32 _pad[13];
};

static_assert(sizeof(NvFp4DenseTmaArgs) == 896, "NvFp4DenseTmaArgs size mismatch");

extern "C" __global__ __launch_bounds__(384, 1) void nvfp4_prefill_tma_2term(
    const __grid_constant__ NvFp4DenseTmaArgs p
) {
    constexpr i32 BT = 128;
    constexpr i32 BR = 128;
    constexpr i32 ST = 3;
    constexpr i32 CONS_WARPS = 8;
    constexpr i32 PROD_THREADS = 128;
    constexpr i32 WTOK = 64;
    constexpr i32 WROW = 32;
    constexpr i32 MT = 4;
    constexpr i32 MR = 4;
    constexpr i32 A_STAGE = 2 * BT * 64;
    constexpr i32 B_STAGE = BR * 64;
    constexpr i32 ASC_SLOT = 2 * BT * 16;
    constexpr i32 BSC_STAGE = BR * 8;
    constexpr i32 OFF_B = ST * A_STAGE;
    constexpr i32 OFF_ASC = OFF_B + ST * B_STAGE;
    constexpr i32 OFF_BSC = OFF_ASC + 2 * ASC_SLOT;
    constexpr i32 OFF_BAR = OFF_BSC + ST * BSC_STAGE;

    extern __shared__ __align__(1024) u8 smem[];
    pdl_wait(p.pdl);

    u8* a_smem = smem;
    u8* b_smem = smem + OFF_B;
    u32* asc_smem = (u32*)(smem + OFF_ASC);
    u8* bsc_smem = smem + OFF_BSC;
    u64* full = (u64*)(smem + OFF_BAR);
    u64* empty = full + ST;

    i32 tok_tile = (i32)blockIdx.x % p.tok_tiles;
    i32 row_begin = ((i32)blockIdx.x / p.tok_tiles) * BR;
    i32 token_begin = tok_tile * BT;
    i32 ktiles = p.k_cols >> 7;

    if (threadIdx.x == 0u) {
#pragma unroll
        for (i32 s = 0; s < ST; ++s) {
            mbar_init(full + s, 1u);
            mbar_init(empty + s, (u32)CONS_WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();

    if ((i32)threadIdx.x < PROD_THREADS) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (threadIdx.x == 0u) {
            for (i32 kt = 0; kt < ktiles; ++kt) {
                i32 st = kt % ST;
                if (kt >= ST) {
                    mbar_wait(empty + st, 1u ^ ((u32)(kt / ST) & 1u));
                }
                bool load_sc = (kt & 1) == 0;
                u32 tx = (u32)(A_STAGE + B_STAGE + BSC_STAGE + (load_sc ? ASC_SLOT : 0));
                mbar_expect_tx(full + st, tx);
                u8* a0_dst = a_smem + st * A_STAGE;
                u8* a1_dst = a0_dst + BT * 64;
                tma_load_2d(a0_dst, &p.a_codes0, kt * 64, token_begin, full + st);
                tma_load_2d(a1_dst, &p.a_codes1, kt * 64, token_begin, full + st);
                tma_load_2d(b_smem + st * B_STAGE, &p.b_codes, kt * 64, row_begin, full + st);
                if (load_sc) {
                    i32 sc_tile = tok_tile * (p.k_cols >> 8) + (kt >> 1);
                    i32 slot = (kt >> 1) & 1;
                    u8* s0_dst = (u8*)asc_smem + slot * ASC_SLOT;
                    u8* s1_dst = s0_dst + BT * 16;
                    tma_load_2d(s0_dst, &p.a_scales0, 0, sc_tile * 8, full + st);
                    tma_load_2d(s1_dst, &p.a_scales1, 0, sc_tile * 8, full + st);
                }
                i32 bsc_row = ((row_begin >> 7) * (p.k_cols >> 6) + kt * 2) * 32;
                tma_load_2d(bsc_smem + st * BSC_STAGE, &p.b_scales, 0, bsc_row, full + st);
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    i32 ct = (i32)threadIdx.x - PROD_THREADS;
    i32 lane = ct & 31;
    i32 warp = ct >> 5;
    i32 warp_m = warp >> 2;
    i32 warp_n = warp & 3;

    i32 a_mat = lane >> 3;
    i32 a_row_off = (lane & 7) + ((a_mat & 1) << 3);
    i32 a_col_byte = (a_mat >> 1) * 16;
    i32 b_row_off = lane & 7;
    i32 b_col_byte = ((lane >> 3) & 1) * 16;
    i32 sfa_row = ((lane & 1) << 3) | (lane >> 2);
    i32 sfb_row = lane >> 2;

    float acc0[MT][MR][4];
    float acc1[MT][MR][4];
#pragma unroll
    for (i32 mm = 0; mm < MT; ++mm) {
#pragma unroll
        for (i32 mn = 0; mn < MR; ++mn) {
#pragma unroll
            for (i32 j = 0; j < 4; ++j) {
                acc0[mm][mn][j] = 0.0f;
                acc1[mm][mn][j] = 0.0f;
            }
        }
    }

    i32 live_frags = (p.tokens - token_begin - warp_m * WTOK + 15) >> 4;
    if (live_frags <= 0) {
        for (i32 kt = 0; kt < ktiles; ++kt) {
            i32 st = kt % ST;
            mbar_wait(full + st, (u32)(kt / ST) & 1u);
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + st);
        }
        pdl_launch_dependents(p.pdl);
        return;
    }

    for (i32 kt = 0; kt < ktiles; ++kt) {
        i32 st = kt % ST;
        mbar_wait(full + st, (u32)(kt / ST) & 1u);
        const u8* a0_base = a_smem + st * A_STAGE;
        const u8* a1_base = a0_base + BT * 64;
        const u8* b_base = b_smem + st * B_STAGE;
        const u8* bsc_base = bsc_smem + st * BSC_STAGE;
        i32 sc_slot = (kt >> 1) & 1;
        const u32* asc0_base = (const u32*)((const u8*)asc_smem + sc_slot * ASC_SLOT);
        const u32* asc1_base = asc0_base + (BT * 4);

#pragma unroll
        for (i32 k64 = 0; k64 < 2; ++k64) {
            u32 bf[MR][2];
            u32 bsc[MR];
#pragma unroll
            for (i32 mn = 0; mn < MR; ++mn) {
                i32 pair_row = warp_n * WROW + mn * 8;
                i32 r_b = pair_row + b_row_off;
                i32 lb = k64 * 32 + b_col_byte;
                i32 pb = ((lb >> 4) ^ ((r_b >> 1) & 3)) * 16 + (lb & 15);
                ldmatrix_x2(bf[mn][0], bf[mn][1], smem_u32(b_base + r_b * 64 + pb));
                i32 srow = pair_row + sfb_row;
                bsc[mn] = *(const u32*)(bsc_base + (k64 * 32 + (srow & 31)) * 16 + (srow >> 5) * 4);
            }

            u32 af0[MT][4];
            u32 af1[MT][4];
            u32 asc0[MT];
            u32 asc1[MT];
            i32 sc_col = (kt & 1) * 2 + k64;
#pragma unroll
            for (i32 mm = 0; mm < MT; ++mm) {
                i32 plane_row = warp_m * WTOK + mm * 16;
                i32 r_a = plane_row + a_row_off;
                i32 lb = k64 * 32 + a_col_byte;
                i32 pb = ((lb >> 4) ^ ((r_a >> 1) & 3)) * 16 + (lb & 15);
                ldmatrix_x4(af0[mm][0], af0[mm][1], af0[mm][2], af0[mm][3], smem_u32(a0_base + r_a * 64 + pb));
                ldmatrix_x4(af1[mm][0], af1[mm][1], af1[mm][2], af1[mm][3], smem_u32(a1_base + r_a * 64 + pb));
                asc0[mm] = asc0_base[(plane_row + sfa_row) * 4 + sc_col];
                asc1[mm] = asc1_base[(plane_row + sfa_row) * 4 + sc_col];
            }

#pragma unroll
            for (i32 mm = 0; mm < MT; ++mm) {
#pragma unroll
                for (i32 mn = 0; mn < MR; ++mn) {
                    mma_nvf4_16864(acc0[mm][mn], af0[mm], bf[mn][0], bf[mn][1], asc0[mm], bsc[mn]);
                    mma_nvf4_16864(acc1[mm][mn], af1[mm], bf[mn][0], bf[mn][1], asc1[mm], bsc[mn]);
                }
            }
        }
        fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + st);
    }

    float ws = p.w_scale_val * (p.w_scale_ptr ? *p.w_scale_ptr : 1.0f);
    i32 g = lane >> 2;
    i32 q = lane & 3;
    i32 rw = row_begin + warp_n * WROW;

#pragma unroll
    for (i32 mm = 0; mm < MT; ++mm) {
#pragma unroll
        for (i32 h = 0; h < 2; ++h) {
            i32 tk = token_begin + warp_m * WTOK + mm * 16 + g + h * 8;
            if (tk >= p.tokens) continue;
            float alpha = p.gs[tk] * ws;
#pragma unroll
            for (i32 mn = 0; mn < MR; ++mn) {
                i32 r_out = rw + mn * 8 + q * 2;
                if (r_out + 1 < p.n_rows) {
                    float v0 = (acc0[mm][mn][2 * h] + 0.25f * acc1[mm][mn][2 * h]) * alpha;
                    float v1 = (acc0[mm][mn][2 * h + 1] + 0.25f * acc1[mm][mn][2 * h + 1]) * alpha;
                    u64 base_idx = (u64)tk * p.ld_dst + (u64)r_out;
                    if (p.add_residual && p.residual) {
                        if (p.res_bf16) {
                            u32 rpair = *(const u32*)((const u16*)p.residual + base_idx);
                            v0 += bf16_to_f32((u16)(rpair & 0xffffu));
                            v1 += bf16_to_f32((u16)(rpair >> 16));
                        } else {
                            float2 rpair = *(const float2*)((const float*)p.residual + base_idx);
                            v0 += rpair.x;
                            v1 += rpair.y;
                        }
                    }
                    if (p.out_bf16) {
                        *(u32*)((u16*)p.dst + base_idx) = f32x2_to_bf16x2(v0, v1);
                    } else {
                        *(float2*)((float*)p.dst + base_idx) = make_float2(v0, v1);
                    }
                }
            }
        }
    }
    pdl_launch_dependents(p.pdl);
}

extern "C" __global__ __launch_bounds__(384, 1) void nvfp4_prefill_tma_1term(
    const __grid_constant__ NvFp4DenseTmaArgs p
) {
    constexpr i32 BT = 256;
    constexpr i32 BR = 128;
    constexpr i32 ST = 3;
    constexpr i32 CONS_WARPS = 8;
    constexpr i32 PROD_THREADS = 128;
    constexpr i32 WTOK = 64;
    constexpr i32 WROW = 64;
    constexpr i32 MT = 4;
    constexpr i32 MR = 8;
    constexpr i32 A_STAGE = BT * 64;
    constexpr i32 B_STAGE = BR * 64;
    constexpr i32 ASC_SLOT = BT * 16;
    constexpr i32 BSC_STAGE = BR * 8;
    constexpr i32 OFF_B = ST * A_STAGE;
    constexpr i32 OFF_ASC = OFF_B + ST * B_STAGE;
    constexpr i32 OFF_BSC = OFF_ASC + 2 * ASC_SLOT;
    constexpr i32 OFF_BAR = OFF_BSC + ST * BSC_STAGE;

    extern __shared__ __align__(1024) u8 smem[];
    pdl_wait(p.pdl);

    u8* a_smem = smem;
    u8* b_smem = smem + OFF_B;
    u32* asc_smem = (u32*)(smem + OFF_ASC);
    u8* bsc_smem = smem + OFF_BSC;
    u64* full = (u64*)(smem + OFF_BAR);
    u64* empty = full + ST;

    i32 tok_tile = (i32)blockIdx.x % p.tok_tiles;
    i32 row_begin = ((i32)blockIdx.x / p.tok_tiles) * BR;
    i32 token_begin = tok_tile * BT;
    i32 ktiles = p.k_cols >> 7;

    if (threadIdx.x == 0u) {
#pragma unroll
        for (i32 s = 0; s < ST; ++s) {
            mbar_init(full + s, 1u);
            mbar_init(empty + s, (u32)CONS_WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();

    if ((i32)threadIdx.x < PROD_THREADS) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (threadIdx.x == 0u) {
            for (i32 kt = 0; kt < ktiles; ++kt) {
                i32 st = kt % ST;
                if (kt >= ST) {
                    mbar_wait(empty + st, 1u ^ ((u32)(kt / ST) & 1u));
                }
                bool load_sc = (kt & 1) == 0;
                u32 tx = (u32)(A_STAGE + B_STAGE + BSC_STAGE + (load_sc ? ASC_SLOT : 0));
                mbar_expect_tx(full + st, tx);
                tma_load_2d(a_smem + st * A_STAGE, &p.a_codes0, kt * 64, token_begin, full + st);
                tma_load_2d(b_smem + st * B_STAGE, &p.b_codes, kt * 64, row_begin, full + st);
                if (load_sc) {
                    i32 sc_tile = tok_tile * (p.k_cols >> 8) + (kt >> 1);
                    i32 slot = (kt >> 1) & 1;
                    tma_load_2d((u8*)asc_smem + slot * ASC_SLOT, &p.a_scales0, 0, sc_tile * 16, full + st);
                }
                i32 bsc_row = ((row_begin >> 7) * (p.k_cols >> 6) + kt * 2) * 32;
                tma_load_2d(bsc_smem + st * BSC_STAGE, &p.b_scales, 0, bsc_row, full + st);
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    i32 ct = (i32)threadIdx.x - PROD_THREADS;
    i32 lane = ct & 31;
    i32 warp = ct >> 5;
    i32 warp_m = warp >> 1;
    i32 warp_n = warp & 1;

    i32 a_mat = lane >> 3;
    i32 a_row_off = (lane & 7) + ((a_mat & 1) << 3);
    i32 a_col_byte = (a_mat >> 1) * 16;
    i32 b_row_off = lane & 7;
    i32 b_col_byte = ((lane >> 3) & 1) * 16;
    i32 sfa_row = ((lane & 1) << 3) | (lane >> 2);
    i32 sfb_row = lane >> 2;

    float acc[MT][MR][4];
#pragma unroll
    for (i32 mm = 0; mm < MT; ++mm) {
#pragma unroll
        for (i32 mn = 0; mn < MR; ++mn) {
#pragma unroll
            for (i32 j = 0; j < 4; ++j) acc[mm][mn][j] = 0.0f;
        }
    }

    i32 live_frags = (p.tokens - token_begin - warp_m * WTOK + 15) >> 4;
    if (live_frags <= 0) {
        for (i32 kt = 0; kt < ktiles; ++kt) {
            i32 st = kt % ST;
            mbar_wait(full + st, (u32)(kt / ST) & 1u);
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + st);
        }
        pdl_launch_dependents(p.pdl);
        return;
    }

    for (i32 kt = 0; kt < ktiles; ++kt) {
        i32 st = kt % ST;
        mbar_wait(full + st, (u32)(kt / ST) & 1u);
        const u8* a_base = a_smem + st * A_STAGE;
        const u8* b_base = b_smem + st * B_STAGE;
        const u8* bsc_base = bsc_smem + st * BSC_STAGE;
        const u32* asc_base = (const u32*)((const u8*)asc_smem + ((kt >> 1) & 1) * ASC_SLOT);
        i32 sc_col = (kt & 1) * 2;

#pragma unroll
        for (i32 k64 = 0; k64 < 2; ++k64) {
            u32 af[MT][4];
            u32 asc[MT];
            u32 bf[MR][2];
            u32 bsc[MR];
#pragma unroll
            for (i32 mm = 0; mm < MT; ++mm) {
                i32 plane_row = warp_m * WTOK + mm * 16;
                i32 r_a = plane_row + a_row_off;
                i32 lb = k64 * 32 + a_col_byte;
                i32 pb = ((lb >> 4) ^ ((r_a >> 1) & 3)) * 16 + (lb & 15);
                ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3], smem_u32(a_base + r_a * 64 + pb));
                asc[mm] = asc_base[(plane_row + sfa_row) * 4 + sc_col + k64];
            }
#pragma unroll
            for (i32 mn = 0; mn < MR; ++mn) {
                i32 pair_row = warp_n * WROW + mn * 8;
                i32 r_b = pair_row + b_row_off;
                i32 lb = k64 * 32 + b_col_byte;
                i32 pb = ((lb >> 4) ^ ((r_b >> 1) & 3)) * 16 + (lb & 15);
                ldmatrix_x2(bf[mn][0], bf[mn][1], smem_u32(b_base + r_b * 64 + pb));
                i32 srow = pair_row + sfb_row;
                bsc[mn] = *(const u32*)(bsc_base + (k64 * 32 + (srow & 31)) * 16 + (srow >> 5) * 4);
            }
#pragma unroll
            for (i32 mm = 0; mm < MT; ++mm) {
#pragma unroll
                for (i32 mn = 0; mn < MR; ++mn) {
                    mma_nvf4_16864(acc[mm][mn], af[mm], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
                }
            }
        }
        fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + st);
    }

    float ws = p.w_scale_val * (p.w_scale_ptr ? *p.w_scale_ptr : 1.0f);
    i32 g = lane >> 2;
    i32 q = lane & 3;
    i32 rw = row_begin + warp_n * WROW;

#pragma unroll
    for (i32 mm = 0; mm < MT; ++mm) {
#pragma unroll
        for (i32 h = 0; h < 2; ++h) {
            i32 tk = token_begin + warp_m * WTOK + mm * 16 + g + h * 8;
            if (tk >= p.tokens) continue;
            float alpha = p.gs[tk] * ws;
#pragma unroll
            for (i32 mn = 0; mn < MR; ++mn) {
                i32 r_out = rw + mn * 8 + q * 2;
                if (r_out + 1 < p.n_rows) {
                    float v0 = acc[mm][mn][2 * h] * alpha;
                    float v1 = acc[mm][mn][2 * h + 1] * alpha;
                    u64 base_idx = (u64)tk * p.ld_dst + (u64)r_out;
                    if (p.add_residual && p.residual) {
                        if (p.res_bf16) {
                            u32 rpair = *(const u32*)((const u16*)p.residual + base_idx);
                            v0 += bf16_to_f32((u16)(rpair & 0xffffu));
                            v1 += bf16_to_f32((u16)(rpair >> 16));
                        } else {
                            float2 rpair = *(const float2*)((const float*)p.residual + base_idx);
                            v0 += rpair.x;
                            v1 += rpair.y;
                        }
                    }
                    if (p.out_bf16) {
                        *(u32*)((u16*)p.dst + base_idx) = f32x2_to_bf16x2(v0, v1);
                    } else {
                        *(float2*)((float*)p.dst + base_idx) = make_float2(v0, v1);
                    }
                }
            }
        }
    }
    pdl_launch_dependents(p.pdl);
}

extern "C" __global__ __launch_bounds__(128, 4) void nvfp4_prefill_fallback_gemm(
    const u8* __restrict__ q_codes,
    const u32* __restrict__ q_scales,
    const float* __restrict__ q_gs,
    const u8* __restrict__ w,
    const float* __restrict__ w_scale_ptr,
    float w_scale_val,
    const void* __restrict__ residual,
    void* __restrict__ dst,
    u32 m,
    u32 n,
    u32 k,
    u64 ld_dst,
    u32 two_term,
    u32 add_residual,
    u32 res_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 warp_n = warp & 1u;
    u32 warp_m = warp >> 1;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u32 n_base = blockIdx.y * 32u + warp_n * 16u;
    u32 m_base = blockIdx.x * 16u + warp_m * 8u;
    if (n_base >= n || m_base >= m) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 n_k64 = k >> 6;
    u64 row_code_bytes = (u64)(k >> 1);
    const u8* w_scales = w + (u64)n * row_code_bytes;

    u32 ld_row = n_base + group + ((tid >> 1) << 3);
    bool ld_valid = (ld_row < n);
    u32 ld_row_cl = ld_valid ? ld_row : (n - 1u);
    u32 ld_off16 = (tid & 1u) << 4;

    u32 sfa_row = n_base + (((lane & 1u) << 3) | group);
    bool sfa_valid = (sfa_row < n);
    u32 sfa_row_cl = sfa_valid ? sfa_row : (n - 1u);

    u32 m_col = m_base + group;
    bool m_valid = (m_col < m);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 ch = 0u; ch < n_k64; ++ch) {
        uint4 wv = ld_valid
            ? ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)ch << 5) + ld_off16)
            : make_uint4(0u, 0u, 0u, 0u);
        u32 sfa = sfa_valid
            ? ld_nc_u32(w_scales + nvfp4_plane_scale_off(sfa_row_cl, ch, n_k64))
            : 0u;
        u32 wf[4] = {wv.x, wv.y, wv.z, wv.w};
        quad_transpose(wf, (i32)tid);
        u32 af[4] = {wf[0], wf[2], wf[1], wf[3]};

        u32 b0_0 = 0u, b1_0 = 0u, sfb_0 = 0u;
        if (m_valid) {
            const u8* qc0 = q_codes + (u64)m_col * row_code_bytes + ((u64)ch << 5);
            b0_0 = ld_nc_u32(qc0 + (tid << 2));
            b1_0 = ld_nc_u32(qc0 + 16u + (tid << 2));
            sfb_0 = ld_nc_u32(q_scales + (u64)m_col * (u64)n_k64 + (u64)ch);
        }
        mma_nvf4_16864(acc0, af, b0_0, b1_0, sfa, sfb_0);

        if (two_term) {
            u32 b0_1 = 0u, b1_1 = 0u, sfb_1 = 0u;
            if (m_valid) {
                u64 slot1 = (u64)m + (u64)m_col;
                const u8* qc1 = q_codes + slot1 * row_code_bytes + ((u64)ch << 5);
                b0_1 = ld_nc_u32(qc1 + (tid << 2));
                b1_1 = ld_nc_u32(qc1 + 16u + (tid << 2));
                sfb_1 = ld_nc_u32(q_scales + slot1 * (u64)n_k64 + (u64)ch);
            }
            mma_nvf4_16864(acc1, af, b0_1, b1_1, sfa, sfb_1);
        }
    }

    float ws = w_scale_val * (w_scale_ptr ? *w_scale_ptr : 1.0f);
    u64 stride = ld_dst ? ld_dst : (u64)n;
#pragma unroll
    for (u32 r_half = 0u; r_half < 2u; ++r_half) {
        u32 r_out = n_base + group + (r_half << 3);
        if (r_out >= n) continue;
#pragma unroll
        for (u32 e = 0u; e < 2u; ++e) {
            u32 tk = m_base + (tid << 1) + e;
            if (tk >= m) continue;
            u32 ci = (r_half << 1) + e;
            float sum = two_term ? (acc0[ci] + 0.25f * acc1[ci]) : acc0[ci];
            float val = sum * (q_gs[tk] * ws);
            u64 out_idx = (u64)tk * stride + (u64)r_out;
            if (add_residual && residual) {
                float rv = res_bf16
                    ? bf16_to_f32(((const u16*)residual)[out_idx])
                    : ((const float*)residual)[out_idx];
                val += rv;
            }
            if (out_bf16) {
                ((u16*)dst)[out_idx] = f32_to_bf16(val);
            } else {
                ((float*)dst)[out_idx] = val;
            }
        }
    }
    pdl_launch_dependents(pdl);
}
"#;
