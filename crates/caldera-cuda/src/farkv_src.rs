pub const SM120_FARKV_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;
#define INFINITY (__uint_as_float(0x7f800000u))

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

__device__ __forceinline__ u16 f32_to_f16(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float f16_to_f32(u16 x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ u32 f32x2_to_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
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
    return f16_to_f32(h0);
}

__device__ __forceinline__ u32 e4m3x2_to_f16x2(u8 lo, u8 hi) {
    u16 pair = (u16)lo | ((u16)hi << 8);
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return h2;
}

__device__ __forceinline__ u32 e2m1_byte_mul_f16x2(u8 code_byte, u32 sc_f16x2) {
    u16 c = (u16)code_byte;
    u32 out;
    asm("{ .reg .b8 t, pad; .reg .b32 h2; mov.b16 {t, pad}, %1; cvt.rn.f16x2.e2m1x2 h2, t; mul.rn.f16x2 %0, h2, %2; }"
        : "=r"(out) : "h"(c), "r"(sc_f16x2));
    return out;
}

__device__ __forceinline__ uint4 ld_nc16_kv(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_nc8_kv(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ u8 f32x2_to_e2m1x2(float lo, float hi) {
    u16 c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c) : "f"(lo), "f"(hi));
    return (u8)(c & 0xffu);
}

__device__ __forceinline__ uint4 kv4_decode8(u32 codes, u8 scale_code) {
    u32 sc2 = e4m3x2_to_f16x2(scale_code, scale_code);
    uint4 out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 t3, b3;\n"
        "mul.rn.f16x2 %0, t0, %5;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "mul.rn.f16x2 %2, t2, %5;\n"
        "mul.rn.f16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "r"(codes), "r"(sc2));
    return out;
}

__device__ __forceinline__ uint4 kv_i8_decode8(uint2 raw8, u16 scale_f16) {
    float sc = f16_to_f32(scale_f16);
    u32 w0 = raw8.x;
    u32 w1 = raw8.y;
    uint4 out;
    out.x = f32x2_to_f16x2((float)(i8)(w0 & 0xffu) * sc, (float)(i8)((w0 >> 8) & 0xffu) * sc);
    out.y = f32x2_to_f16x2((float)(i8)((w0 >> 16) & 0xffu) * sc, (float)(i8)((w0 >> 24) & 0xffu) * sc);
    out.z = f32x2_to_f16x2((float)(i8)(w1 & 0xffu) * sc, (float)(i8)((w1 >> 8) & 0xffu) * sc);
    out.w = f32x2_to_f16x2((float)(i8)((w1 >> 16) & 0xffu) * sc, (float)(i8)((w1 >> 24) & 0xffu) * sc);
    return out;
}

__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x2(u32& r0, u32& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x2_t(u32& r0, u32& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma16816_f16(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16_zfill(void* dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
#else
    (void)dst;
    (void)src;
    (void)ok;
#endif
}

__device__ __forceinline__ void cp_async8_zfill(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
}

__device__ __forceinline__ void cp_async4_zfill(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(ok ? 4 : 0));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

__device__ __forceinline__ u64 hybrid_kv_default_cell_bytes(u32 kv_format, u32 n_kv, u32 hd) {
    if (kv_format == 1u) {
        return (((u64)n_kv * (u64)((hd >> 1) + (hd >> 4)) + 15ull) & ~15ull);
    }
    if (kv_format == 2u) {
        return (((u64)n_kv * (u64)hd + (u64)n_kv * (u64)(hd >> 6) * 2ull + 15ull) & ~15ull);
    }
    return (u64)n_kv * (u64)hd * 2ull;
}

extern "C" __global__ __launch_bounds__(256, 2) void hybrid_kv_append(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    u8* __restrict__ k_cache,
    u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    u32 num_tokens,
    u32 n_kv,
    u32 hd,
    u32 k_in_stride,
    u32 v_in_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 start_pos,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 kv_format,
    u32 in_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 item = blockIdx.x * 8u + warp;
    u32 total_items = num_tokens * n_kv * 2u;
    if (item >= total_items) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 is_v = item & 1u;
    u32 th = item >> 1;
    u32 tok = th / n_kv;
    u32 head = th - tok * n_kv;
    u32 pos = positions ? positions[tok] : (start_pos + tok);
    if (pos < kv_base_pos) {
        pdl_launch_dependents(pdl);
        return;
    }
    u64 rel_pos = (u64)(pos - kv_base_pos);
    u64 cell = (ring_cells > 0u) ? (u64)(pos % ring_cells) : rel_pos;

    u64 def_cb = hybrid_kv_default_cell_bytes(kv_format, n_kv, hd);
    u64 cs = is_v ? (v_cell_stride ? v_cell_stride : def_cb) : (k_cell_stride ? k_cell_stride : def_cb);
    u8* cell_ptr = (is_v ? v_cache : k_cache) + cell * cs;

    u32 in_stride = is_v ? (v_in_stride ? v_in_stride : (n_kv * hd)) : (k_in_stride ? k_in_stride : (n_kv * hd));
    const void* src_base = is_v ? v_in : k_in;
    u64 src_off = (u64)tok * (u64)in_stride + (u64)head * (u64)hd;

    u32 chunks128 = hd >> 7;
#pragma unroll 1
    for (u32 ch = 0u; ch < chunks128; ++ch) {
        u32 d0 = (ch << 7) + (lane << 2);
        float x0, x1, x2, x3;
        if (in_bf16) {
            uint2 u = *(const uint2*)((const u16*)src_base + src_off + d0);
            x0 = bf16_to_f32((u16)(u.x & 0xffffu));
            x1 = bf16_to_f32((u16)(u.x >> 16));
            x2 = bf16_to_f32((u16)(u.y & 0xffffu));
            x3 = bf16_to_f32((u16)(u.y >> 16));
        } else {
            float4 v = *(const float4*)((const float*)src_base + src_off + d0);
            x0 = v.x; x1 = v.y; x2 = v.z; x3 = v.w;
        }

        if (kv_format == 0u) {
            u16* dst16 = (u16*)cell_ptr + (u64)head * (u64)hd + d0;
            *(uint2*)dst16 = make_uint2(f32x2_to_f16x2(x0, x1), f32x2_to_f16x2(x2, x3));
        } else if (kv_format == 1u) {
            float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            am = quad_max(am);
            u8 sb = f32_to_e4m3(fmaxf(am, 6.0f * 0.001953125f) * (1.0f / 6.0f));
            float sd = e4m3_to_f32(sb);
            float inv = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
            u8 c0 = f32x2_to_e2m1x2(fminf(fmaxf(x0 * inv, -6.0f), 6.0f), fminf(fmaxf(x1 * inv, -6.0f), 6.0f));
            u8 c1 = f32x2_to_e2m1x2(fminf(fmaxf(x2 * inv, -6.0f), 6.0f), fminf(fmaxf(x3 * inv, -6.0f), 6.0f));
            u32 rb = hd >> 1;
            *(u16*)(cell_ptr + (u64)head * (u64)rb + (d0 >> 1)) = (u16)((u16)c0 | ((u16)c1 << 8));
            if ((lane & 3u) == 0u) {
                cell_ptr[(u64)n_kv * (u64)rb + (u64)head * (u64)(hd >> 4) + (d0 >> 4)] = sb;
            }
        } else {
            float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
#pragma unroll
            for (i32 o = 1; o < 16; o <<= 1) {
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            }
            u16 sh16 = f32_to_f16(am * (1.0f / 127.0f));
            float sd = f16_to_f32(sh16);
            float inv = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
            i32 q0 = __float2int_rn(fminf(fmaxf(x0 * inv, -127.0f), 127.0f));
            i32 q1 = __float2int_rn(fminf(fmaxf(x1 * inv, -127.0f), 127.0f));
            i32 q2 = __float2int_rn(fminf(fmaxf(x2 * inv, -127.0f), 127.0f));
            i32 q3 = __float2int_rn(fminf(fmaxf(x3 * inv, -127.0f), 127.0f));
            u32 packed = (u32)(u8)(i8)q0
                       | ((u32)(u8)(i8)q1 << 8)
                       | ((u32)(u8)(i8)q2 << 16)
                       | ((u32)(u8)(i8)q3 << 24);
            *(u32*)(cell_ptr + (u64)head * (u64)hd + d0) = packed;
            if ((lane & 15u) == 0u) {
                u16* sc_ptr = (u16*)(cell_ptr + (u64)n_kv * (u64)hd);
                sc_ptr[(u64)head * (u64)(hd >> 6) + (d0 >> 6)] = sh16;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

struct __align__(16) NvFp4DecodeDynSmem {
    u8 raw_half[2][2304];
    u16 kv_f16[2][16][136];
};

extern "C" __global__ __launch_bounds__(64, 4) void hybrid_decode_nvfp4_2kv128_chunks(
    const void* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    u32 num_queries,
    u32 n_head,
    u32 q_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 default_pos0,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 window,
    u32 key_lo,
    u32 key_hi,
    float scale,
    u32 num_splits,
    u32 q_bf16,
    u32 causal,
    u32 pdl
) {
    extern __shared__ __align__(16) u8 smem_nvfp4_dec[];
    NvFp4DecodeDynSmem* sm = (NvFp4DecodeDynSmem*)smem_nvfp4_dec;

    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    u32 split = blockIdx.x;
    u32 q_idx = blockIdx.y;
    if (q_idx >= num_queries || split >= num_splits) {
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 G = n_head >> 1;

    u32 pos = positions ? positions[q_idx] : (default_pos0 + q_idx);
    u32 c_hi = causal ? (pos + 1u) : key_hi;
    u32 s_lo = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    u32 eff_lo = (s_lo > key_lo) ? s_lo : key_lo;
    u32 eff_hi = (c_hi < key_hi) ? c_hi : key_hi;

    auto write_empty = [&]() {
        for (u32 e = 0u; e < 2u; ++e) {
            u32 rr = g + (e << 3);
            if (rr < G) {
                u32 head = warp * G + rr;
                u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
                if (t == 0u) part_ml[slot] = make_float2(-INFINITY, 0.0f);
                float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
                for (i32 dt = 0; dt < 16; ++dt) *(float2*)(dst + dt * 8) = make_float2(0.0f, 0.0f);
            }
        }
    };

    if (eff_lo >= eff_hi) {
        write_empty();
        return;
    }

    u32 t_min = eff_lo >> 4;
    u32 t_max = (eff_hi - 1u) >> 4;
    u32 total_tiles = t_max - t_min + 1u;
    u32 my_t0 = t_min + (u32)(((u64)split * (u64)total_tiles) / (u64)num_splits);
    u32 my_t1_excl = t_min + (u32)(((u64)(split + 1u) * (u64)total_tiles) / (u64)num_splits);

    if (my_t0 >= my_t1_excl) {
        write_empty();
        return;
    }

    u64 k_cs = k_cell_stride ? k_cell_stride : 144ull;
    u64 v_cs = v_cell_stride ? v_cell_stride : 144ull;
    bool packed_cells = (k_cs == 144ull && v_cs == 144ull);

    auto stage_half_tile = [&](bool is_v, u32 buf, u32 tile_idx) {
        u32 base_key = tile_idx << 4;
        u8* dst = sm->raw_half[buf];
        if (packed_cells && ring_cells == 0u && base_key >= eff_lo && base_key >= kv_base_pos && (base_key + 16u) <= eff_hi) {
            u64 c0 = (u64)(base_key - kv_base_pos);
            const u8* src = (is_v ? v_cache : k_cache) + c0 * 144ull;
            u32 off0 = tid << 4;
            cp_async16_zfill(dst + off0, src + off0, true);
            cp_async16_zfill(dst + 1024u + off0, src + 1024u + off0, true);
            if (tid < 16u) {
                cp_async16_zfill(dst + 2048u + (tid << 4), src + 2048u + (tid << 4), true);
            }
        } else {
            auto async_chunk = [&](u32 chunk_idx) {
                u32 j = chunk_idx / 9u;
                u32 c16 = chunk_idx - j * 9u;
                u32 key = base_key + j;
                bool ok = (key >= eff_lo && key < eff_hi && key >= kv_base_pos);
                u64 cell = ok ? ((ring_cells > 0u) ? (u64)(key % ring_cells) : (u64)(key - kv_base_pos)) : 0ull;
                const u8* base = is_v ? (v_cache + cell * v_cs) : (k_cache + cell * k_cs);
                const u8* src_ptr = ok ? (base + (c16 << 4)) : (is_v ? v_cache : k_cache);
                cp_async16_zfill(dst + (chunk_idx << 4), src_ptr, ok);
            };
            async_chunk(tid);
            async_chunk(64u + tid);
            if (tid < 16u) {
                async_chunk(128u + tid);
            }
        }
    };

    u32 n_my_tiles = my_t1_excl - my_t0;
    stage_half_tile(false, 0u, my_t0);
    cp_commit();
    stage_half_tile(true, 1u, my_t0);
    cp_commit();

    u32 qf[8][4];
    u32 ql[8][4];
    u32 q_row_stride = q_stride ? q_stride : (n_head * 128u);
#pragma unroll
    for (i32 ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            u32 e = (u32)(r & 1);
            u32 rr = g + (e << 3);
            bool ok = (rr < G);
            u32 head = warp * G + (ok ? rr : 0u);
            u32 d = (u32)(ks * 16 + (i32)(t << 1) + ((r >> 1) << 3));
            u64 q_off = (u64)q_idx * (u64)q_row_stride + (u64)head * 128ull + (u64)d;
            float vx = 0.0f, vy = 0.0f;
            if (ok) {
                if (q_bf16) {
                    u32 p2 = *(const u32*)((const u16*)q + q_off);
                    vx = bf16_to_f32((u16)(p2 & 0xffffu)) * scale;
                    vy = bf16_to_f32((u16)(p2 >> 16)) * scale;
                } else {
                    float2 p2 = *(const float2*)((const float*)q + q_off);
                    vx = p2.x * scale;
                    vy = p2.y * scale;
                }
            }
            u32 hi = f32x2_to_f16x2(vx, vy);
            qf[ks][r] = hi;
            float hx = f16_to_f32((u16)(hi & 0xffffu));
            float hy = f16_to_f32((u16)(hi >> 16));
            ql[ks][r] = f32x2_to_f16x2(vx - hx, vy - hy);
        }
    }

    float o[16][4];
#pragma unroll
    for (i32 i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m_st[2] = {-INFINITY, -INFINITY};
    float l_st[2] = {0.0f, 0.0f};
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    u32 h_code_off = warp * 64u;
    u32 h_sc_off = 128u + warp * 8u;
    u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
    u32 k_col_bit = ((lane >> 3) & 1u) << 3;
    u32 v_row = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 v_col_off = (lane >> 4) << 3;

    auto decode_raw_to_f16 = [&](const u8* raw_src) {
#pragma unroll
        for (u32 i = 0u; i < 4u; ++i) {
            u32 blk = lane + (i << 5);
            u32 j = blk >> 3;
            u32 g16 = blk & 7u;
            const u8* cell_p = raw_src + j * 144u;
            uint2 kc2 = *(const uint2*)(cell_p + h_code_off + (g16 << 3));
            u8 sc_b = cell_p[h_sc_off + g16];
            *(uint4*)(&sm->kv_f16[warp][j][g16 << 4]) = kv4_decode8(kc2.x, sc_b);
            *(uint4*)(&sm->kv_f16[warp][j][(g16 << 4) + 8u]) = kv4_decode8(kc2.y, sc_b);
        }
    };

    for (u32 idx = 0u; idx < n_my_tiles; ++idx) {
        u32 tile = my_t0 + idx;
        cp_wait<1>();
        __syncthreads();

        decode_raw_to_f16(sm->raw_half[0]);
        __syncthreads();
        if (idx + 1u < n_my_tiles) {
            stage_half_tile(false, 0u, tile + 1u);
        }
        cp_commit();

        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (i32 ks = 0; ks < 8; ++ks) {
            u32 b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, &sm->kv_f16[warp][k_row][(u32)(ks * 16) + k_col_bit]);
            mma16816_f16(s[0], qf[ks], b0, b1);
            mma16816_f16(s[1], qf[ks], b2, b3);
            mma16816_f16(s[0], ql[ks], b0, b1);
            mma16816_f16(s[1], ql[ks], b2, b3);
        }

        float p[2][2][2];
#pragma unroll
        for (i32 e = 0; e < 2; ++e) {
            float v[2][2];
            float mx = -INFINITY;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    u32 key = (tile << 4) + (u32)(nt * 8) + (t << 1) + (u32)c;
                    bool ok = (key >= eff_lo && key < eff_hi);
                    v[nt][c] = ok ? (s[nt][2 * e + c] * kLog2e) : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = quad_max(mx);
            float mn = fmaxf(m_st[e], mx);
            float corr = (mn == -INFINITY) ? 1.0f : exp2f(m_st[e] - mn);
            float sum = 0.0f;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    p[e][nt][c] = (v[nt][c] == -INFINITY) ? 0.0f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            }
            l_st[e] = l_st[e] * corr + sum;
            m_st[e] = mn;
#pragma unroll
            for (i32 dt = 0; dt < 16; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

        u32 pa[4] = {
            f32x2_to_f16x2(p[0][0][0], p[0][0][1]),
            f32x2_to_f16x2(p[1][0][0], p[1][0][1]),
            f32x2_to_f16x2(p[0][1][0], p[0][1][1]),
            f32x2_to_f16x2(p[1][1][0], p[1][1][1])
        };

        cp_wait<1>();
        __syncthreads();
        decode_raw_to_f16(sm->raw_half[1]);
        __syncthreads();
        if (idx + 1u < n_my_tiles) {
            stage_half_tile(true, 1u, tile + 1u);
        }
        cp_commit();

#pragma unroll
        for (i32 dt = 0; dt < 16; dt += 2) {
            u32 b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, &sm->kv_f16[warp][v_row][(u32)(dt * 8) + v_col_off]);
            mma16816_f16(o[dt], pa, b0, b1);
            mma16816_f16(o[dt + 1], pa, b2, b3);
        }
    }
    cp_wait<0>();

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L = quad_sum(l_st[e]);
        u32 rr = g + ((u32)e << 3);
        if (rr >= G) continue;
        u32 head = warp * G + rr;
        u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
        if (t == 0u) {
            float m_ln = (m_st[e] == -INFINITY) ? -INFINITY : (m_st[e] * kLn2);
            part_ml[slot] = make_float2(m_ln, L);
        }
        float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            *(float2*)(dst + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 6) void hybrid_decode_general_chunks_128(
    const void* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    u32 num_queries,
    u32 n_head,
    u32 n_kv,
    u32 hd,
    u32 q_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 default_pos0,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 window,
    u32 key_lo,
    u32 key_hi,
    float scale,
    u32 num_splits,
    u32 kv_format,
    u32 q_bf16,
    u32 causal,
    u32 pdl
) {
    __shared__ __align__(16) u16 k_f16[16][136];
    __shared__ __align__(16) u16 v_f16[16][136];

    pdl_wait(pdl);
    u32 split = blockIdx.x;
    u32 qk = blockIdx.y;
    u32 q_idx = qk / n_kv;
    u32 kvh = qk - q_idx * n_kv;
    if (q_idx >= num_queries || split >= num_splits) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 lane = threadIdx.x & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 G = n_head / n_kv;

    u32 pos = positions ? positions[q_idx] : (default_pos0 + q_idx);
    u32 c_hi = causal ? (pos + 1u) : key_hi;
    u32 s_lo = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    u32 eff_lo = (s_lo > key_lo) ? s_lo : key_lo;
    u32 eff_hi = (c_hi < key_hi) ? c_hi : key_hi;

    auto write_empty = [&]() {
        for (u32 e = 0u; e < 2u; ++e) {
            u32 rr = g + (e << 3);
            if (rr < G) {
                u32 head = kvh * G + rr;
                u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
                if (t == 0u) part_ml[slot] = make_float2(-INFINITY, 0.0f);
                float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
                for (i32 dt = 0; dt < 16; ++dt) {
                    *(float2*)(dst + (u64)dt * 8ull) = make_float2(0.0f, 0.0f);
                }
            }
        }
    };

    if (eff_lo >= eff_hi) {
        write_empty();
        pdl_launch_dependents(pdl);
        return;
    }

    u32 t_min = eff_lo >> 4;
    u32 t_max = (eff_hi - 1u) >> 4;
    u32 total_tiles = t_max - t_min + 1u;
    u32 tiles_per = (total_tiles + num_splits - 1u) / num_splits;
    u32 my_t0 = t_min + split * tiles_per;
    u32 my_t1_excl = my_t0 + tiles_per;
    if (my_t1_excl > t_max + 1u) my_t1_excl = t_max + 1u;
    if (my_t0 >= my_t1_excl) {
        write_empty();
        pdl_launch_dependents(pdl);
        return;
    }

    u64 def_cb = hybrid_kv_default_cell_bytes(kv_format, n_kv, 128u);
    u64 k_cs = k_cell_stride ? k_cell_stride : def_cb;
    u64 v_cs = v_cell_stride ? v_cell_stride : def_cb;
    u32 q_row_stride = q_stride ? q_stride : (n_head * 128u);

    u32 qf[8][4];
    u32 ql[8][4];
#pragma unroll
    for (i32 ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            u32 e = (u32)(r & 1);
            u32 rr = g + (e << 3);
            bool ok = (rr < G);
            u32 head = kvh * G + (ok ? rr : 0u);
            u32 d = (u32)(ks * 16) + (t << 1) + ((u32)(r >> 1) << 3);
            u64 q_off = (u64)q_idx * (u64)q_row_stride + (u64)head * 128ull + (u64)d;
            float vx = 0.0f, vy = 0.0f;
            if (ok) {
                if (q_bf16) {
                    u32 p2 = *(const u32*)((const u16*)q + q_off);
                    vx = bf16_to_f32((u16)(p2 & 0xffffu)) * scale;
                    vy = bf16_to_f32((u16)(p2 >> 16)) * scale;
                } else {
                    float2 p2 = *(const float2*)((const float*)q + q_off);
                    vx = p2.x * scale;
                    vy = p2.y * scale;
                }
            }
            u32 hi = f32x2_to_f16x2(vx, vy);
            qf[ks][r] = hi;
            float hx = f16_to_f32((u16)(hi & 0xffffu));
            float hy = f16_to_f32((u16)(hi >> 16));
            ql[ks][r] = f32x2_to_f16x2(vx - hx, vy - hy);
        }
    }

    float o[16][4];
#pragma unroll
    for (i32 i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m_st[2] = {-INFINITY, -INFINITY};
    float l_st[2] = {0.0f, 0.0f};
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    for (u32 tile = my_t0; tile < my_t1_excl; ++tile) {
        for (u32 idx = lane; idx < 256u; idx += 32u) {
            u32 j = idx >> 4;
            u32 c8 = idx & 15u;
            u32 key = (tile << 4) + j;
            bool ok = (key >= eff_lo && key < eff_hi && key >= kv_base_pos);
            uint4 kw = make_uint4(0u, 0u, 0u, 0u);
            uint4 vw = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                u64 cell = (ring_cells > 0u) ? (u64)(key % ring_cells) : (u64)(key - kv_base_pos);
                const u8* kp = k_cache + cell * k_cs;
                const u8* vp = v_cache + cell * v_cs;
                if (kv_format == 0u) {
                    kw = *(const uint4*)((const u16*)kp + (u64)kvh * 128ull + (c8 << 3));
                    vw = *(const uint4*)((const u16*)vp + (u64)kvh * 128ull + (c8 << 3));
                } else if (kv_format == 1u) {
                    u32 kc = *(const u32*)(kp + (u64)kvh * 64ull + (c8 << 2));
                    u32 vc = *(const u32*)(vp + (u64)kvh * 64ull + (c8 << 2));
                    u8 ks = kp[(u64)n_kv * 64ull + (u64)kvh * 8ull + (c8 >> 1)];
                    u8 vs = vp[(u64)n_kv * 64ull + (u64)kvh * 8ull + (c8 >> 1)];
                    kw = kv4_decode8(kc, ks);
                    vw = kv4_decode8(vc, vs);
                } else {
                    uint2 kr = *(const uint2*)(kp + (u64)kvh * 128ull + (c8 << 3));
                    uint2 vr = *(const uint2*)(vp + (u64)kvh * 128ull + (c8 << 3));
                    u16 ks = ((const u16*)(kp + (u64)n_kv * 128ull))[(u64)kvh * 2ull + (c8 >> 3)];
                    u16 vs = ((const u16*)(vp + (u64)n_kv * 128ull))[(u64)kvh * 2ull + (c8 >> 3)];
                    kw = kv_i8_decode8(kr, ks);
                    vw = kv_i8_decode8(vr, vs);
                }
            }
            *(uint4*)(&k_f16[j][c8 << 3]) = kw;
            *(uint4*)(&v_f16[j][c8 << 3]) = vw;
        }
        __syncwarp();

        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (i32 ks = 0; ks < 8; ++ks) {
            u32 b0, b1, b2, b3;
            u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
            u32 k_col = (u32)(ks * 16) + (((lane >> 3) & 1u) << 3);
            ldsm_x4(b0, b1, b2, b3, &k_f16[k_row][k_col]);
            mma16816_f16(s[0], qf[ks], b0, b1);
            mma16816_f16(s[1], qf[ks], b2, b3);
            mma16816_f16(s[0], ql[ks], b0, b1);
            mma16816_f16(s[1], ql[ks], b2, b3);
        }

        float p[2][2][2];
#pragma unroll
        for (i32 e = 0; e < 2; ++e) {
            float v[2][2];
            float mx = -INFINITY;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    u32 key = (tile << 4) + (u32)(nt * 8) + (t << 1) + (u32)c;
                    bool ok = (key >= eff_lo && key < eff_hi);
                    v[nt][c] = ok ? (s[nt][2 * e + c] * kLog2e) : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = quad_max(mx);
            float mn = fmaxf(m_st[e], mx);
            float corr = (mn == -INFINITY) ? 1.0f : exp2f(m_st[e] - mn);
            float sum = 0.0f;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    p[e][nt][c] = (v[nt][c] == -INFINITY) ? 0.0f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            }
            l_st[e] = l_st[e] * corr + sum;
            m_st[e] = mn;
#pragma unroll
            for (i32 dt = 0; dt < 16; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

        u32 pa[4] = {
            f32x2_to_f16x2(p[0][0][0], p[0][0][1]),
            f32x2_to_f16x2(p[1][0][0], p[1][0][1]),
            f32x2_to_f16x2(p[0][1][0], p[0][1][1]),
            f32x2_to_f16x2(p[1][1][0], p[1][1][1])
        };
        u32 v_row = (lane & 7u) + (((lane >> 3) & 1u) << 3);
        u32 v_col_off = (lane >> 4) << 3;
#pragma unroll
        for (i32 dt = 0; dt < 16; dt += 2) {
            u32 b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, &v_f16[v_row][(u32)(dt * 8) + v_col_off]);
            mma16816_f16(o[dt], pa, b0, b1);
            mma16816_f16(o[dt + 1], pa, b2, b3);
        }
        __syncwarp();
    }

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L = quad_sum(l_st[e]);
        u32 rr = g + ((u32)e << 3);
        if (rr >= G) continue;
        u32 head = kvh * G + rr;
        u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
        if (t == 0u) {
            float m_ln = (m_st[e] == -INFINITY) ? -INFINITY : (m_st[e] * kLn2);
            part_ml[slot] = make_float2(m_ln, L);
        }
        float* dst = part_o + slot * 128ull + (u64)(t << 1);
#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            *(float2*)(dst + (u64)dt * 8ull) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(64, 3) void hybrid_decode_general_chunks_256(
    const void* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    u32 num_queries,
    u32 n_head,
    u32 n_kv,
    u32 hd,
    u32 q_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 default_pos0,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 window,
    u32 key_lo,
    u32 key_hi,
    float scale,
    u32 num_splits,
    u32 kv_format,
    u32 q_bf16,
    u32 causal,
    u32 pdl
) {
    __shared__ __align__(16) u16 k_f16[16][264];
    __shared__ __align__(16) u16 v_f16[16][264];
    __shared__ float s_qk[2][32][8];

    pdl_wait(pdl);
    u32 split = blockIdx.x;
    u32 qk = blockIdx.y;
    u32 q_idx = qk / n_kv;
    u32 kvh = qk - q_idx * n_kv;
    if (q_idx >= num_queries || split >= num_splits) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 tid = threadIdx.x;
    u32 d_half = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 G = n_head / n_kv;
    u32 d_base = d_half * 128u;

    u32 pos = positions ? positions[q_idx] : (default_pos0 + q_idx);
    u32 c_hi = causal ? (pos + 1u) : key_hi;
    u32 s_lo = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    u32 eff_lo = (s_lo > key_lo) ? s_lo : key_lo;
    u32 eff_hi = (c_hi < key_hi) ? c_hi : key_hi;

    auto write_empty = [&]() {
        for (u32 e = 0u; e < 2u; ++e) {
            u32 rr = g + (e << 3);
            if (rr < G) {
                u32 head = kvh * G + rr;
                u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
                if (d_half == 0u && t == 0u) part_ml[slot] = make_float2(-INFINITY, 0.0f);
                float* dst = part_o + slot * 256ull + (u64)d_base + (u64)(t << 1);
#pragma unroll
                for (i32 dt = 0; dt < 16; ++dt) {
                    *(float2*)(dst + (u64)dt * 8ull) = make_float2(0.0f, 0.0f);
                }
            }
        }
    };

    if (eff_lo >= eff_hi) {
        write_empty();
        pdl_launch_dependents(pdl);
        return;
    }

    u32 t_min = eff_lo >> 4;
    u32 t_max = (eff_hi - 1u) >> 4;
    u32 total_tiles = t_max - t_min + 1u;
    u32 tiles_per = (total_tiles + num_splits - 1u) / num_splits;
    u32 my_t0 = t_min + split * tiles_per;
    u32 my_t1_excl = my_t0 + tiles_per;
    if (my_t1_excl > t_max + 1u) my_t1_excl = t_max + 1u;
    if (my_t0 >= my_t1_excl) {
        write_empty();
        pdl_launch_dependents(pdl);
        return;
    }

    u64 def_cb = hybrid_kv_default_cell_bytes(kv_format, n_kv, 256u);
    u64 k_cs = k_cell_stride ? k_cell_stride : def_cb;
    u64 v_cs = v_cell_stride ? v_cell_stride : def_cb;
    u32 q_row_stride = q_stride ? q_stride : (n_head * 256u);

    u32 qf[8][4];
    u32 ql[8][4];
#pragma unroll
    for (i32 ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            u32 e = (u32)(r & 1);
            u32 rr = g + (e << 3);
            bool ok = (rr < G);
            u32 head = kvh * G + (ok ? rr : 0u);
            u32 d = d_base + (u32)(ks * 16) + (t << 1) + ((u32)(r >> 1) << 3);
            u64 q_off = (u64)q_idx * (u64)q_row_stride + (u64)head * 256ull + (u64)d;
            float vx = 0.0f, vy = 0.0f;
            if (ok) {
                if (q_bf16) {
                    u32 p2 = *(const u32*)((const u16*)q + q_off);
                    vx = bf16_to_f32((u16)(p2 & 0xffffu)) * scale;
                    vy = bf16_to_f32((u16)(p2 >> 16)) * scale;
                } else {
                    float2 p2 = *(const float2*)((const float*)q + q_off);
                    vx = p2.x * scale;
                    vy = p2.y * scale;
                }
            }
            u32 hi = f32x2_to_f16x2(vx, vy);
            qf[ks][r] = hi;
            float hx = f16_to_f32((u16)(hi & 0xffffu));
            float hy = f16_to_f32((u16)(hi >> 16));
            ql[ks][r] = f32x2_to_f16x2(vx - hx, vy - hy);
        }
    }

    float o[16][4];
#pragma unroll
    for (i32 i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m_st[2] = {-INFINITY, -INFINITY};
    float l_st[2] = {0.0f, 0.0f};
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    for (u32 tile = my_t0; tile < my_t1_excl; ++tile) {
        for (u32 idx = tid; idx < 512u; idx += 64u) {
            u32 j = idx >> 5;
            u32 c8 = idx & 31u;
            u32 key = (tile << 4) + j;
            bool ok = (key >= eff_lo && key < eff_hi && key >= kv_base_pos);
            uint4 kw = make_uint4(0u, 0u, 0u, 0u);
            uint4 vw = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                u64 cell = (ring_cells > 0u) ? (u64)(key % ring_cells) : (u64)(key - kv_base_pos);
                const u8* kp = k_cache + cell * k_cs;
                const u8* vp = v_cache + cell * v_cs;
                if (kv_format == 0u) {
                    kw = *(const uint4*)((const u16*)kp + (u64)kvh * 256ull + (c8 << 3));
                    vw = *(const uint4*)((const u16*)vp + (u64)kvh * 256ull + (c8 << 3));
                } else if (kv_format == 1u) {
                    u32 kc = *(const u32*)(kp + (u64)kvh * 128ull + (c8 << 2));
                    u32 vc = *(const u32*)(vp + (u64)kvh * 128ull + (c8 << 2));
                    u8 ks = kp[(u64)n_kv * 128ull + (u64)kvh * 16ull + (c8 >> 1)];
                    u8 vs = vp[(u64)n_kv * 128ull + (u64)kvh * 16ull + (c8 >> 1)];
                    kw = kv4_decode8(kc, ks);
                    vw = kv4_decode8(vc, vs);
                } else {
                    uint2 kr = *(const uint2*)(kp + (u64)kvh * 256ull + (c8 << 3));
                    uint2 vr = *(const uint2*)(vp + (u64)kvh * 256ull + (c8 << 3));
                    u16 ks = ((const u16*)(kp + (u64)n_kv * 256ull))[(u64)kvh * 4ull + (c8 >> 3)];
                    u16 vs = ((const u16*)(vp + (u64)n_kv * 256ull))[(u64)kvh * 4ull + (c8 >> 3)];
                    kw = kv_i8_decode8(kr, ks);
                    vw = kv_i8_decode8(vr, vs);
                }
            }
            *(uint4*)(&k_f16[j][c8 << 3]) = kw;
            *(uint4*)(&v_f16[j][c8 << 3]) = vw;
        }
        __syncthreads();

        float s_part[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (i32 ks = 0; ks < 8; ++ks) {
            u32 b0, b1, b2, b3;
            u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
            u32 k_col = d_base + (u32)(ks * 16) + (((lane >> 3) & 1u) << 3);
            ldsm_x4(b0, b1, b2, b3, &k_f16[k_row][k_col]);
            mma16816_f16(s_part[0], qf[ks], b0, b1);
            mma16816_f16(s_part[1], qf[ks], b2, b3);
            mma16816_f16(s_part[0], ql[ks], b0, b1);
            mma16816_f16(s_part[1], ql[ks], b2, b3);
        }
#pragma unroll
        for (i32 j = 0; j < 4; ++j) {
            s_qk[d_half][lane][j] = s_part[0][j];
            s_qk[d_half][lane][4 + j] = s_part[1][j];
        }
        __syncthreads();

        float s[2][4];
#pragma unroll
        for (i32 j = 0; j < 4; ++j) {
            s[0][j] = s_qk[0][lane][j] + s_qk[1][lane][j];
            s[1][j] = s_qk[0][lane][4 + j] + s_qk[1][lane][4 + j];
        }

        float p[2][2][2];
#pragma unroll
        for (i32 e = 0; e < 2; ++e) {
            float v[2][2];
            float mx = -INFINITY;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    u32 key = (tile << 4) + (u32)(nt * 8) + (t << 1) + (u32)c;
                    bool ok = (key >= eff_lo && key < eff_hi);
                    v[nt][c] = ok ? (s[nt][2 * e + c] * kLog2e) : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            }
            mx = quad_max(mx);
            float mn = fmaxf(m_st[e], mx);
            float corr = (mn == -INFINITY) ? 1.0f : exp2f(m_st[e] - mn);
            float sum = 0.0f;
#pragma unroll
            for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (i32 c = 0; c < 2; ++c) {
                    p[e][nt][c] = (v[nt][c] == -INFINITY) ? 0.0f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            }
            l_st[e] = l_st[e] * corr + sum;
            m_st[e] = mn;
#pragma unroll
            for (i32 dt = 0; dt < 16; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }

        u32 pa[4] = {
            f32x2_to_f16x2(p[0][0][0], p[0][0][1]),
            f32x2_to_f16x2(p[1][0][0], p[1][0][1]),
            f32x2_to_f16x2(p[0][1][0], p[0][1][1]),
            f32x2_to_f16x2(p[1][1][0], p[1][1][1])
        };
        u32 v_row = (lane & 7u) + (((lane >> 3) & 1u) << 3);
        u32 v_col_off = (lane >> 4) << 3;
#pragma unroll
        for (i32 dt = 0; dt < 16; dt += 2) {
            u32 b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, &v_f16[v_row][d_base + (u32)(dt * 8) + v_col_off]);
            mma16816_f16(o[dt], pa, b0, b1);
            mma16816_f16(o[dt + 1], pa, b2, b3);
        }
        __syncthreads();
    }

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L = quad_sum(l_st[e]);
        u32 rr = g + ((u32)e << 3);
        if (rr >= G) continue;
        u32 head = kvh * G + rr;
        u64 slot = ((u64)q_idx * (u64)n_head + (u64)head) * (u64)num_splits + (u64)split;
        if (d_half == 0u && t == 0u) {
            float m_ln = (m_st[e] == -INFINITY) ? -INFINITY : (m_st[e] * kLn2);
            part_ml[slot] = make_float2(m_ln, L);
        }
        float* dst = part_o + slot * 256ull + (u64)d_base + (u64)(t << 1);
#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            *(float2*)(dst + (u64)dt * 8ull) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void hybrid_decode_attn_merge(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    float* __restrict__ acc_o,
    float2* __restrict__ acc_ml,
    const void* __restrict__ gate,
    void* __restrict__ out,
    u32 num_queries,
    u32 n_head,
    u32 hd,
    u32 gate_stride,
    u32 num_splits,
    u32 pass_flags,
    u32 gate_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    __shared__ float wt[512];
    __shared__ float wmax[8];
    __shared__ float4 grp_acc[32][9];
    __shared__ float g_max;
    __shared__ float g_sum;

    u32 qh = blockIdx.x;
    if (qh >= num_queries * n_head) {
        return;
    }
    u32 q_idx = qh / n_head;
    u32 head = qh - q_idx * n_head;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;

    bool do_init = (pass_flags & 1u) != 0u;
    bool do_final = (pass_flags & 2u) != 0u;

    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    if (!do_init && acc_ml) {
        float2 pml = acc_ml[qh];
        m_prev = pml.x;
        l_prev = pml.y;
    }

    float my_m0 = -INFINITY;
    float my_l0 = 0.0f;
    float my_m1 = -INFINITY;
    float my_l1 = 0.0f;
    if (tid < num_splits) {
        float2 ml = part_ml[(u64)qh * (u64)num_splits + (u64)tid];
        my_m0 = ml.x;
        my_l0 = ml.y;
    }
    if (tid + 256u < num_splits) {
        float2 ml = part_ml[(u64)qh * (u64)num_splits + (u64)(tid + 256u)];
        my_m1 = ml.x;
        my_l1 = ml.y;
    }

    float wm = fmaxf(my_m0, my_m1);
    if (tid == 0u) wm = fmaxf(wm, m_prev);
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
    }
    if (lane == 0u) wmax[warp] = wm;
    __syncthreads();

    if (tid == 0u) {
        float M = wmax[0];
#pragma unroll
        for (u32 w = 1u; w < 8u; ++w) M = fmaxf(M, wmax[w]);
        g_max = M;
    }
    __syncthreads();

    float M = g_max;
    float my_w0 = (tid < num_splits && my_m0 > -INFINITY && M > -INFINITY) ? expf(my_m0 - M) : 0.0f;
    float my_w1 = (tid + 256u < num_splits && my_m1 > -INFINITY && M > -INFINITY) ? expf(my_m1 - M) : 0.0f;
    wt[tid] = my_w0;
    wt[tid + 256u] = my_w1;
    float wl = my_l0 * my_w0 + my_l1 * my_w1;
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        wl += __shfl_xor_sync(0xffffffffu, wl, o);
    }
    if (lane == 0u) wmax[warp] = wl;
    __syncthreads();

    if (tid == 0u) {
        float alpha_p = (!do_init && m_prev > -INFINITY && M > -INFINITY) ? expf(m_prev - M) : 0.0f;
        float L = l_prev * alpha_p;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) L += wmax[w];
        g_sum = L;
        if (blockIdx.y == 0u && acc_ml) {
            acc_ml[qh] = make_float2(M, L);
        }
    }
    __syncthreads();

    u32 slices32 = hd >> 5;
    u32 d_grp = tid & 7u;
    u32 s_grp = tid >> 3;
    const float* qh_part = part_o + (u64)qh * (u64)num_splits * (u64)hd;
    float alpha_p = (!do_init && m_prev > -INFINITY && M > -INFINITY) ? expf(m_prev - M) : 0.0f;
    float L = g_sum;
    float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
    u32 gs = gate_stride ? gate_stride : (n_head * hd);

#pragma unroll 1
    for (u32 sl = blockIdx.y; sl < slices32; sl += gridDim.y) {
        u32 d0 = (sl << 5) + (d_grp << 2);
        float4 psum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 s = s_grp; s < num_splits; s += 32u) {
            float w = wt[s];
            float4 pv = *(const float4*)(qh_part + (u64)s * (u64)hd + (u64)d0);
            psum.x = fmaf(pv.x, w, psum.x);
            psum.y = fmaf(pv.y, w, psum.y);
            psum.z = fmaf(pv.z, w, psum.z);
            psum.w = fmaf(pv.w, w, psum.w);
        }
        grp_acc[s_grp][d_grp] = psum;
        __syncthreads();

        if (s_grp < 8u) {
            float4 a0 = grp_acc[s_grp][d_grp];
            float4 a1 = grp_acc[s_grp + 8u][d_grp];
            float4 a2 = grp_acc[s_grp + 16u][d_grp];
            float4 a3 = grp_acc[s_grp + 24u][d_grp];
            grp_acc[s_grp][d_grp] = make_float4(
                a0.x + a1.x + a2.x + a3.x,
                a0.y + a1.y + a2.y + a3.y,
                a0.z + a1.z + a2.z + a3.z,
                a0.w + a1.w + a2.w + a3.w
            );
        }
        __syncthreads();

        if (s_grp == 0u) {
            float4 acc = (!do_init && acc_o)
                ? *(const float4*)(acc_o + (u64)qh * (u64)hd + (u64)d0)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            acc.x *= alpha_p;
            acc.y *= alpha_p;
            acc.z *= alpha_p;
            acc.w *= alpha_p;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) {
                float4 wp = grp_acc[w][d_grp];
                acc.x += wp.x;
                acc.y += wp.y;
                acc.z += wp.z;
                acc.w += wp.w;
            }
            if (acc_o) {
                *(float4*)(acc_o + (u64)qh * (u64)hd + (u64)d0) = acc;
            }
            if (do_final && out) {
                float v[4] = {acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l};
                if (gate) {
                    u64 goff = (u64)q_idx * (u64)gs + (u64)head * (u64)hd + (u64)d0;
                    if (gate_bf16) {
                        uint2 gp = *(const uint2*)((const u16*)gate + goff);
                        v[0] *= (1.0f / (1.0f + expf(-bf16_to_f32((u16)(gp.x & 0xffffu)))));
                        v[1] *= (1.0f / (1.0f + expf(-bf16_to_f32((u16)(gp.x >> 16)))));
                        v[2] *= (1.0f / (1.0f + expf(-bf16_to_f32((u16)(gp.y & 0xffffu)))));
                        v[3] *= (1.0f / (1.0f + expf(-bf16_to_f32((u16)(gp.y >> 16)))));
                    } else {
                        float4 gp = *(const float4*)((const float*)gate + goff);
                        v[0] *= (1.0f / (1.0f + expf(-gp.x)));
                        v[1] *= (1.0f / (1.0f + expf(-gp.y)));
                        v[2] *= (1.0f / (1.0f + expf(-gp.z)));
                        v[3] *= (1.0f / (1.0f + expf(-gp.w)));
                    }
                }
                u64 ooff = (u64)qh * (u64)hd + (u64)d0;
                if (out_bf16) {
                    *(uint2*)((u16*)out + ooff) = make_uint2(
                        f32x2_to_bf16x2(v[0], v[1]),
                        f32x2_to_bf16x2(v[2], v[3])
                    );
                } else {
                    *(float4*)((float*)out + ooff) = make_float4(v[0], v[1], v[2], v[3]);
                }
            }
        }
        if (sl + gridDim.y < slices32) {
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void hybrid_prompt_attn_128(
    const void* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    float* __restrict__ acc_o,
    float2* __restrict__ acc_ml,
    const void* __restrict__ gate,
    void* __restrict__ out,
    u32 num_queries,
    u32 n_head,
    u32 n_kv,
    u32 hd,
    u32 q_stride,
    u32 gate_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 pos0,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 window,
    u32 key_lo,
    u32 key_hi,
    float scale,
    u32 kv_format,
    u32 pass_flags,
    u32 q_bf16,
    u32 gate_bf16,
    u32 out_bf16,
    u32 causal,
    u32 pdl
) {
    __shared__ __align__(16) u16 kv_stage[2][2][16][136];

    pdl_wait(pdl);
    u32 kvh = blockIdx.y;
    u32 G = n_head / n_kv;
    u32 total_qrows = num_queries * G;
    u32 block_qr0 = blockIdx.x * 64u;
    if (kvh >= n_kv || block_qr0 >= total_qrows) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;

    u32 r_qidx[2];
    u32 r_head[2];
    u32 r_lo[2];
    u32 r_hi[2];
    bool r_ok[2];

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        u32 qr = block_qr0 + warp * 16u + g + ((u32)e << 3);
        r_ok[e] = (qr < total_qrows);
        u32 qi = r_ok[e] ? (qr / G) : (num_queries - 1u);
        u32 gh = r_ok[e] ? (qr - qi * G) : 0u;
        r_qidx[e] = qi;
        r_head[e] = kvh * G + gh;
        u32 p = positions ? positions[qi] : (pos0 + qi);
        u32 chi = causal ? (p + 1u) : key_hi;
        u32 slo = (window > 0u && p + 1u > window) ? (p + 1u - window) : 0u;
        r_lo[e] = (slo > key_lo) ? slo : key_lo;
        r_hi[e] = (chi < key_hi) ? chi : key_hi;
    }

    __shared__ u32 s_bmin;
    __shared__ u32 s_bmax;
    if (tid == 0u) {
        s_bmin = 0xffffffffu;
        s_bmax = 0u;
    }
    __syncthreads();

    if (t == 0u) {
        for (i32 e = 0; e < 2; ++e) {
            if (r_ok[e] && r_lo[e] < r_hi[e]) {
                atomicMin(&s_bmin, r_lo[e]);
                atomicMax(&s_bmax, r_hi[e]);
            }
        }
    }
    __syncthreads();

    u32 b_lo = s_bmin;
    u32 b_hi = s_bmax;

    u32 q_row_stride = q_stride ? q_stride : (n_head * 128u);
    u32 qf[8][4];
    u32 ql[8][4];
#pragma unroll
    for (i32 ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            u32 e = (u32)(r & 1);
            u32 d = (u32)(ks * 16) + (t << 1) + ((u32)(r >> 1) << 3);
            float vx = 0.0f, vy = 0.0f;
            if (r_ok[e]) {
                u64 q_off = (u64)r_qidx[e] * (u64)q_row_stride + (u64)r_head[e] * 128ull + (u64)d;
                if (q_bf16) {
                    u32 p2 = *(const u32*)((const u16*)q + q_off);
                    vx = bf16_to_f32((u16)(p2 & 0xffffu)) * scale;
                    vy = bf16_to_f32((u16)(p2 >> 16)) * scale;
                } else {
                    float2 p2 = *(const float2*)((const float*)q + q_off);
                    vx = p2.x * scale;
                    vy = p2.y * scale;
                }
            }
            u32 hi = f32x2_to_f16x2(vx, vy);
            qf[ks][r] = hi;
            float hx = f16_to_f32((u16)(hi & 0xffffu));
            float hy = f16_to_f32((u16)(hi >> 16));
            ql[ks][r] = f32x2_to_f16x2(vx - hx, vy - hy);
        }
    }

    float o[16][4];
#pragma unroll
    for (i32 i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m_st[2] = {-INFINITY, -INFINITY};
    float l_st[2] = {0.0f, 0.0f};
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    u64 def_cb = hybrid_kv_default_cell_bytes(kv_format, n_kv, 128u);
    u64 k_cs = k_cell_stride ? k_cell_stride : def_cb;
    u64 v_cs = v_cell_stride ? v_cell_stride : def_cb;

    auto load_kv_tile = [&](u32 tile_idx, i32 stage) {
        for (u32 idx = tid; idx < 256u; idx += 128u) {
            u32 j = idx >> 4;
            u32 c8 = idx & 15u;
            u32 key = (tile_idx << 4) + j;
            bool ok = (key >= b_lo && key < b_hi && key >= kv_base_pos);
            uint4 kw = make_uint4(0u, 0u, 0u, 0u);
            uint4 vw = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                u64 cell = (ring_cells > 0u) ? (u64)(key % ring_cells) : (u64)(key - kv_base_pos);
                const u8* kp = k_cache + cell * k_cs;
                const u8* vp = v_cache + cell * v_cs;
                if (kv_format == 0u) {
                    kw = *(const uint4*)((const u16*)kp + (u64)kvh * 128ull + (c8 << 3));
                    vw = *(const uint4*)((const u16*)vp + (u64)kvh * 128ull + (c8 << 3));
                } else if (kv_format == 1u) {
                    u32 kc = *(const u32*)(kp + (u64)kvh * 64ull + (c8 << 2));
                    u32 vc = *(const u32*)(vp + (u64)kvh * 64ull + (c8 << 2));
                    u8 ks = kp[(u64)n_kv * 64ull + (u64)kvh * 8ull + (c8 >> 1)];
                    u8 vs = vp[(u64)n_kv * 64ull + (u64)kvh * 8ull + (c8 >> 1)];
                    kw = kv4_decode8(kc, ks);
                    vw = kv4_decode8(vc, vs);
                } else {
                    uint2 kr = *(const uint2*)(kp + (u64)kvh * 128ull + (c8 << 3));
                    uint2 vr = *(const uint2*)(vp + (u64)kvh * 128ull + (c8 << 3));
                    u16 ks = ((const u16*)(kp + (u64)n_kv * 128ull))[(u64)kvh * 2ull + (c8 >> 3)];
                    u16 vs = ((const u16*)(vp + (u64)n_kv * 128ull))[(u64)kvh * 2ull + (c8 >> 3)];
                    kw = kv_i8_decode8(kr, ks);
                    vw = kv_i8_decode8(vr, vs);
                }
            }
            *(uint4*)(&kv_stage[stage][0][j][c8 << 3]) = kw;
            *(uint4*)(&kv_stage[stage][1][j][c8 << 3]) = vw;
        }
    };

    if (b_lo < b_hi) {
        u32 t0 = b_lo >> 4;
        u32 t1 = (b_hi - 1u) >> 4;
        load_kv_tile(t0, 0);
        __syncthreads();

        for (u32 tile = t0; tile <= t1; ++tile) {
            i32 st = (i32)((tile - t0) & 1u);
            if (tile < t1) {
                load_kv_tile(tile + 1u, st ^ 1);
            }

            float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
            for (i32 ks = 0; ks < 8; ++ks) {
                u32 b0, b1, b2, b3;
                u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
                u32 k_col = (u32)(ks * 16) + (((lane >> 3) & 1u) << 3);
                ldsm_x4(b0, b1, b2, b3, &kv_stage[st][0][k_row][k_col]);
                mma16816_f16(s[0], qf[ks], b0, b1);
                mma16816_f16(s[1], qf[ks], b2, b3);
                mma16816_f16(s[0], ql[ks], b0, b1);
                mma16816_f16(s[1], ql[ks], b2, b3);
            }

            float p[2][2][2];
#pragma unroll
            for (i32 e = 0; e < 2; ++e) {
                float v[2][2];
                float mx = -INFINITY;
#pragma unroll
                for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (i32 c = 0; c < 2; ++c) {
                        u32 key = (tile << 4) + (u32)(nt * 8) + (t << 1) + (u32)c;
                        bool ok = (r_ok[e] && key >= r_lo[e] && key < r_hi[e]);
                        v[nt][c] = ok ? (s[nt][2 * e + c] * kLog2e) : -INFINITY;
                        mx = fmaxf(mx, v[nt][c]);
                    }
                }
                mx = quad_max(mx);
                float mn = fmaxf(m_st[e], mx);
                float corr = (mn == -INFINITY) ? 1.0f : exp2f(m_st[e] - mn);
                float sum = 0.0f;
#pragma unroll
                for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (i32 c = 0; c < 2; ++c) {
                        p[e][nt][c] = (v[nt][c] == -INFINITY) ? 0.0f : exp2f(v[nt][c] - mn);
                        sum += p[e][nt][c];
                    }
                }
                l_st[e] = l_st[e] * corr + sum;
                m_st[e] = mn;
#pragma unroll
                for (i32 dt = 0; dt < 16; ++dt) {
                    o[dt][2 * e] *= corr;
                    o[dt][2 * e + 1] *= corr;
                }
            }

            u32 pa[4] = {
                f32x2_to_f16x2(p[0][0][0], p[0][0][1]),
                f32x2_to_f16x2(p[1][0][0], p[1][0][1]),
                f32x2_to_f16x2(p[0][1][0], p[0][1][1]),
                f32x2_to_f16x2(p[1][1][0], p[1][1][1])
            };
            u32 v_row = (lane & 7u) + (((lane >> 3) & 1u) << 3);
            u32 v_col_off = (lane >> 4) << 3;
#pragma unroll
            for (i32 dt = 0; dt < 16; dt += 2) {
                u32 b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, &kv_stage[st][1][v_row][(u32)(dt * 8) + v_col_off]);
                mma16816_f16(o[dt], pa, b0, b1);
                mma16816_f16(o[dt + 1], pa, b2, b3);
            }
            __syncthreads();
        }
    }

    bool do_init = (pass_flags & 1u) != 0u;
    bool do_final = (pass_flags & 2u) != 0u;
    u32 gs = gate_stride ? gate_stride : (n_head * 128u);

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L_cur = quad_sum(l_st[e]);
        if (!r_ok[e]) continue;
        float m_cur = (m_st[e] == -INFINITY) ? -INFINITY : (m_st[e] * kLn2);
        u64 qh = (u64)r_qidx[e] * (u64)n_head + (u64)r_head[e];

        float m_prev = -INFINITY;
        float l_prev = 0.0f;
        if (!do_init && acc_ml) {
            float2 pml = acc_ml[qh];
            m_prev = pml.x;
            l_prev = pml.y;
        }
        float M = fmaxf(m_prev, m_cur);
        float alpha_p = (!do_init && m_prev > -INFINITY && M > -INFINITY) ? expf(m_prev - M) : 0.0f;
        float alpha_c = (m_cur > -INFINITY && M > -INFINITY) ? expf(m_cur - M) : 0.0f;
        float L = l_prev * alpha_p + L_cur * alpha_c;
        if (t == 0u && acc_ml) {
            acc_ml[qh] = make_float2(M, L);
        }
        float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;

#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            u32 d = (u32)(dt * 8) + (t << 1);
            float v0 = o[dt][2 * e] * alpha_c;
            float v1 = o[dt][2 * e + 1] * alpha_c;
            if (!do_init && acc_o) {
                float2 po = *(const float2*)(acc_o + qh * 128ull + (u64)d);
                v0 += po.x * alpha_p;
                v1 += po.y * alpha_p;
            }
            if (acc_o) {
                *(float2*)(acc_o + qh * 128ull + (u64)d) = make_float2(v0, v1);
            }
            if (do_final && out) {
                float f0 = v0 * inv_l;
                float f1 = v1 * inv_l;
                if (gate) {
                    u64 goff = (u64)r_qidx[e] * (u64)gs + (u64)r_head[e] * 128ull + (u64)d;
                    float g0, g1;
                    if (gate_bf16) {
                        u32 gp = *(const u32*)((const u16*)gate + goff);
                        g0 = bf16_to_f32((u16)(gp & 0xffffu));
                        g1 = bf16_to_f32((u16)(gp >> 16));
                    } else {
                        float2 gp = *(const float2*)((const float*)gate + goff);
                        g0 = gp.x;
                        g1 = gp.y;
                    }
                    f0 *= (1.0f / (1.0f + expf(-g0)));
                    f1 *= (1.0f / (1.0f + expf(-g1)));
                }
                u64 ooff = qh * 128ull + (u64)d;
                if (out_bf16) {
                    *(u32*)((u16*)out + ooff) = f32x2_to_bf16x2(f0, f1);
                } else {
                    *(float2*)((float*)out + ooff) = make_float2(f0, f1);
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 1) void hybrid_prompt_attn_256(
    const void* __restrict__ q,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ positions,
    float* __restrict__ acc_o,
    float2* __restrict__ acc_ml,
    const void* __restrict__ gate,
    void* __restrict__ out,
    u32 num_queries,
    u32 n_head,
    u32 n_kv,
    u32 hd,
    u32 q_stride,
    u32 gate_stride,
    u64 k_cell_stride,
    u64 v_cell_stride,
    u32 pos0,
    u32 kv_base_pos,
    u32 ring_cells,
    u32 window,
    u32 key_lo,
    u32 key_hi,
    float scale,
    u32 kv_format,
    u32 pass_flags,
    u32 q_bf16,
    u32 gate_bf16,
    u32 out_bf16,
    u32 causal,
    u32 pdl
) {
    __shared__ __align__(16) u16 kv_stage[2][2][16][264];
    __shared__ float s_qk[2][2][32][8];

    pdl_wait(pdl);
    u32 kvh = blockIdx.y;
    u32 G = n_head / n_kv;
    u32 total_qrows = num_queries * G;
    u32 block_qr0 = blockIdx.x * 32u;
    if (kvh >= n_kv || block_qr0 >= total_qrows) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 warp_rg = warp >> 1;
    u32 d_half = warp & 1u;
    u32 d_base = d_half * 128u;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;

    u32 r_qidx[2];
    u32 r_head[2];
    u32 r_lo[2];
    u32 r_hi[2];
    bool r_ok[2];

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        u32 qr = block_qr0 + warp_rg * 16u + g + ((u32)e << 3);
        r_ok[e] = (qr < total_qrows);
        u32 qi = r_ok[e] ? (qr / G) : (num_queries - 1u);
        u32 gh = r_ok[e] ? (qr - qi * G) : 0u;
        r_qidx[e] = qi;
        r_head[e] = kvh * G + gh;
        u32 p = positions ? positions[qi] : (pos0 + qi);
        u32 chi = causal ? (p + 1u) : key_hi;
        u32 slo = (window > 0u && p + 1u > window) ? (p + 1u - window) : 0u;
        r_lo[e] = (slo > key_lo) ? slo : key_lo;
        r_hi[e] = (chi < key_hi) ? chi : key_hi;
    }

    __shared__ u32 s_bmin;
    __shared__ u32 s_bmax;
    if (tid == 0u) {
        s_bmin = 0xffffffffu;
        s_bmax = 0u;
    }
    __syncthreads();

    if (d_half == 0u && t == 0u) {
        for (i32 e = 0; e < 2; ++e) {
            if (r_ok[e] && r_lo[e] < r_hi[e]) {
                atomicMin(&s_bmin, r_lo[e]);
                atomicMax(&s_bmax, r_hi[e]);
            }
        }
    }
    __syncthreads();

    u32 b_lo = s_bmin;
    u32 b_hi = s_bmax;

    u32 q_row_stride = q_stride ? q_stride : (n_head * 256u);
    u32 qf[8][4];
    u32 ql[8][4];
#pragma unroll
    for (i32 ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            u32 e = (u32)(r & 1);
            u32 d = d_base + (u32)(ks * 16) + (t << 1) + ((u32)(r >> 1) << 3);
            float vx = 0.0f, vy = 0.0f;
            if (r_ok[e]) {
                u64 q_off = (u64)r_qidx[e] * (u64)q_row_stride + (u64)r_head[e] * 256ull + (u64)d;
                if (q_bf16) {
                    u32 p2 = *(const u32*)((const u16*)q + q_off);
                    vx = bf16_to_f32((u16)(p2 & 0xffffu)) * scale;
                    vy = bf16_to_f32((u16)(p2 >> 16)) * scale;
                } else {
                    float2 p2 = *(const float2*)((const float*)q + q_off);
                    vx = p2.x * scale;
                    vy = p2.y * scale;
                }
            }
            u32 hi = f32x2_to_f16x2(vx, vy);
            qf[ks][r] = hi;
            float hx = f16_to_f32((u16)(hi & 0xffffu));
            float hy = f16_to_f32((u16)(hi >> 16));
            ql[ks][r] = f32x2_to_f16x2(vx - hx, vy - hy);
        }
    }

    float o[16][4];
#pragma unroll
    for (i32 i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m_st[2] = {-INFINITY, -INFINITY};
    float l_st[2] = {0.0f, 0.0f};
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    u64 def_cb = hybrid_kv_default_cell_bytes(kv_format, n_kv, 256u);
    u64 k_cs = k_cell_stride ? k_cell_stride : def_cb;
    u64 v_cs = v_cell_stride ? v_cell_stride : def_cb;

    auto load_kv_tile = [&](u32 tile_idx, i32 stage) {
        for (u32 idx = tid; idx < 512u; idx += 128u) {
            u32 j = idx >> 5;
            u32 c8 = idx & 31u;
            u32 key = (tile_idx << 4) + j;
            bool ok = (key >= b_lo && key < b_hi && key >= kv_base_pos);
            uint4 kw = make_uint4(0u, 0u, 0u, 0u);
            uint4 vw = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                u64 cell = (ring_cells > 0u) ? (u64)(key % ring_cells) : (u64)(key - kv_base_pos);
                const u8* kp = k_cache + cell * k_cs;
                const u8* vp = v_cache + cell * v_cs;
                if (kv_format == 0u) {
                    kw = *(const uint4*)((const u16*)kp + (u64)kvh * 256ull + (c8 << 3));
                    vw = *(const uint4*)((const u16*)vp + (u64)kvh * 256ull + (c8 << 3));
                } else if (kv_format == 1u) {
                    u32 kc = *(const u32*)(kp + (u64)kvh * 128ull + (c8 << 2));
                    u32 vc = *(const u32*)(vp + (u64)kvh * 128ull + (c8 << 2));
                    u8 ks = kp[(u64)n_kv * 128ull + (u64)kvh * 16ull + (c8 >> 1)];
                    u8 vs = vp[(u64)n_kv * 128ull + (u64)kvh * 16ull + (c8 >> 1)];
                    kw = kv4_decode8(kc, ks);
                    vw = kv4_decode8(vc, vs);
                } else {
                    uint2 kr = *(const uint2*)(kp + (u64)kvh * 256ull + (c8 << 3));
                    uint2 vr = *(const uint2*)(vp + (u64)kvh * 256ull + (c8 << 3));
                    u16 ks = ((const u16*)(kp + (u64)n_kv * 256ull))[(u64)kvh * 4ull + (c8 >> 3)];
                    u16 vs = ((const u16*)(vp + (u64)n_kv * 256ull))[(u64)kvh * 4ull + (c8 >> 3)];
                    kw = kv_i8_decode8(kr, ks);
                    vw = kv_i8_decode8(vr, vs);
                }
            }
            *(uint4*)(&kv_stage[stage][0][j][c8 << 3]) = kw;
            *(uint4*)(&kv_stage[stage][1][j][c8 << 3]) = vw;
        }
    };

    if (b_lo < b_hi) {
        u32 t0 = b_lo >> 4;
        u32 t1 = (b_hi - 1u) >> 4;
        load_kv_tile(t0, 0);
        __syncthreads();

        for (u32 tile = t0; tile <= t1; ++tile) {
            i32 st = (i32)((tile - t0) & 1u);
            if (tile < t1) {
                load_kv_tile(tile + 1u, st ^ 1);
            }

            float s_part[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
            for (i32 ks = 0; ks < 8; ++ks) {
                u32 b0, b1, b2, b3;
                u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
                u32 k_col = d_base + (u32)(ks * 16) + (((lane >> 3) & 1u) << 3);
                ldsm_x4(b0, b1, b2, b3, &kv_stage[st][0][k_row][k_col]);
                mma16816_f16(s_part[0], qf[ks], b0, b1);
                mma16816_f16(s_part[1], qf[ks], b2, b3);
                mma16816_f16(s_part[0], ql[ks], b0, b1);
                mma16816_f16(s_part[1], ql[ks], b2, b3);
            }
#pragma unroll
            for (i32 j = 0; j < 4; ++j) {
                s_qk[warp_rg][d_half][lane][j] = s_part[0][j];
                s_qk[warp_rg][d_half][lane][4 + j] = s_part[1][j];
            }
            __syncthreads();

            float s[2][4];
#pragma unroll
            for (i32 j = 0; j < 4; ++j) {
                s[0][j] = s_qk[warp_rg][0][lane][j] + s_qk[warp_rg][1][lane][j];
                s[1][j] = s_qk[warp_rg][0][lane][4 + j] + s_qk[warp_rg][1][lane][4 + j];
            }

            float p[2][2][2];
#pragma unroll
            for (i32 e = 0; e < 2; ++e) {
                float v[2][2];
                float mx = -INFINITY;
#pragma unroll
                for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (i32 c = 0; c < 2; ++c) {
                        u32 key = (tile << 4) + (u32)(nt * 8) + (t << 1) + (u32)c;
                        bool ok = (r_ok[e] && key >= r_lo[e] && key < r_hi[e]);
                        v[nt][c] = ok ? (s[nt][2 * e + c] * kLog2e) : -INFINITY;
                        mx = fmaxf(mx, v[nt][c]);
                    }
                }
                mx = quad_max(mx);
                float mn = fmaxf(m_st[e], mx);
                float corr = (mn == -INFINITY) ? 1.0f : exp2f(m_st[e] - mn);
                float sum = 0.0f;
#pragma unroll
                for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (i32 c = 0; c < 2; ++c) {
                        p[e][nt][c] = (v[nt][c] == -INFINITY) ? 0.0f : exp2f(v[nt][c] - mn);
                        sum += p[e][nt][c];
                    }
                }
                l_st[e] = l_st[e] * corr + sum;
                m_st[e] = mn;
#pragma unroll
                for (i32 dt = 0; dt < 16; ++dt) {
                    o[dt][2 * e] *= corr;
                    o[dt][2 * e + 1] *= corr;
                }
            }

            u32 pa[4] = {
                f32x2_to_f16x2(p[0][0][0], p[0][0][1]),
                f32x2_to_f16x2(p[1][0][0], p[1][0][1]),
                f32x2_to_f16x2(p[0][1][0], p[0][1][1]),
                f32x2_to_f16x2(p[1][1][0], p[1][1][1])
            };
            u32 v_row = (lane & 7u) + (((lane >> 3) & 1u) << 3);
            u32 v_col_off = (lane >> 4) << 3;
#pragma unroll
            for (i32 dt = 0; dt < 16; dt += 2) {
                u32 b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, &kv_stage[st][1][v_row][d_base + (u32)(dt * 8) + v_col_off]);
                mma16816_f16(o[dt], pa, b0, b1);
                mma16816_f16(o[dt + 1], pa, b2, b3);
            }
            __syncthreads();
        }
    }

    bool do_init = (pass_flags & 1u) != 0u;
    bool do_final = (pass_flags & 2u) != 0u;
    u32 gs = gate_stride ? gate_stride : (n_head * 256u);

    float2 pml_prev[2] = {make_float2(-INFINITY, 0.0f), make_float2(-INFINITY, 0.0f)};
    if (!do_init && acc_ml) {
#pragma unroll
        for (i32 e = 0; e < 2; ++e) {
            if (r_ok[e]) {
                u64 qh = (u64)r_qidx[e] * (u64)n_head + (u64)r_head[e];
                pml_prev[e] = acc_ml[qh];
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L_cur = quad_sum(l_st[e]);
        if (!r_ok[e]) continue;
        float m_cur = (m_st[e] == -INFINITY) ? -INFINITY : (m_st[e] * kLn2);
        u64 qh = (u64)r_qidx[e] * (u64)n_head + (u64)r_head[e];

        float m_prev = pml_prev[e].x;
        float l_prev = pml_prev[e].y;
        float M = fmaxf(m_prev, m_cur);
        float alpha_p = (!do_init && m_prev > -INFINITY && M > -INFINITY) ? expf(m_prev - M) : 0.0f;
        float alpha_c = (m_cur > -INFINITY && M > -INFINITY) ? expf(m_cur - M) : 0.0f;
        float L = l_prev * alpha_p + L_cur * alpha_c;
        if (d_half == 0u && t == 0u && acc_ml) {
            acc_ml[qh] = make_float2(M, L);
        }
        float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;

#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            u32 d = d_base + (u32)(dt * 8) + (t << 1);
            float v0 = o[dt][2 * e] * alpha_c;
            float v1 = o[dt][2 * e + 1] * alpha_c;
            if (!do_init && acc_o) {
                float2 po = *(const float2*)(acc_o + qh * 256ull + (u64)d);
                v0 += po.x * alpha_p;
                v1 += po.y * alpha_p;
            }
            if (acc_o) {
                *(float2*)(acc_o + qh * 256ull + (u64)d) = make_float2(v0, v1);
            }
            if (do_final && out) {
                float f0 = v0 * inv_l;
                float f1 = v1 * inv_l;
                if (gate) {
                    u64 goff = (u64)r_qidx[e] * (u64)gs + (u64)r_head[e] * 256ull + (u64)d;
                    float g0, g1;
                    if (gate_bf16) {
                        u32 gp = *(const u32*)((const u16*)gate + goff);
                        g0 = bf16_to_f32((u16)(gp & 0xffffu));
                        g1 = bf16_to_f32((u16)(gp >> 16));
                    } else {
                        float2 gp = *(const float2*)((const float*)gate + goff);
                        g0 = gp.x;
                        g1 = gp.y;
                    }
                    f0 *= (1.0f / (1.0f + expf(-g0)));
                    f1 *= (1.0f / (1.0f + expf(-g1)));
                }
                u64 ooff = qh * 256ull + (u64)d;
                if (out_bf16) {
                    *(u32*)((u16*)out + ooff) = f32x2_to_bf16x2(f0, f1);
                } else {
                    *(float2*)((float*)out + ooff) = make_float2(f0, f1);
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}
"#;
