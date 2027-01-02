pub const DEEPSEEK_V4_KERNELS_SRC: &str = r#"#include <caldera/ptx_common.cuh>
#include <caldera/fp_cvt.cuh>
#include <caldera/reduce.cuh>

#define DS41_HAD128_SCALE 0.08838834764831845f
#define DS41_NEG_INF (-3.402823466e+38f)

struct Ds41Exl3RateDesc {
    u32 gate_trellis_off;
    u32 gate_suh_off;
    u32 gate_svh_off;
    u32 up_trellis_off;
    u32 up_suh_off;
    u32 up_svh_off;
    u32 down_trellis_off;
    u32 down_suh_off;
    u32 down_svh_off;
    u16 k2_gate;
    u16 k2_up;
    u16 k2_down;
    u16 pad;
    u32 total_bytes;
};

__device__ __forceinline__ u16 ds41_load_u16_unaligned(const u8* p) {
    if ((((u64)p) & 1ull) == 0ull) {
        return *(const u16*)p;
    }
    return (u16)p[0] | ((u16)p[1] << 8);
}

__device__ __forceinline__ u32 ds41_load_u32_inbounds(const u8* p) {
    u32 mis = (u32)(((u64)p) & 3ull);
    if (mis == 0u) {
        return *(const u32*)p;
    }
    if (mis == 2u) {
        return (u32)(*(const u16*)p) | ((u32)(*(const u16*)(p + 2u)) << 16);
    }
    return (u32)p[0] | ((u32)(*(const u16*)(p + 1u)) << 8) | ((u32)p[3] << 24);
}

__device__ __forceinline__ u32 ds41_ld_w_u32(const u32* p, u64 pol, u32 use_l2_hints) {
    return (use_l2_hints != 0u) ? ld_stream_ef_u32(p, pol) : __ldg(p);
}

__device__ __forceinline__ uint4 ds41_ld_w_u4(const uint4* p, u64 pol, u32 use_l2_hints) {
    return (use_l2_hints != 0u) ? ld_stream_ef_u4(p, pol) : __ldg(p);
}

__device__ __forceinline__ i32 ds41_dp4a_s32(i32 a, i32 b, i32 c) {
    i32 d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float ds41_dot_dp4a_q8x3(i32 w4, int4 qx) {
    i32 hm = ds41_dp4a_s32(w4, qx.y, ds41_dp4a_s32(w4, qx.x, 0) * 256);
    i32 lo = ds41_dp4a_s32(w4, qx.z, 0);
    return __int_as_float(qx.w) * fmaf((float)hm, 256.0f, (float)lo);
}

__device__ __forceinline__ i32 ds41_u6x4_to_s8x4(u32 u6x4) {
    u32 t = u6x4 ^ 0x20202020u;
    return (i32)((t & 0x1f1f1f1fu) | ((t & 0x20202020u) * 7u));
}

__device__ __forceinline__ void ds41_load_q6_k_sb_raw(
    const u8* blk,
    u32 lane,
    u64 pol,
    u32 use_l2_hints,
    u32& raw_lo,
    u32& raw_hi,
    u32& aux16
) {
    if ((((u64)blk) & 1ull) != 0ull) {
        raw_lo = ds41_load_u32_inbounds(blk + lane * 4u);
        raw_hi = (lane < 20u) ? ds41_load_u32_inbounds(blk + 128u + lane * 4u) : 0u;
        aux16 = (lane == 20u) ? (u32)ds41_load_u16_unaligned(blk + 208u) : 0u;
    } else if ((((u64)blk) & 2ull) == 0ull) {
        const u32* w32 = (const u32*)blk;
        raw_lo = ds41_ld_w_u32(w32 + lane, pol, use_l2_hints);
        raw_hi = (lane < 20u) ? ds41_ld_w_u32(w32 + 32u + lane, pol, use_l2_hints) : 0u;
        aux16 = (lane == 20u) ? (u32)__ldg((const u16*)(blk + 208u)) : 0u;
    } else {
        const u32* w32 = (const u32*)(blk + 2u);
        raw_lo = ds41_ld_w_u32(w32 + lane, pol, use_l2_hints);
        raw_hi = (lane < 20u) ? ds41_ld_w_u32(w32 + 32u + lane, pol, use_l2_hints) : 0u;
        aux16 = (lane == 0u) ? (((u32)__ldg((const u16*)blk)) << 16) : 0u;
    }
}

__device__ __forceinline__ void ds41_unpack_q6_k_sb_raw(
    const u8* blk,
    u32 lane,
    u32 half,
    u32 sub_half,
    u32 in_sub,
    u32 sc_idx0,
    u32 raw_lo,
    u32 raw_hi,
    u32 aux16,
    i32& s8_0,
    i32& s8_1,
    i32& sc0,
    i32& sc1,
    float& d_w
) {
    u32 ql4;
    u32 tail_w;
    if ((((u64)blk) & 3ull) == 2ull) {
        u32 prev_lo = __shfl_up_sync(0xffffffffu, raw_lo, 1);
        if (lane == 0u) {
            prev_lo = aux16;
        }
        ql4 = __funnelshift_r(prev_lo, raw_lo, 16);
        u32 w31 = __shfl_sync(0xffffffffu, raw_lo, 31);
        u32 prev_hi = __shfl_up_sync(0xffffffffu, raw_hi, 1);
        if (lane == 0u) {
            prev_hi = w31;
        }
        tail_w = __funnelshift_r(prev_hi, raw_hi, 16);
        float df = (lane == 19u) ? f16_to_f32((u16)(raw_hi >> 16)) : 0.0f;
        d_w = __shfl_sync(0xffffffffu, df, 19);
    } else {
        ql4 = raw_lo;
        tail_w = raw_hi;
        float df = (lane == 20u) ? f16_to_f32((u16)aux16) : 0.0f;
        d_w = __shfl_sync(0xffffffffu, df, 20);
    }
    u32 qh4 = __shfl_sync(0xffffffffu, tail_w, half * 8u + in_sub);
    u32 sc_w0 = __shfl_sync(0xffffffffu, tail_w, 16u + (sc_idx0 >> 2));
    u32 sc_w1 = __shfl_sync(0xffffffffu, tail_w, 17u + (sc_idx0 >> 2));
    u32 sc_shift = (sc_idx0 & 3u) * 8u;
    sc0 = (i32)((i8)((sc_w0 >> sc_shift) & 0xffu));
    sc1 = (i32)((i8)((sc_w1 >> sc_shift) & 0xffu));
    u32 sh0 = sub_half * 2u;
    u32 u6_0 = (ql4 & 0x0f0f0f0fu) | (((qh4 >> sh0) & 0x03030303u) << 4);
    u32 u6_1 = ((ql4 >> 4) & 0x0f0f0f0fu) | (((qh4 >> (sh0 + 4u)) & 0x03030303u) << 4);
    s8_0 = ds41_u6x4_to_s8x4(u6_0);
    s8_1 = ds41_u6x4_to_s8x4(u6_1);
}

__device__ __forceinline__ void ds41_load_q6_k_sb_warp(
    const u8* blk,
    u32 lane,
    u32 half,
    u32 sub_half,
    u32 in_sub,
    u32 sc_idx0,
    u64 pol,
    u32 use_l2_hints,
    i32& s8_0,
    i32& s8_1,
    i32& sc0,
    i32& sc1,
    float& d_w
) {
    u32 rlo, rhi, aux;
    ds41_load_q6_k_sb_raw(blk, lane, pol, use_l2_hints, rlo, rhi, aux);
    ds41_unpack_q6_k_sb_raw(blk, lane, half, sub_half, in_sub, sc_idx0, rlo, rhi, aux, s8_0, s8_1, sc0, sc1, d_w);
}

__device__ __forceinline__ void ds41_load_q8_0_quad_aligned4_raw(
    const u32* q_base,
    u32 lane,
    u64 pol,
    u32 use_l2_hints,
    u32& raw0,
    u32& raw1
) {
    raw0 = ds41_ld_w_u32(q_base + lane, pol, use_l2_hints);
    raw1 = (lane < 2u) ? ds41_ld_w_u32(q_base + 32u + lane, pol, use_l2_hints) : 0u;
}

__device__ __forceinline__ void ds41_unpack_q8_0_quad_aligned4(
    u32 sub,
    u32 in_sub,
    u32 raw0,
    u32 raw1,
    i32& w_q4,
    float& d_w
) {
    u32 idx_lo = sub * 8u + (sub >> 1) + (sub & 1u) + in_sub;
    u32 from0 = __shfl_sync(0xffffffffu, raw0, idx_lo & 31u);
    u32 from1 = __shfl_sync(0xffffffffu, raw1, idx_lo & 31u);
    u32 w0 = (idx_lo < 32u) ? from0 : from1;
    u32 w1 = __shfl_sync(0xffffffffu, raw0, (idx_lo + 1u) & 31u);
    w_q4 = ((sub & 1u) == 0u) ? (i32)__funnelshift_r(w0, w1, 16) : (i32)w0;
    u32 d_lane = sub * 8u + (sub >> 1);
    u32 d_word = __shfl_sync(0xffffffffu, raw0, d_lane);
    u16 d_bits = ((sub & 1u) == 0u) ? (u16)(d_word & 0xffffu) : (u16)(d_word >> 16);
    d_w = f16_to_f32(d_bits);
}

__device__ __forceinline__ void ds41_load_q8_0_quad_warp(
    const u8* w_row,
    u32 b,
    u32 n_blocks,
    u32 lane,
    u32 in_sub,
    u64 pol,
    u32 use_l2_hints,
    i32& w_q4,
    float& d_w
) {
    bool valid = b < n_blocks;
    const u8* blk = valid ? (w_row + (u64)b * 34ull) : w_row;
    u32 u4 = 0u;
    float df = 0.0f;
    if (!valid) {
        u4 = 0u;
        df = 0.0f;
    } else if ((((u64)blk) & 1ull) != 0ull) {
        if (in_sub == 0u) {
            df = f16_to_f32(ds41_load_u16_unaligned(blk));
        }
        u4 = ds41_load_u32_inbounds(blk + 2u + (in_sub << 2));
    } else if ((((u64)blk) & 2ull) != 0ull) {
        if (in_sub == 0u) {
            df = f16_to_f32(__ldg((const u16*)blk));
        }
        u4 = ds41_ld_w_u32(((const u32*)(blk + 2u)) + in_sub, pol, use_l2_hints);
    } else {
        u4 = ds41_ld_w_u32(((const u32*)blk) + in_sub, pol, use_l2_hints);
        if (in_sub == 0u) {
            df = f16_to_f32((u16)(u4 & 0xffffu));
        }
    }
    bool shift16 = valid && ((((u64)blk) & 3ull) == 0ull);
    u32 next_u4 = __shfl_down_sync(0xffffffffu, u4, 1);
    if (shift16) {
        if (in_sub == 7u) {
            next_u4 = (u32)__ldg((const u16*)(blk + 32u));
        }
        u4 = __funnelshift_r(u4, next_u4, 16);
    }
    d_w = __shfl_sync(0xffffffffu, df, lane & 24u);
    w_q4 = valid ? (i32)u4 : 0;
}

__device__ __forceinline__ u32 ds41_ord_desc_f32(float v) {
    if (isnan(v)) {
        return 0xffffffffu;
    }
    u32 u = __float_as_uint(v);
    return ~((u & 0x80000000u) ? ~u : (u | 0x80000000u));
}

__device__ __forceinline__ float ds41_e2m1_to_f32(u32 nib) {
    u32 sel = (nib & 7u) << 4;
    u32 f16_bits;
    asm("prmt.b32 %0, 0x3e3c3800, 0x46444240, %1;" : "=r"(f16_bits) : "r"(sel));
    return f16_to_f32((u16)(f16_bits | ((nib & 8u) << 12)));
}

__device__ __forceinline__ void ds41_e2m1x2_to_f32x2(u32 byte_val, float& lo_f, float& hi_f) {
    u32 sel = ((byte_val & 0x07u) << 4) | ((byte_val & 0x70u) << 8);
    u32 f16x2;
    asm("prmt.b32 %0, 0x3e3c3800, 0x46444240, %1;" : "=r"(f16x2) : "r"(sel));
    f16x2 |= ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
    lo_f = f16_to_f32((u16)(f16x2 & 0xffffu));
    hi_f = f16_to_f32((u16)(f16x2 >> 16));
}

__device__ __forceinline__ u32 ds41_f32_to_e2m1_code(float q, float orig_x) {
    float aq = fabsf(q);
    u32 mag = 0u;
    if (aq >= 5.0f) {
        mag = 7u;
    } else if (aq >= 3.5f) {
        mag = 6u;
    } else if (aq >= 2.5f) {
        mag = 5u;
    } else if (aq >= 1.75f) {
        mag = 4u;
    } else if (aq >= 1.25f) {
        mag = 3u;
    } else if (aq >= 0.75f) {
        mag = 2u;
    } else if (aq >= 0.25f) {
        mag = 1u;
    }
    u32 sign = ((__float_as_uint(orig_x) & 0x80000000u) != 0u && mag != 0u) ? 8u : 0u;
    return sign | mag;
}

__device__ __forceinline__ float ds41_fq_scale(float x, float s, float b) {
    return __fmaf_rn(s, x, b);
}

__device__ __forceinline__ float ds41_fq_step(float x) {
    return (x > 0.0f) ? 1.0f : 0.0f;
}

__device__ __forceinline__ float ds41_fq_clamp(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float ds41_fq_pow2_ceil(float a) {
    float g = ds41_fq_scale(a, 8388609.0f, 0.0f);
    float hi = __fadd_rn(g, __fsub_rn(a, g));
    return __fmul_rn(hi, ds41_fq_scale(ds41_fq_step(__fsub_rn(a, hi)), 1.0f, 1.0f));
}

__device__ __forceinline__ float ds41_fq_pow2_floor(float a) {
    float f = ds41_fq_pow2_ceil(a);
    return __fmul_rn(f, ds41_fq_scale(ds41_fq_step(__fsub_rn(f, a)), -0.5f, 1.0f));
}

__device__ __forceinline__ float ds41_fq_round_fmt(float v, int mbits, float min_normal) {
    float p = ds41_fq_pow2_floor(fabsf(v));
    if (p < min_normal) {
        p = min_normal;
    }
    float k = (float)(1 << mbits);
    float c = 12582912.0f;
    float y = ds41_fq_scale(__fdiv_rn(v, p), k, 0.0f);
    float r = ds41_fq_scale(ds41_fq_scale(y, 1.0f, c), 1.0f, -c);
    return __fmul_rn(ds41_fq_scale(r, 1.0f / k, 0.0f), p);
}

__device__ __forceinline__ float ds41_warp_max_16(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 16));
    }
    return v;
}

__device__ __forceinline__ double ds41_warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        u32 lo = __double2loint(v);
        u32 hi = __double2hiint(v);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        v += __hiloint2double((i32)hi, (i32)lo);
    }
    return v;
}

__device__ __forceinline__ double ds41_block_reduce_sum_256_f64(double v, double* s_warp) {
    u32 tid = threadIdx.x;
    v = ds41_warp_reduce_sum_f64(v);
    if ((tid & 31u) == 0u) {
        s_warp[tid >> 5] = v;
    }
    __syncthreads();
    double acc = (tid < 8u) ? s_warp[tid] : 0.0;
    if (tid < 32u) {
        acc = ds41_warp_reduce_sum_f64(acc);
        if (tid == 0u) {
            s_warp[0] = acc;
        }
    }
    __syncthreads();
    double out = s_warp[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ u64 ds41_paged_row_byte_offset(
    u32 logical_row,
    const u32* block_table,
    u32 page_size,
    u64 row_bytes
) {
    if (block_table != nullptr && page_size > 0u) {
        u32 page_id = block_table[logical_row / page_size];
        u32 page_off = logical_row % page_size;
        return ((u64)page_id * (u64)page_size + (u64)page_off) * row_bytes;
    }
    return (u64)logical_row * row_bytes;
}

__device__ __forceinline__ u32 ds41_bytesum_plus(u32 x, u32 acc) {
    u32 out;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, %2;" : "=r"(out) : "r"(x), "r"(acc));
    return out;
}

__device__ __forceinline__ u32 ds41_decode2h_mul1(u32 s0, u32 s1) {
    u32 a = ds41_bytesum_plus(s0 * 0x83DCD12Du, 0x6400u);
    u32 b = ds41_bytesum_plus(s1 * 0x83DCD12Du, 0x6400u);
    u32 pk;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(pk) : "r"(a), "r"(b));
    u32 out;
    asm("fma.rn.f16x2 %0, %1, %2, %3;"
        : "=r"(out)
        : "r"(pk), "r"(0x1eee1eeeu), "r"(0xc931c931u));
    return out;
}

__device__ __forceinline__ u32 ds41_fsh(u32 lo, u32 hi, i32 s) {
    return (u32)((((u64)hi << 32) | (u64)lo) >> s);
}

__device__ __forceinline__ void ds41_decode_states_mul1(const u32 (&s)[8], u32 (&f)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[i] = ds41_decode2h_mul1(s[2 * i] & 0xffffu, s[2 * i + 1] & 0xffffu);
    }
}

__device__ __forceinline__ void ds41_had128_warp(float (&v)[4], u32 lane) {
    float s0 = v[0] + v[1];
    float d0 = v[0] - v[1];
    float s1 = v[2] + v[3];
    float d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float o = __shfl_xor_sync(0xffffffffu, v[i], m);
            v[i] = (lane & (u32)m) ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= DS41_HAD128_SCALE;
    }
}

__device__ __forceinline__ void ds41_mma_m16n8k16_f32_f16(
    float (&c)[4],
    u32 a0,
    u32 a1,
    u32 a2,
    u32 a3,
    u32 b0,
    u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <int K2>
__device__ __forceinline__ void ds41_slice_frags_mul1(u32 w0, u32 lane, u32 (&f)[4]) {
    u32 s[8];
    if constexpr (K2 == 8) {
        u32 prev = __shfl_sync(0xffffffffu, w0, (lane + 31u) & 31u);
        u32 x = ds41_fsh(w0, prev, 20);
        s[0] = x >> 8;
        s[1] = x >> 4;
        s[2] = x;
        s[3] = w0 >> 16;
        s[4] = w0 >> 12;
        s[5] = w0 >> 8;
        s[6] = w0 >> 4;
        s[7] = w0;
    } else if constexpr (K2 == 2) {
        u32 i1 = lane >> 2;
        u32 i0 = (i1 + 7u) & 7u;
        u32 hi = __shfl_sync(0xffffffffu, w0, (int)i0);
        u32 lo = __shfl_sync(0xffffffffu, w0, (int)i1);
        u32 b = ds41_fsh(lo, hi, (i32)((3u - (lane & 3u)) * 8u));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j] = b >> (7 - j);
        }
    } else if constexpr (K2 == 4) {
        u32 i1 = lane >> 1;
        u32 i0 = (i1 + 15u) & 15u;
        u32 hi = __shfl_sync(0xffffffffu, w0, (int)i0);
        u32 lo = __shfl_sync(0xffffffffu, w0, (int)i1);
        u32 b = ds41_fsh(lo, hi, (i32)((1u - (lane & 1u)) * 16u));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j] = b >> ((7 - j) * 2);
        }
    } else if constexpr (K2 == 5) {
        i32 b0 = 626 + 20 * (i32)lane;
        i32 b2 = 660 + 20 * (i32)lane;
        i32 i0 = (b0 >> 5) % 20;
        i32 i2 = ((b2 - 1) >> 5) % 20;
        i32 s2 = (((b2 - 1) >> 5) + 1) * 32 - b2;
        u32 a = __shfl_sync(0xffffffffu, w0, i0);
        u32 b = __shfl_sync(0xffffffffu, w0, i2);
        u32 hi = ds41_fsh(b, a, s2);
        u32 lo = ds41_fsh(b, a, s2 + 10);
        s[7] = hi;
        s[6] = hi >> 3;
        s[5] = hi >> 5;
        s[4] = hi >> 8;
        s[3] = lo;
        s[2] = lo >> 3;
        s[1] = lo >> 5;
        s[0] = lo >> 8;
    } else if constexpr (K2 == 6) {
        i32 p = (i32)lane * 8;
        i32 b1 = (p + 257) * 3;
        i32 b0 = b1 - 16;
        i32 b2 = b1 + 21;
        i32 i0 = (b0 >> 5) % 24;
        i32 i2 = ((b2 - 1) >> 5) % 24;
        i32 s2 = (((b2 - 1) >> 5) + 1) * 32 - b2;
        u32 a = __shfl_sync(0xffffffffu, w0, i0);
        u32 b = __shfl_sync(0xffffffffu, w0, i2);
        u32 hi = ds41_fsh(b, a, s2);
        u32 lo = ds41_fsh(b, a, s2 + 12);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[7 - j] = hi >> (3 * j);
            s[3 - j] = lo >> (3 * j);
        }
    }
    ds41_decode_states_mul1(s, f);
}

template <int K2, int G>
__device__ __forceinline__ void ds41_states_group_wide(u32 w0, u32 w1, i32 p, u32* s_out) {
    constexpr i32 K = K2 / 2;
    constexpr i32 NW = 4 * K2;
    i32 b0 = (p + 257) * K - 16;
    i32 b2 = b0 + (G - 1) * K + 16;
    i32 idx0 = (b0 >> 5) % NW;
    i32 idx2 = ((b2 - 1) >> 5) % NW;
    i32 s2 = (((b2 - 1) >> 5) + 1) * 32 - b2;
    u32 a0 = __shfl_sync(0xffffffffu, w0, idx0 & 31);
    u32 a1 = __shfl_sync(0xffffffffu, w1, idx0 & 31);
    u32 a = (idx0 < 32) ? a0 : a1;
    u32 c0 = __shfl_sync(0xffffffffu, w0, idx2 & 31);
    u32 c1 = __shfl_sync(0xffffffffu, w1, idx2 & 31);
    u32 b = (idx2 < 32) ? c0 : c1;
#pragma unroll
    for (int j = 0; j < G; ++j) {
        s_out[G - 1 - j] = ds41_fsh(b, a, s2 + j * K);
    }
}

template <int K2>
__device__ __forceinline__ void ds41_slice_frags_mul1_wide(u32 w0, u32 w1, u32 lane, u32 (&f)[4]) {
    u32 s[8];
    i32 p = (i32)lane * 8;
    if constexpr (K2 == 14) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            ds41_states_group_wide<K2, 2>(w0, w1, p + 2 * g, s + 2 * g);
        }
    } else {
        ds41_states_group_wide<K2, 4>(w0, w1, p, s);
        ds41_states_group_wide<K2, 4>(w0, w1, p + 4, s + 4);
    }
    ds41_decode_states_mul1(s, f);
}

extern "C" __global__ void ds41_had128_mul_f16(
    const void* __restrict__ x,
    const u16* __restrict__ suh,
    u16* __restrict__ out,
    u32 num_tokens,
    u32 k_dim,
    u32 x_is_f16
) {
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 col0 = (blockIdx.x * 8u + warp) * 128u;
    u32 tok = blockIdx.y;
    if (tok >= num_tokens || col0 >= k_dim) {
        return;
    }
    u32 base = col0 + lane * 4u;
    u64 row_off = (u64)tok * (u64)k_dim + (u64)base;
    float v[4];
    if (x_is_f16) {
        const u16* x16 = ((const u16*)x) + row_off;
        v[0] = f16_to_f32(x16[0]);
        v[1] = f16_to_f32(x16[1]);
        v[2] = f16_to_f32(x16[2]);
        v[3] = f16_to_f32(x16[3]);
    } else {
        const float* xf = ((const float*)x) + row_off;
        v[0] = xf[0];
        v[1] = xf[1];
        v[2] = xf[2];
        v[3] = xf[3];
    }
    const u16* sp = suh + base;
    v[0] *= f16_to_f32(sp[0]);
    v[1] *= f16_to_f32(sp[1]);
    v[2] *= f16_to_f32(sp[2]);
    v[3] *= f16_to_f32(sp[3]);
    ds41_had128_warp(v, lane);
    u32 h01 = f32x2_to_f16x2(v[0], v[1]);
    u32 h23 = f32x2_to_f16x2(v[2], v[3]);
    u16* dst = out + row_off;
    dst[0] = (u16)(h01 & 0xffffu);
    dst[1] = (u16)(h01 >> 16);
    dst[2] = (u16)(h23 & 0xffffu);
    dst[3] = (u16)(h23 >> 16);
}

template <int K2>
__device__ __forceinline__ void ds41_exl3_gemv_compute_128(
    const u32* __restrict__ trellis,
    const float* __restrict__ x_base,
    const i32* __restrict__ ent_tok,
    u32 row_base,
    u32 nc,
    const u16* __restrict__ suh,
    const u16* __restrict__ svh,
    u32 k_dim,
    u32 n_dim,
    u32 col_block,
    u16* sm_xb,
    float* sm_out,
    float (&v_out)[4]
) {
    constexpr u32 W = 4u * (u32)K2;
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 ld = n_dim >> 4;
    u32 tc0 = col_block * 8u;
    u64 sstride = (u64)ld * (u64)W;
    const u32* tile_base = trellis + (u64)(tc0 + warp) * (u64)W;
    u32 nq = k_dim >> 7;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 q = 0u; q < nq; ++q) {
        u16* xq = sm_xb + (q & 1u) * (8u * 128u);
        if (warp < nc) {
            u32 src_row = (ent_tok != nullptr) ? (u32)ent_tok[row_base + warp] : (row_base + warp);
            u32 k_base = q * 128u + lane * 4u;
            const float* xf = x_base + (u64)src_row * (u64)k_dim + (u64)k_base;
            const u16* sp = suh + k_base;
            float xv[4];
            xv[0] = xf[0] * f16_to_f32(sp[0]);
            xv[1] = xf[1] * f16_to_f32(sp[1]);
            xv[2] = xf[2] * f16_to_f32(sp[2]);
            xv[3] = xf[3] * f16_to_f32(sp[3]);
            ds41_had128_warp(xv, lane);
            u32 h01 = f32x2_to_f16x2(xv[0], xv[1]);
            u32 h23 = f32x2_to_f16x2(xv[2], xv[3]);
            u32* dst32 = (u32*)(xq + warp * 128u + lane * 4u);
            dst32[0] = h01;
            dst32[1] = h23;
        }
        __syncthreads();

        u64 q_off = (u64)(q * 8u) * sstride;
        if constexpr (K2 <= 8) {
            u32 wc[8];
            bool ok = (W == 32u) || (lane < W);
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                wc[s] = ok ? __ldg(tile_base + q_off + (u64)s * sstride + (u64)lane) : 0u;
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                u32 f[4];
                ds41_slice_frags_mul1<K2>(wc[s], lane, f);
                u32 b0 = 0u;
                u32 b1 = 0u;
                if (g < nc) {
                    const u16* xr = xq + g * 128u + (u32)s * 16u + 2u * t;
                    b0 = *(const u32*)xr;
                    b1 = *(const u32*)(xr + 8u);
                }
                ds41_mma_m16n8k16_f32_f16(c, f[0], f[2], f[1], f[3], b0, b1);
            }
        } else {
            bool ok1 = (W == 64u) || ((lane + 32u) < W);
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                u32 w0 = __ldg(tile_base + q_off + (u64)s * sstride + (u64)lane);
                u32 w1 = ok1 ? __ldg(tile_base + q_off + (u64)s * sstride + (u64)(lane + 32u)) : 0u;
                u32 f[4];
                ds41_slice_frags_mul1_wide<K2>(w0, w1, lane, f);
                u32 b0 = 0u;
                u32 b1 = 0u;
                if (g < nc) {
                    const u16* xr = xq + g * 128u + (u32)s * 16u + 2u * t;
                    b0 = *(const u32*)xr;
                    b1 = *(const u32*)(xr + 8u);
                }
                ds41_mma_m16n8k16_f32_f16(c, f[0], f[2], f[1], f[3], b0, b1);
            }
        }
    }

    u32 o = warp * 16u + g;
    if (2u * t < nc) {
        sm_out[(2u * t) * 128u + o] = c[0];
        sm_out[(2u * t) * 128u + o + 8u] = c[2];
    }
    if (2u * t + 1u < nc) {
        sm_out[(2u * t + 1u) * 128u + o] = c[1];
        sm_out[(2u * t + 1u) * 128u + o + 8u] = c[3];
    }
    __syncthreads();

    if (warp < nc) {
        const float* red = sm_out + warp * 128u + lane * 4u;
        v_out[0] = red[0];
        v_out[1] = red[1];
        v_out[2] = red[2];
        v_out[3] = red[3];
        ds41_had128_warp(v_out, lane);
        u32 out_col = col_block * 128u + lane * 4u;
        const u16* vp = svh + out_col;
        v_out[0] *= f16_to_f32(vp[0]);
        v_out[1] *= f16_to_f32(vp[1]);
        v_out[2] *= f16_to_f32(vp[2]);
        v_out[3] *= f16_to_f32(vp[3]);
    } else {
        v_out[0] = 0.0f;
        v_out[1] = 0.0f;
        v_out[2] = 0.0f;
        v_out[3] = 0.0f;
    }
    __syncthreads();
}

__device__ __forceinline__ void ds41_exl3_gemv_dispatch_k2(
    u32 k2,
    const u32* __restrict__ trellis,
    const float* __restrict__ x_base,
    const i32* __restrict__ ent_tok,
    u32 row_base,
    u32 nc,
    const u16* __restrict__ suh,
    const u16* __restrict__ svh,
    u32 k_dim,
    u32 n_dim,
    u32 col_block,
    u16* sm_xb,
    float* sm_out,
    float (&v_out)[4]
) {
    if (k2 == 2u) {
        ds41_exl3_gemv_compute_128<2>(trellis, x_base, ent_tok, row_base, nc, suh, svh, k_dim, n_dim, col_block, sm_xb, sm_out, v_out);
    } else if (k2 == 4u) {
        ds41_exl3_gemv_compute_128<4>(trellis, x_base, ent_tok, row_base, nc, suh, svh, k_dim, n_dim, col_block, sm_xb, sm_out, v_out);
    } else if (k2 == 5u) {
        ds41_exl3_gemv_compute_128<5>(trellis, x_base, ent_tok, row_base, nc, suh, svh, k_dim, n_dim, col_block, sm_xb, sm_out, v_out);
    } else if (k2 == 6u) {
        ds41_exl3_gemv_compute_128<6>(trellis, x_base, ent_tok, row_base, nc, suh, svh, k_dim, n_dim, col_block, sm_xb, sm_out, v_out);
    } else if (k2 == 8u) {
        ds41_exl3_gemv_compute_128<8>(trellis, x_base, ent_tok, row_base, nc, suh, svh, k_dim, n_dim, col_block, sm_xb, sm_out, v_out);
    } else if (k2 == 10u) {
        ds41_exl3_gemv_compute_128<10>(trellis, x_base, ent_tok, row_base, nc, suh, svh, k_dim, n_dim, col_block, sm_xb, sm_out, v_out);
    } else if (k2 == 12u) {
        ds41_exl3_gemv_compute_128<12>(trellis, x_base, ent_tok, row_base, nc, suh, svh, k_dim, n_dim, col_block, sm_xb, sm_out, v_out);
    } else if (k2 == 14u) {
        ds41_exl3_gemv_compute_128<14>(trellis, x_base, ent_tok, row_base, nc, suh, svh, k_dim, n_dim, col_block, sm_xb, sm_out, v_out);
    } else if (k2 == 16u) {
        ds41_exl3_gemv_compute_128<16>(trellis, x_base, ent_tok, row_base, nc, suh, svh, k_dim, n_dim, col_block, sm_xb, sm_out, v_out);
    } else {
        v_out[0] = 0.0f;
        v_out[1] = 0.0f;
        v_out[2] = 0.0f;
        v_out[3] = 0.0f;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_exl3_mul1_gemv(
    const u32* __restrict__ trellis,
    const float* __restrict__ x,
    const u16* __restrict__ suh,
    const u16* __restrict__ svh,
    float* __restrict__ y,
    u32 k_dim,
    u32 n_dim,
    u32 num_tokens,
    u32 k2
) {
    __shared__ __align__(16) u16 sm_xb[2 * 8 * 128];
    __shared__ __align__(16) float sm_out[8 * 128];

    u32 tok_base = blockIdx.y * 8u;
    if (tok_base >= num_tokens || blockIdx.x * 128u >= n_dim) {
        return;
    }
    u32 rem = num_tokens - tok_base;
    u32 nc = rem < 8u ? rem : 8u;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    ds41_exl3_gemv_dispatch_k2(k2, trellis, x, nullptr, tok_base, nc, suh, svh, k_dim, n_dim, blockIdx.x, sm_xb, sm_out, v);

    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    if (warp < nc) {
        u32 out_col = blockIdx.x * 128u + lane * 4u;
        float* dst = y + (u64)(tok_base + warp) * (u64)n_dim + (u64)out_col;
        dst[0] = v[0];
        dst[1] = v[1];
        dst[2] = v[2];
        dst[3] = v[3];
    }
}

extern "C" __global__ void ds41_dspark_build_groups(
    const i32* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const u64* __restrict__ expert_ptrs,
    const u8* __restrict__ rate_buckets,
    u64* __restrict__ grp_ptr_out,
    i32* __restrict__ grp_eid_out,
    u8* __restrict__ grp_bucket_out,
    i32* __restrict__ grp_start_out,
    i32* __restrict__ n_groups_out,
    i32* __restrict__ ent_tok_out,
    float* __restrict__ ent_weights_out,
    float* __restrict__ out_to_zero,
    u32 num_tokens,
    u32 top_k,
    u32 num_experts,
    u32 out_zero_floats
) {
    if (out_to_zero != nullptr && out_zero_floats > 0u) {
        u64 gtid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
        u64 gstride = (u64)gridDim.x * (u64)blockDim.x;
        for (u64 i = gtid; i < (u64)out_zero_floats; i += gstride) {
            out_to_zero[i] = 0.0f;
        }
    }
    if (blockIdx.x != 0u) {
        return;
    }

    __shared__ i32 s_count[512];
    __shared__ i32 s_write_cursor[512];
    __shared__ i32 s_uq[512];
    __shared__ i32 s_ng;

    u32 tid = threadIdx.x;
    for (u32 e = tid; e < 512u; e += 256u) {
        s_count[e] = 0;
        s_write_cursor[e] = 0;
        s_uq[e] = 0;
    }
    __syncthreads();

    u32 total = num_tokens * top_k;
    for (u32 idx = tid; idx < total; idx += 256u) {
        i32 eid = top_ids[idx];
        if (eid >= 0 && (u32)eid < num_experts && (u32)eid < 512u) {
            if (expert_ptrs == nullptr || expert_ptrs[(u32)eid] != 0ull) {
                atomicAdd(&s_count[(u32)eid], 1);
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        i32 ng = 0;
        i32 pos = 0;
        u32 lim = num_experts < 512u ? num_experts : 512u;
        for (u32 e = 0u; e < lim; ++e) {
            i32 c = s_count[e];
            if (c > 0) {
                s_uq[(u32)ng] = (i32)e;
                s_write_cursor[e] = pos;
                grp_start_out[(u32)ng] = pos;
                pos += c;
                ++ng;
            }
        }
        grp_start_out[(u32)ng] = pos;
        *n_groups_out = ng;
        s_ng = ng;
    }
    __syncthreads();

    u32 ng_u = (u32)s_ng;
    for (u32 g = tid; g < ng_u; g += 256u) {
        u32 e = (u32)s_uq[g];
        grp_ptr_out[g] = (expert_ptrs != nullptr) ? expert_ptrs[e] : 0ull;
        if (grp_eid_out != nullptr) {
            grp_eid_out[g] = (i32)e;
        }
        if (grp_bucket_out != nullptr) {
            grp_bucket_out[g] = (rate_buckets != nullptr) ? rate_buckets[e] : 0u;
        }
    }

    if (tid < 32u) {
        u32 lane = tid;
        for (u32 idx = 0u; idx < total; ++idx) {
            i32 eid = top_ids[idx];
            if (eid >= 0 && (u32)eid < num_experts && (u32)eid < 512u) {
                u32 eu = (u32)eid;
                if ((eu & 31u) == lane && s_count[eu] > 0) {
                    i32 dst = s_write_cursor[eu];
                    s_write_cursor[eu] = dst + 1;
                    ent_tok_out[(u32)dst] = (i32)(idx / top_k);
                    if (ent_weights_out != nullptr) {
                        ent_weights_out[(u32)dst] = (top_weights != nullptr) ? top_weights[idx] : 1.0f;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void ds41_resolve_group_meta(
    u32 grp,
    const u64* expert_ptrs,
    const u8* rate_buckets,
    const u64* grp_ptr,
    const i32* grp_eid,
    const u8* grp_bucket,
    u32 num_experts,
    u32 num_rate_descs,
    const u8*& blob_out,
    u32& bucket_out
) {
    u64 raw_ptr = 0ull;
    if (grp_ptr != nullptr) {
        raw_ptr = grp_ptr[grp];
    } else if (expert_ptrs != nullptr && grp_eid != nullptr) {
        i32 eid = grp_eid[grp];
        if (eid >= 0 && (u32)eid < num_experts) {
            raw_ptr = expert_ptrs[(u32)eid];
        }
    }
    u32 b = 0u;
    if (grp_bucket != nullptr) {
        b = (u32)grp_bucket[grp];
    } else if (rate_buckets != nullptr && grp_eid != nullptr) {
        i32 eid = grp_eid[grp];
        if (eid >= 0 && (u32)eid < num_experts) {
            b = (u32)rate_buckets[(u32)eid];
        }
    }
    if (b >= num_rate_descs) {
        b = 0u;
    }
    blob_out = (const u8*)raw_ptr;
    bucket_out = b;
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_exl3_grouped_gu_swiglu_gemv(
    const Ds41Exl3RateDesc* __restrict__ rate_descs,
    const u64* __restrict__ expert_ptrs,
    const u8* __restrict__ rate_buckets,
    const u64* __restrict__ grp_ptr,
    const i32* __restrict__ grp_eid,
    const u8* __restrict__ grp_bucket,
    const i32* __restrict__ grp_start,
    const i32* __restrict__ n_groups_ptr,
    const i32* __restrict__ ent_tok,
    const i32* __restrict__ ent_dst,
    const float* __restrict__ x,
    float* __restrict__ inter_out,
    u32 n_embd,
    u32 n_ff,
    u32 num_experts,
    u32 num_rate_descs,
    u32 max_groups,
    float swiglu_limit
) {
    __shared__ __align__(16) u16 sm_xb[2 * 8 * 128];
    __shared__ __align__(16) float sm_out[8 * 128];
    __shared__ __align__(16) float sm_gate[8 * 128];

    if (blockIdx.x * 128u >= n_ff || num_rate_descs == 0u) {
        return;
    }
    i32 ng_s = (n_groups_ptr != nullptr) ? *n_groups_ptr : (i32)max_groups;
    if (ng_s <= 0) {
        return;
    }
    u32 ng = (u32)ng_s;
    if (ng > max_groups) {
        ng = max_groups;
    }

    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;

    for (u32 grp = blockIdx.y; grp < ng; grp += gridDim.y) {
        const u8* blob = nullptr;
        u32 bucket = 0u;
        ds41_resolve_group_meta(grp, expert_ptrs, rate_buckets, grp_ptr, grp_eid, grp_bucket, num_experts, num_rate_descs, blob, bucket);
        if (blob == nullptr) {
            continue;
        }
        Ds41Exl3RateDesc desc = rate_descs[bucket];
        i32 m0_s = grp_start[grp];
        i32 m1_s = grp_start[grp + 1u];
        if (m1_s <= m0_s) {
            continue;
        }
        u32 m0 = (u32)m0_s;
        u32 m1 = (u32)m1_s;

        const u32* tr_g = (const u32*)(blob + desc.gate_trellis_off);
        const u16* suh_g = (const u16*)(blob + desc.gate_suh_off);
        const u16* svh_g = (const u16*)(blob + desc.gate_svh_off);
        const u32* tr_u = (const u32*)(blob + desc.up_trellis_off);
        const u16* suh_u = (const u16*)(blob + desc.up_suh_off);
        const u16* svh_u = (const u16*)(blob + desc.up_svh_off);

        for (u32 mm = m0; mm < m1; mm += 8u) {
            u32 rem = m1 - mm;
            u32 nc = rem < 8u ? rem : 8u;
            float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ds41_exl3_gemv_dispatch_k2(
                (u32)desc.k2_gate, tr_g, x, ent_tok, mm, nc, suh_g, svh_g, n_embd, n_ff, blockIdx.x, sm_xb, sm_out, vg
            );
            if (warp < nc) {
                float* gp = sm_gate + warp * 128u + lane * 4u;
                gp[0] = vg[0];
                gp[1] = vg[1];
                gp[2] = vg[2];
                gp[3] = vg[3];
            }
            __syncthreads();

            float vu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ds41_exl3_gemv_dispatch_k2(
                (u32)desc.k2_up, tr_u, x, ent_tok, mm, nc, suh_u, svh_u, n_embd, n_ff, blockIdx.x, sm_xb, sm_out, vu
            );
            if (warp < nc) {
                const float* gp = sm_gate + warp * 128u + lane * 4u;
                u32 dst_row = (ent_dst != nullptr) ? (u32)ent_dst[mm + warp] : (mm + warp);
                float* dst = inter_out + (u64)dst_row * (u64)n_ff + (u64)(blockIdx.x * 128u + lane * 4u);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float g = gp[i];
                    float u = vu[i];
                    if (swiglu_limit > 0.0f) {
                        g = fminf(g, swiglu_limit);
                        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                    }
                    dst[i] = (g / (1.0f + expf(-g))) * u;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_exl3_grouped_down_accum_gemv(
    const Ds41Exl3RateDesc* __restrict__ rate_descs,
    const u64* __restrict__ expert_ptrs,
    const u8* __restrict__ rate_buckets,
    const u64* __restrict__ grp_ptr,
    const i32* __restrict__ grp_eid,
    const u8* __restrict__ grp_bucket,
    const i32* __restrict__ grp_start,
    const i32* __restrict__ n_groups_ptr,
    const i32* __restrict__ ent_src,
    const i32* __restrict__ ent_tok,
    const float* __restrict__ ent_weights,
    const float* __restrict__ inter_in,
    float* __restrict__ out,
    u32 n_embd,
    u32 n_ff,
    u32 num_experts,
    u32 num_rate_descs,
    u32 max_groups,
    u32 atomic_accum
) {
    __shared__ __align__(16) u16 sm_xb[2 * 8 * 128];
    __shared__ __align__(16) float sm_out[8 * 128];

    if (blockIdx.x * 128u >= n_embd || num_rate_descs == 0u) {
        return;
    }
    i32 ng_s = (n_groups_ptr != nullptr) ? *n_groups_ptr : (i32)max_groups;
    if (ng_s <= 0) {
        return;
    }
    u32 ng = (u32)ng_s;
    if (ng > max_groups) {
        ng = max_groups;
    }

    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;

    for (u32 grp = blockIdx.y; grp < ng; grp += gridDim.y) {
        const u8* blob = nullptr;
        u32 bucket = 0u;
        ds41_resolve_group_meta(grp, expert_ptrs, rate_buckets, grp_ptr, grp_eid, grp_bucket, num_experts, num_rate_descs, blob, bucket);
        if (blob == nullptr) {
            continue;
        }
        Ds41Exl3RateDesc desc = rate_descs[bucket];
        i32 m0_s = grp_start[grp];
        i32 m1_s = grp_start[grp + 1u];
        if (m1_s <= m0_s) {
            continue;
        }
        u32 m0 = (u32)m0_s;
        u32 m1 = (u32)m1_s;

        const u32* tr_d = (const u32*)(blob + desc.down_trellis_off);
        const u16* suh_d = (const u16*)(blob + desc.down_suh_off);
        const u16* svh_d = (const u16*)(blob + desc.down_svh_off);

        for (u32 mm = m0; mm < m1; mm += 8u) {
            u32 rem = m1 - mm;
            u32 nc = rem < 8u ? rem : 8u;
            float vd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ds41_exl3_gemv_dispatch_k2(
                (u32)desc.k2_down, tr_d, inter_in, ent_src, mm, nc, suh_d, svh_d, n_ff, n_embd, blockIdx.x, sm_xb, sm_out, vd
            );
            if (warp < nc) {
                u32 idx = mm + warp;
                u32 tok = (ent_tok != nullptr) ? (u32)ent_tok[idx] : idx;
                float w = (ent_weights != nullptr) ? ent_weights[idx] : 1.0f;
                float* dst = out + (u64)tok * (u64)n_embd + (u64)(blockIdx.x * 128u + lane * 4u);
                if (atomic_accum != 0u) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        atomicAdd(dst + i, w * vd[i]);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst[i] = w * vd[i];
                    }
                }
            }
        }
    }
}

#define DS41_TC_BM 32u
#define DS41_TC_AP 136u

__device__ __forceinline__ void ds41_tc_load_a(
    const float* __restrict__ xf,
    const i32* __restrict__ idx,
    u32 ldx,
    u32 r0,
    u32 nrows,
    u32 k0,
    const u16* __restrict__ suh,
    u16* sm_a
) {
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    for (u32 rr = warp; rr < DS41_TC_BM; rr += 8u) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (rr < nrows) {
            u32 row = (idx != nullptr) ? (u32)idx[r0 + rr] : (r0 + rr);
            u32 col = k0 + lane * 4u;
            const float* src = xf + (u64)row * (u64)ldx + (u64)col;
            v[0] = src[0] * f16_to_f32(suh[col + 0u]);
            v[1] = src[1] * f16_to_f32(suh[col + 1u]);
            v[2] = src[2] * f16_to_f32(suh[col + 2u]);
            v[3] = src[3] * f16_to_f32(suh[col + 3u]);
            ds41_had128_warp(v, lane);
        }
        u32 h01 = f32x2_to_f16x2(v[0], v[1]);
        u32 h23 = f32x2_to_f16x2(v[2], v[3]);
        u32* dst32 = (u32*)(sm_a + rr * DS41_TC_AP + lane * 4u);
        dst32[0] = h01;
        dst32[1] = h23;
    }
}

__device__ __forceinline__ void ds41_tc_a_frags(
    const u16* sm_a,
    u32 mt,
    u32 s,
    u32 lane,
    u32 (&a)[4]
) {
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    const u16* p = sm_a + (mt * 16u + g) * DS41_TC_AP + s * 16u + 2u * t;
    a[0] = *(const u32*)p;
    a[1] = *(const u32*)(p + 8u * DS41_TC_AP);
    a[2] = *(const u32*)(p + 8u);
    a[3] = *(const u32*)(p + 8u * DS41_TC_AP + 8u);
}

__device__ __forceinline__ void ds41_tc_store_acc(
    const float (&acc)[2][2][4],
    float* sm_t
) {
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            u32 c = warp * 16u + (u32)ns * 8u + 2u * t;
            u32 r = (u32)mt * 16u + g;
            sm_t[r * 128u + c] = acc[mt][ns][0];
            sm_t[r * 128u + c + 1u] = acc[mt][ns][1];
            sm_t[(r + 8u) * 128u + c] = acc[mt][ns][2];
            sm_t[(r + 8u) * 128u + c + 1u] = acc[mt][ns][3];
        }
    }
}

template <int K2>
__device__ __forceinline__ void ds41_tc_single_mat_tile(
    const u32* __restrict__ tr,
    const u16* __restrict__ suh,
    const float* __restrict__ x,
    const i32* __restrict__ ent_idx,
    u32 k_dim,
    u32 ld,
    u32 col_block,
    u32 r0,
    u32 nrows,
    u16* sm_a,
    float* sm_t
) {
    constexpr u32 W = 4u * (u32)K2;
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    float acc[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[mt][ns][i] = 0.0f;
            }
        }
    }

    u64 sstride = (u64)ld * (u64)W;
    bool ok = (W == 32u) || (lane < W);
    for (u32 k0 = 0u; k0 < k_dim; k0 += 128u) {
        ds41_tc_load_a(x, ent_idx, k_dim, r0, nrows, k0, suh, sm_a);
        __syncthreads();

        const u32* trp = tr + ((u64)(k0 >> 4) * (u64)ld + (u64)(col_block * 8u + warp)) * (u64)W;
        if constexpr (K2 <= 8) {
            u32 w_reg[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                w_reg[s] = ok ? __ldg(trp + (u64)s * sstride + (u64)lane) : 0u;
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                u32 bf[4];
                ds41_slice_frags_mul1<K2>(w_reg[s], lane, bf);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    u32 af[4];
                    ds41_tc_a_frags(sm_a, (u32)mt, (u32)s, lane, af);
                    ds41_mma_m16n8k16_f32_f16(acc[mt][0], af[0], af[1], af[2], af[3], bf[0], bf[1]);
                    ds41_mma_m16n8k16_f32_f16(acc[mt][1], af[0], af[1], af[2], af[3], bf[2], bf[3]);
                }
            }
        } else {
            bool ok1 = (W == 64u) || ((lane + 32u) < W);
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                u32 w0 = __ldg(trp + (u64)s * sstride + (u64)lane);
                u32 w1 = ok1 ? __ldg(trp + (u64)s * sstride + (u64)(lane + 32u)) : 0u;
                u32 bf[4];
                ds41_slice_frags_mul1_wide<K2>(w0, w1, lane, bf);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    u32 af[4];
                    ds41_tc_a_frags(sm_a, (u32)mt, (u32)s, lane, af);
                    ds41_mma_m16n8k16_f32_f16(acc[mt][0], af[0], af[1], af[2], af[3], bf[0], bf[1]);
                    ds41_mma_m16n8k16_f32_f16(acc[mt][1], af[0], af[1], af[2], af[3], bf[2], bf[3]);
                }
            }
        }
        __syncthreads();
    }
    ds41_tc_store_acc(acc, sm_t);
    __syncthreads();
}

__device__ __forceinline__ void ds41_tc_single_dispatch_k2(
    u32 k2,
    const u32* __restrict__ tr,
    const u16* __restrict__ suh,
    const float* __restrict__ x,
    const i32* __restrict__ ent_idx,
    u32 k_dim,
    u32 ld,
    u32 col_block,
    u32 r0,
    u32 nrows,
    u16* sm_a,
    float* sm_t
) {
    if (k2 == 2u) {
        ds41_tc_single_mat_tile<2>(tr, suh, x, ent_idx, k_dim, ld, col_block, r0, nrows, sm_a, sm_t);
    } else if (k2 == 4u) {
        ds41_tc_single_mat_tile<4>(tr, suh, x, ent_idx, k_dim, ld, col_block, r0, nrows, sm_a, sm_t);
    } else if (k2 == 5u) {
        ds41_tc_single_mat_tile<5>(tr, suh, x, ent_idx, k_dim, ld, col_block, r0, nrows, sm_a, sm_t);
    } else if (k2 == 6u) {
        ds41_tc_single_mat_tile<6>(tr, suh, x, ent_idx, k_dim, ld, col_block, r0, nrows, sm_a, sm_t);
    } else if (k2 == 8u) {
        ds41_tc_single_mat_tile<8>(tr, suh, x, ent_idx, k_dim, ld, col_block, r0, nrows, sm_a, sm_t);
    } else if (k2 == 10u) {
        ds41_tc_single_mat_tile<10>(tr, suh, x, ent_idx, k_dim, ld, col_block, r0, nrows, sm_a, sm_t);
    } else if (k2 == 12u) {
        ds41_tc_single_mat_tile<12>(tr, suh, x, ent_idx, k_dim, ld, col_block, r0, nrows, sm_a, sm_t);
    } else if (k2 == 14u) {
        ds41_tc_single_mat_tile<14>(tr, suh, x, ent_idx, k_dim, ld, col_block, r0, nrows, sm_a, sm_t);
    } else if (k2 == 16u) {
        ds41_tc_single_mat_tile<16>(tr, suh, x, ent_idx, k_dim, ld, col_block, r0, nrows, sm_a, sm_t);
    } else {
        for (u32 i = threadIdx.x; i < DS41_TC_BM * 128u; i += 256u) {
            sm_t[i] = 0.0f;
        }
        __syncthreads();
    }
}

template <int K2>
__device__ __forceinline__ void ds41_tc_dual_gu_tile(
    const u32* __restrict__ trg,
    const u16* __restrict__ suhg,
    const u32* __restrict__ tru,
    const u16* __restrict__ suhu,
    const float* __restrict__ x,
    const i32* __restrict__ ent_tok,
    u32 n_embd,
    u32 ld,
    u32 col_block,
    u32 r0,
    u32 nrows,
    u16* sm_a0,
    u16* sm_a1,
    float* sm_t0,
    float* sm_t1
) {
    constexpr u32 W = 4u * (u32)K2;
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    float acc_g[2][2][4];
    float acc_u[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc_g[mt][ns][i] = 0.0f;
                acc_u[mt][ns][i] = 0.0f;
            }
        }
    }

    u64 sstride = (u64)ld * (u64)W;
    bool ok = (W == 32u) || (lane < W);
    for (u32 k0 = 0u; k0 < n_embd; k0 += 128u) {
        ds41_tc_load_a(x, ent_tok, n_embd, r0, nrows, k0, suhg, sm_a0);
        ds41_tc_load_a(x, ent_tok, n_embd, r0, nrows, k0, suhu, sm_a1);
        __syncthreads();

        u64 tile_off = ((u64)(k0 >> 4) * (u64)ld + (u64)(col_block * 8u + warp)) * (u64)W;
        const u32* pg = trg + tile_off;
        const u32* pu = tru + tile_off;
        u32 wg[8];
        u32 wu[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            wg[s] = ok ? __ldg(pg + (u64)s * sstride + (u64)lane) : 0u;
            wu[s] = ok ? __ldg(pu + (u64)s * sstride + (u64)lane) : 0u;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            u32 bg[4];
            u32 bu[4];
            ds41_slice_frags_mul1<K2>(wg[s], lane, bg);
            ds41_slice_frags_mul1<K2>(wu[s], lane, bu);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                u32 afg[4];
                u32 afu[4];
                ds41_tc_a_frags(sm_a0, (u32)mt, (u32)s, lane, afg);
                ds41_tc_a_frags(sm_a1, (u32)mt, (u32)s, lane, afu);
                ds41_mma_m16n8k16_f32_f16(acc_g[mt][0], afg[0], afg[1], afg[2], afg[3], bg[0], bg[1]);
                ds41_mma_m16n8k16_f32_f16(acc_g[mt][1], afg[0], afg[1], afg[2], afg[3], bg[2], bg[3]);
                ds41_mma_m16n8k16_f32_f16(acc_u[mt][0], afu[0], afu[1], afu[2], afu[3], bu[0], bu[1]);
                ds41_mma_m16n8k16_f32_f16(acc_u[mt][1], afu[0], afu[1], afu[2], afu[3], bu[2], bu[3]);
            }
        }
        __syncthreads();
    }
    ds41_tc_store_acc(acc_g, sm_t0);
    ds41_tc_store_acc(acc_u, sm_t1);
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_exl3_grouped_tc_gu_swiglu_gemm(
    const Ds41Exl3RateDesc* __restrict__ rate_descs,
    const u64* __restrict__ expert_ptrs,
    const u8* __restrict__ rate_buckets,
    const u64* __restrict__ grp_ptr,
    const i32* __restrict__ grp_eid,
    const u8* __restrict__ grp_bucket,
    const i32* __restrict__ grp_start,
    const i32* __restrict__ n_groups_ptr,
    const i32* __restrict__ ent_tok,
    const i32* __restrict__ ent_dst,
    const float* __restrict__ x,
    float* __restrict__ inter_out,
    u32 n_embd,
    u32 n_ff,
    u32 num_experts,
    u32 num_rate_descs,
    u32 max_groups,
    float swiglu_limit
) {
    __shared__ __align__(16) u8 sm_raw[2 * DS41_TC_BM * 128 * 4];

    u32 col_block = blockIdx.y;
    if (col_block * 128u >= n_ff || num_rate_descs == 0u) {
        return;
    }
    i32 ng_s = (n_groups_ptr != nullptr) ? *n_groups_ptr : (i32)max_groups;
    if (ng_s <= 0) {
        return;
    }
    u32 ng = (u32)ng_s;
    if (ng > max_groups) {
        ng = max_groups;
    }

    u16* sm_a0 = (u16*)sm_raw;
    u16* sm_a1 = sm_a0 + DS41_TC_BM * DS41_TC_AP;
    float* sm_t0 = (float*)sm_raw;
    float* sm_t1 = sm_t0 + DS41_TC_BM * 128u;
    u16* sm_a_hi = (u16*)sm_t1;

    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    u32 ld = n_ff >> 4;

    for (u32 grp = blockIdx.z; grp < ng; grp += gridDim.z) {
        const u8* blob = nullptr;
        u32 bucket = 0u;
        ds41_resolve_group_meta(grp, expert_ptrs, rate_buckets, grp_ptr, grp_eid, grp_bucket, num_experts, num_rate_descs, blob, bucket);
        if (blob == nullptr) {
            continue;
        }
        Ds41Exl3RateDesc desc = rate_descs[bucket];
        i32 e0_s = grp_start[grp];
        i32 e1_s = grp_start[grp + 1u];
        if (e1_s <= e0_s) {
            continue;
        }
        u32 e0 = (u32)e0_s;
        u32 ne = (u32)(e1_s - e0_s);

        const u32* trg = (const u32*)(blob + desc.gate_trellis_off);
        const u16* suhg = (const u16*)(blob + desc.gate_suh_off);
        const u16* svhg = (const u16*)(blob + desc.gate_svh_off) + col_block * 128u;
        const u32* tru = (const u32*)(blob + desc.up_trellis_off);
        const u16* suhu = (const u16*)(blob + desc.up_suh_off);
        const u16* svhu = (const u16*)(blob + desc.up_svh_off) + col_block * 128u;

        for (u32 rb = blockIdx.x; rb * DS41_TC_BM < ne; rb += gridDim.x) {
            u32 r0 = e0 + rb * DS41_TC_BM;
            u32 rem = ne - rb * DS41_TC_BM;
            u32 nrows = rem < DS41_TC_BM ? rem : DS41_TC_BM;

            if (desc.k2_gate == desc.k2_up && desc.k2_gate <= 8u) {
                u32 k2 = (u32)desc.k2_gate;
                if (k2 == 2u) {
                    ds41_tc_dual_gu_tile<2>(trg, suhg, tru, suhu, x, ent_tok, n_embd, ld, col_block, r0, nrows, sm_a0, sm_a1, sm_t0, sm_t1);
                } else if (k2 == 4u) {
                    ds41_tc_dual_gu_tile<4>(trg, suhg, tru, suhu, x, ent_tok, n_embd, ld, col_block, r0, nrows, sm_a0, sm_a1, sm_t0, sm_t1);
                } else if (k2 == 5u) {
                    ds41_tc_dual_gu_tile<5>(trg, suhg, tru, suhu, x, ent_tok, n_embd, ld, col_block, r0, nrows, sm_a0, sm_a1, sm_t0, sm_t1);
                } else if (k2 == 6u) {
                    ds41_tc_dual_gu_tile<6>(trg, suhg, tru, suhu, x, ent_tok, n_embd, ld, col_block, r0, nrows, sm_a0, sm_a1, sm_t0, sm_t1);
                } else if (k2 == 8u) {
                    ds41_tc_dual_gu_tile<8>(trg, suhg, tru, suhu, x, ent_tok, n_embd, ld, col_block, r0, nrows, sm_a0, sm_a1, sm_t0, sm_t1);
                }
            } else {
                ds41_tc_single_dispatch_k2((u32)desc.k2_gate, trg, suhg, x, ent_tok, n_embd, ld, col_block, r0, nrows, sm_a0, sm_t0);
                ds41_tc_single_dispatch_k2((u32)desc.k2_up, tru, suhu, x, ent_tok, n_embd, ld, col_block, r0, nrows, sm_a_hi, sm_t1);
            }

            for (u32 rr = warp; rr < nrows; rr += 8u) {
                float vg[4];
                float vu[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vg[i] = sm_t0[rr * 128u + lane * 4u + (u32)i];
                    vu[i] = sm_t1[rr * 128u + lane * 4u + (u32)i];
                }
                ds41_had128_warp(vg, lane);
                ds41_had128_warp(vu, lane);
                u32 dst_row = (ent_dst != nullptr) ? (u32)ent_dst[r0 + rr] : (r0 + rr);
                float* dst = inter_out + (u64)dst_row * (u64)n_ff + (u64)(col_block * 128u + lane * 4u);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float g = vg[i] * f16_to_f32(svhg[lane * 4u + (u32)i]);
                    float u = vu[i] * f16_to_f32(svhu[lane * 4u + (u32)i]);
                    if (swiglu_limit > 0.0f) {
                        g = fminf(g, swiglu_limit);
                        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                    }
                    dst[i] = (g / (1.0f + expf(-g))) * u;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_exl3_grouped_tc_down_gemm(
    const Ds41Exl3RateDesc* __restrict__ rate_descs,
    const u64* __restrict__ expert_ptrs,
    const u8* __restrict__ rate_buckets,
    const u64* __restrict__ grp_ptr,
    const i32* __restrict__ grp_eid,
    const u8* __restrict__ grp_bucket,
    const i32* __restrict__ grp_start,
    const i32* __restrict__ n_groups_ptr,
    const i32* __restrict__ ent_src,
    const i32* __restrict__ ent_tok,
    const float* __restrict__ ent_weights,
    const float* __restrict__ inter_in,
    float* __restrict__ out,
    u32 n_embd,
    u32 n_ff,
    u32 num_experts,
    u32 num_rate_descs,
    u32 max_groups,
    u32 atomic_accum
) {
    __shared__ __align__(16) u8 sm_raw[DS41_TC_BM * 128 * 4];

    u32 col_block = blockIdx.y;
    if (col_block * 128u >= n_embd || num_rate_descs == 0u) {
        return;
    }
    i32 ng_s = (n_groups_ptr != nullptr) ? *n_groups_ptr : (i32)max_groups;
    if (ng_s <= 0) {
        return;
    }
    u32 ng = (u32)ng_s;
    if (ng > max_groups) {
        ng = max_groups;
    }

    u16* sm_a = (u16*)sm_raw;
    float* sm_t = (float*)sm_raw;
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    u32 ld = n_embd >> 4;

    for (u32 grp = blockIdx.z; grp < ng; grp += gridDim.z) {
        const u8* blob = nullptr;
        u32 bucket = 0u;
        ds41_resolve_group_meta(grp, expert_ptrs, rate_buckets, grp_ptr, grp_eid, grp_bucket, num_experts, num_rate_descs, blob, bucket);
        if (blob == nullptr) {
            continue;
        }
        Ds41Exl3RateDesc desc = rate_descs[bucket];
        i32 e0_s = grp_start[grp];
        i32 e1_s = grp_start[grp + 1u];
        if (e1_s <= e0_s) {
            continue;
        }
        u32 e0 = (u32)e0_s;
        u32 ne = (u32)(e1_s - e0_s);

        const u32* trd = (const u32*)(blob + desc.down_trellis_off);
        const u16* suhd = (const u16*)(blob + desc.down_suh_off);
        const u16* svhd = (const u16*)(blob + desc.down_svh_off) + col_block * 128u;

        for (u32 rb = blockIdx.x; rb * DS41_TC_BM < ne; rb += gridDim.x) {
            u32 r0 = e0 + rb * DS41_TC_BM;
            u32 rem = ne - rb * DS41_TC_BM;
            u32 nrows = rem < DS41_TC_BM ? rem : DS41_TC_BM;

            ds41_tc_single_dispatch_k2((u32)desc.k2_down, trd, suhd, inter_in, ent_src, n_ff, ld, col_block, r0, nrows, sm_a, sm_t);

            for (u32 rr = warp; rr < nrows; rr += 8u) {
                float vd[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    vd[i] = sm_t[rr * 128u + lane * 4u + (u32)i];
                }
                ds41_had128_warp(vd, lane);
                u32 idx = r0 + rr;
                u32 tok = (ent_tok != nullptr) ? (u32)ent_tok[idx] : idx;
                float w = (ent_weights != nullptr) ? ent_weights[idx] : 1.0f;
                float* dst = out + (u64)tok * (u64)n_embd + (u64)(col_block * 128u + lane * 4u);
                if (atomic_accum != 0u) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        atomicAdd(dst + i, w * vd[i] * f16_to_f32(svhd[lane * 4u + (u32)i]));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst[i] = w * vd[i] * f16_to_f32(svhd[lane * 4u + (u32)i]);
                    }
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void ds41_clamped_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u32 n,
    float limit
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float g = gate[idx];
    float u = up[idx];
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    out[idx] = (g / (1.0f + expf(-g))) * u;
}

extern "C" __global__ void ds41_hc_mix_sinkhorn_f32(
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const float* __restrict__ x_state,
    const float* __restrict__ pre_override,
    const float* __restrict__ sublayer_out,
    float* __restrict__ hc_pre_out,
    float* __restrict__ hc_post_out,
    float* __restrict__ hc_comb_out,
    float* __restrict__ x_collapsed_out,
    float* __restrict__ x_state_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_iters,
    float hc_eps
) {
    __shared__ float s_pre[4];
    __shared__ float s_post[4];
    __shared__ float s_cb[16];

    u32 tok = blockIdx.y;
    if (tok >= num_tokens) {
        return;
    }

    if (threadIdx.x < 32u) {
        u32 lane = threadIdx.x;
        const float* m = mixes + (u64)tok * 24ull;
        float sc0 = hc_scale[0];
        float sc1 = hc_scale[1];
        float sc2 = hc_scale[2];

        float pre_v = 0.0f;
        float post_v = 0.0f;
        if (lane < 4u) {
            float vp = m[lane] * sc0 + hc_base[lane];
            pre_v = (1.0f / (1.0f + expf(-vp))) + hc_eps;
            float vq = m[4u + lane] * sc1 + hc_base[4u + lane];
            post_v = 2.0f * (1.0f / (1.0f + expf(-vq)));
            s_pre[lane] = pre_v;
            s_post[lane] = post_v;
        }

        float val = (lane < 16u) ? (m[8u + lane] * sc2 + hc_base[8u + lane]) : 0.0f;
        u32 rbase = (lane < 16u) ? (lane & 12u) : 0u;
        u32 cbase = (lane < 16u) ? (lane & 3u) : 0u;

        float v0 = __shfl_sync(0xffffffffu, val, rbase + 0u);
        float v1 = __shfl_sync(0xffffffffu, val, rbase + 1u);
        float v2 = __shfl_sync(0xffffffffu, val, rbase + 2u);
        float v3 = __shfl_sync(0xffffffffu, val, rbase + 3u);
        float mx = fmaxf(fmaxf(fmaxf(v0, v1), v2), v3);
        float cb = (lane < 16u) ? expf(val - mx) : 0.0f;

        float e0 = __shfl_sync(0xffffffffu, cb, rbase + 0u);
        float e1 = __shfl_sync(0xffffffffu, cb, rbase + 1u);
        float e2 = __shfl_sync(0xffffffffu, cb, rbase + 2u);
        float e3 = __shfl_sync(0xffffffffu, cb, rbase + 3u);
        float den = ((e0 + e1) + e2) + e3;
        if (lane < 16u) {
            cb = (cb / den) + hc_eps;
        }

        float c0 = __shfl_sync(0xffffffffu, cb, cbase + 0u);
        float c1 = __shfl_sync(0xffffffffu, cb, cbase + 4u);
        float c2 = __shfl_sync(0xffffffffu, cb, cbase + 8u);
        float c3 = __shfl_sync(0xffffffffu, cb, cbase + 12u);
        float col_sum = (((hc_eps + c0) + c1) + c2) + c3;
        if (lane < 16u) {
            cb /= col_sum;
        }

        for (u32 it = 1u; it < hc_iters; ++it) {
            float r0 = __shfl_sync(0xffffffffu, cb, rbase + 0u);
            float r1 = __shfl_sync(0xffffffffu, cb, rbase + 1u);
            float r2 = __shfl_sync(0xffffffffu, cb, rbase + 2u);
            float r3 = __shfl_sync(0xffffffffu, cb, rbase + 3u);
            float row_sum = (((hc_eps + r0) + r1) + r2) + r3;
            if (lane < 16u) {
                cb /= row_sum;
            }

            float k0 = __shfl_sync(0xffffffffu, cb, cbase + 0u);
            float k1 = __shfl_sync(0xffffffffu, cb, cbase + 4u);
            float k2 = __shfl_sync(0xffffffffu, cb, cbase + 8u);
            float k3 = __shfl_sync(0xffffffffu, cb, cbase + 12u);
            float csum = (((hc_eps + k0) + k1) + k2) + k3;
            if (lane < 16u) {
                cb /= csum;
            }
        }

        if (lane < 16u) {
            s_cb[lane] = cb;
        }

        if (blockIdx.x == 0u) {
            if (hc_pre_out != nullptr && lane < 4u) {
                hc_pre_out[(u64)tok * 4ull + (u64)lane] = pre_v;
            }
            if (hc_post_out != nullptr && lane < 4u) {
                hc_post_out[(u64)tok * 4ull + (u64)lane] = post_v;
            }
            if (hc_comb_out != nullptr && lane < 16u) {
                hc_comb_out[(u64)tok * 16ull + (u64)lane] = cb;
            }
        }
    }
    __syncthreads();

    u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_size || x_state == nullptr) {
        return;
    }

    u64 base_tok = (u64)tok * 4ull * (u64)hidden_size;
    float xs0 = x_state[base_tok + 0ull * (u64)hidden_size + (u64)d];
    float xs1 = x_state[base_tok + 1ull * (u64)hidden_size + (u64)d];
    float xs2 = x_state[base_tok + 2ull * (u64)hidden_size + (u64)d];
    float xs3 = x_state[base_tok + 3ull * (u64)hidden_size + (u64)d];

    if (x_collapsed_out != nullptr) {
        float p0 = (pre_override != nullptr) ? pre_override[(u64)tok * 4ull + 0ull] : s_pre[0];
        float p1 = (pre_override != nullptr) ? pre_override[(u64)tok * 4ull + 1ull] : s_pre[1];
        float p2 = (pre_override != nullptr) ? pre_override[(u64)tok * 4ull + 2ull] : s_pre[2];
        float p3 = (pre_override != nullptr) ? pre_override[(u64)tok * 4ull + 3ull] : s_pre[3];
        x_collapsed_out[(u64)tok * (u64)hidden_size + (u64)d] =
            p0 * xs0 + p1 * xs1 + p2 * xs2 + p3 * xs3;
    }

    if (x_state_out != nullptr && sublayer_out != nullptr) {
        float cur = sublayer_out[(u64)tok * (u64)hidden_size + (u64)d];
#pragma unroll
        for (int dst = 0; dst < 4; ++dst) {
            float mixed = s_post[dst] * cur
                + s_cb[0 * 4 + dst] * xs0
                + s_cb[1 * 4 + dst] * xs1
                + s_cb[2 * 4 + dst] * xs2
                + s_cb[3 * 4 + dst] * xs3;
            x_state_out[base_tok + (u64)dst * (u64)hidden_size + (u64)d] = mixed;
        }
    }
}

extern "C" __global__ void ds41_hc_pre_f32(
    const float* __restrict__ x_state,
    const float* __restrict__ hc_pre,
    float* __restrict__ x_collapsed_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count
) {
    u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    u32 tok = blockIdx.y;
    if (d >= hidden_size || tok >= num_tokens || hc_count == 0u) {
        return;
    }
    u64 base_tok = (u64)tok * (u64)hc_count * (u64)hidden_size + (u64)d;
    const float* pw = hc_pre + (u64)tok * (u64)hc_count;
    float acc = 0.0f;
    if (hc_count == 4u) {
        acc = pw[0] * x_state[base_tok]
            + pw[1] * x_state[base_tok + (u64)hidden_size]
            + pw[2] * x_state[base_tok + 2ull * (u64)hidden_size]
            + pw[3] * x_state[base_tok + 3ull * (u64)hidden_size];
    } else {
        for (u32 c = 0u; c < hc_count; ++c) {
            acc += pw[c] * x_state[base_tok + (u64)c * (u64)hidden_size];
        }
    }
    x_collapsed_out[(u64)tok * (u64)hidden_size + (u64)d] = acc;
}

extern "C" __global__ void ds41_hc_post_f32(
    const float* __restrict__ delta,
    const float* __restrict__ x_state,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    float* __restrict__ x_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count
) {
    u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    u32 tok = blockIdx.y;
    if (d >= hidden_size || tok >= num_tokens || hc_count == 0u || hc_count > 8u) {
        return;
    }
    u64 base_tok = (u64)tok * (u64)hc_count * (u64)hidden_size + (u64)d;
    float cur = delta[(u64)tok * (u64)hidden_size + (u64)d];
    const float* qw = hc_post + (u64)tok * (u64)hc_count;
    const float* cb = hc_comb + (u64)tok * (u64)hc_count * (u64)hc_count;

    if (hc_count == 4u) {
        float xs0 = x_state[base_tok];
        float xs1 = x_state[base_tok + (u64)hidden_size];
        float xs2 = x_state[base_tok + 2ull * (u64)hidden_size];
        float xs3 = x_state[base_tok + 3ull * (u64)hidden_size];
#pragma unroll
        for (int dst = 0; dst < 4; ++dst) {
            float val = qw[dst] * cur
                + cb[0 * 4 + dst] * xs0
                + cb[1 * 4 + dst] * xs1
                + cb[2 * 4 + dst] * xs2
                + cb[3 * 4 + dst] * xs3;
            x_out[base_tok + (u64)dst * (u64)hidden_size] = val;
        }
    } else {
        __shared__ float s_xs[8][256];
        u32 tid = threadIdx.x;
        for (u32 src = 0u; src < hc_count; ++src) {
            s_xs[src][tid] = x_state[base_tok + (u64)src * (u64)hidden_size];
        }
        for (u32 dst = 0u; dst < hc_count; ++dst) {
            float val = qw[dst] * cur;
            for (u32 src = 0u; src < hc_count; ++src) {
                val += cb[src * hc_count + dst] * s_xs[src][tid];
            }
            x_out[base_tok + (u64)dst * (u64)hidden_size] = val;
        }
    }
}

__device__ __forceinline__ void ds41_rope_sincos_pair(
    i32 pos,
    u32 pair,
    double inv_freq_step,
    float freq_scale,
    float corr_low,
    float corr_high,
    float ext_factor,
    float mscale,
    u32 inverse,
    float& s_val,
    float& c_val
) {
    double base_p = inv_freq_step;
    double inv_d = 1.0;
    u32 p_bits = pair;
#pragma unroll
    for (int b = 0; b < 5; ++b) {
        if ((p_bits & 1u) != 0u) {
            inv_d *= base_p;
        }
        base_p *= base_p;
        p_bits >>= 1u;
    }
    float inv_freq = (float)inv_d;
    float theta_extrap = __fmul_rn((float)pos, inv_freq);
    float theta = __fmul_rn(freq_scale, theta_extrap);
    if (ext_factor != 0.0f) {
        float denom = fmaxf(0.001f, __fsub_rn(corr_high, corr_low));
        float y = __fdiv_rn(__fsub_rn((float)pair, corr_low), denom);
        float clamped = fminf(fmaxf(y, 0.0f), 1.0f);
        float ramp_mix = __fmul_rn(__fsub_rn(1.0f, clamped), ext_factor);
        theta = __fadd_rn(
            __fmul_rn(theta, __fsub_rn(1.0f, ramp_mix)),
            __fmul_rn(theta_extrap, ramp_mix)
        );
    }
    double td = (double)theta;
    long long q = __double2ll_rn(td * 0.15915494309189533576888376337251);
    double qd = (double)q;
    float theta_red = (float)((td - qd * 6.2831853071795862319959269370884)
        - qd * 2.4492935982947064108578308615718e-16);
    __sincosf(theta_red, &s_val, &c_val);
    c_val *= mscale;
    s_val *= mscale;
    if (inverse != 0u) {
        s_val = -s_val;
    }
}

extern "C" __global__ void ds41_rope_tail64_normal_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const i32* __restrict__ positions,
    u32 num_tokens,
    u32 num_heads,
    u32 head_dim,
    i32 pos_offset,
    u32 inverse,
    double inv_freq_step,
    float freq_scale,
    float corr_low,
    float corr_high,
    float ext_factor,
    float mscale
) {
    u32 h = blockIdx.x;
    u32 t = blockIdx.y;
    if (h >= num_heads || t >= num_tokens || head_dim < 64u) {
        return;
    }
    u64 base = ((u64)t * (u64)num_heads + (u64)h) * (u64)head_dim;
    u32 tail_off = head_dim - 64u;
    if (src != dst) {
        for (u32 d = threadIdx.x; d < tail_off; d += blockDim.x) {
            dst[base + (u64)d] = src[base + (u64)d];
        }
    }
    if (threadIdx.x < 32u) {
        u32 pair = threadIdx.x;
        i32 pos = (positions != nullptr) ? (positions[t] + pos_offset) : ((i32)t + pos_offset);
        float s_val;
        float c_val;
        ds41_rope_sincos_pair(pos, pair, inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale, inverse, s_val, c_val);
        u64 idx0 = base + (u64)tail_off + (u64)(2u * pair);
        float x0 = src[idx0];
        float x1 = src[idx0 + 1ull];
        dst[idx0] = x0 * c_val - x1 * s_val;
        dst[idx0 + 1ull] = x0 * s_val + x1 * c_val;
    }
}

extern "C" __global__ void ds41_fake_quant_fp8_pow2_32_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    u32 n
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    float xi = (idx < n) ? src[idx] : 0.0f;
    float amax = warp_reduce_max(fabsf(xi));
    if (idx >= n) {
        return;
    }
    float t = __fdiv_rn(fmaxf(amax, 1e-4f), 448.0f);
    float s = ds41_fq_pow2_ceil(t);
    float v = ds41_fq_clamp(__fdiv_rn(xi, s), -448.0f, 448.0f);
    float q = ds41_fq_round_fmt(v, 3, 0.015625f);
    dst[idx] = __fmul_rn(q, s);
}

extern "C" __global__ void ds41_fake_quant_fp4_e4m3_16_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    u32 n
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    float xi = (idx < n) ? src[idx] : 0.0f;
    float amax = ds41_warp_max_16(fabsf(xi));
    if (idx >= n) {
        return;
    }
    float t = __fdiv_rn(fmaxf(amax, 0.01171875f), 6.0f);
    float s = ds41_fq_round_fmt(t, 3, 0.015625f);
    float v = ds41_fq_clamp(__fdiv_rn(xi, s), -6.0f, 6.0f);
    float q = ds41_fq_round_fmt(v, 1, 1.0f);
    dst[idx] = __fmul_rn(q, s);
}

extern "C" __global__ void ds41_fake_quant_fp4_pow2_32_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    u32 n
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    float xi = (idx < n) ? src[idx] : 0.0f;
    float amax = warp_reduce_max(fabsf(xi));
    if (idx >= n) {
        return;
    }
    float floor_v = 6.0f * 1.1754943508222875e-38f;
    float t = __fdiv_rn(fmaxf(amax, floor_v), 6.0f);
    float s = ds41_fq_pow2_ceil(t);
    float v = ds41_fq_clamp(__fdiv_rn(xi, s), -6.0f, 6.0f);
    float q = ds41_fq_round_fmt(v, 1, 1.0f);
    dst[idx] = __fmul_rn(q, s);
}

extern "C" __global__ void ds41_kv_pack_nvfp4_scatter(
    const float* __restrict__ src,
    u8* __restrict__ comp_cache,
    const u32* __restrict__ block_table,
    const i32* __restrict__ cslots,
    u32 num_tokens,
    u32 d_head,
    u32 page_size,
    i32 slot_offset
) {
    __shared__ i32 s_slot;
    u32 tok = blockIdx.y;
    if (tok >= num_tokens || (d_head & 15u) != 0u) {
        return;
    }
    if (threadIdx.x == 0u) {
        i32 sl = (cslots != nullptr) ? (cslots[tok] + slot_offset) : ((i32)tok + slot_offset);
        if (sl >= 0 && cslots != nullptr) {
            for (u32 u = tok + 1u; u < num_tokens; ++u) {
                if (cslots[u] + slot_offset == sl) {
                    sl = -1;
                    break;
                }
            }
        }
        s_slot = sl;
    }
    __syncthreads();
    if (s_slot < 0) {
        return;
    }

    u32 col = blockIdx.x * 256u + threadIdx.x;
    bool in_range = col < d_head;
    float xi = in_range ? src[(u64)tok * (u64)d_head + (u64)col] : 0.0f;
    float amax = ds41_warp_max_16(fabsf(xi));
    float t = __fdiv_rn(fmaxf(amax, 0.01171875f), 6.0f);
    float s_raw = fminf(ds41_fq_round_fmt(t, 3, 0.015625f), 448.0f);
    u8 sb = f32_to_fp8_e4m3(s_raw);
    float s = fp8_e4m3_to_f32(sb);
    float v = ds41_fq_clamp(__fdiv_rn(xi, s), -6.0f, 6.0f);
    float q = ds41_fq_round_fmt(v, 1, 1.0f);
    u32 code = ds41_f32_to_e2m1_code(q, xi);
    u32 partner_code = __shfl_down_sync(0xffffffffu, code, 1);

    if (!in_range) {
        return;
    }
    u64 row_bytes = (u64)(d_head >> 4) * 9ull;
    u64 row_off = ds41_paged_row_byte_offset((u32)s_slot, block_table, page_size, row_bytes);
    u32 blk_idx = col >> 4;
    u32 in16 = col & 15u;
    u8* blk_dst = comp_cache + row_off + (u64)blk_idx * 9ull;
    if (in16 == 0u) {
        blk_dst[0] = sb;
    }
    if ((in16 & 1u) == 0u) {
        blk_dst[1u + (in16 >> 1)] = (u8)((code & 0x0fu) | ((partner_code & 0x0fu) << 4));
    }
}

extern "C" __global__ void ds41_idxk_pack_mxfp4_scatter(
    const float* __restrict__ src,
    u8* __restrict__ idxk_cache,
    const u32* __restrict__ block_table,
    const i32* __restrict__ cslots,
    u32 num_tokens,
    u32 id_dim,
    u32 page_size,
    i32 slot_offset
) {
    __shared__ i32 s_slot;
    u32 tok = blockIdx.y;
    if (tok >= num_tokens || (id_dim & 31u) != 0u) {
        return;
    }
    if (threadIdx.x == 0u) {
        i32 sl = (cslots != nullptr) ? (cslots[tok] + slot_offset) : ((i32)tok + slot_offset);
        if (sl >= 0 && cslots != nullptr) {
            for (u32 u = tok + 1u; u < num_tokens; ++u) {
                if (cslots[u] + slot_offset == sl) {
                    sl = -1;
                    break;
                }
            }
        }
        s_slot = sl;
    }
    __syncthreads();
    if (s_slot < 0) {
        return;
    }

    u32 col = blockIdx.x * 256u + threadIdx.x;
    bool in_range = col < id_dim;
    float xi = in_range ? src[(u64)tok * (u64)id_dim + (u64)col] : 0.0f;
    float amax = warp_reduce_max(fabsf(xi));
    float floor_v = 6.0f * 1.1754943508222875e-38f;
    float t = __fdiv_rn(fmaxf(amax, floor_v), 6.0f);
    float s = ds41_fq_pow2_ceil(t);
    u32 s_bits = __float_as_uint(s);
    u8 e8 = (u8)((s_bits >> 23) & 0xffu);
    if (e8 == 0u) {
        e8 = 1u;
    } else if (e8 == 255u) {
        e8 = 254u;
    }
    float s_dec = ue8m0_to_f32(e8);
    float v = ds41_fq_clamp(__fdiv_rn(xi, s_dec), -6.0f, 6.0f);
    float q = ds41_fq_round_fmt(v, 1, 1.0f);
    u32 code = ds41_f32_to_e2m1_code(q, xi);
    u32 hi_code = __shfl_down_sync(0xffffffffu, code, 16);

    if (!in_range) {
        return;
    }
    u64 row_bytes = (u64)(id_dim >> 5) * 17ull;
    u64 row_off = ds41_paged_row_byte_offset((u32)s_slot, block_table, page_size, row_bytes);
    u32 blk_idx = col >> 5;
    u32 in32 = col & 31u;
    u8* blk_dst = idxk_cache + row_off + (u64)blk_idx * 17ull;
    if (in32 == 0u) {
        blk_dst[0] = e8;
    }
    if (in32 < 16u) {
        blk_dst[1u + in32] = (u8)((code & 0x0fu) | ((hi_code & 0x0fu) << 4));
    }
}

extern "C" __global__ void ds41_swa_ring_write_bf16(
    const float* __restrict__ kv_in,
    const i32* __restrict__ positions,
    u16* __restrict__ swa_ring,
    i32* __restrict__ swa_ring_pos,
    float* __restrict__ kv_fq_out,
    u32 num_tokens,
    u32 d_head,
    u32 raw_cap,
    i32 pos_offset,
    u32 apply_fp8_fake_quant
) {
    __shared__ i32 s_ring_slot;
    __shared__ i32 s_pos_val;

    u32 tok = blockIdx.y;
    if (tok >= num_tokens || raw_cap == 0u || (d_head & 31u) != 0u) {
        return;
    }
    if (threadIdx.x == 0u) {
        i32 p = (positions != nullptr) ? (positions[tok] + pos_offset) : ((i32)tok + pos_offset);
        i32 cap_s = (i32)raw_cap;
        i32 rslot = p % cap_s;
        if (rslot < 0) {
            rslot += cap_s;
        }
        bool superseded = false;
        for (u32 u = tok + 1u; u < num_tokens; ++u) {
            i32 pu = (positions != nullptr) ? (positions[u] + pos_offset) : ((i32)u + pos_offset);
            i32 ru = pu % cap_s;
            if (ru < 0) {
                ru += cap_s;
            }
            if (ru == rslot) {
                superseded = true;
                break;
            }
        }
        s_pos_val = p;
        s_ring_slot = superseded ? -1 : rslot;
        if (!superseded && blockIdx.x == 0u && swa_ring_pos != nullptr) {
            swa_ring_pos[(u32)rslot] = p;
        }
    }
    __syncthreads();

    u32 col = blockIdx.x * 256u + threadIdx.x;
    bool in_range = col < d_head;
    float val = in_range ? kv_in[(u64)tok * (u64)d_head + (u64)col] : 0.0f;
    if (apply_fp8_fake_quant != 0u) {
        float amax = warp_reduce_max(fabsf(val));
        float t = __fdiv_rn(fmaxf(amax, 1e-4f), 448.0f);
        float s = ds41_fq_pow2_ceil(t);
        float v = ds41_fq_clamp(__fdiv_rn(val, s), -448.0f, 448.0f);
        float q = ds41_fq_round_fmt(v, 3, 0.015625f);
        val = __fmul_rn(q, s);
    }
    if (!in_range) {
        return;
    }
    if (kv_fq_out != nullptr) {
        kv_fq_out[(u64)tok * (u64)d_head + (u64)col] = val;
    }
    if (s_ring_slot >= 0) {
        swa_ring[(u64)(u32)s_ring_slot * (u64)d_head + (u64)col] = f32_to_bf16(val);
    }
}

extern "C" __global__ void ds41_kv_compress_pool2_f32(
    float* __restrict__ st_kv,
    float* __restrict__ st_sc,
    const float* __restrict__ cur_kv,
    const float* __restrict__ cur_sc,
    float* __restrict__ latent_out,
    const i32* __restrict__ positions_ptr,
    float* __restrict__ hist_kv,
    float* __restrict__ hist_sc,
    u32 num_tokens,
    u32 d_head,
    i32 pos0,
    u32 hist_cap
) {
    u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= d_head || num_tokens == 0u) {
        return;
    }
    float ring_kv0 = st_kv[(u64)d];
    float ring_kv1 = st_kv[(u64)d_head + (u64)d];
    float ring_sc0 = st_sc[(u64)d];
    float ring_sc1 = st_sc[(u64)d_head + (u64)d];

    i64 p_start = (positions_ptr != nullptr) ? (i64)positions_ptr[0] : (i64)pos0;
    if (hist_kv != nullptr && hist_sc != nullptr && hist_cap > 0u) {
        u32 hkeep = num_tokens < hist_cap ? num_tokens : hist_cap;
        u32 hskip = num_tokens - hkeep;
        for (u32 j = 0u; j < hkeep; ++j) {
            u32 src_t = hskip + j;
            i64 p = p_start + (i64)src_t;
            if (p >= 0) {
                u64 hslot = (u64)p % (u64)hist_cap;
                u64 src_off = (u64)src_t * (u64)d_head + (u64)d;
                u64 dst_off = hslot * (u64)d_head + (u64)d;
                hist_kv[dst_off] = cur_kv[src_off];
                hist_sc[dst_off] = cur_sc[src_off];
            }
        }
    }
    for (u32 t = 0u; t < num_tokens; ++t) {
        i64 p = p_start + (i64)t;
        i64 g0 = (p >> 1) << 1;
        i64 q0 = g0;
        i64 q1 = (p >= g0 + 1) ? (g0 + 1) : g0;

        float kv0;
        float sc0;
        if (q0 >= p_start) {
            u64 off0 = (u64)(q0 - p_start) * (u64)d_head + (u64)d;
            kv0 = cur_kv[off0];
            sc0 = cur_sc[off0];
        } else if ((q0 & 1) == 0) {
            kv0 = ring_kv0;
            sc0 = ring_sc0;
        } else {
            kv0 = ring_kv1;
            sc0 = ring_sc1;
        }

        float kv1;
        float sc1;
        if (q1 >= p_start) {
            u64 off1 = (u64)(q1 - p_start) * (u64)d_head + (u64)d;
            kv1 = cur_kv[off1];
            sc1 = cur_sc[off1];
        } else if ((q1 & 1) == 0) {
            kv1 = ring_kv0;
            sc1 = ring_sc0;
        } else {
            kv1 = ring_kv1;
            sc1 = ring_sc1;
        }

        float m = fmaxf(sc0, sc1);
        float e0 = expf(sc0 - m);
        float e1 = expf(sc1 - m);
        float den = e0 + e1;
        latent_out[(u64)t * (u64)d_head + (u64)d] = (kv0 * e0 + kv1 * e1) / den;
    }

    u32 keep = num_tokens < 2u ? num_tokens : 2u;
    for (u32 j = 0u; j < keep; ++j) {
        u32 src_t = num_tokens - keep + j;
        i64 p = p_start + (i64)src_t;
        u64 slot = (u64)(p & 1);
        u64 src_off = (u64)src_t * (u64)d_head + (u64)d;
        st_kv[slot * (u64)d_head + (u64)d] = cur_kv[src_off];
        st_sc[slot * (u64)d_head + (u64)d] = cur_sc[src_off];
    }
}

__device__ __forceinline__ float4 ds41_dequant_mxfp4_quad(const u8* row_ptr, u32 col) {
    u32 blk_idx = col >> 5;
    u32 in32 = col & 31u;
    const u8* blk = row_ptr + (u64)blk_idx * 17ull;
    float sc = ue8m0_to_f32(blk[0]);
    u32 off = (in32 < 16u) ? in32 : (in32 - 16u);
    u32 shift = (in32 < 16u) ? 0u : 4u;
    float f0 = sc * ds41_e2m1_to_f32(((u32)blk[1u + off + 0u] >> shift) & 0x0fu);
    float f1 = sc * ds41_e2m1_to_f32(((u32)blk[1u + off + 1u] >> shift) & 0x0fu);
    float f2 = sc * ds41_e2m1_to_f32(((u32)blk[1u + off + 2u] >> shift) & 0x0fu);
    float f3 = sc * ds41_e2m1_to_f32(((u32)blk[1u + off + 3u] >> shift) & 0x0fu);
    return make_float4(f0, f1, f2, f3);
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_lightning_indexer_scores_mxfp4(
    const float* __restrict__ iq,
    const float* __restrict__ iw,
    const u8* __restrict__ idxk_cache,
    const u32* __restrict__ block_table,
    const i32* __restrict__ nvis,
    const i32* __restrict__ cand_blocks,
    float* __restrict__ scores_out,
    u32 q_count,
    u32 gcap,
    u32 n_heads,
    u32 id_dim,
    u32 page_size,
    u32 cand_k,
    u32 cand_block_size,
    float weight_scale
) {
    __shared__ __align__(16) float s_iq[64 * 128];
    __shared__ float s_iw[64];
    __shared__ u32 s_key_valid_mask;

    u32 q = blockIdx.y;
    u32 k_start = blockIdx.x * 32u;
    if (q >= q_count || k_start >= gcap || n_heads == 0u || n_heads > 64u || (id_dim & 31u) != 0u) {
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    i32 nvis_q = (nvis != nullptr) ? nvis[q] : (i32)gcap;
    if (nvis_q < 0) {
        nvis_q = 0;
    }

    if ((i32)k_start >= nvis_q) {
        if (tid < 32u && (k_start + tid) < gcap) {
            scores_out[(u64)q * (u64)gcap + (u64)(k_start + tid)] = __int_as_float(0xff800000);
        }
        return;
    }

    if (tid == 0u) {
        u32 m = 0u;
        for (u32 j = 0u; j < 32u; ++j) {
            u32 k_idx = k_start + j;
            if (k_idx < gcap && (i32)k_idx < nvis_q) {
                m |= (1u << j);
            }
        }
        s_key_valid_mask = (cand_blocks != nullptr && cand_k > 0u && cand_block_size > 0u) ? 0u : m;
    }
    __syncthreads();

    if (cand_blocks != nullptr && cand_k > 0u && cand_block_size > 0u) {
        u32 blk_lo = k_start / cand_block_size;
        u32 blk_hi = (k_start + 31u) / cand_block_size;
        u32 local_mask = 0u;
        const i32* cq = cand_blocks + (u64)q * (u64)cand_k;
        for (u32 c = tid; c < cand_k; c += 256u) {
            i32 b = cq[c];
            if (b >= (i32)blk_lo && b <= (i32)blk_hi) {
                u32 bu = (u32)b;
                for (u32 j = 0u; j < 32u; ++j) {
                    u32 k_idx = k_start + j;
                    if (k_idx < gcap && (i32)k_idx < nvis_q && (k_idx / cand_block_size) == bu) {
                        local_mask |= (1u << j);
                    }
                }
            }
        }
        if (local_mask != 0u) {
            atomicOr(&s_key_valid_mask, local_mask);
        }
        __syncthreads();
        if (s_key_valid_mask == 0u) {
            if (tid < 32u && (k_start + tid) < gcap) {
                scores_out[(u64)q * (u64)gcap + (u64)(k_start + tid)] = __int_as_float(0xff800000);
            }
            return;
        }
    }

    u32 valid_mask = s_key_valid_mask;
    if (tid < n_heads) {
        s_iw[tid] = iw[(u64)q * (u64)n_heads + (u64)tid] * weight_scale;
    }

    u32 k_base = k_start + warp * 4u;
    bool v0 = ((valid_mask >> (warp * 4u + 0u)) & 1u) != 0u;
    bool v1 = ((valid_mask >> (warp * 4u + 1u)) & 1u) != 0u;
    bool v2 = ((valid_mask >> (warp * 4u + 2u)) & 1u) != 0u;
    bool v3 = ((valid_mask >> (warp * 4u + 3u)) & 1u) != 0u;
    u64 row_bytes = (u64)(id_dim >> 5) * 17ull;
    const u8* r0 = v0 ? (idxk_cache + ds41_paged_row_byte_offset(k_base + 0u, block_table, page_size, row_bytes)) : nullptr;
    const u8* r1 = v1 ? (idxk_cache + ds41_paged_row_byte_offset(k_base + 1u, block_table, page_size, row_bytes)) : nullptr;
    const u8* r2 = v2 ? (idxk_cache + ds41_paged_row_byte_offset(k_base + 2u, block_table, page_size, row_bytes)) : nullptr;
    const u8* r3 = v3 ? (idxk_cache + ds41_paged_row_byte_offset(k_base + 3u, block_table, page_size, row_bytes)) : nullptr;

    float sc0 = 0.0f;
    float sc1 = 0.0f;
    float sc2 = 0.0f;
    float sc3 = 0.0f;

    if (id_dim == 128u) {
        u32 total_q = n_heads * 128u;
        const float* iq_q = iq + (u64)q * (u64)total_q;
        for (u32 i = tid; i < total_q; i += 256u) {
            s_iq[i] = iq_q[i];
        }
        __syncthreads();

        u32 col = lane * 4u;
        float4 kv0 = v0 ? ds41_dequant_mxfp4_quad(r0, col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kv1 = v1 ? ds41_dequant_mxfp4_quad(r1, col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kv2 = v2 ? ds41_dequant_mxfp4_quad(r2, col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kv3 = v3 ? ds41_dequant_mxfp4_quad(r3, col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (u32 h = 0u; h < n_heads; ++h) {
            float4 qv = *(const float4*)(s_iq + h * 128u + col);
            float d0 = warp_reduce_sum(qv.x * kv0.x + qv.y * kv0.y + qv.z * kv0.z + qv.w * kv0.w);
            float d1 = warp_reduce_sum(qv.x * kv1.x + qv.y * kv1.y + qv.z * kv1.z + qv.w * kv1.w);
            float d2 = warp_reduce_sum(qv.x * kv2.x + qv.y * kv2.y + qv.z * kv2.z + qv.w * kv2.w);
            float d3 = warp_reduce_sum(qv.x * kv3.x + qv.y * kv3.y + qv.z * kv3.z + qv.w * kv3.w);
            float w = s_iw[h];
            sc0 += w * fmaxf(d0, 0.0f);
            sc1 += w * fmaxf(d1, 0.0f);
            sc2 += w * fmaxf(d2, 0.0f);
            sc3 += w * fmaxf(d3, 0.0f);
        }
    } else {
        __syncthreads();
        const float* iq_q = iq + (u64)q * (u64)n_heads * (u64)id_dim;
        for (u32 h = 0u; h < n_heads; ++h) {
            const float* qh = iq_q + (u64)h * (u64)id_dim;
            float p0 = 0.0f;
            float p1 = 0.0f;
            float p2 = 0.0f;
            float p3 = 0.0f;
            for (u32 c0 = lane * 4u; c0 < id_dim; c0 += 128u) {
                float4 qv = make_float4(qh[c0 + 0u], qh[c0 + 1u], qh[c0 + 2u], qh[c0 + 3u]);
                if (v0) {
                    float4 kv = ds41_dequant_mxfp4_quad(r0, c0);
                    p0 += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
                if (v1) {
                    float4 kv = ds41_dequant_mxfp4_quad(r1, c0);
                    p1 += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
                if (v2) {
                    float4 kv = ds41_dequant_mxfp4_quad(r2, c0);
                    p2 += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
                if (v3) {
                    float4 kv = ds41_dequant_mxfp4_quad(r3, c0);
                    p3 += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
            }
            float w = s_iw[h];
            sc0 += w * fmaxf(warp_reduce_sum(p0), 0.0f);
            sc1 += w * fmaxf(warp_reduce_sum(p1), 0.0f);
            sc2 += w * fmaxf(warp_reduce_sum(p2), 0.0f);
            sc3 += w * fmaxf(warp_reduce_sum(p3), 0.0f);
        }
    }

    if (lane == 0u) {
        float neg_inf = __int_as_float(0xff800000);
        float* row_out = scores_out + (u64)q * (u64)gcap;
        if (k_base + 0u < gcap) row_out[k_base + 0u] = v0 ? sc0 : neg_inf;
        if (k_base + 1u < gcap) row_out[k_base + 1u] = v1 ? sc1 : neg_inf;
        if (k_base + 2u < gcap) row_out[k_base + 2u] = v2 ? sc2 : neg_inf;
        if (k_base + 3u < gcap) row_out[k_base + 3u] = v3 ? sc3 : neg_inf;
    }
}

template <u32 N>
__device__ __forceinline__ void ds41_bitonic_sort_u64_asc(u64* s_buf) {
    u32 tid = threadIdx.x;
    for (u32 k = 2u; k <= N; k <<= 1) {
        for (u32 j = (k >> 1); j > 0u; j >>= 1) {
            for (u32 pair = tid; pair < (N >> 1); pair += 256u) {
                u32 i = ((pair / j) * (2u * j)) + (pair & (j - 1u));
                u32 ixj = i ^ j;
                bool asc = (i & k) == 0u;
                u64 a = s_buf[i];
                u64 b = s_buf[ixj];
                if ((a > b) == asc) {
                    s_buf[i] = b;
                    s_buf[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

template <u32 N>
__device__ __forceinline__ void ds41_bitonic_sort_u32_asc(u32* s_idx) {
    u32 tid = threadIdx.x;
    for (u32 k = 2u; k <= N; k <<= 1) {
        for (u32 j = (k >> 1); j > 0u; j >>= 1) {
            for (u32 pair = tid; pair < (N >> 1); pair += 256u) {
                u32 i = ((pair / j) * (2u * j)) + (pair & (j - 1u));
                u32 ixj = i ^ j;
                bool asc = (i & k) == 0u;
                u32 a = s_idx[i];
                u32 b = s_idx[ixj];
                if ((a > b) == asc) {
                    s_idx[i] = b;
                    s_idx[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_cand_block_select(
    const float* __restrict__ scores,
    const i32* __restrict__ nvis,
    i32* __restrict__ cand_blocks_out,
    u32 q_count,
    u32 gcap,
    u32 cbs,
    u32 cb,
    u32 sort_ascending
) {
    __shared__ u64 s_buf[4096];

    u32 q = blockIdx.x;
    if (q >= q_count || gcap == 0u || cbs == 0u || cb == 0u || cb > 2048u) {
        return;
    }
    u32 nblk = (gcap + cbs - 1u) / cbs;
    u32 ncb = cb < nblk ? cb : nblk;
    u32 tid = threadIdx.x;

    for (u32 i = tid; i < 4096u; i += 256u) {
        s_buf[i] = ~0ull;
    }
    __syncthreads();

    i32 nvis_q = (nvis != nullptr) ? nvis[q] : (i32)gcap;
    i32 pinned_blk = (nvis_q > 0) ? ((nvis_q - 1) / (i32)cbs) : -1;
    const float* sc_row = scores + (u64)q * (u64)gcap;

    for (u32 b0 = 0u; b0 < nblk; b0 += 2048u) {
        u64 thresh = (b0 >= 2048u) ? s_buf[ncb - 1u] : ~0ull;
        u32 any_better = 0u;
        for (u32 off = tid; off < 2048u; off += 256u) {
            u32 blk = b0 + off;
            u64 key = ~0ull;
            if (blk < nblk) {
                u32 k0 = blk * cbs;
                u32 k1 = k0 + cbs;
                if (k1 > gcap) {
                    k1 = gcap;
                }
                float mx = sc_row[k0];
                for (u32 k = k0 + 1u; k < k1; ++k) {
                    mx = fmaxf(mx, sc_row[k]);
                }
                if ((i32)blk == pinned_blk) {
                    mx += 1.0e30f;
                }
                key = ((u64)ds41_ord_desc_f32(mx) << 32) | (u64)blk;
            }
            s_buf[2048u + off] = key;
            if (key < thresh) {
                any_better = 1u;
            }
        }
        if (__syncthreads_or((int)any_better)) {
            ds41_bitonic_sort_u64_asc<4096u>(s_buf);
        } else {
            __syncthreads();
        }
    }

    if (sort_ascending != 0u) {
        u32* s_idx = (u32*)(s_buf + 2048u);
        for (u32 i = tid; i < 2048u; i += 256u) {
            s_idx[i] = (i < ncb) ? (u32)(s_buf[i] & 0xffffffffull) : 0xffffffffu;
        }
        __syncthreads();
        ds41_bitonic_sort_u32_asc<2048u>(s_idx);
        for (u32 i = tid; i < ncb; i += 256u) {
            cand_blocks_out[(u64)q * (u64)ncb + (u64)i] = (i32)s_idx[i];
        }
    } else {
        for (u32 i = tid; i < ncb; i += 256u) {
            cand_blocks_out[(u64)q * (u64)ncb + (u64)i] = (i32)(s_buf[i] & 0xffffffffull);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_indexer_topk_sorted(
    const float* __restrict__ scores,
    const i32* __restrict__ nvis,
    i32* __restrict__ sel_out,
    float* __restrict__ selm_out,
    u32 q_count,
    u32 gcap,
    u32 top_k
) {
    __shared__ u64 s_buf[2048];

    u32 q = blockIdx.x;
    if (q >= q_count || gcap == 0u || top_k == 0u || top_k > 1024u) {
        return;
    }
    u32 k_pick = top_k < gcap ? top_k : gcap;
    u32 tid = threadIdx.x;

    for (u32 i = tid; i < 2048u; i += 256u) {
        s_buf[i] = ~0ull;
    }
    __syncthreads();

    const float* sc_row = scores + (u64)q * (u64)gcap;
    for (u32 k0 = 0u; k0 < gcap; k0 += 1024u) {
        u64 thresh = (k0 >= 1024u) ? s_buf[k_pick - 1u] : ~0ull;
        u32 any_better = 0u;
        for (u32 off = tid; off < 1024u; off += 256u) {
            u32 idx = k0 + off;
            u64 key = ~0ull;
            if (idx < gcap) {
                key = ((u64)ds41_ord_desc_f32(sc_row[idx]) << 32) | (u64)idx;
            }
            s_buf[1024u + off] = key;
            if (key < thresh) {
                any_better = 1u;
            }
        }
        if (__syncthreads_or((int)any_better)) {
            ds41_bitonic_sort_u64_asc<2048u>(s_buf);
        } else {
            __syncthreads();
        }
    }

    u32* s_idx = (u32*)(s_buf + 1024u);
    for (u32 i = tid; i < 1024u; i += 256u) {
        s_idx[i] = (i < k_pick) ? (u32)(s_buf[i] & 0xffffffffull) : 0xffffffffu;
    }
    __syncthreads();
    ds41_bitonic_sort_u32_asc<1024u>(s_idx);

    i32 nvis_q = (nvis != nullptr) ? nvis[q] : (i32)gcap;
    float neg_inf = __int_as_float(0xff800000);
    for (u32 i = tid; i < k_pick; i += 256u) {
        i32 picked = (i32)s_idx[i];
        sel_out[(u64)q * (u64)k_pick + (u64)i] = picked;
        if (selm_out != nullptr) {
            selm_out[(u64)q * (u64)k_pick + (u64)i] = (picked >= 0 && picked < nvis_q) ? 0.0f : neg_inf;
        }
    }
}

extern "C" __global__ void ds41_csa_flash_attn_d512_f32(
    const float* __restrict__ q,
    const float* __restrict__ swa_kv,
    const i32* __restrict__ swa_indices,
    u32 swa_cap,
    u32 swa_len,
    const float* __restrict__ comp_kv,
    const i32* __restrict__ comp_indices,
    u32 comp_cap,
    u32 comp_topk,
    const float* __restrict__ attn_sinks,
    float* __restrict__ out,
    u32 num_tokens,
    u32 n_head,
    float scale
) {
    __shared__ __align__(16) float s_kv[8][512];
    __shared__ u32 s_valid[8];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 tok = blockIdx.y;
    if (tok >= num_tokens) {
        return;
    }
    u32 h = blockIdx.x * 8u + warp;
    bool active_head = h < n_head;

    float q_reg[16];
    float o_reg[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        o_reg[i] = 0.0f;
    }
    float m_acc = 0.0f;
    float l_acc = 1.0f;
    if (active_head) {
        const float* q_h = q + ((u64)tok * (u64)n_head + (u64)h) * 512ull;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_reg[i] = q_h[lane + 32u * (u32)i] * scale;
        }
        m_acc = (attn_sinks != nullptr) ? attn_sinks[h] : DS41_NEG_INF;
        l_acc = (attn_sinks != nullptr) ? 1.0f : 0.0f;
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_reg[i] = 0.0f;
        }
    }

    u32 total_keys = swa_len + comp_topk;
    for (u32 k0 = 0u; k0 < total_keys; k0 += 8u) {
#pragma unroll
        for (u32 slot = 0u; slot < 8u; ++slot) {
            u32 k_idx = k0 + slot;
            const float* src_row = nullptr;
            if (k_idx < swa_len) {
                i32 ridx = (swa_indices != nullptr)
                    ? swa_indices[(u64)tok * (u64)swa_len + (u64)k_idx]
                    : (i32)k_idx;
                if (ridx >= 0 && (u32)ridx < swa_cap && swa_kv != nullptr) {
                    src_row = swa_kv + (u64)(u32)ridx * 512ull;
                }
            } else if (k_idx < total_keys) {
                u32 c_idx = k_idx - swa_len;
                i32 ridx = (comp_indices != nullptr)
                    ? comp_indices[(u64)tok * (u64)comp_topk + (u64)c_idx]
                    : -1;
                if (ridx >= 0 && (u32)ridx < comp_cap && comp_kv != nullptr) {
                    src_row = comp_kv + (u64)(u32)ridx * 512ull;
                }
            }
            if (src_row != nullptr) {
                s_kv[slot][tid] = src_row[tid];
                s_kv[slot][tid + 256u] = src_row[tid + 256u];
            } else {
                s_kv[slot][tid] = 0.0f;
                s_kv[slot][tid + 256u] = 0.0f;
            }
            if (tid == 0u) {
                s_valid[slot] = (src_row != nullptr) ? 1u : 0u;
            }
        }
        __syncthreads();

        if (active_head) {
#pragma unroll
            for (u32 slot = 0u; slot < 8u; ++slot) {
                if (s_valid[slot] != 0u) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        dot += q_reg[i] * s_kv[slot][lane + 32u * (u32)i];
                    }
                    float score = warp_reduce_sum(dot);
                    float m_new = fmaxf(m_acc, score);
                    float alpha = expf(m_acc - m_new);
                    float beta = expf(score - m_new);
                    l_acc = l_acc * alpha + beta;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        o_reg[i] = o_reg[i] * alpha + beta * s_kv[slot][lane + 32u * (u32)i];
                    }
                    m_acc = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (active_head) {
        float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
        float* out_h = out + ((u64)tok * (u64)n_head + (u64)h) * 512ull;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_h[lane + 32u * (u32)i] = o_reg[i] * inv_l;
        }
    }
}

__device__ __forceinline__ void ds41_apply_inv_tail64_epilogue_warp(
    float (&o_reg)[16],
    u32 lane,
    i32 q_pos,
    double inv_freq_step,
    float freq_scale,
    float corr_low,
    float corr_high,
    float ext_factor,
    float mscale
) {
    u32 even = (lane & 1u) == 0u ? 1u : 0u;
    u32 p0 = lane >> 1;
    float s0, c0;
    ds41_rope_sincos_pair(q_pos, p0, inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale, 1u, s0, c0);
    float mate14 = __shfl_xor_sync(0xffffffffu, o_reg[14], 1);
    float x0_14 = even ? o_reg[14] : mate14;
    float x1_14 = even ? mate14 : o_reg[14];
    o_reg[14] = even ? (x0_14 * c0 - x1_14 * s0) : (x0_14 * s0 + x1_14 * c0);

    u32 p1 = 16u + p0;
    float s1, c1;
    ds41_rope_sincos_pair(q_pos, p1, inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale, 1u, s1, c1);
    float mate15 = __shfl_xor_sync(0xffffffffu, o_reg[15], 1);
    float x0_15 = even ? o_reg[15] : mate15;
    float x1_15 = even ? mate15 : o_reg[15];
    o_reg[15] = even ? (x0_15 * c1 - x1_15 * s1) : (x0_15 * s1 + x1_15 * c1);
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_csa_flash_attn_d512_mixed(
    const float* __restrict__ q,
    const i32* __restrict__ q_positions,
    const u16* __restrict__ swa_ring_bf16,
    const i32* __restrict__ swa_ring_pos,
    const float* __restrict__ cur_kv_f32,
    const u8* __restrict__ comp_kv_nvfp4,
    const u32* __restrict__ block_table,
    const i32* __restrict__ comp_indices,
    const float* __restrict__ comp_mask,
    const i32* __restrict__ comp_nvis,
    const float* __restrict__ attn_sinks,
    float* __restrict__ partial_ml,
    float* __restrict__ partial_o,
    float* __restrict__ out,
    u32 q_len,
    u32 n_head,
    u32 raw_cap,
    u32 swa_window,
    u32 page_size,
    u32 comp_cap,
    u32 comp_topk,
    u32 num_splits,
    i32 pos_offset,
    i32 cur_kv_pos0,
    float scale,
    u32 apply_inv_rope,
    double inv_freq_step,
    float freq_scale,
    float corr_low,
    float corr_high,
    float ext_factor,
    float mscale,
    u32 bidir_block
) {
    __shared__ __align__(16) float s_kv[4][512];
    __shared__ u32 s_valid[4];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 tok = blockIdx.y;
    u32 split_idx = blockIdx.z;
    if (tok >= q_len || split_idx >= num_splits) {
        return;
    }

    i32 q_pos = (q_positions != nullptr) ? (q_positions[tok] + pos_offset) : ((i32)tok + pos_offset);
    i32 eff_cur_kv_pos0 = (cur_kv_pos0 == (-2147483647 - 1))
        ? ((q_positions != nullptr) ? (q_positions[0] + pos_offset) : pos_offset)
        : cur_kv_pos0;
    i32 p_lo;
    u32 swa_count;
    if (bidir_block != 0u) {
        p_lo = (eff_cur_kv_pos0 - 1) - (i32)swa_window + 1;
        if (p_lo < 0) {
            p_lo = 0;
        }
        i32 p_hi = eff_cur_kv_pos0 + (i32)q_len - 1;
        swa_count = (p_hi >= p_lo) ? (u32)(p_hi - p_lo + 1) : 0u;
    } else {
        p_lo = q_pos - (i32)swa_window + 1;
        if (p_lo < 0) {
            p_lo = 0;
        }
        swa_count = (swa_window > 0u && q_pos >= p_lo) ? (u32)(q_pos - p_lo + 1) : 0u;
    }
    u32 total_keys = swa_count + comp_topk;
    u32 keys_per_split = (total_keys + num_splits - 1u) / num_splits;
    if (keys_per_split == 0u) {
        keys_per_split = 1u;
    }
    u32 k_begin = split_idx * keys_per_split;
    u32 k_end = k_begin + keys_per_split;
    if (k_begin > total_keys) {
        k_begin = total_keys;
    }
    if (k_end > total_keys) {
        k_end = total_keys;
    }

    u32 h = blockIdx.x * 8u + warp;
    bool active_head = h < n_head;

    float q_reg[16];
    float o_reg[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        o_reg[i] = 0.0f;
    }
    float m_acc = DS41_NEG_INF;
    float l_acc = 0.0f;
    if (active_head) {
        const float* q_h = q + ((u64)tok * (u64)n_head + (u64)h) * 512ull;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_reg[i] = q_h[lane + 32u * (u32)i] * scale;
        }
        if (num_splits == 1u && attn_sinks != nullptr) {
            m_acc = attn_sinks[h];
            l_acc = 1.0f;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_reg[i] = 0.0f;
        }
    }

    u32 nv_slot = tid >> 6;
    u32 nv_in64 = tid & 63u;
    u32 nv_g16 = nv_in64 >> 1;
    u32 nv_half = nv_in64 & 1u;

    for (u32 k0 = k_begin; k0 < k_end; k0 += 4u) {
        u32 k_idx_s = k0 + nv_slot;
        bool slot_valid = false;
        bool is_nvfp4 = false;
        const float* f32_row = nullptr;
        const u16* bf16_row = nullptr;
        const u8* nvfp4_row = nullptr;

        if (k_idx_s < k_end) {
            if (k_idx_s < swa_count) {
                i32 raw_p = p_lo + (i32)k_idx_s;
                if (cur_kv_f32 != nullptr && raw_p >= eff_cur_kv_pos0 && raw_p < eff_cur_kv_pos0 + (i32)q_len) {
                    f32_row = cur_kv_f32 + (u64)(u32)(raw_p - eff_cur_kv_pos0) * 512ull;
                    slot_valid = true;
                } else if (swa_ring_bf16 != nullptr && raw_cap > 0u && swa_window > 0u && (bidir_block == 0u || raw_p < eff_cur_kv_pos0)) {
                    i32 cap_s = (i32)raw_cap;
                    i32 rslot = raw_p % cap_s;
                    if (rslot < 0) {
                        rslot += cap_s;
                    }
                    if (swa_ring_pos == nullptr || swa_ring_pos[(u32)rslot] == raw_p) {
                        bf16_row = swa_ring_bf16 + (u64)(u32)rslot * 512ull;
                        slot_valid = true;
                    }
                }
            } else {
                u32 c_idx = k_idx_s - swa_count;
                if (comp_kv_nvfp4 != nullptr && comp_indices != nullptr && c_idx < comp_topk) {
                    i32 c_row = comp_indices[(u64)tok * (u64)comp_topk + (u64)c_idx];
                    bool mask_ok = (comp_mask == nullptr)
                        || (comp_mask[(u64)tok * (u64)comp_topk + (u64)c_idx] > -1.0e30f);
                    bool nvis_ok = (comp_nvis == nullptr) || (c_row < comp_nvis[tok]);
                    if (c_row >= 0 && (comp_cap == 0u || (u32)c_row < comp_cap) && mask_ok && nvis_ok) {
                        u64 row_off = ds41_paged_row_byte_offset((u32)c_row, block_table, page_size, 288ull);
                        nvfp4_row = comp_kv_nvfp4 + row_off;
                        slot_valid = true;
                        is_nvfp4 = true;
                    }
                }
            }
        }

        if (nv_in64 == 0u) {
            s_valid[nv_slot] = slot_valid ? 1u : 0u;
        }

        u32 base_d = nv_g16 * 16u + nv_half * 8u;
        if (!slot_valid) {
            *(float4*)(&s_kv[nv_slot][base_d + 0u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(float4*)(&s_kv[nv_slot][base_d + 4u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else if (is_nvfp4) {
            const u8* blk16 = nvfp4_row + (u64)nv_g16 * 9ull;
            float sc = fp8_e4m3_to_f32(blk16[0]);
            u32 p4 = ds41_load_u32_inbounds(blk16 + 1u + nv_half * 4u);
            float e0, e1, e2, e3, e4, e5, e6, e7;
            ds41_e2m1x2_to_f32x2(p4 & 0xffu, e0, e1);
            ds41_e2m1x2_to_f32x2((p4 >> 8) & 0xffu, e2, e3);
            ds41_e2m1x2_to_f32x2((p4 >> 16) & 0xffu, e4, e5);
            ds41_e2m1x2_to_f32x2(p4 >> 24, e6, e7);
            *(float4*)(&s_kv[nv_slot][base_d + 0u]) = make_float4(sc * e0, sc * e1, sc * e2, sc * e3);
            *(float4*)(&s_kv[nv_slot][base_d + 4u]) = make_float4(sc * e4, sc * e5, sc * e6, sc * e7);
        } else if (bf16_row != nullptr) {
            if ((((u64)(bf16_row + base_d)) & 15ull) == 0ull) {
                uint4 u = __ldg((const uint4*)(bf16_row + base_d));
                *(float4*)(&s_kv[nv_slot][base_d + 0u]) = make_float4(
                    bf16_to_f32((u16)(u.x & 0xffffu)),
                    bf16_to_f32((u16)(u.x >> 16)),
                    bf16_to_f32((u16)(u.y & 0xffffu)),
                    bf16_to_f32((u16)(u.y >> 16))
                );
                *(float4*)(&s_kv[nv_slot][base_d + 4u]) = make_float4(
                    bf16_to_f32((u16)(u.z & 0xffffu)),
                    bf16_to_f32((u16)(u.z >> 16)),
                    bf16_to_f32((u16)(u.w & 0xffffu)),
                    bf16_to_f32((u16)(u.w >> 16))
                );
            } else {
#pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    s_kv[nv_slot][base_d + j] = bf16_to_f32(bf16_row[base_d + j]);
                }
            }
        } else {
            if ((((u64)(f32_row + base_d)) & 15ull) == 0ull) {
                *(float4*)(&s_kv[nv_slot][base_d + 0u]) = __ldg((const float4*)(f32_row + base_d + 0u));
                *(float4*)(&s_kv[nv_slot][base_d + 4u]) = __ldg((const float4*)(f32_row + base_d + 4u));
            } else {
#pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    s_kv[nv_slot][base_d + j] = f32_row[base_d + j];
                }
            }
        }
        __syncthreads();

        if (active_head) {
#pragma unroll
            for (u32 slot = 0u; slot < 4u; ++slot) {
                if (s_valid[slot] != 0u) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        dot += q_reg[i] * s_kv[slot][lane + 32u * (u32)i];
                    }
                    float score = warp_reduce_sum(dot);
                    float m_new = fmaxf(m_acc, score);
                    float alpha = (m_acc <= -1.0e37f) ? 0.0f : expf(m_acc - m_new);
                    float beta = expf(score - m_new);
                    l_acc = l_acc * alpha + beta;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        o_reg[i] = o_reg[i] * alpha + beta * s_kv[slot][lane + 32u * (u32)i];
                    }
                    m_acc = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (!active_head) {
        return;
    }

    if (num_splits == 1u) {
        float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_reg[i] *= inv_l;
        }
        if (apply_inv_rope != 0u) {
            ds41_apply_inv_tail64_epilogue_warp(
                o_reg, lane, q_pos, inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale
            );
        }
        float* out_h = out + ((u64)tok * (u64)n_head + (u64)h) * 512ull;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_h[lane + 32u * (u32)i] = o_reg[i];
        }
    } else {
        u64 split_slot = ((u64)tok * (u64)n_head + (u64)h) * (u64)num_splits + (u64)split_idx;
        if (lane == 0u) {
            partial_ml[split_slot * 2ull + 0ull] = m_acc;
            partial_ml[split_slot * 2ull + 1ull] = l_acc;
        }
        float* po = partial_o + split_slot * 512ull;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            po[lane + 32u * (u32)i] = o_reg[i];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_csa_flash_attn_d512_splitk_reduce(
    const float* __restrict__ partial_ml,
    const float* __restrict__ partial_o,
    const float* __restrict__ attn_sinks,
    const i32* __restrict__ q_positions,
    float* __restrict__ out,
    u32 q_len,
    u32 n_head,
    u32 num_splits,
    i32 pos_offset,
    u32 apply_inv_rope,
    double inv_freq_step,
    float freq_scale,
    float corr_low,
    float corr_high,
    float ext_factor,
    float mscale
) {
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 h = blockIdx.x * 8u + warp;
    u32 tok = blockIdx.y;
    if (tok >= q_len || h >= n_head) {
        return;
    }

    u64 base_slot = ((u64)tok * (u64)n_head + (u64)h) * (u64)num_splits;
    float m_max = (attn_sinks != nullptr) ? attn_sinks[h] : DS41_NEG_INF;
    for (u32 s = 0u; s < num_splits; ++s) {
        float ms = partial_ml[(base_slot + (u64)s) * 2ull + 0ull];
        float ls = partial_ml[(base_slot + (u64)s) * 2ull + 1ull];
        if (ls > 0.0f) {
            m_max = fmaxf(m_max, ms);
        }
    }

    float l_tot = (attn_sinks != nullptr && m_max > -1.0e37f) ? expf(attn_sinks[h] - m_max) : 0.0f;
    float o_reg[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        o_reg[i] = 0.0f;
    }

    for (u32 s = 0u; s < num_splits; ++s) {
        float ms = partial_ml[(base_slot + (u64)s) * 2ull + 0ull];
        float ls = partial_ml[(base_slot + (u64)s) * 2ull + 1ull];
        if (ls > 0.0f) {
            float w = expf(ms - m_max);
            l_tot += ls * w;
            const float* po = partial_o + (base_slot + (u64)s) * 512ull;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o_reg[i] += w * po[lane + 32u * (u32)i];
            }
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        o_reg[i] *= inv_l;
    }

    if (apply_inv_rope != 0u) {
        i32 q_pos = (q_positions != nullptr) ? (q_positions[tok] + pos_offset) : ((i32)tok + pos_offset);
        ds41_apply_inv_tail64_epilogue_warp(
            o_reg, lane, q_pos, inv_freq_step, freq_scale, corr_low, corr_high, ext_factor, mscale
        );
    }

    float* out_h = out + ((u64)tok * (u64)n_head + (u64)h) * 512ull;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out_h[lane + 32u * (u32)i] = o_reg[i];
    }
}

__device__ __forceinline__ void ds41_stage_wo_a_act_256(
    const float* __restrict__ o_in,
    u32 tok_base,
    u32 nc,
    u32 group_idx,
    u32 o_groups,
    u32 ogd,
    u32 k0,
    u32 attn_o_fp8,
    float (*s_x)[256]
) {
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    if (warp < nc) {
        const float* row = o_in + ((u64)(tok_base + warp) * (u64)o_groups + (u64)group_idx) * (u64)ogd;
#pragma unroll
        for (u32 b = 0u; b < 8u; ++b) {
            u32 col = k0 + b * 32u + lane;
            float xi = (col < ogd) ? row[col] : 0.0f;
            if (attn_o_fp8 != 0u) {
                float amax = warp_reduce_max(fabsf(xi));
                float t = __fdiv_rn(fmaxf(amax, 1e-4f), 448.0f);
                float s = ds41_fq_pow2_ceil(t);
                float v = ds41_fq_clamp(__fdiv_rn(xi, s), -448.0f, 448.0f);
                float q = ds41_fq_round_fmt(v, 3, 0.015625f);
                xi = __fmul_rn(q, s);
            }
            s_x[warp][b * 32u + lane] = xi;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void ds41_grouped_wo_a_q8_0(
    const float* __restrict__ o_in,
    const u8* __restrict__ wo_a,
    float* __restrict__ oa_out,
    u32 num_tokens,
    u32 o_groups,
    u32 ogd,
    u32 o_lora,
    u32 attn_o_fp8
) {
    __shared__ float s_x[8][256];

    u32 g = blockIdx.y;
    u32 tok_base = blockIdx.z * 8u;
    if (g >= o_groups || tok_base >= num_tokens || (ogd & 31u) != 0u) {
        return;
    }
    u32 rem = num_tokens - tok_base;
    u32 nc = rem < 8u ? rem : 8u;

    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 out_row_in_g = blockIdx.x * 8u + warp;
    bool row_valid = out_row_in_g < o_lora;

    u32 n_blocks = ogd >> 5;
    u64 w_row_bytes = (u64)n_blocks * 34ull;
    const u8* w_row = row_valid ? (wo_a + ((u64)g * (u64)o_lora + (u64)out_row_in_g) * w_row_bytes) : wo_a;
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;

    float acc[8];
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        acc[mi] = 0.0f;
    }

    for (u32 k0 = 0u; k0 < ogd; k0 += 256u) {
        ds41_stage_wo_a_act_256(o_in, tok_base, nc, g, o_groups, ogd, k0, attn_o_fp8, s_x);
        __syncthreads();

        if (row_valid) {
            u32 b0 = k0 >> 5;
#pragma unroll
            for (u32 step = 0u; step < 2u; ++step) {
                u32 b_rel = step * 4u + sub;
                u32 b = b0 + b_rel;
                i32 w_q4;
                float d;
                ds41_load_q8_0_quad_warp(w_row, b, n_blocks, lane, in_sub, 0ull, 0u, w_q4, d);
                if (b < n_blocks) {
                    u32 u4 = (u32)w_q4;
                    float w0 = d * (float)((i8)(u4 & 0xffu));
                    float w1 = d * (float)((i8)((u4 >> 8) & 0xffu));
                    float w2 = d * (float)((i8)((u4 >> 16) & 0xffu));
                    float w3 = d * (float)((i8)(u4 >> 24));
                    u32 x_off = b_rel * 32u + (in_sub << 2);
#pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        if ((u32)mi < nc) {
                            const float* xp = s_x[mi] + x_off;
                            acc[mi] += w0 * xp[0] + w1 * xp[1] + w2 * xp[2] + w3 * xp[3];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if ((u32)mi < nc) {
                float sum = warp_reduce_sum(acc[mi]);
                if (lane == 0u) {
                    oa_out[((u64)(tok_base + (u32)mi) * (u64)o_groups + (u64)g) * (u64)o_lora + (u64)out_row_in_g] = sum;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void ds41_grouped_wo_a_q6_k(
    const float* __restrict__ o_in,
    const u8* __restrict__ wo_a,
    float* __restrict__ oa_out,
    u32 num_tokens,
    u32 o_groups,
    u32 ogd,
    u32 o_lora,
    u32 attn_o_fp8
) {
    __shared__ float s_x[8][256];

    u32 g = blockIdx.y;
    u32 tok_base = blockIdx.z * 8u;
    if (g >= o_groups || tok_base >= num_tokens || (ogd & 255u) != 0u) {
        return;
    }
    u32 rem = num_tokens - tok_base;
    u32 nc = rem < 8u ? rem : 8u;

    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 out_row_in_g = blockIdx.x * 8u + warp;
    bool row_valid = out_row_in_g < o_lora;

    u32 n_sb = ogd >> 8;
    u64 w_row_bytes = (u64)n_sb * 210ull;
    const u8* w_row = row_valid ? (wo_a + ((u64)g * (u64)o_lora + (u64)out_row_in_g) * w_row_bytes) : wo_a;

    float acc[8];
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        acc[mi] = 0.0f;
    }

    u32 half = lane >> 4;
    u32 sub_half = (lane >> 3) & 1u;
    u32 in_sub = lane & 7u;
    u32 l4 = in_sub << 2;
    u32 is = in_sub >> 2;
    u32 sc_idx0 = half * 8u + sub_half * 2u + is;
    u32 x_idx0 = half * 128u + sub_half * 32u + l4;
    u32 x_idx1 = x_idx0 + 64u;

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        u32 k0 = sb << 8;
        ds41_stage_wo_a_act_256(o_in, tok_base, nc, g, o_groups, ogd, k0, attn_o_fp8, s_x);
        __syncthreads();

        if (row_valid) {
            const u8* blk = w_row + (u64)sb * 210ull;
            i32 s8_0, s8_1, sc0, sc1;
            float d_w;
            ds41_load_q6_k_sb_warp(blk, lane, half, sub_half, in_sub, sc_idx0, 0ull, 0u, s8_0, s8_1, sc0, sc1, d_w);
            float dsc0 = d_w * (float)sc0;
            float dsc1 = d_w * (float)sc1;
            u32 u0 = (u32)s8_0;
            u32 u1 = (u32)s8_1;
            float a0 = dsc0 * (float)((i8)(u0 & 0xffu));
            float a1 = dsc0 * (float)((i8)((u0 >> 8) & 0xffu));
            float a2 = dsc0 * (float)((i8)((u0 >> 16) & 0xffu));
            float a3 = dsc0 * (float)((i8)(u0 >> 24));

            float b0 = dsc1 * (float)((i8)(u1 & 0xffu));
            float b1 = dsc1 * (float)((i8)((u1 >> 8) & 0xffu));
            float b2 = dsc1 * (float)((i8)((u1 >> 16) & 0xffu));
            float b3 = dsc1 * (float)((i8)(u1 >> 24));

#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if ((u32)mi < nc) {
                    const float* xp0 = s_x[mi] + x_idx0;
                    const float* xp1 = s_x[mi] + x_idx1;
                    acc[mi] += a0 * xp0[0] + a1 * xp0[1] + a2 * xp0[2] + a3 * xp0[3];
                    acc[mi] += b0 * xp1[0] + b1 * xp1[1] + b2 * xp1[2] + b3 * xp1[3];
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if ((u32)mi < nc) {
                float sum = warp_reduce_sum(acc[mi]);
                if (lane == 0u) {
                    oa_out[((u64)(tok_base + (u32)mi) * (u64)o_groups + (u64)g) * (u64)o_lora + (u64)out_row_in_g] = sum;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void ds41_grouped_wo_a_f16(
    const float* __restrict__ o_in,
    const void* __restrict__ wo_a,
    float* __restrict__ oa_out,
    u32 num_tokens,
    u32 o_groups,
    u32 ogd,
    u32 o_lora,
    u32 attn_o_fp8,
    u32 w_dtype
) {
    __shared__ float s_x[8][256];

    u32 g = blockIdx.y;
    u32 tok_base = blockIdx.z * 8u;
    if (g >= o_groups || tok_base >= num_tokens || (ogd & 31u) != 0u) {
        return;
    }
    u32 rem = num_tokens - tok_base;
    u32 nc = rem < 8u ? rem : 8u;

    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 out_row_in_g = blockIdx.x * 8u + warp;
    bool row_valid = out_row_in_g < o_lora;
    u64 row_idx = (u64)g * (u64)o_lora + (u64)out_row_in_g;

    float acc[8];
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        acc[mi] = 0.0f;
    }

    for (u32 k0 = 0u; k0 < ogd; k0 += 256u) {
        ds41_stage_wo_a_act_256(o_in, tok_base, nc, g, o_groups, ogd, k0, attn_o_fp8, s_x);
        __syncthreads();

        if (row_valid) {
            for (u32 c_rel = lane; c_rel < 256u && (k0 + c_rel) < ogd; c_rel += 32u) {
                u64 w_idx = row_idx * (u64)ogd + (u64)(k0 + c_rel);
                float wv;
                if (w_dtype == 0u) {
                    wv = ((const float*)wo_a)[w_idx];
                } else if (w_dtype == 1u) {
                    wv = bf16_to_f32(((const u16*)wo_a)[w_idx]);
                } else {
                    wv = f16_to_f32(((const u16*)wo_a)[w_idx]);
                }
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if ((u32)mi < nc) {
                        acc[mi] += wv * s_x[mi][c_rel];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if ((u32)mi < nc) {
                float sum = warp_reduce_sum(acc[mi]);
                if (lane == 0u) {
                    oa_out[((u64)(tok_base + (u32)mi) * (u64)o_groups + (u64)g) * (u64)o_lora + (u64)out_row_in_g] = sum;
                }
            }
        }
    }
}

extern "C" __global__ void ds41_rms_norm_f32(
    const float* __restrict__ x,
    const void* __restrict__ weight,
    float* __restrict__ out,
    u32 rows,
    u32 hidden_size,
    u32 w_dtype,
    float eps
) {
    __shared__ double s_warp[8];

    u32 row = blockIdx.x;
    if (row >= rows || hidden_size == 0u) {
        return;
    }
    u32 tid = threadIdx.x;
    const float* xr = x + (u64)row * (u64)hidden_size;
    float* yr = out + (u64)row * (u64)hidden_size;

    double sum_sq = 0.0;
    bool vec4_ok = ((hidden_size & 3u) == 0u) && ((((u64)xr | (u64)yr) & 15ull) == 0ull);
    if (vec4_ok) {
        u32 n4 = hidden_size >> 2;
        const float4* xr4 = (const float4*)xr;
        for (u32 i = tid; i < n4; i += 256u) {
            float4 v = __ldg(xr4 + i);
            sum_sq += (double)v.x * (double)v.x
                + (double)v.y * (double)v.y
                + (double)v.z * (double)v.z
                + (double)v.w * (double)v.w;
        }
    } else {
        for (u32 i = tid; i < hidden_size; i += 256u) {
            double v = (double)xr[i];
            sum_sq += v * v;
        }
    }
    double tot_sq = ds41_block_reduce_sum_256_f64(sum_sq, s_warp);
    float inv_rms = (float)(1.0 / sqrt(tot_sq / (double)hidden_size + (double)eps));

    if (vec4_ok && weight == nullptr) {
        u32 n4 = hidden_size >> 2;
        const float4* xr4 = (const float4*)xr;
        float4* yr4 = (float4*)yr;
        for (u32 i = tid; i < n4; i += 256u) {
            float4 v = __ldg(xr4 + i);
            yr4[i] = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
        }
    } else if (vec4_ok && weight != nullptr && w_dtype == 0u && ((((u64)weight) & 15ull) == 0ull)) {
        u32 n4 = hidden_size >> 2;
        const float4* xr4 = (const float4*)xr;
        const float4* wr4 = (const float4*)weight;
        float4* yr4 = (float4*)yr;
        for (u32 i = tid; i < n4; i += 256u) {
            float4 v = __ldg(xr4 + i);
            float4 wv = __ldg(wr4 + i);
            yr4[i] = make_float4(
                (v.x * inv_rms) * wv.x,
                (v.y * inv_rms) * wv.y,
                (v.z * inv_rms) * wv.z,
                (v.w * inv_rms) * wv.w
            );
        }
    } else {
        for (u32 i = tid; i < hidden_size; i += 256u) {
            float wv = 1.0f;
            if (weight != nullptr) {
                if (w_dtype == 0u) {
                    wv = ((const float*)weight)[i];
                } else if (w_dtype == 1u) {
                    wv = bf16_to_f32(((const u16*)weight)[i]);
                } else {
                    wv = f16_to_f32(((const u16*)weight)[i]);
                }
            }
            yr[i] = (xr[i] * inv_rms) * wv;
        }
    }
}

extern "C" __global__ void ds41_dense_lora_add_f32(
    const float* __restrict__ x,
    const float* __restrict__ lora_a,
    const float* __restrict__ lora_b,
    float* __restrict__ y,
    u32 num_tokens,
    u32 in_features,
    u32 out_features,
    u32 rank,
    float scale
) {
    __shared__ float s_hidden[64];
    __shared__ float s_warp[8];

    u32 tok = blockIdx.y;
    if (tok >= num_tokens || rank == 0u || rank > 64u || in_features == 0u || out_features == 0u) {
        return;
    }

    u32 tid = threadIdx.x;
    const float* xt = x + (u64)tok * (u64)in_features;

    for (u32 r = 0u; r < rank; ++r) {
        const float* ar = lora_a + (u64)r * (u64)in_features;
        float part = 0.0f;
        for (u32 k = tid; k < in_features; k += 256u) {
            part = fmaf(__ldg(ar + k), __ldg(xt + k), part);
        }
        float full = block_reduce_sum_256(part, s_warp);
        if (tid == 0u) {
            s_hidden[r] = full * scale;
        }
    }
    __syncthreads();

    u32 out_per_tile = (out_features + gridDim.x - 1u) / gridDim.x;
    u32 n_start = blockIdx.x * out_per_tile;
    u32 n_end = n_start + out_per_tile;
    if (n_end > out_features) {
        n_end = out_features;
    }
    float* yt = y + (u64)tok * (u64)out_features;
    if (rank == 1u) {
        float h0 = s_hidden[0];
        for (u32 n = n_start + tid; n < n_end; n += 256u) {
            yt[n] = fmaf(__ldg(lora_b + n), h0, yt[n]);
        }
    } else {
        for (u32 n = n_start + tid; n < n_end; n += 256u) {
            const float* br = lora_b + (u64)n * (u64)rank;
            float acc = 0.0f;
            for (u32 r = 0u; r < rank; ++r) {
                acc = fmaf(__ldg(br + r), s_hidden[r], acc);
            }
            yt[n] += acc;
        }
    }
}

__device__ __forceinline__ float ds41_gumbel_from_counter(u64 seed, u32 step_idx, u32 vocab_idx) {
    u64 z = seed ^ (((u64)step_idx << 32) | (u64)vocab_idx);
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    u32 r = (u32)(z >> 32);
    float u = ((float)r + 0.5f) * (1.0f / 4294967296.0f);
    u = fminf(fmaxf(u, 1.0e-7f), 1.0f - 1.0e-7f);
    return -logf(-logf(u));
}

__device__ __forceinline__ float ds41_read_markov_elem(const void* ptr, u64 row, u32 col, u32 markov_dim, u32 w_dtype) {
    if (w_dtype == 0u) {
        return ((const float*)ptr)[row * (u64)markov_dim + (u64)col];
    }
    if (w_dtype == 1u) {
        return bf16_to_f32(((const u16*)ptr)[row * (u64)markov_dim + (u64)col]);
    }
    if (w_dtype == 2u) {
        return f16_to_f32(((const u16*)ptr)[row * (u64)markov_dim + (u64)col]);
    }
    u32 n_blocks = markov_dim >> 5;
    const u8* blk = ((const u8*)ptr) + (row * (u64)n_blocks + (u64)(col >> 5)) * 34ull;
    float d = f16_to_f32(ds41_load_u16_unaligned(blk));
    i8 q = (i8)blk[2u + (col & 31u)];
    return d * (float)q;
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_dspark_markov_conf_step(
    const float* __restrict__ logits,
    const float* __restrict__ hn,
    const void* __restrict__ markov_w1,
    const void* __restrict__ markov_w2,
    const float* __restrict__ conf_proj,
    const i32* __restrict__ prev_tok_ptr,
    const float* __restrict__ gumbel_noise,
    float* __restrict__ adjusted_logits_out,
    u64* __restrict__ partial_best_scratch,
    u32* __restrict__ retire_cnt_scratch,
    i32* __restrict__ next_tok_out,
    float* __restrict__ conf_out,
    u32 vocab_size,
    u32 hidden_size,
    u32 markov_dim,
    u32 w1_dtype,
    u32 w2_dtype,
    i32 prev_tok_fallback,
    float temperature,
    u64 rng_seed,
    u32 step_idx,
    float conf_bias,
    u32 apply_sigmoid
) {
    __shared__ __align__(16) float s_e[512];
    __shared__ float s_warp[8];
    __shared__ u64 s_best[8];

    if (vocab_size == 0u || markov_dim == 0u || markov_dim > 512u || (markov_dim & 31u) != 0u) {
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;

    i32 ptok = (prev_tok_ptr != nullptr) ? *prev_tok_ptr : prev_tok_fallback;
    if (ptok < 0 || (u32)ptok >= vocab_size) {
        ptok = 0;
    }

    for (u32 i = tid; i < markov_dim; i += 256u) {
        s_e[i] = ds41_read_markov_elem(markov_w1, (u64)(u32)ptok, i, markov_dim, w1_dtype);
    }
    __syncthreads();

    if (blockIdx.x == 0u && conf_out != nullptr && conf_proj != nullptr && hn != nullptr) {
        float part_c = 0.0f;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            part_c = fmaf(conf_proj[d], hn[d], part_c);
        }
        for (u32 m = tid; m < markov_dim; m += 256u) {
            part_c = fmaf(conf_proj[hidden_size + m], s_e[m], part_c);
        }
        float c_val = block_reduce_sum_256(part_c, s_warp) + conf_bias;
        if (tid == 0u) {
            conf_out[0] = (apply_sigmoid != 0u) ? (1.0f / (1.0f + expf(-c_val))) : c_val;
        }
    }

    u64 local_best = ~0ull;
    u32 total_warps = gridDim.x * 8u;
    u32 global_warp = blockIdx.x * 8u + warp;
    bool sampled = temperature > 0.0f;
    float inv_temp = sampled ? (1.0f / temperature) : 1.0f;
    u32 n_q8_blocks = markov_dim >> 5;

    for (u32 v = global_warp; v < vocab_size; v += total_warps) {
        float dot_part = 0.0f;
        if (w2_dtype == 3u) {
            const u8* row_q8 = ((const u8*)markov_w2) + (u64)v * (u64)n_q8_blocks * 34ull;
            u32 sub = lane >> 3;
            u32 in_sub = lane & 7u;
            for (u32 b0 = 0u; b0 < n_q8_blocks; b0 += 4u) {
                u32 b = b0 + sub;
                i32 w_q4;
                float d;
                ds41_load_q8_0_quad_warp(row_q8, b, n_q8_blocks, lane, in_sub, 0ull, 0u, w_q4, d);
                if (b < n_q8_blocks) {
                    u32 u4 = (u32)w_q4;
                    float4 ev = *(const float4*)(s_e + b * 32u + (in_sub << 2));
                    dot_part = fmaf(
                        d,
                        (float)((i8)(u4 & 0xffu)) * ev.x
                            + (float)((i8)((u4 >> 8) & 0xffu)) * ev.y
                            + (float)((i8)((u4 >> 16) & 0xffu)) * ev.z
                            + (float)((i8)(u4 >> 24)) * ev.w,
                        dot_part
                    );
                }
            }
        } else {
            for (u32 c = lane; c < markov_dim; c += 32u) {
                float wv = ds41_read_markov_elem(markov_w2, (u64)v, c, markov_dim, w2_dtype);
                dot_part = fmaf(wv, s_e[c], dot_part);
            }
        }
        float bias_v = warp_reduce_sum(dot_part);
        if (lane == 0u) {
            float li = logits[v] + bias_v;
            if (adjusted_logits_out != nullptr) {
                adjusted_logits_out[v] = li;
            }
            float score = li;
            if (sampled) {
                float gum = (gumbel_noise != nullptr)
                    ? gumbel_noise[v]
                    : ds41_gumbel_from_counter(rng_seed, step_idx, v);
                score = li * inv_temp + gum;
            }
            u64 key = ((u64)ds41_ord_desc_f32(score) << 32) | (u64)v;
            if (key < local_best) {
                local_best = key;
            }
        }
    }

    if (lane == 0u) {
        s_best[warp] = local_best;
    }
    __syncthreads();

    if (tid == 0u) {
        u64 cta_best = ~0ull;
        for (u32 w = 0u; w < 8u; ++w) {
            if (s_best[w] < cta_best) {
                cta_best = s_best[w];
            }
        }
        if (gridDim.x == 1u || partial_best_scratch == nullptr || retire_cnt_scratch == nullptr) {
            if (blockIdx.x == 0u && next_tok_out != nullptr) {
                next_tok_out[0] = (cta_best == ~0ull) ? 0 : (i32)(cta_best & 0xffffffffull);
            }
        } else {
            partial_best_scratch[blockIdx.x] = cta_best;
            __threadfence();
            u32 prev_done = atomicAdd(retire_cnt_scratch, 1u);
            if (prev_done + 1u == gridDim.x) {
                __threadfence();
                u64 win = ~0ull;
                for (u32 b = 0u; b < gridDim.x; ++b) {
                    u64 cand = partial_best_scratch[b];
                    if (cand < win) {
                        win = cand;
                    }
                }
                if (next_tok_out != nullptr) {
                    next_tok_out[0] = (win == ~0ull) ? 0 : (i32)(win & 0xffffffffull);
                }
                *retire_cnt_scratch = 0u;
                __threadfence();
            }
        }
    }
}

extern "C" __global__ void ds41_router_sqrt_softplus_topk_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ vl_bias,
    const u8* __restrict__ is_img,
    const float* __restrict__ route_bias,
    i32* __restrict__ top_ids,
    float* __restrict__ top_weights,
    u32 num_tokens,
    u32 num_experts,
    u32 top_k,
    u32 norm_topk,
    float weights_scale
) {
    __shared__ u64 s_keys[1024];
    __shared__ float s_scores[1024];

    u32 tok = blockIdx.x;
    if (tok >= num_tokens || num_experts == 0u || num_experts > 1024u || top_k == 0u || top_k > 32u) {
        return;
    }
    bool img_row = (vl_bias != nullptr) && (is_img != nullptr) && (is_img[tok] != 0u);
    const float* row = logits + (u64)tok * (u64)num_experts;

    for (u32 e = threadIdx.x; e < num_experts; e += blockDim.x) {
        float xv = row[e];
        float sp = (xv > 20.0f) ? xv : log1pf(expf(xv));
        float sc = sqrtf(sp);
        float b = img_row ? vl_bias[e] : ((bias != nullptr) ? bias[e] : 0.0f);
        if (route_bias != nullptr) {
            b += route_bias[e];
        }
        float sel = sc + b;
        u32 ord = ds41_ord_desc_f32(sel);
        s_keys[e] = ((u64)ord << 32) | (u64)e;
        s_scores[e] = sc;
    }
    __syncthreads();

    if (threadIdx.x >= 32u) {
        return;
    }
    u32 lane = threadIdx.x;
    i32* ids_row = top_ids + (u64)tok * (u64)top_k;
    float w_pick = 0.0f;

    for (u32 j = 0u; j < top_k; ++j) {
        u64 best = ~0ull;
        for (u32 c = lane; c < num_experts; c += 32u) {
            u64 kv = s_keys[c];
            if (kv < best) {
                best = kv;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            u64 other = __shfl_xor_sync(0xffffffffu, best, off);
            if (other < best) {
                best = other;
            }
        }
        u32 win = (u32)(best & 0xffffffffull);
        if (lane == j) {
            w_pick = s_scores[win];
        }
        if (lane == 0u) {
            ids_row[j] = (i32)win;
            s_keys[win] = ~0ull;
        }
        __syncwarp(0xffffffffu);
    }

    if (top_weights != nullptr) {
        float q = w_pick;
        if (norm_topk != 0u) {
            float sum = warp_reduce_sum(w_pick);
            q = w_pick / (sum + 1e-20f);
        }
        if (lane < top_k) {
            top_weights[(u64)tok * (u64)top_k + (u64)lane] = q * weights_scale;
        }
    }
}

extern "C" __global__ void ds41_engram_gate_add_f32(
    float* __restrict__ x_state,
    const float* __restrict__ engram_kv,
    const float* __restrict__ wqk,
    const u8* __restrict__ is_img,
    float* __restrict__ gates_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count,
    float rms_eps
) {
    __shared__ float s_w0[8];
    __shared__ float s_w1[8];
    __shared__ float s_w2[8];

    u32 h = blockIdx.x;
    u32 tok = blockIdx.y;
    if (h >= hc_count || tok >= num_tokens || hidden_size == 0u) {
        return;
    }

    float* x_vec = x_state + ((u64)tok * (u64)hc_count + (u64)h) * (u64)hidden_size;
    u64 kv_stride = (u64)(hc_count + 1u) * (u64)hidden_size;
    const float* k_vec = engram_kv + (u64)tok * kv_stride + (u64)h * (u64)hidden_size;
    const float* v_vec = engram_kv + (u64)tok * kv_stride + (u64)hc_count * (u64)hidden_size;
    const float* w_vec = wqk + (u64)h * (u64)hidden_size;

    if (is_img != nullptr && is_img[tok] != 0u) {
        if (gates_out != nullptr && threadIdx.x == 0u) {
            gates_out[(u64)tok * (u64)hc_count + (u64)h] = 0.0f;
        }
        return;
    }

    float sum_x2 = 0.0f;
    float sum_k2 = 0.0f;
    for (u32 d = threadIdx.x; d < hidden_size; d += 256u) {
        float xv = x_vec[d];
        float kv = k_vec[d];
        sum_x2 += xv * xv;
        sum_k2 += kv * kv;
    }
    float tot_x2 = block_reduce_sum_256(sum_x2, s_w0);
    float tot_k2 = block_reduce_sum_256(sum_k2, s_w1);
    float inv_d = 1.0f / (float)hidden_size;
    float inv_rms_x = rsqrtf(tot_x2 * inv_d + rms_eps);
    float inv_rms_k = rsqrtf(tot_k2 * inv_d + rms_eps);

    float part_dot = 0.0f;
    for (u32 d = threadIdx.x; d < hidden_size; d += 256u) {
        float hn = x_vec[d] * inv_rms_x;
        float kn = k_vec[d] * inv_rms_k;
        part_dot += hn * kn * w_vec[d];
    }
    float dot = block_reduce_sum_256(part_dot, s_w2) * rsqrtf((float)hidden_size);
    float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    float gate = 1.0f / (1.0f + expf(-(sgn * mag)));

    if (gates_out != nullptr && threadIdx.x == 0u) {
        gates_out[(u64)tok * (u64)hc_count + (u64)h] = gate;
    }

    for (u32 d = threadIdx.x; d < hidden_size; d += 256u) {
        x_vec[d] += gate * v_vec[d];
    }
}

extern "C" __global__ void ds41_vision_2d_rope_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    u32 h_patches,
    u32 w_patches,
    u32 n_heads,
    u32 head_dim,
    u32 src_row_stride,
    u32 dst_row_stride,
    float rope_theta
) {
    u32 n_patches = h_patches * w_patches;
    u32 patch = blockIdx.y;
    if (patch >= n_patches || head_dim == 0u || (head_dim & 3u) != 0u) {
        return;
    }
    u32 half = head_dim >> 1;
    u32 nf = head_dim >> 2;
    u32 row = patch / w_patches;
    u32 col = patch % w_patches;

    u32 total_pairs = n_heads * half;
    const float* src_p = src + (u64)patch * (u64)src_row_stride;
    float* dst_p = dst + (u64)patch * (u64)dst_row_stride;

    for (u32 idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_pairs; idx += gridDim.x * blockDim.x) {
        u32 h = idx / half;
        u32 d = idx % half;
        u32 base = h * head_dim;
        float x1 = src_p[base + d];
        float x2 = src_p[base + d + half];
        if (bias != nullptr) {
            x1 += bias[base + d];
            x2 += bias[base + d + half];
        }
        u32 freq_idx = d % nf;
        float inv_freq = powf(rope_theta, -((float)(2u * freq_idx)) / (float)half);
        float coord = (d < nf) ? (float)row : (float)col;
        float sn;
        float cs;
        __sincosf(coord * inv_freq, &sn, &cs);
        dst_p[base + d] = x1 * cs - x2 * sn;
        dst_p[base + d + half] = x2 * cs + x1 * sn;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ds41_vision_flash_attn_hd64_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    u32 n_patches,
    u32 n_heads,
    u32 q_row_stride,
    u32 k_row_stride,
    u32 v_row_stride,
    u32 out_row_stride,
    float scale
) {
    __shared__ __align__(16) float s_k[32][64];
    __shared__ __align__(16) float s_v[32][64];

    u32 h = blockIdx.y;
    if (h >= n_heads || n_patches == 0u) {
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 q_local = tid >> 2;
    u32 sub = tid & 3u;
    u32 base_lane = lane & 28u;
    u32 q_idx = blockIdx.x * 64u + q_local;
    bool active_q = q_idx < n_patches;
    bool warp_active = (blockIdx.x * 64u + warp * 8u) < n_patches;

    float q_reg[16];
    float o_reg[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_reg[i] = 0.0f;
        o_reg[i] = 0.0f;
    }
    if (active_q) {
        const float* q_ptr = q + (u64)q_idx * (u64)q_row_stride + (u64)h * 64ull;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            u32 c0 = (u32)g * 16u + sub * 4u;
            q_reg[g * 4 + 0] = q_ptr[c0 + 0u] * scale;
            q_reg[g * 4 + 1] = q_ptr[c0 + 1u] * scale;
            q_reg[g * 4 + 2] = q_ptr[c0 + 2u] * scale;
            q_reg[g * 4 + 3] = q_ptr[c0 + 3u] * scale;
        }
    }

    float m_acc = DS41_NEG_INF;
    float l_acc = 0.0f;

    for (u32 kv0 = 0u; kv0 < n_patches; kv0 += 32u) {
        u32 tile_len = (n_patches - kv0) < 32u ? (n_patches - kv0) : 32u;
        for (u32 idx = tid; idx < 32u * 64u; idx += 256u) {
            u32 r = idx >> 6;
            u32 c = idx & 63u;
            if (r < tile_len) {
                s_k[r][c] = k[(u64)(kv0 + r) * (u64)k_row_stride + (u64)h * 64ull + (u64)c];
                s_v[r][c] = v[(u64)(kv0 + r) * (u64)v_row_stride + (u64)h * 64ull + (u64)c];
            } else {
                s_k[r][c] = 0.0f;
                s_v[r][c] = 0.0f;
            }
        }
        __syncthreads();

        if (warp_active) {
            u32 r = 0u;
            for (; r + 4u <= tile_len; r += 4u) {
                float d0 = 0.0f;
                float d1 = 0.0f;
                float d2 = 0.0f;
                float d3 = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    u32 c0 = (u32)g * 16u + sub * 4u;
                    float4 k0 = *(const float4*)(&s_k[r + 0u][c0]);
                    float4 k1 = *(const float4*)(&s_k[r + 1u][c0]);
                    float4 k2 = *(const float4*)(&s_k[r + 2u][c0]);
                    float4 k3 = *(const float4*)(&s_k[r + 3u][c0]);
                    float qx = q_reg[g * 4 + 0];
                    float qy = q_reg[g * 4 + 1];
                    float qz = q_reg[g * 4 + 2];
                    float qw = q_reg[g * 4 + 3];
                    d0 = fmaf(qx, k0.x, fmaf(qy, k0.y, fmaf(qz, k0.z, fmaf(qw, k0.w, d0))));
                    d1 = fmaf(qx, k1.x, fmaf(qy, k1.y, fmaf(qz, k1.z, fmaf(qw, k1.w, d1))));
                    d2 = fmaf(qx, k2.x, fmaf(qy, k2.y, fmaf(qz, k2.z, fmaf(qw, k2.w, d2))));
                    d3 = fmaf(qx, k3.x, fmaf(qy, k3.y, fmaf(qz, k3.z, fmaf(qw, k3.w, d3))));
                }
                d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
                d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
                d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
                d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
                d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
                d3 += __shfl_xor_sync(0xffffffffu, d3, 2);
                d3 += __shfl_xor_sync(0xffffffffu, d3, 1);

                float tmax = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
                float m_new = fmaxf(m_acc, tmax);
                float alpha = (m_acc <= -1.0e37f) ? 0.0f : ((m_acc == m_new) ? 1.0f : expf(m_acc - m_new));
                float my_s = (sub < 2u) ? ((sub == 0u) ? d0 : d1) : ((sub == 2u) ? d2 : d3);
                float my_b = expf(my_s - m_new);
                float b0 = __shfl_sync(0xffffffffu, my_b, base_lane);
                float b1 = __shfl_sync(0xffffffffu, my_b, base_lane + 1u);
                float b2 = __shfl_sync(0xffffffffu, my_b, base_lane + 2u);
                float b3 = __shfl_sync(0xffffffffu, my_b, base_lane + 3u);

                l_acc = l_acc * alpha + (b0 + b1 + b2 + b3);
                m_acc = m_new;

                if (alpha != 1.0f) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        o_reg[i] *= alpha;
                    }
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    u32 c0 = (u32)g * 16u + sub * 4u;
                    float4 v0 = *(const float4*)(&s_v[r + 0u][c0]);
                    float4 v1 = *(const float4*)(&s_v[r + 1u][c0]);
                    float4 v2 = *(const float4*)(&s_v[r + 2u][c0]);
                    float4 v3 = *(const float4*)(&s_v[r + 3u][c0]);
                    o_reg[g * 4 + 0] = fmaf(b0, v0.x, fmaf(b1, v1.x, fmaf(b2, v2.x, fmaf(b3, v3.x, o_reg[g * 4 + 0]))));
                    o_reg[g * 4 + 1] = fmaf(b0, v0.y, fmaf(b1, v1.y, fmaf(b2, v2.y, fmaf(b3, v3.y, o_reg[g * 4 + 1]))));
                    o_reg[g * 4 + 2] = fmaf(b0, v0.z, fmaf(b1, v1.z, fmaf(b2, v2.z, fmaf(b3, v3.z, o_reg[g * 4 + 2]))));
                    o_reg[g * 4 + 3] = fmaf(b0, v0.w, fmaf(b1, v1.w, fmaf(b2, v2.w, fmaf(b3, v3.w, o_reg[g * 4 + 3]))));
                }
            }
            for (; r < tile_len; ++r) {
                float d0 = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    u32 c0 = (u32)g * 16u + sub * 4u;
                    float4 k0 = *(const float4*)(&s_k[r][c0]);
                    d0 = fmaf(
                        q_reg[g * 4 + 0],
                        k0.x,
                        fmaf(
                            q_reg[g * 4 + 1],
                            k0.y,
                            fmaf(q_reg[g * 4 + 2], k0.z, fmaf(q_reg[g * 4 + 3], k0.w, d0))
                        )
                    );
                }
                d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
                d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
                float m_new = fmaxf(m_acc, d0);
                float alpha = (m_acc <= -1.0e37f) ? 0.0f : ((m_acc == m_new) ? 1.0f : expf(m_acc - m_new));
                float beta = expf(d0 - m_new);
                l_acc = l_acc * alpha + beta;
                m_acc = m_new;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    u32 c0 = (u32)g * 16u + sub * 4u;
                    float4 v0 = *(const float4*)(&s_v[r][c0]);
                    o_reg[g * 4 + 0] = fmaf(beta, v0.x, o_reg[g * 4 + 0] * alpha);
                    o_reg[g * 4 + 1] = fmaf(beta, v0.y, o_reg[g * 4 + 1] * alpha);
                    o_reg[g * 4 + 2] = fmaf(beta, v0.z, o_reg[g * 4 + 2] * alpha);
                    o_reg[g * 4 + 3] = fmaf(beta, v0.w, o_reg[g * 4 + 3] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (active_q) {
        float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
        float* out_ptr = out + (u64)q_idx * (u64)out_row_stride + (u64)h * 64ull;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            u32 c0 = (u32)g * 16u + sub * 4u;
            out_ptr[c0 + 0u] = o_reg[g * 4 + 0] * inv_l;
            out_ptr[c0 + 1u] = o_reg[g * 4 + 1] * inv_l;
            out_ptr[c0 + 2u] = o_reg[g * 4 + 2] * inv_l;
            out_ptr[c0 + 3u] = o_reg[g * 4 + 3] * inv_l;
        }
    }
}

extern "C" __global__ void ds41_vision_downsample_concat_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    u32 h_patches,
    u32 w_patches,
    u32 channels,
    u32 scale_factor
) {
    if (h_patches == 0u || w_patches == 0u || channels == 0u || scale_factor == 0u) {
        return;
    }
    u32 out_w = (w_patches + scale_factor - 1u) / scale_factor;
    u32 out_h = (h_patches + scale_factor - 1u) / scale_factor;
    u32 n_out = out_h * out_w;
    u32 out_row = blockIdx.y;
    if (out_row >= n_out) {
        return;
    }

    u32 bi = out_row / out_w;
    u32 bj = out_row % out_w;
    u32 mm = scale_factor * scale_factor;
    u32 out_dim = channels * mm;

    for (u32 f = blockIdx.x * blockDim.x + threadIdx.x; f < out_dim; f += gridDim.x * blockDim.x) {
        u32 c = f / mm;
        u32 k = f % mm;
        u32 py = bi * scale_factor + (k / scale_factor);
        u32 px = bj * scale_factor + (k % scale_factor);
        float val = (py < h_patches && px < w_patches)
            ? src[((u64)py * (u64)w_patches + (u64)px) * (u64)channels + (u64)c]
            : 0.0f;
        dst[(u64)out_row * (u64)out_dim + (u64)f] = val;
    }
}

extern "C" __global__ void ds41_vision_layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    u32 rows,
    u32 hidden_size,
    float eps,
    u32 subtract_mean
) {
    __shared__ double s_warp[8];

    u32 row = blockIdx.x;
    if (row >= rows || hidden_size == 0u) {
        return;
    }
    u32 tid = threadIdx.x;
    const float* xr = x + (u64)row * (u64)hidden_size;
    float* yr = out + (u64)row * (u64)hidden_size;

    double mean = 0.0;
    if (subtract_mean != 0u) {
        double sum_v = 0.0;
        for (u32 i = tid; i < hidden_size; i += 256u) {
            sum_v += (double)xr[i];
        }
        mean = ds41_block_reduce_sum_256_f64(sum_v, s_warp) / (double)hidden_size;
    }

    double sum_sq = 0.0;
    for (u32 i = tid; i < hidden_size; i += 256u) {
        double d = (double)xr[i] - mean;
        sum_sq += d * d;
    }
    double var = ds41_block_reduce_sum_256_f64(sum_sq, s_warp) / (double)hidden_size;
    float inv_std = (float)(1.0 / sqrt(var + (double)eps));
    float mean_f = (float)mean;

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float w = (weight != nullptr) ? weight[i] : 1.0f;
        float b = (bias != nullptr) ? bias[i] : 0.0f;
        yr[i] = ((xr[i] - mean_f) * inv_std) * w + b;
    }
}

extern "C" __global__ void ds41_add_bias_rows_f32(
    float* __restrict__ mat,
    const float* __restrict__ bias,
    u32 rows,
    u32 cols
) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) {
        return;
    }
    float b = bias[c];
    for (u32 r = blockIdx.y; r < rows; r += gridDim.y) {
        mat[(u64)r * (u64)cols + (u64)c] += b;
    }
}

extern "C" __global__ void ds41_add_inplace_f32(
    float* dst,
    const float* delta,
    u32 n
) {
    u64 i = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (i < (u64)n) {
        dst[i] += delta[i];
    }
}

extern "C" __global__ void ds41_split_qkv_f32(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    u32 rows,
    u32 width
) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) {
        return;
    }
    u64 w = (u64)width;
    u64 w3 = 3ull * w;
    for (u32 r = blockIdx.y; r < rows; r += gridDim.y) {
        const float* src = qkv + (u64)r * w3;
        u64 dst_off = (u64)r * w + (u64)c;
        q[dst_off] = src[c];
        k[dst_off] = src[w + (u64)c];
        v[dst_off] = src[2ull * w + (u64)c];
    }
}

extern "C" __global__ void ds41_gelu_erf_inplace_f32(
    float* __restrict__ x,
    u32 n
) {
    u64 i = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (i < (u64)n) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
}

extern "C" __global__ void ds41_f32_to_bf16(
    const float* __restrict__ src,
    u16* __restrict__ dst,
    u32 n
) {
    u64 base = ((u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x) * 2ull;
    if (base + 1ull < (u64)n && ((((u64)src) & 7ull) == 0ull) && ((((u64)dst) & 3ull) == 0ull)) {
        float2 v = *(const float2*)(src + base);
        *(u32*)(dst + base) = f32x2_to_bf16x2(v.x, v.y);
    } else if (base < (u64)n) {
        dst[base] = f32_to_bf16(src[base]);
        if (base + 1ull < (u64)n) {
            dst[base + 1ull] = f32_to_bf16(src[base + 1ull]);
        }
    }
}

extern "C" __global__ void ds41_record_globaltimer_u64(u64* __restrict__ dst, u32 idx) {
    u64 t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    dst[idx] = t;
}

extern "C" __global__ void ds41_quantize_x_q8_1(
    const float* __restrict__ x,
    int4* __restrict__ q8_qs,
    u32 total_rows,
    u32 k,
    u32 apply_fp8_fake_quant
) {
    u32 row = blockIdx.y;
    if (row >= total_rows || (k & 31u) != 0u) {
        return;
    }
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 n_blocks = k >> 5;
    u32 b = blockIdx.x * 8u + warp;
    if (b >= n_blocks) {
        return;
    }
    const float* xr = x + (u64)row * (u64)k;
    float xi = xr[b * 32u + lane];
    if (apply_fp8_fake_quant != 0u) {
        float amax_fq = warp_reduce_max(fabsf(xi));
        float t = __fdiv_rn(fmaxf(amax_fq, 1e-4f), 448.0f);
        float s = ds41_fq_pow2_ceil(t);
        float v = ds41_fq_clamp(__fdiv_rn(xi, s), -448.0f, 448.0f);
        float q = ds41_fq_round_fmt(v, 3, 0.015625f);
        xi = __fmul_rn(q, s);
    }
    float amax = fabsf(xi);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    float dx = amax * (1.0f / 8323071.0f);
    float inv_dx = (amax > 0.0f) ? (8323071.0f / amax) : 0.0f;
    i32 qi = __float2int_rn(xi * inv_dx);
    qi = (qi < -8323071) ? -8323071 : ((qi > 8323071) ? 8323071 : qi);
    i32 lo_i = (i32)((i8)(qi & 0xff));
    i32 t_i = (qi - lo_i) >> 8;
    i32 mid_i = (i32)((i8)(t_i & 0xff));
    i32 hi_i = (t_i - mid_i) >> 8;
    u32 h0 = (u32)(hi_i & 0xff);
    u32 h1 = __shfl_down_sync(0xffffffffu, h0, 1);
    u32 h2 = __shfl_down_sync(0xffffffffu, h0, 2);
    u32 h3 = __shfl_down_sync(0xffffffffu, h0, 3);
    u32 m0 = (u32)(mid_i & 0xff);
    u32 m1 = __shfl_down_sync(0xffffffffu, m0, 1);
    u32 m2 = __shfl_down_sync(0xffffffffu, m0, 2);
    u32 m3 = __shfl_down_sync(0xffffffffu, m0, 3);
    u32 l0 = (u32)(lo_i & 0xff);
    u32 l1 = __shfl_down_sync(0xffffffffu, l0, 1);
    u32 l2 = __shfl_down_sync(0xffffffffu, l0, 2);
    u32 l3 = __shfl_down_sync(0xffffffffu, l0, 3);
    if ((lane & 3u) == 0u) {
        q8_qs[(u64)row * (u64)(k >> 2) + (u64)(b * 8u + (lane >> 2))] = make_int4(
            (i32)(h0 | (h1 << 8) | (h2 << 16) | (h3 << 24)),
            (i32)(m0 | (m1 << 8) | (m2 << 16) | (m3 << 24)),
            (i32)(l0 | (l1 << 8) | (l2 << 16) | (l3 << 24)),
            __float_as_int(dx)
        );
    }
}

extern "C" __global__ void ds41_splitk_reduce_f32(
    const float* __restrict__ part,
    float* __restrict__ out,
    u32 total_elems,
    u32 split_k
) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (((total_elems & 3u) == 0u) && ((((u64)part | (u64)out) & 15ull) == 0ull)) {
        u32 n4 = total_elems >> 2;
        if (idx >= n4) {
            return;
        }
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* p4 = (const float4*)part;
        for (u32 sk = 0u; sk < split_k; ++sk) {
            float4 v = __ldg(p4 + (u64)sk * (u64)n4 + (u64)idx);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        ((float4*)out)[idx] = acc;
    } else {
        if (idx >= total_elems) {
            return;
        }
        float acc = 0.0f;
        for (u32 sk = 0u; sk < split_k; ++sk) {
            acc += __ldg(part + (u64)sk * (u64)total_elems + (u64)idx);
        }
        out[idx] = acc;
    }
}

template <int M_MAX>
__device__ __forceinline__ void ds41_gemv_q6_k_q8_1_body(
    const int4* __restrict__ q8_qs,
    const u8* __restrict__ w,
    float* __restrict__ y_or_part,
    u32 m,
    u32 o_groups,
    u32 o_lora,
    u32 n_sb,
    u32 split_k,
    u32 use_l2_hints
) {
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 out_row_in_g = blockIdx.x * 4u + warp;
    u32 g = blockIdx.y;
    u32 sk = blockIdx.z;
    if (out_row_in_g >= o_lora || g >= o_groups || sk >= split_k) {
        return;
    }

    u64 pol = (use_l2_hints != 0u) ? l2_evict_first_policy() : 0ull;
    u32 sb_per_split = (n_sb + split_k - 1u) / split_k;
    u32 sb_begin = sk * sb_per_split;
    u32 sb_end = sb_begin + sb_per_split;
    if (sb_end > n_sb) {
        sb_end = n_sb;
    }

    u64 w_row_bytes = (u64)n_sb * 210ull;
    const u8* w_row = w + ((u64)g * (u64)o_lora + (u64)out_row_in_g) * w_row_bytes;

    u32 half = lane >> 4;
    u32 sub_half = (lane >> 3) & 1u;
    u32 in_sub = lane & 7u;
    u32 is = in_sub >> 2;
    u32 sc_idx0 = half * 8u + sub_half * 2u + is;
    u32 qs_in_sb0 = half * 32u + sub_half * 8u + in_sub;
    u32 qs_row_stride = n_sb * 64u;

    float acc[M_MAX];
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        acc[mi] = 0.0f;
    }

    u32 sb = sb_begin;
    for (; sb + 2u <= sb_end; sb += 2u) {
        const u8* blk0 = w_row + (u64)sb * 210ull;
        const u8* blk1 = blk0 + 210ull;
        u32 rlo0, rhi0, aux0, rlo1, rhi1, aux1;
        ds41_load_q6_k_sb_raw(blk0, lane, pol, use_l2_hints, rlo0, rhi0, aux0);
        ds41_load_q6_k_sb_raw(blk1, lane, pol, use_l2_hints, rlo1, rhi1, aux1);

        i32 s8_0, s8_1, sc0, sc1;
        float d_w;
        ds41_unpack_q6_k_sb_raw(blk0, lane, half, sub_half, in_sub, sc_idx0, rlo0, rhi0, aux0, s8_0, s8_1, sc0, sc1, d_w);
        float dsc0 = d_w * (float)sc0;
        float dsc1 = d_w * (float)sc1;
        u32 qs_off0 = sb * 64u + qs_in_sb0;
#pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if ((u32)mi < m) {
                u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                const int4* qs_r = q8_qs + act_row * (u64)qs_row_stride;
                int4 qx0 = __ldg(qs_r + qs_off0);
                int4 qx1 = __ldg(qs_r + qs_off0 + 16u);
                acc[mi] = fmaf(dsc0, ds41_dot_dp4a_q8x3(s8_0, qx0), fmaf(dsc1, ds41_dot_dp4a_q8x3(s8_1, qx1), acc[mi]));
            }
        }

        ds41_unpack_q6_k_sb_raw(blk1, lane, half, sub_half, in_sub, sc_idx0, rlo1, rhi1, aux1, s8_0, s8_1, sc0, sc1, d_w);
        dsc0 = d_w * (float)sc0;
        dsc1 = d_w * (float)sc1;
        u32 qs_off1 = qs_off0 + 64u;
#pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if ((u32)mi < m) {
                u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                const int4* qs_r = q8_qs + act_row * (u64)qs_row_stride;
                int4 qx0 = __ldg(qs_r + qs_off1);
                int4 qx1 = __ldg(qs_r + qs_off1 + 16u);
                acc[mi] = fmaf(dsc0, ds41_dot_dp4a_q8x3(s8_0, qx0), fmaf(dsc1, ds41_dot_dp4a_q8x3(s8_1, qx1), acc[mi]));
            }
        }
    }
    if (sb < sb_end) {
        const u8* blk = w_row + (u64)sb * 210ull;
        u32 rlo, rhi, aux;
        ds41_load_q6_k_sb_raw(blk, lane, pol, use_l2_hints, rlo, rhi, aux);
        i32 s8_0, s8_1, sc0, sc1;
        float d_w;
        ds41_unpack_q6_k_sb_raw(blk, lane, half, sub_half, in_sub, sc_idx0, rlo, rhi, aux, s8_0, s8_1, sc0, sc1, d_w);
        float dsc0 = d_w * (float)sc0;
        float dsc1 = d_w * (float)sc1;
        u32 qs_off0 = sb * 64u + qs_in_sb0;
#pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if ((u32)mi < m) {
                u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                const int4* qs_r = q8_qs + act_row * (u64)qs_row_stride;
                int4 qx0 = __ldg(qs_r + qs_off0);
                int4 qx1 = __ldg(qs_r + qs_off0 + 16u);
                acc[mi] = fmaf(dsc0, ds41_dot_dp4a_q8x3(s8_0, qx0), fmaf(dsc1, ds41_dot_dp4a_q8x3(s8_1, qx1), acc[mi]));
            }
        }
    }

    u32 total_n = o_groups * o_lora;
    u32 col = g * o_lora + out_row_in_g;
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if ((u32)mi < m) {
            float sum = warp_reduce_sum(acc[mi]);
            if (lane == 0u) {
                u64 dst_idx = (split_k == 1u)
                    ? ((u64)mi * (u64)total_n + (u64)col)
                    : (((u64)sk * (u64)m + (u64)mi) * (u64)total_n + (u64)col);
                y_or_part[dst_idx] = sum;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void ds41_gemv_q6_k_q8_1(
    const int4* __restrict__ q8_qs,
    const u8* __restrict__ w,
    float* __restrict__ y_or_part,
    u32 m,
    u32 o_groups,
    u32 o_lora,
    u32 n_sb,
    u32 split_k,
    u32 use_l2_hints
) {
    if (m == 1u) {
        ds41_gemv_q6_k_q8_1_body<1>(q8_qs, w, y_or_part, 1u, o_groups, o_lora, n_sb, split_k, use_l2_hints);
    } else if (m <= 4u) {
        ds41_gemv_q6_k_q8_1_body<4>(q8_qs, w, y_or_part, m, o_groups, o_lora, n_sb, split_k, use_l2_hints);
    } else {
        ds41_gemv_q6_k_q8_1_body<8>(q8_qs, w, y_or_part, m, o_groups, o_lora, n_sb, split_k, use_l2_hints);
    }
}

template <int M_MAX>
__device__ __forceinline__ void ds41_gemv_q8_0_q8_1_body(
    const int4* __restrict__ q8_qs,
    const u8* __restrict__ w,
    float* __restrict__ y_or_part,
    u32 m,
    u32 o_groups,
    u32 o_lora,
    u32 n_blocks,
    u32 split_k,
    u32 use_l2_hints
) {
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 out_row_in_g = blockIdx.x * 4u + warp;
    u32 g = blockIdx.y;
    u32 sk = blockIdx.z;
    if (out_row_in_g >= o_lora || g >= o_groups || sk >= split_k) {
        return;
    }

    u64 pol = (use_l2_hints != 0u) ? l2_evict_first_policy() : 0ull;
    u32 n_quads = (n_blocks + 3u) >> 2;
    u32 quads_per_split = (n_quads + split_k - 1u) / split_k;
    u32 q_begin = sk * quads_per_split;
    u32 q_end = q_begin + quads_per_split;
    if (q_end > n_quads) {
        q_end = n_quads;
    }

    u64 w_row_bytes = (u64)n_blocks * 34ull;
    const u8* w_row = w + ((u64)g * (u64)o_lora + (u64)out_row_in_g) * w_row_bytes;
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    u32 qs_row_stride = n_blocks * 8u;

    float acc[M_MAX];
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        acc[mi] = 0.0f;
    }

    bool row_aligned4 = ((((u64)w_row) & 3ull) == 0ull);
    u32 full_quads_end = n_blocks >> 2;
    u32 fast_end = row_aligned4 ? ((q_end < full_quads_end) ? q_end : full_quads_end) : q_begin;
    u32 q = q_begin;
    for (; q + 2u <= fast_end; q += 2u) {
        u32 r0_a, r1_a, r0_b, r1_b;
        ds41_load_q8_0_quad_aligned4_raw((const u32*)(w_row + (u64)q * 136ull), lane, pol, use_l2_hints, r0_a, r1_a);
        ds41_load_q8_0_quad_aligned4_raw((const u32*)(w_row + (u64)(q + 1u) * 136ull), lane, pol, use_l2_hints, r0_b, r1_b);

        i32 w_q4_a;
        float d_w_a;
        ds41_unpack_q8_0_quad_aligned4(sub, in_sub, r0_a, r1_a, w_q4_a, d_w_a);
        u32 qs_off_a = (q * 4u + sub) * 8u + in_sub;
#pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if ((u32)mi < m) {
                u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                int4 qx = __ldg(q8_qs + act_row * (u64)qs_row_stride + (u64)qs_off_a);
                acc[mi] = fmaf(d_w_a, ds41_dot_dp4a_q8x3(w_q4_a, qx), acc[mi]);
            }
        }

        i32 w_q4_b;
        float d_w_b;
        ds41_unpack_q8_0_quad_aligned4(sub, in_sub, r0_b, r1_b, w_q4_b, d_w_b);
        u32 qs_off_b = qs_off_a + 32u;
#pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if ((u32)mi < m) {
                u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                int4 qx = __ldg(q8_qs + act_row * (u64)qs_row_stride + (u64)qs_off_b);
                acc[mi] = fmaf(d_w_b, ds41_dot_dp4a_q8x3(w_q4_b, qx), acc[mi]);
            }
        }
    }
    for (; q < fast_end; ++q) {
        u32 r0, r1;
        ds41_load_q8_0_quad_aligned4_raw((const u32*)(w_row + (u64)q * 136ull), lane, pol, use_l2_hints, r0, r1);
        i32 w_q4;
        float d_w;
        ds41_unpack_q8_0_quad_aligned4(sub, in_sub, r0, r1, w_q4, d_w);
        u32 qs_off = (q * 4u + sub) * 8u + in_sub;
#pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if ((u32)mi < m) {
                u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                int4 qx = __ldg(q8_qs + act_row * (u64)qs_row_stride + (u64)qs_off);
                acc[mi] = fmaf(d_w, ds41_dot_dp4a_q8x3(w_q4, qx), acc[mi]);
            }
        }
    }
    for (; q < q_end; ++q) {
        u32 b = q * 4u + sub;
        i32 w_q4;
        float d_w;
        ds41_load_q8_0_quad_warp(w_row, b, n_blocks, lane, in_sub, pol, use_l2_hints, w_q4, d_w);
        if (b < n_blocks) {
            u32 qs_off = b * 8u + in_sub;
#pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if ((u32)mi < m) {
                    u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                    int4 qx = __ldg(q8_qs + act_row * (u64)qs_row_stride + (u64)qs_off);
                    acc[mi] = fmaf(d_w, ds41_dot_dp4a_q8x3(w_q4, qx), acc[mi]);
                }
            }
        }
    }

    u32 total_n = o_groups * o_lora;
    u32 col = g * o_lora + out_row_in_g;
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if ((u32)mi < m) {
            float sum = warp_reduce_sum(acc[mi]);
            if (lane == 0u) {
                u64 dst_idx = (split_k == 1u)
                    ? ((u64)mi * (u64)total_n + (u64)col)
                    : (((u64)sk * (u64)m + (u64)mi) * (u64)total_n + (u64)col);
                y_or_part[dst_idx] = sum;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void ds41_gemv_q8_0_q8_1(
    const int4* __restrict__ q8_qs,
    const u8* __restrict__ w,
    float* __restrict__ y_or_part,
    u32 m,
    u32 o_groups,
    u32 o_lora,
    u32 n_blocks,
    u32 split_k,
    u32 use_l2_hints
) {
    if (m == 1u) {
        ds41_gemv_q8_0_q8_1_body<1>(q8_qs, w, y_or_part, 1u, o_groups, o_lora, n_blocks, split_k, use_l2_hints);
    } else if (m <= 4u) {
        ds41_gemv_q8_0_q8_1_body<4>(q8_qs, w, y_or_part, m, o_groups, o_lora, n_blocks, split_k, use_l2_hints);
    } else {
        ds41_gemv_q8_0_q8_1_body<8>(q8_qs, w, y_or_part, m, o_groups, o_lora, n_blocks, split_k, use_l2_hints);
    }
}

template <int M_MAX>
__device__ __forceinline__ void ds41_gemv_bf16_f16_splitk_body(
    const float* __restrict__ x,
    const void* __restrict__ w,
    float* __restrict__ y_or_part,
    u32 m,
    u32 o_groups,
    u32 o_lora,
    u32 k,
    u32 split_k,
    u32 w_dtype,
    u32 use_l2_hints
) {
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 out_row_in_g = blockIdx.x * 4u + warp;
    u32 g = blockIdx.y;
    u32 sk = blockIdx.z;
    if (out_row_in_g >= o_lora || g >= o_groups || sk >= split_k) {
        return;
    }

    u64 pol = (use_l2_hints != 0u) ? l2_evict_first_policy() : 0ull;
    u64 row_idx = (u64)g * (u64)o_lora + (u64)out_row_in_g;

    float acc[M_MAX];
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        acc[mi] = 0.0f;
    }

    bool align16 = ((((u64)x | (u64)w) & 15ull) == 0ull);
    if (w_dtype == 0u && ((k & 3u) == 0u) && align16) {
        u32 k4 = k >> 2;
        u32 steps = (k4 + 31u) >> 5;
        u32 steps_per_split = (steps + split_k - 1u) / split_k;
        u32 s_begin = sk * steps_per_split;
        u32 s_end = s_begin + steps_per_split;
        if (s_end > steps) {
            s_end = steps;
        }
        const uint4* w_row4 = ((const uint4*)w) + row_idx * (u64)k4;
        for (u32 s = s_begin; s < s_end; ++s) {
            u32 idx4 = s * 32u + lane;
            if (idx4 < k4) {
                uint4 wu = ds41_ld_w_u4(w_row4 + idx4, pol, use_l2_hints);
                float w0 = __uint_as_float(wu.x);
                float w1 = __uint_as_float(wu.y);
                float w2 = __uint_as_float(wu.z);
                float w3 = __uint_as_float(wu.w);
#pragma unroll
                for (int mi = 0; mi < M_MAX; ++mi) {
                    if ((u32)mi < m) {
                        u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                        float4 xv = __ldg(((const float4*)x) + act_row * (u64)k4 + (u64)idx4);
                        acc[mi] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[mi]))));
                    }
                }
            }
        }
    } else if ((w_dtype == 1u || w_dtype == 2u) && ((k & 7u) == 0u) && align16) {
        u32 k8 = k >> 3;
        u32 k4 = k >> 2;
        u32 steps = (k8 + 31u) >> 5;
        u32 steps_per_split = (steps + split_k - 1u) / split_k;
        u32 s_begin = sk * steps_per_split;
        u32 s_end = s_begin + steps_per_split;
        if (s_end > steps) {
            s_end = steps;
        }
        const uint4* w_row8 = ((const uint4*)w) + row_idx * (u64)k8;
        for (u32 s = s_begin; s < s_end; ++s) {
            u32 idx8 = s * 32u + lane;
            if (idx8 < k8) {
                uint4 wu = ds41_ld_w_u4(w_row8 + idx8, pol, use_l2_hints);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                if (w_dtype == 1u) {
                    w0 = bf16_to_f32((u16)(wu.x & 0xffffu));
                    w1 = bf16_to_f32((u16)(wu.x >> 16));
                    w2 = bf16_to_f32((u16)(wu.y & 0xffffu));
                    w3 = bf16_to_f32((u16)(wu.y >> 16));
                    w4 = bf16_to_f32((u16)(wu.z & 0xffffu));
                    w5 = bf16_to_f32((u16)(wu.z >> 16));
                    w6 = bf16_to_f32((u16)(wu.w & 0xffffu));
                    w7 = bf16_to_f32((u16)(wu.w >> 16));
                } else {
                    w0 = f16_to_f32((u16)(wu.x & 0xffffu));
                    w1 = f16_to_f32((u16)(wu.x >> 16));
                    w2 = f16_to_f32((u16)(wu.y & 0xffffu));
                    w3 = f16_to_f32((u16)(wu.y >> 16));
                    w4 = f16_to_f32((u16)(wu.z & 0xffffu));
                    w5 = f16_to_f32((u16)(wu.z >> 16));
                    w6 = f16_to_f32((u16)(wu.w & 0xffffu));
                    w7 = f16_to_f32((u16)(wu.w >> 16));
                }
#pragma unroll
                for (int mi = 0; mi < M_MAX; ++mi) {
                    if ((u32)mi < m) {
                        u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                        const float4* xr4 = ((const float4*)x) + act_row * (u64)k4 + (u64)idx8 * 2ull;
                        float4 x0 = __ldg(xr4 + 0ull);
                        float4 x1 = __ldg(xr4 + 1ull);
                        acc[mi] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[mi]))));
                        acc[mi] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[mi]))));
                    }
                }
            }
        }
    } else {
        u32 steps = (k + 31u) >> 5;
        u32 steps_per_split = (steps + split_k - 1u) / split_k;
        u32 s_begin = sk * steps_per_split;
        u32 s_end = s_begin + steps_per_split;
        if (s_end > steps) {
            s_end = steps;
        }
        for (u32 s = s_begin; s < s_end; ++s) {
            u32 c = s * 32u + lane;
            if (c < k) {
                u64 w_idx = row_idx * (u64)k + (u64)c;
                float wv = (w_dtype == 0u)
                    ? __ldg(((const float*)w) + w_idx)
                    : ((w_dtype == 1u)
                        ? bf16_to_f32(__ldg(((const u16*)w) + w_idx))
                        : f16_to_f32(__ldg(((const u16*)w) + w_idx)));
#pragma unroll
                for (int mi = 0; mi < M_MAX; ++mi) {
                    if ((u32)mi < m) {
                        u64 act_row = (u64)mi * (u64)o_groups + (u64)g;
                        acc[mi] = fmaf(wv, __ldg(x + act_row * (u64)k + (u64)c), acc[mi]);
                    }
                }
            }
        }
    }

    u32 total_n = o_groups * o_lora;
    u32 col = g * o_lora + out_row_in_g;
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if ((u32)mi < m) {
            float sum = warp_reduce_sum(acc[mi]);
            if (lane == 0u) {
                u64 dst_idx = (split_k == 1u)
                    ? ((u64)mi * (u64)total_n + (u64)col)
                    : (((u64)sk * (u64)m + (u64)mi) * (u64)total_n + (u64)col);
                y_or_part[dst_idx] = sum;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void ds41_gemv_bf16_f16_splitk(
    const float* __restrict__ x,
    const void* __restrict__ w,
    float* __restrict__ y_or_part,
    u32 m,
    u32 o_groups,
    u32 o_lora,
    u32 k,
    u32 split_k,
    u32 w_dtype,
    u32 use_l2_hints
) {
    if (m == 1u) {
        ds41_gemv_bf16_f16_splitk_body<1>(x, w, y_or_part, 1u, o_groups, o_lora, k, split_k, w_dtype, use_l2_hints);
    } else if (m <= 4u) {
        ds41_gemv_bf16_f16_splitk_body<4>(x, w, y_or_part, m, o_groups, o_lora, k, split_k, w_dtype, use_l2_hints);
    } else {
        ds41_gemv_bf16_f16_splitk_body<8>(x, w, y_or_part, m, o_groups, o_lora, k, split_k, w_dtype, use_l2_hints);
    }
}

template <int M_MAX>
__device__ __forceinline__ void ds41_gemv_gate_up_swiglu_q6_k_q8_1_body(
    const int4* __restrict__ q8_qs,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    float* __restrict__ inter_out,
    u32 m,
    u32 n,
    u32 n_sb,
    float limit,
    u32 use_l2_hints
) {
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 col = blockIdx.x * 4u + warp;
    if (col >= n) {
        return;
    }

    u64 pol = (use_l2_hints != 0u) ? l2_evict_first_policy() : 0ull;
    u64 w_row_bytes = (u64)n_sb * 210ull;
    const u8* wg_row = w_gate + (u64)col * w_row_bytes;
    const u8* wu_row = w_up + (u64)col * w_row_bytes;

    u32 half = lane >> 4;
    u32 sub_half = (lane >> 3) & 1u;
    u32 in_sub = lane & 7u;
    u32 is = in_sub >> 2;
    u32 sc_idx0 = half * 8u + sub_half * 2u + is;
    u32 qs_in_sb0 = half * 32u + sub_half * 8u + in_sub;
    u32 qs_row_stride = n_sb * 64u;

    float acc_g[M_MAX];
    float acc_u[M_MAX];
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        acc_g[mi] = 0.0f;
        acc_u[mi] = 0.0f;
    }

    for (u32 sb = 0u; sb < n_sb; ++sb) {
        const u8* blkg = wg_row + (u64)sb * 210ull;
        const u8* blku = wu_row + (u64)sb * 210ull;
        u32 rlog, rhig, auxg, rlou, rhiu, auxu;
        ds41_load_q6_k_sb_raw(blkg, lane, pol, use_l2_hints, rlog, rhig, auxg);
        ds41_load_q6_k_sb_raw(blku, lane, pol, use_l2_hints, rlou, rhiu, auxu);

        i32 sg0, sg1, scg0, scg1;
        float dg_w;
        ds41_unpack_q6_k_sb_raw(blkg, lane, half, sub_half, in_sub, sc_idx0, rlog, rhig, auxg, sg0, sg1, scg0, scg1, dg_w);

        i32 su0, su1, scu0, scu1;
        float du_w;
        ds41_unpack_q6_k_sb_raw(blku, lane, half, sub_half, in_sub, sc_idx0, rlou, rhiu, auxu, su0, su1, scu0, scu1, du_w);
        float dscg0 = dg_w * (float)scg0;
        float dscg1 = dg_w * (float)scg1;
        float dscu0 = du_w * (float)scu0;
        float dscu1 = du_w * (float)scu1;

        u32 qs_off0 = sb * 64u + qs_in_sb0;
#pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if ((u32)mi < m) {
                const int4* qs_r = q8_qs + (u64)mi * (u64)qs_row_stride;
                int4 qx0 = __ldg(qs_r + qs_off0);
                int4 qx1 = __ldg(qs_r + qs_off0 + 16u);
                acc_g[mi] = fmaf(dscg0, ds41_dot_dp4a_q8x3(sg0, qx0), fmaf(dscg1, ds41_dot_dp4a_q8x3(sg1, qx1), acc_g[mi]));
                acc_u[mi] = fmaf(dscu0, ds41_dot_dp4a_q8x3(su0, qx0), fmaf(dscu1, ds41_dot_dp4a_q8x3(su1, qx1), acc_u[mi]));
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if ((u32)mi < m) {
            float g = warp_reduce_sum(acc_g[mi]);
            float u = warp_reduce_sum(acc_u[mi]);
            if (lane == 0u) {
                if (limit > 0.0f) {
                    g = fminf(g, limit);
                    u = fminf(fmaxf(u, -limit), limit);
                }
                inter_out[(u64)mi * (u64)n + (u64)col] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void ds41_gemv_gate_up_clamped_swiglu_q6_k_q8_1(
    const int4* __restrict__ q8_qs,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    float* __restrict__ inter_out,
    u32 m,
    u32 n,
    u32 n_sb,
    float limit,
    u32 use_l2_hints
) {
    if (m == 1u) {
        ds41_gemv_gate_up_swiglu_q6_k_q8_1_body<1>(q8_qs, w_gate, w_up, inter_out, 1u, n, n_sb, limit, use_l2_hints);
    } else if (m <= 4u) {
        ds41_gemv_gate_up_swiglu_q6_k_q8_1_body<4>(q8_qs, w_gate, w_up, inter_out, m, n, n_sb, limit, use_l2_hints);
    } else {
        ds41_gemv_gate_up_swiglu_q6_k_q8_1_body<8>(q8_qs, w_gate, w_up, inter_out, m, n, n_sb, limit, use_l2_hints);
    }
}

template <int M_MAX>
__device__ __forceinline__ void ds41_gemv_gate_up_swiglu_q8_0_q8_1_body(
    const int4* __restrict__ q8_qs,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    float* __restrict__ inter_out,
    u32 m,
    u32 n,
    u32 n_blocks,
    float limit,
    u32 use_l2_hints
) {
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 col = blockIdx.x * 4u + warp;
    if (col >= n) {
        return;
    }

    u64 pol = (use_l2_hints != 0u) ? l2_evict_first_policy() : 0ull;
    u64 w_row_bytes = (u64)n_blocks * 34ull;
    const u8* wg_row = w_gate + (u64)col * w_row_bytes;
    const u8* wu_row = w_up + (u64)col * w_row_bytes;
    u32 sub = lane >> 3;
    u32 in_sub = lane & 7u;
    u32 qs_row_stride = n_blocks * 8u;

    float acc_g[M_MAX];
    float acc_u[M_MAX];
#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        acc_g[mi] = 0.0f;
        acc_u[mi] = 0.0f;
    }

    bool both_aligned4 = ((((u64)wg_row | (u64)wu_row) & 3ull) == 0ull);
    u32 full_quads = n_blocks >> 2;
    u32 q_idx = 0u;
    if (both_aligned4) {
        for (; q_idx < full_quads; ++q_idx) {
            u32 r0_g, r1_g, r0_u, r1_u;
            ds41_load_q8_0_quad_aligned4_raw((const u32*)(wg_row + (u64)q_idx * 136ull), lane, pol, use_l2_hints, r0_g, r1_g);
            ds41_load_q8_0_quad_aligned4_raw((const u32*)(wu_row + (u64)q_idx * 136ull), lane, pol, use_l2_hints, r0_u, r1_u);
            i32 wg_q4, wu_q4;
            float dg_w, du_w;
            ds41_unpack_q8_0_quad_aligned4(sub, in_sub, r0_g, r1_g, wg_q4, dg_w);
            ds41_unpack_q8_0_quad_aligned4(sub, in_sub, r0_u, r1_u, wu_q4, du_w);
            u32 qs_off = (q_idx * 4u + sub) * 8u + in_sub;
#pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if ((u32)mi < m) {
                    int4 qx = __ldg(q8_qs + (u64)mi * (u64)qs_row_stride + (u64)qs_off);
                    acc_g[mi] = fmaf(dg_w, ds41_dot_dp4a_q8x3(wg_q4, qx), acc_g[mi]);
                    acc_u[mi] = fmaf(du_w, ds41_dot_dp4a_q8x3(wu_q4, qx), acc_u[mi]);
                }
            }
        }
    }
    for (u32 b0 = q_idx * 4u; b0 < n_blocks; b0 += 4u) {
        u32 b = b0 + sub;
        i32 wg_q4, wu_q4;
        float dg_w, du_w;
        ds41_load_q8_0_quad_warp(wg_row, b, n_blocks, lane, in_sub, pol, use_l2_hints, wg_q4, dg_w);
        ds41_load_q8_0_quad_warp(wu_row, b, n_blocks, lane, in_sub, pol, use_l2_hints, wu_q4, du_w);
        if (b < n_blocks) {
            u32 qs_off = b * 8u + in_sub;
#pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if ((u32)mi < m) {
                    int4 qx = __ldg(q8_qs + (u64)mi * (u64)qs_row_stride + (u64)qs_off);
                    acc_g[mi] = fmaf(dg_w, ds41_dot_dp4a_q8x3(wg_q4, qx), acc_g[mi]);
                    acc_u[mi] = fmaf(du_w, ds41_dot_dp4a_q8x3(wu_q4, qx), acc_u[mi]);
                }
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if ((u32)mi < m) {
            float g = warp_reduce_sum(acc_g[mi]);
            float u = warp_reduce_sum(acc_u[mi]);
            if (lane == 0u) {
                if (limit > 0.0f) {
                    g = fminf(g, limit);
                    u = fminf(fmaxf(u, -limit), limit);
                }
                inter_out[(u64)mi * (u64)n + (u64)col] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void ds41_gemv_gate_up_clamped_swiglu_q8_0_q8_1(
    const int4* __restrict__ q8_qs,
    const u8* __restrict__ w_gate,
    const u8* __restrict__ w_up,
    float* __restrict__ inter_out,
    u32 m,
    u32 n,
    u32 n_blocks,
    float limit,
    u32 use_l2_hints
) {
    if (m == 1u) {
        ds41_gemv_gate_up_swiglu_q8_0_q8_1_body<1>(q8_qs, w_gate, w_up, inter_out, 1u, n, n_blocks, limit, use_l2_hints);
    } else if (m <= 4u) {
        ds41_gemv_gate_up_swiglu_q8_0_q8_1_body<4>(q8_qs, w_gate, w_up, inter_out, m, n, n_blocks, limit, use_l2_hints);
    } else {
        ds41_gemv_gate_up_swiglu_q8_0_q8_1_body<8>(q8_qs, w_gate, w_up, inter_out, m, n, n_blocks, limit, use_l2_hints);
    }
}
"#;
