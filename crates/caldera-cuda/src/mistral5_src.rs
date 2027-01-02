pub const MISTRAL5_GENERAL_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

__device__ __forceinline__ void pdl_wait(u32 enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void pdl_launch_dependents(u32 enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl) {
        asm volatile("griddepcontrol.launch_dependents;" :::);
    }
#else
    (void)enable_pdl;
#endif
}

template <class T>
__device__ __forceinline__ T* pdl_coherent(T* ptr) {
    asm("" : "+l"(ptr));
    return ptr;
}

__device__ __forceinline__ u64 l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_stream_ef_u4(const void* p, u64 pol) {
    uint4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
#else
    (void)pol;
    r = __ldg((const uint4*)p);
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_stream_ef_u2(const void* p, u64 pol) {
    uint2 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p), "l"(pol));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p));
#else
    (void)pol;
    r = __ldg((const uint2*)p);
#endif
    return r;
}

__device__ __forceinline__ u32 ld_stream_ef_u32(const void* p, u64 pol) {
    u32 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(r)
                 : "l"(p), "l"(pol));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(r)
                 : "l"(p));
#else
    (void)pol;
    r = __ldg((const u32*)p);
#endif
    return r;
}

__device__ __forceinline__ u32 ld_nc_l2_256b_u32(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 v;
    asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg((const u32*)p);
#endif
}

__device__ __forceinline__ void l2_discard_128(const void* line) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(line) : "memory");
#else
    (void)line;
#endif
}

__device__ __forceinline__ void l2_discard_range_cta(const void* ptr, u64 bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    u64 start = ((u64)ptr + 127ull) & ~127ull;
    u64 end = ((u64)ptr + bytes) & ~127ull;
    if (end <= start) return;
    u64 off = ((u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x) * 128ull;
    u64 stride = (u64)gridDim.x * (u64)blockDim.x * 128ull;
    for (u64 addr = start + off; addr < end; addr += stride) {
        asm volatile("discard.global.L2 [%0], 128;" :: "l"((const void*)addr) : "memory");
    }
#else
    (void)ptr;
    (void)bytes;
#endif
}

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    return __uint_as_float(((u32)x) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
#else
    u32 bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (u16)((bits >> 16) | 0x0040u);
    u32 lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (u16)(bits >> 16);
#endif
}

__device__ __forceinline__ u32 f32x2_to_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(b), "f"(a));
    return out;
#else
    return (u32)f32_to_bf16(a) | ((u32)f32_to_bf16(b) << 16);
#endif
}

__device__ __forceinline__ float f16_to_f32_gen(u16 x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ u16 f32_to_f16(float x) {
    u32 bits = __float_as_uint(x);
    u16 sign = (u16)((bits >> 16) & 0x8000u);
    i32 exp = (i32)((bits >> 23) & 0xffu) - 127;
    u32 mant = bits & 0x007fffffu;
    if (exp > 15) return (u16)(sign | 0x7c00u);
    if (exp < -24) return sign;
    if (exp < -14) {
        u32 m = (mant | 0x00800000u) >> (-14 - exp + 13);
        return (u16)(sign | (u16)m);
    }
    u16 h_exp = (u16)((exp + 15) << 10);
    u16 h_mant = (u16)(mant >> 13);
    u32 rem = mant & 0x1fffu;
    u16 out = (u16)(sign | h_exp | h_mant);
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u) != 0u)) {
        out = (u16)(out + 1u);
    }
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

__device__ __forceinline__ void fp8x2_to_f32x2(u16 pair, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u32 f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(pair));
    u16 h0 = (u16)(f16x2 & 0xffffu);
    u16 h1 = (u16)(f16x2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
#else
    f0 = fp8_e4m3_to_f32((u8)(pair & 0xffu));
    f1 = fp8_e4m3_to_f32((u8)(pair >> 8));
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

__device__ __forceinline__ float e8m0_to_f32(u8 e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(((u32)e) << 23);
}

__device__ __forceinline__ float pow2_scale_amax(float amax) {
    if (amax <= 0.0f) return 0.0f;
    float q = amax * (1.0f / 448.0f);
    int e = 0;
    float m = frexpf(q, &e);
    if (m == 0.5f) {
        return ldexpf(1.0f, e - 1);
    }
    return ldexpf(1.0f, e);
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float relu2_clamped_f(float z, float clamp) {
    if (z <= 0.0f || clamp <= 0.0f) return 0.0f;
    float v = fmaxf(clamp * tanhf(z / clamp), 0.0f);
    return v * v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

struct Df2 {
    float hi;
    float lo;
};

__device__ __forceinline__ Df2 df2_add(Df2 a, Df2 b) {
    float s = __fadd_rn(a.hi, b.hi);
    float v = __fsub_rn(s, a.hi);
    float e = __fadd_rn(__fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, v)), __fsub_rn(b.hi, v)), __fadd_rn(a.lo, b.lo));
    float hi = __fadd_rn(s, e);
    Df2 out;
    out.hi = hi;
    out.lo = __fsub_rn(e, __fsub_rn(hi, s));
    return out;
}

__device__ __forceinline__ Df2 df2_sqr_add(Df2 acc, float x) {
    float p = __fmul_rn(x, x);
    float e = fmaf(x, x, -p);
    Df2 sq;
    sq.hi = p;
    sq.lo = e;
    return df2_add(acc, sq);
}

__device__ __forceinline__ Df2 warp_reduce_sum_df2(Df2 v) {
    for (int off = 16; off > 0; off >>= 1) {
        Df2 o;
        o.hi = __shfl_xor_sync(0xffffffffu, v.hi, off);
        o.lo = __shfl_xor_sync(0xffffffffu, v.lo, off);
        v = df2_add(v, o);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* s_warp) {
    u32 tid = threadIdx.x;
    v = warp_reduce_sum(v);
    if ((tid & 31u) == 0u) {
        s_warp[tid >> 5] = v;
    }
    __syncthreads();
    float acc = (tid < 8u) ? s_warp[tid] : 0.0f;
    if (tid < 32u) {
        acc = warp_reduce_sum(acc);
        if (tid == 0u) s_warp[0] = acc;
    }
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* s_warp) {
    u32 tid = threadIdx.x;
    v = warp_reduce_max(v);
    if ((tid & 31u) == 0u) {
        s_warp[tid >> 5] = v;
    }
    __syncthreads();
    float acc = (tid < 8u) ? s_warp[tid] : -3.402823466e+38f;
    if (tid < 32u) {
        acc = warp_reduce_max(acc);
        if (tid == 0u) s_warp[0] = acc;
    }
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

extern "C" __global__ void wide_residual_step(
    float* streams,
    const float* update,
    const float* update2,
    const float* write_logits,
    const float* retain_logits,
    const float* read1_logits,
    const float* norm1,
    float* out1,
    const float* read2_logits,
    const float* norm2,
    float* out2,
    u32 rows,
    u32 hidden_size,
    float max_forget,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    __shared__ float s_warp1[8];
    __shared__ float s_warp1_lo[8];
    __shared__ float s_warp2[8];
    __shared__ float s_warp2_lo[8];

    bool do_write = (update != 0 && write_logits != 0 && retain_logits != 0);
    bool do_read1 = (out1 != 0 && read1_logits != 0 && norm1 != 0);
    bool do_read2 = (out2 != 0 && read2_logits != 0 && norm2 != 0);

    float wr0 = 0.0f, wr1 = 0.0f, wr2 = 0.0f;
    float rt0 = 1.0f, rt1 = 1.0f, rt2 = 1.0f;
    float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f;
    float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f;
    if (do_write) {
        wr0 = 2.0f * sigmoid_f(__ldg(write_logits + 0u));
        wr1 = 2.0f * sigmoid_f(__ldg(write_logits + 1u));
        wr2 = 2.0f * sigmoid_f(__ldg(write_logits + 2u));
        rt0 = 1.0f - max_forget * sigmoid_f(-__ldg(retain_logits + 0u));
        rt1 = 1.0f - max_forget * sigmoid_f(-__ldg(retain_logits + 1u));
        rt2 = 1.0f - max_forget * sigmoid_f(-__ldg(retain_logits + 2u));
    }
    if (do_read1) {
        r10 = sigmoid_f(__ldg(read1_logits + 0u));
        r11 = sigmoid_f(__ldg(read1_logits + 1u));
        r12 = sigmoid_f(__ldg(read1_logits + 2u));
    }
    if (do_read2) {
        r20 = sigmoid_f(__ldg(read2_logits + 0u));
        r21 = sigmoid_f(__ldg(read2_logits + 1u));
        r22 = sigmoid_f(__ldg(read2_logits + 2u));
    }

    float* st_base = streams + (u64)row * 3ull * hidden_size;
    float* st0 = st_base;
    float* st1 = st_base + hidden_size;
    float* st2 = st_base + 2ull * hidden_size;
    const float* u1_row = update ? (update + (u64)row * hidden_size) : 0;
    const float* u2_row = update2 ? (update2 + (u64)row * hidden_size) : 0;
    float* o1_row = out1 ? (out1 + (u64)row * hidden_size) : 0;
    float* o2_row = out2 ? (out2 + (u64)row * hidden_size) : 0;

    bool fast4 = ((hidden_size & 3u) == 0u)
        && (hidden_size <= 4096u)
        && ((((u64)st0 | (u64)st1 | (u64)st2) & 15ull) == 0ull)
        && (!do_write || ((((u64)u1_row | (u64)u2_row) & 15ull) == 0ull))
        && (!do_read1 || ((((u64)o1_row | (u64)norm1) & 15ull) == 0ull))
        && (!do_read2 || ((((u64)o2_row | (u64)norm2) & 15ull) == 0ull));

    Df2 sq1 = {0.0f, 0.0f};
    Df2 sq2 = {0.0f, 0.0f};

    if (fast4) {
        u32 n4 = hidden_size >> 2;
        float4* st0_4 = (float4*)st0;
        float4* st1_4 = (float4*)st1;
        float4* st2_4 = (float4*)st2;
        const float4* u1_4 = (const float4*)u1_row;
        const float4* u2_4 = (const float4*)u2_row;

        float4 o1_reg[4];
        float4 o2_reg[4];

        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            u32 idx = tid + k * 256u;
            if (idx < n4) {
                float4 v0 = st0_4[idx];
                float4 v1 = st1_4[idx];
                float4 v2 = st2_4[idx];
                if (do_write) {
                    float4 u = u1_4[idx];
                    if (u2_4) {
                        float4 u2 = u2_4[idx];
                        u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
                    }
                    v0.x = v0.x * rt0 + u.x * wr0;
                    v0.y = v0.y * rt0 + u.y * wr0;
                    v0.z = v0.z * rt0 + u.z * wr0;
                    v0.w = v0.w * rt0 + u.w * wr0;
                    v1.x = v1.x * rt1 + u.x * wr1;
                    v1.y = v1.y * rt1 + u.y * wr1;
                    v1.z = v1.z * rt1 + u.z * wr1;
                    v1.w = v1.w * rt1 + u.w * wr1;
                    v2.x = v2.x * rt2 + u.x * wr2;
                    v2.y = v2.y * rt2 + u.y * wr2;
                    v2.z = v2.z * rt2 + u.z * wr2;
                    v2.w = v2.w * rt2 + u.w * wr2;
                    st0_4[idx] = v0;
                    st1_4[idx] = v1;
                    st2_4[idx] = v2;
                }
                if (do_read1) {
                    float4 o1;
                    o1.x = r10 * v0.x + r11 * v1.x + r12 * v2.x;
                    o1.y = r10 * v0.y + r11 * v1.y + r12 * v2.y;
                    o1.z = r10 * v0.z + r11 * v1.z + r12 * v2.z;
                    o1.w = r10 * v0.w + r11 * v1.w + r12 * v2.w;
                    o1_reg[k] = o1;
                    sq1 = df2_sqr_add(sq1, o1.x);
                    sq1 = df2_sqr_add(sq1, o1.y);
                    sq1 = df2_sqr_add(sq1, o1.z);
                    sq1 = df2_sqr_add(sq1, o1.w);
                }
                if (do_read2) {
                    float4 o2;
                    o2.x = r20 * v0.x + r21 * v1.x + r22 * v2.x;
                    o2.y = r20 * v0.y + r21 * v1.y + r22 * v2.y;
                    o2.z = r20 * v0.z + r21 * v1.z + r22 * v2.z;
                    o2.w = r20 * v0.w + r21 * v1.w + r22 * v2.w;
                    o2_reg[k] = o2;
                    sq2 = df2_sqr_add(sq2, o2.x);
                    sq2 = df2_sqr_add(sq2, o2.y);
                    sq2 = df2_sqr_add(sq2, o2.z);
                    sq2 = df2_sqr_add(sq2, o2.w);
                }
            }
        }

        if (do_read1 || do_read2) {
            Df2 w1 = do_read1 ? warp_reduce_sum_df2(sq1) : Df2{0.0f, 0.0f};
            Df2 w2 = do_read2 ? warp_reduce_sum_df2(sq2) : Df2{0.0f, 0.0f};
            if (lane == 0u) {
                s_warp1[warp_id] = w1.hi;
                s_warp1_lo[warp_id] = w1.lo;
                s_warp2[warp_id] = w2.hi;
                s_warp2_lo[warp_id] = w2.lo;
            }
            __syncthreads();
            if (tid == 0u) {
                double a1 = 0.0;
                double a2 = 0.0;
                #pragma unroll
                for (u32 w = 0u; w < 8u; ++w) {
                    a1 += (double)s_warp1[w] + (double)s_warp1_lo[w];
                    a2 += (double)s_warp2[w] + (double)s_warp2_lo[w];
                }
                s_warp1[0] = (float)(1.0 / sqrt(a1 / (double)hidden_size + (double)eps));
                s_warp2[0] = (float)(1.0 / sqrt(a2 / (double)hidden_size + (double)eps));
            }
            __syncthreads();
            float inv1 = s_warp1[0];
            float inv2 = s_warp2[0];
            const float4* n1_4 = (const float4*)norm1;
            const float4* n2_4 = (const float4*)norm2;
            float4* o1_4 = (float4*)o1_row;
            float4* o2_4 = (float4*)o2_row;

            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                u32 idx = tid + k * 256u;
                if (idx < n4) {
                    if (do_read1) {
                        float4 nw = n1_4[idx];
                        float4 o1 = o1_reg[k];
                        o1.x = (o1.x * inv1) * nw.x;
                        o1.y = (o1.y * inv1) * nw.y;
                        o1.z = (o1.z * inv1) * nw.z;
                        o1.w = (o1.w * inv1) * nw.w;
                        o1_4[idx] = o1;
                    }
                    if (do_read2) {
                        float4 nw = n2_4[idx];
                        float4 o2 = o2_reg[k];
                        o2.x = (o2.x * inv2) * nw.x;
                        o2.y = (o2.y * inv2) * nw.y;
                        o2.z = (o2.z * inv2) * nw.z;
                        o2.w = (o2.w * inv2) * nw.w;
                        o2_4[idx] = o2;
                    }
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float v0 = st0[i];
        float v1 = st1[i];
        float v2 = st2[i];
        if (do_write) {
            float u = u1_row[i] + (u2_row ? u2_row[i] : 0.0f);
            v0 = v0 * rt0 + u * wr0;
            v1 = v1 * rt1 + u * wr1;
            v2 = v2 * rt2 + u * wr2;
            st0[i] = v0;
            st1[i] = v1;
            st2[i] = v2;
        }
        if (do_read1) {
            float o1 = r10 * v0 + r11 * v1 + r12 * v2;
            sq1 = df2_sqr_add(sq1, o1);
        }
        if (do_read2) {
            float o2 = r20 * v0 + r21 * v1 + r22 * v2;
            sq2 = df2_sqr_add(sq2, o2);
        }
    }

    float inv1 = 0.0f;
    float inv2 = 0.0f;
    if (do_read1) {
        Df2 w = warp_reduce_sum_df2(sq1);
        if (lane == 0u) {
            s_warp1[warp_id] = w.hi;
            s_warp1_lo[warp_id] = w.lo;
        }
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) tot += (double)s_warp1[k] + (double)s_warp1_lo[k];
            s_warp1[0] = (float)(1.0 / sqrt(tot / (double)hidden_size + (double)eps));
        }
        __syncthreads();
        inv1 = s_warp1[0];
    }
    if (do_read2) {
        Df2 w = warp_reduce_sum_df2(sq2);
        if (lane == 0u) {
            s_warp2[warp_id] = w.hi;
            s_warp2_lo[warp_id] = w.lo;
        }
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) tot += (double)s_warp2[k] + (double)s_warp2_lo[k];
            s_warp2[0] = (float)(1.0 / sqrt(tot / (double)hidden_size + (double)eps));
        }
        __syncthreads();
        inv2 = s_warp2[0];
    }

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float v0 = st0[i];
        float v1 = st1[i];
        float v2 = st2[i];
        if (do_read1) {
            float o1 = r10 * v0 + r11 * v1 + r12 * v2;
            o1_row[i] = (o1 * inv1) * norm1[i];
        }
        if (do_read2) {
            float o2 = r20 * v0 + r21 * v1 + r22 * v2;
            o2_row[i] = (o2 * inv2) * norm2[i];
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void dequant_mxfp8_tile_to_bf16(
    const u8* w,
    u16* out_bf16,
    u32 n_start,
    u32 cur_n,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y;
    u32 n_chunks = k >> 7;
    u32 tid = threadIdx.x;
    u32 blk_idx = blockIdx.x * 4u + (tid >> 5);
    if (row >= cur_n || blk_idx >= n_chunks) return;
    u32 lane = tid & 31u;
    u32 g = lane >> 3;

    const u8* src_blk = w + ((u64)(n_start + row) * n_chunks + blk_idx) * 132ull;
    float scale = e8m0_to_f32(src_blk[g]);
    u32 packed = *((const u32*)(src_blk + 4u + lane * 4u));
    float f0, f1, f2, f3;
    fp8x2_to_f32x2((u16)(packed & 0xffffu), f0, f1);
    fp8x2_to_f32x2((u16)(packed >> 16), f2, f3);
    u32 bf_lo = f32x2_to_bf16x2(f0 * scale, f1 * scale);
    u32 bf_hi = f32x2_to_bf16x2(f2 * scale, f3 * scale);
    uint2 out_v;
    out_v.x = bf_lo;
    out_v.y = bf_hi;
    ((uint2*)(out_bf16 + (u64)row * k + (u64)blk_idx * 128ull))[lane] = out_v;
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void dequant_mxfp8_pair_tile_to_bf16(
    const u8* __restrict__ w_paired,
    u16* __restrict__ out_bf16,
    u32 n_start,
    u32 cur_n,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 nb = k >> 5;
    u32 local_tile = blockIdx.y;
    u32 local_row0 = local_tile * 16u;
    u32 u = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (local_row0 >= cur_n || u >= nb) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 lane = threadIdx.x & 31u;
    u32 g = lane & 7u;
    u32 t = lane >> 3;
    u32 global_tile = (n_start >> 4) + local_tile;
    const u8* tile = w_paired + (u64)global_tile * (u64)nb * 528ull;
    const u16* sc_base = (const u16*)(tile + (u64)nb * 512ull);
    u16 s16 = sc_base[8u * u + g];
    float da = e8m0_to_f32((u8)(s16 & 0xffu));
    float db = e8m0_to_f32((u8)(s16 >> 8));
    const u32* w = (const u32*)(tile + (u64)u * 512ull) + lane;
    #pragma unroll
    for (u32 j = 0u; j < 2u; ++j) {
        u32 w0 = w[64u * j];
        u32 w1 = w[64u * j + 32u];
        float a0, a1, a2, a3;
        float b0, b1, b2, b3;
        fp8x2_to_f32x2((u16)(w0 & 0xffffu), a0, a1);
        fp8x2_to_f32x2((u16)(w1 & 0xffffu), a2, a3);
        fp8x2_to_f32x2((u16)(w0 >> 16), b0, b1);
        fp8x2_to_f32x2((u16)(w1 >> 16), b2, b3);
        u64 k_off = (u64)u * 32ull + (u64)(16u * j + 4u * t);
        uint2 va;
        va.x = f32x2_to_bf16x2(a0 * da, a1 * da);
        va.y = f32x2_to_bf16x2(a2 * da, a3 * da);
        *(uint2*)(out_bf16 + (u64)(local_row0 + g) * (u64)k + k_off) = va;
        uint2 vb;
        vb.x = f32x2_to_bf16x2(b0 * db, b1 * db);
        vb.y = f32x2_to_bf16x2(b2 * db, b3 * db);
        *(uint2*)(out_bf16 + (u64)(local_row0 + g + 8u) * (u64)k + k_off) = vb;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void f32_to_bf16_vec(
    const float* src,
    u16* dst,
    u64 count,
    u32 pdl
) {
    pdl_wait(pdl);
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    if ((((u64)src & 15ull) == 0ull) && (((u64)dst & 7ull) == 0ull)) {
        u64 count4 = count >> 2;
        const float4* s4 = (const float4*)src;
        uint2* d4 = (uint2*)dst;
        for (u64 i = idx; i < count4; i += stride) {
            float4 v = s4[i];
            uint2 out_v;
            out_v.x = f32x2_to_bf16x2(v.x, v.y);
            out_v.y = f32x2_to_bf16x2(v.z, v.w);
            d4[i] = out_v;
        }
        u64 base = count4 << 2;
        for (u64 i = base + idx; i < count; i += stride) {
            dst[i] = f32_to_bf16(src[i]);
        }
    } else {
        for (u64 i = idx; i < count; i += stride) {
            dst[i] = f32_to_bf16(src[i]);
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void copy_tile_strided_f32(
    const float* tile,
    float* dst,
    u32 m,
    u32 cur_n,
    u32 n_start,
    u32 full_n,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y;
    if (row >= m) return;
    u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    if (((cur_n & 3u) == 0u) && ((n_start & 3u) == 0u) && ((full_n & 3u) == 0u)
        && ((((u64)tile | (u64)dst) & 15ull) == 0ull)) {
        u32 col4 = col;
        if (col4 < (cur_n >> 2)) {
            ((float4*)(dst + (u64)row * full_n + n_start))[col4] =
                ((const float4*)(tile + (u64)row * cur_n))[col4];
        }
    } else if (col < cur_n) {
        dst[(u64)row * full_n + n_start + col] = tile[(u64)row * cur_n + col];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void copy_tile_strided_bf16(
    const u16* tile,
    u16* dst,
    u32 m,
    u32 cur_n,
    u32 n_start,
    u32 full_n,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y;
    if (row >= m) return;
    u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    if (((cur_n & 3u) == 0u) && ((n_start & 3u) == 0u) && ((full_n & 3u) == 0u)
        && ((((u64)tile | (u64)dst) & 7ull) == 0ull)) {
        u32 col4 = col;
        if (col4 < (cur_n >> 2)) {
            ((uint2*)(dst + (u64)row * full_n + n_start))[col4] =
                ((const uint2*)(tile + (u64)row * cur_n))[col4];
        }
    } else if (col < cur_n) {
        dst[(u64)row * full_n + n_start + col] = tile[(u64)row * cur_n + col];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void gdp_conv_prep(
    const float* proj,
    const float* conv_w,
    float* conv_state,
    const u64* conv_state_ptrs,
    float* y_out,
    u32 batch,
    u32 tokens_per_seq,
    u32 conv_cols,
    u32 proj_stride,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 seq = blockIdx.y;
    u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq >= batch || col >= conv_cols) return;

    float* st = conv_state_ptrs
        ? (float*)(conv_state_ptrs[seq])
        : (conv_state + (u64)seq * 3ull * conv_cols);

    float s0 = st[col];
    float s1 = st[(u64)conv_cols + col];
    float s2 = st[(u64)2ull * conv_cols + col];

    const float* w = conv_w + (u64)col * 4ull;
    float w0 = w[0];
    float w1 = w[1];
    float w2 = w[2];
    float w3 = w[3];

    for (u32 t = 0u; t < tokens_per_seq; ++t) {
        u32 global_t = seq * tokens_per_seq + t;
        float x = proj[(u64)global_t * proj_stride + col];
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        y_out[(u64)global_t * conv_cols + col] = silu_f(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    st[col] = s0;
    st[(u64)conv_cols + col] = s1;
    st[(u64)2ull * conv_cols + col] = s2;
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void gdp_conv_prep_prompt(
    const float* __restrict__ proj,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    const u64* __restrict__ conv_state_ptrs,
    float* __restrict__ y_out,
    u32 batch,
    u32 tokens_per_seq,
    u32 conv_cols,
    u32 proj_stride,
    u32 pdl
) {
    pdl_wait(pdl);
    proj = pdl_coherent(proj);
    u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    u32 t0 = blockIdx.y * 16u;
    u32 seq = blockIdx.z;
    if (seq >= batch || col >= conv_cols || t0 >= tokens_per_seq) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 t1 = t0 + 16u;
    if (t1 > tokens_per_seq) t1 = tokens_per_seq;
    const float* st = conv_state_ptrs
        ? (const float*)(conv_state_ptrs[seq])
        : (conv_state + (u64)seq * 3ull * conv_cols);
    const float* w = conv_w + (u64)col * 4ull;
    float w0 = w[0];
    float w1 = w[1];
    float w2 = w[2];
    float w3 = w[3];
    u64 seq_base = (u64)seq * tokens_per_seq;
    float s0 = (t0 >= 3u)
        ? proj[(seq_base + (u64)(t0 - 3u)) * proj_stride + col]
        : st[(u64)t0 * conv_cols + col];
    float s1 = (t0 >= 2u)
        ? proj[(seq_base + (u64)(t0 - 2u)) * proj_stride + col]
        : st[(u64)(t0 + 1u) * conv_cols + col];
    float s2 = (t0 >= 1u)
        ? proj[(seq_base + (u64)(t0 - 1u)) * proj_stride + col]
        : st[(u64)(t0 + 2u) * conv_cols + col];
    for (u32 t = t0; t < t1; ++t) {
        u64 gt = seq_base + t;
        float x = proj[gt * proj_stride + col];
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        y_out[gt * conv_cols + col] = silu_f(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void gdp_conv_state_update(
    const float* __restrict__ proj,
    float* __restrict__ conv_state,
    const u64* __restrict__ conv_state_ptrs,
    u32 batch,
    u32 tokens_per_seq,
    u32 conv_cols,
    u32 proj_stride,
    u32 pdl
) {
    pdl_wait(pdl);
    proj = pdl_coherent(proj);
    u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    u32 seq = blockIdx.y;
    if (seq >= batch || col >= conv_cols || tokens_per_seq < 3u) {
        pdl_launch_dependents(pdl);
        return;
    }
    float* st = conv_state_ptrs
        ? (float*)(conv_state_ptrs[seq])
        : (conv_state + (u64)seq * 3ull * conv_cols);
    u64 seq_end = (u64)seq * tokens_per_seq + tokens_per_seq;
    st[col] = proj[(seq_end - 3ull) * proj_stride + col];
    st[(u64)conv_cols + col] = proj[(seq_end - 2ull) * proj_stride + col];
    st[(u64)2ull * conv_cols + col] = proj[(seq_end - 1ull) * proj_stride + col];
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float4 load_f4_safe(const float* p, u32 lane, u32 dim, bool fast128) {
    if (fast128) {
        return ((const float4*)p)[lane];
    }
    u32 d = lane * 4u;
    float4 v;
    v.x = (d < dim) ? p[d] : 0.0f;
    v.y = (d + 1u < dim) ? p[d + 1u] : 0.0f;
    v.z = (d + 2u < dim) ? p[d + 2u] : 0.0f;
    v.w = (d + 3u < dim) ? p[d + 3u] : 0.0f;
    return v;
}

__device__ __forceinline__ void store_f4_safe(float* p, u32 lane, u32 dim, bool fast128, float4 v) {
    if (fast128) {
        ((float4*)p)[lane] = v;
        return;
    }
    u32 d = lane * 4u;
    if (d < dim) p[d] = v.x;
    if (d + 1u < dim) p[d + 1u] = v.y;
    if (d + 2u < dim) p[d + 2u] = v.z;
    if (d + 3u < dim) p[d + 3u] = v.w;
}

__device__ __forceinline__ float dot4_f(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float reduce4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

extern "C" __global__ void gdp_scan(
    const float* conv_y,
    const float* ab,
    const float* a_log,
    const float* dt_bias,
    float* s_state,
    const u64* s_state_ptrs,
    float* out,
    u32 batch,
    u32 tokens_per_seq,
    u32 n_heads,
    u32 qk_dim,
    u32 v_dim,
    u32 num_householder,
    u32 conv_cols,
    u32 ab_stride,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 h = blockIdx.x;
    u32 seq = blockIdx.y;
    if (h >= n_heads || seq >= batch) return;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 r = tid >> 2;
    u32 g = tid & 3u;
    bool active_r = (r < v_dim);

    float* S_head = (s_state_ptrs
        ? (float*)(s_state_ptrs[seq])
        : (s_state + (u64)seq * n_heads * v_dim * qk_dim))
        + (u64)h * v_dim * qk_dim;

    bool s_fast128 = (qk_dim == 128u) && (((u64)S_head & 15ull) == 0ull);
    bool cy_fast128 = (qk_dim == 128u) && ((conv_cols & 3u) == 0u) && (((u64)conv_y & 15ull) == 0ull);

    float4 s_reg[8];
    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        if (active_r) {
            s_reg[c] = load_f4_safe(S_head + (u64)r * qk_dim, c * 4u + g, qk_dim, s_fast128);
        } else {
            s_reg[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ float4 s_q4[32];
    __shared__ float4 s_k4[3][32];
    __shared__ float s_v[3][64];
    __shared__ float s_beta[3];
    __shared__ float s_decay;

    u32 k_off = n_heads * qk_dim;
    u32 v_off = k_off + n_heads * num_householder * qk_dim;
    float q_scale = rsqrtf((float)qk_dim);

    for (u32 t = 0u; t < tokens_per_seq; ++t) {
        u32 global_t = seq * tokens_per_seq + t;
        const float* cy = conv_y + (u64)global_t * conv_cols;
        const float* ab_row = ab + (u64)global_t * ab_stride;

        if (warp_id == 0u) {
            float4 qv = load_f4_safe(cy + (u64)h * qk_dim, lane, qk_dim, cy_fast128);
            float inv = rsqrtf(warp_reduce_sum(dot4_f(qv, qv)) + 1e-6f);
            s_q4[lane] = make_float4(qv.x * inv, qv.y * inv, qv.z * inv, qv.w * inv);
        } else if (warp_id >= 1u && warp_id <= num_householder) {
            u32 j = warp_id - 1u;
            float4 kv = load_f4_safe(
                cy + k_off + ((u64)h * num_householder + j) * qk_dim,
                lane,
                qk_dim,
                cy_fast128
            );
            float inv = rsqrtf(warp_reduce_sum(dot4_f(kv, kv)) + 1e-6f);
            s_k4[j][lane] = make_float4(kv.x * inv, kv.y * inv, kv.z * inv, kv.w * inv);
        }

        if (tid < v_dim) {
            for (u32 j = 0u; j < num_householder; ++j) {
                s_v[j][tid] = cy[v_off + ((u64)h * num_householder + j) * v_dim + tid];
            }
        }
        if (tid == 0u) {
            float a_val = ab_row[h];
            float g_val = expf(a_log[h]) * softplus_f(a_val + dt_bias[h]);
            s_decay = expf(-g_val);
        }
        if (tid < num_householder) {
            s_beta[tid] = sigmoid_f(ab_row[n_heads + h * num_householder + tid]);
        }
        __syncthreads();

        float decay = s_decay;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            s_reg[c].x *= decay;
            s_reg[c].y *= decay;
            s_reg[c].z *= decay;
            s_reg[c].w *= decay;
        }

        for (u32 j = 0u; j < num_householder; ++j) {
            float sk = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                sk += dot4_f(s_reg[c], s_k4[j][c * 4u + g]);
            }
            sk = reduce4_sum(sk);
            float delta = active_r ? (s_beta[j] * (s_v[j][r] - sk)) : 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                float4 kv = s_k4[j][c * 4u + g];
                s_reg[c].x += delta * kv.x;
                s_reg[c].y += delta * kv.y;
                s_reg[c].z += delta * kv.z;
                s_reg[c].w += delta * kv.w;
            }
        }

        float o_dot = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            o_dot += dot4_f(s_reg[c], s_q4[c * 4u + g]);
        }
        o_dot = reduce4_sum(o_dot) * q_scale;
        if (active_r && g == 0u) {
            out[((u64)global_t * n_heads + h) * v_dim + r] = o_dot;
        }
        __syncthreads();
    }

    if (active_r) {
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            store_f4_safe(S_head + (u64)r * qk_dim, c * 4u + g, qk_dim, s_fast128, s_reg[c]);
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void gdp_gram(
    const float* conv_y,
    const float* ab,
    const float* a_log,
    const float* dt_bias,
    float* q_normed,
    float* k_normed,
    float* v_out,
    float* decay_out,
    float* beta_out,
    float* gram_kk,
    float* gram_kq,
    u32 batch,
    u32 tokens_per_seq,
    u32 n_heads,
    u32 qk_dim,
    u32 v_dim,
    u32 conv_cols,
    u32 ab_stride,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 c_idx = blockIdx.x;
    u32 h = blockIdx.y;
    u32 seq = blockIdx.z;
    u32 n_chunks = (tokens_per_seq + 15u) >> 4;
    if (c_idx >= n_chunks || h >= n_heads || seq >= batch) return;

    u32 t_start = c_idx * 16u;
    u32 len = tokens_per_seq - t_start;
    if (len > 16u) len = 16u;
    u32 n_keys = len * 3u;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    union KqOrW {
        struct {
            float kT[128][49];
            float qT[128][17];
        } kq;
        float W[48][49];
    };
    __shared__ KqOrW u_mem;
    __shared__ float s_L[48][49];
    __shared__ float s_gkq[16][49];
    __shared__ float s_decay[16];
    __shared__ float s_beta[48];
    __shared__ float s_D[16][16];

    u32 k_off = n_heads * qk_dim;
    u32 v_off = k_off + n_heads * 3u * qk_dim;
    u64 head_base_t = ((u64)seq * n_heads + h) * tokens_per_seq;
    bool cy_fast128 = (qk_dim == 128u) && ((conv_cols & 3u) == 0u) && (((u64)conv_y & 15ull) == 0ull);
    bool qn_fast128 = (qk_dim == 128u) && (((u64)q_normed & 15ull) == 0ull);
    bool kn_fast128 = (qk_dim == 128u) && (((u64)k_normed & 15ull) == 0ull);
    bool v_fast64 = (v_dim == 64u) && ((conv_cols & 3u) == 0u) && ((v_off & 3u) == 0u)
        && (((u64)conv_y & 15ull) == 0ull) && (((u64)v_out & 15ull) == 0ull);
    float alog_exp = expf(a_log[h]);
    float dt_b = dt_bias[h];

    for (u32 ti = warp_id; ti < 16u; ti += 8u) {
        u32 d4 = lane * 4u;
        if (ti < len) {
            u32 global_t = seq * tokens_per_seq + t_start + ti;
            const float* cy = conv_y + (u64)global_t * conv_cols;
            const float* ab_row = ab + (u64)global_t * ab_stride;

            float4 qv = load_f4_safe(cy + (u64)h * qk_dim, lane, qk_dim, cy_fast128);
            float invq = rsqrtf(warp_reduce_sum(dot4_f(qv, qv)) + 1e-6f);
            float4 qn = make_float4(qv.x * invq, qv.y * invq, qv.z * invq, qv.w * invq);
            store_f4_safe(q_normed + (head_base_t + t_start + ti) * qk_dim, lane, qk_dim, qn_fast128, qn);
            u_mem.kq.qT[d4 + 0u][ti] = qn.x;
            u_mem.kq.qT[d4 + 1u][ti] = qn.y;
            u_mem.kq.qT[d4 + 2u][ti] = qn.z;
            u_mem.kq.qT[d4 + 3u][ti] = qn.w;

            #pragma unroll
            for (u32 j = 0u; j < 3u; ++j) {
                float4 kv = load_f4_safe(cy + k_off + ((u64)h * 3u + j) * qk_dim, lane, qk_dim, cy_fast128);
                float invk = rsqrtf(warp_reduce_sum(dot4_f(kv, kv)) + 1e-6f);
                float4 kn = make_float4(kv.x * invk, kv.y * invk, kv.z * invk, kv.w * invk);
                u32 p = ti * 3u + j;
                store_f4_safe(
                    k_normed + (head_base_t * 3ull + (u64)(t_start + ti) * 3ull + j) * qk_dim,
                    lane,
                    qk_dim,
                    kn_fast128,
                    kn
                );
                u_mem.kq.kT[d4 + 0u][p] = kn.x;
                u_mem.kq.kT[d4 + 1u][p] = kn.y;
                u_mem.kq.kT[d4 + 2u][p] = kn.z;
                u_mem.kq.kT[d4 + 3u][p] = kn.w;

                u64 v_dst = (head_base_t * 3ull + (u64)(t_start + ti) * 3ull + j) * v_dim;
                const float* v_src = cy + v_off + ((u64)h * 3u + j) * v_dim;
                if (v_fast64) {
                    if (lane < 16u) {
                        ((float4*)(v_out + v_dst))[lane] = ((const float4*)v_src)[lane];
                    }
                } else {
                    for (u32 d = lane; d < v_dim; d += 32u) {
                        v_out[v_dst + d] = v_src[d];
                    }
                }
                if (lane == 0u) {
                    float b = sigmoid_f(ab_row[n_heads + h * 3u + j]);
                    beta_out[head_base_t * 3ull + (u64)(t_start + ti) * 3ull + j] = b;
                    s_beta[p] = b;
                }
            }
            if (lane == 0u) {
                float g = alog_exp * softplus_f(ab_row[h] + dt_b);
                float dec = expf(-g);
                decay_out[head_base_t + t_start + ti] = dec;
                s_decay[ti] = dec;
            }
        } else {
            u_mem.kq.qT[d4 + 0u][ti] = 0.0f;
            u_mem.kq.qT[d4 + 1u][ti] = 0.0f;
            u_mem.kq.qT[d4 + 2u][ti] = 0.0f;
            u_mem.kq.qT[d4 + 3u][ti] = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 3u; ++j) {
                u32 p = ti * 3u + j;
                u_mem.kq.kT[d4 + 0u][p] = 0.0f;
                u_mem.kq.kT[d4 + 1u][p] = 0.0f;
                u_mem.kq.kT[d4 + 2u][p] = 0.0f;
                u_mem.kq.kT[d4 + 3u][p] = 0.0f;
                if (lane == 0u) s_beta[p] = 0.0f;
            }
            if (lane == 0u) s_decay[ti] = 1.0f;
        }
    }
    __syncthreads();

    if (tid < 16u) {
        float prod = 1.0f;
        for (u32 t2 = tid; t2 < 16u; ++t2) {
            if (t2 > tid && t2 < len) prod *= s_decay[t2];
            s_D[tid][t2] = (t2 < len) ? prod : 0.0f;
        }
    }
    __syncthreads();

    for (u32 qidx = tid; qidx < 12u * 48u; qidx += 256u) {
        u32 p2_base = (qidx / 48u) * 4u;
        u32 p1 = qidx - (p2_base >> 2) * 48u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (p1 < p2_base + 3u && p1 < n_keys) {
            #pragma unroll 8
            for (u32 d = 0u; d < qk_dim; ++d) {
                float b = u_mem.kq.kT[d][p1];
                a0 += u_mem.kq.kT[d][p2_base + 0u] * b;
                a1 += u_mem.kq.kT[d][p2_base + 1u] * b;
                a2 += u_mem.kq.kT[d][p2_base + 2u] * b;
                a3 += u_mem.kq.kT[d][p2_base + 3u] * b;
            }
        }
        u32 t1 = p1 / 3u;
        s_L[p2_base + 0u][p1] = (p1 < p2_base + 0u && p2_base + 0u < n_keys)
            ? (a0 * s_beta[p2_base + 0u] * s_D[t1][(p2_base + 0u) / 3u]) : 0.0f;
        s_L[p2_base + 1u][p1] = (p1 < p2_base + 1u && p2_base + 1u < n_keys)
            ? (a1 * s_beta[p2_base + 1u] * s_D[t1][(p2_base + 1u) / 3u]) : 0.0f;
        s_L[p2_base + 2u][p1] = (p1 < p2_base + 2u && p2_base + 2u < n_keys)
            ? (a2 * s_beta[p2_base + 2u] * s_D[t1][(p2_base + 2u) / 3u]) : 0.0f;
        s_L[p2_base + 3u][p1] = (p1 < p2_base + 3u && p2_base + 3u < n_keys)
            ? (a3 * s_beta[p2_base + 3u] * s_D[t1][(p2_base + 3u) / 3u]) : 0.0f;
    }

    if (tid < 4u * 48u) {
        u32 t2_base = (tid / 48u) * 4u;
        u32 p1 = tid - (t2_base >> 2) * 48u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (p1 < (t2_base + 4u) * 3u && p1 < n_keys) {
            #pragma unroll 8
            for (u32 d = 0u; d < qk_dim; ++d) {
                float b = u_mem.kq.kT[d][p1];
                a0 += u_mem.kq.qT[d][t2_base + 0u] * b;
                a1 += u_mem.kq.qT[d][t2_base + 1u] * b;
                a2 += u_mem.kq.qT[d][t2_base + 2u] * b;
                a3 += u_mem.kq.qT[d][t2_base + 3u] * b;
            }
        }
        u32 t1 = p1 / 3u;
        s_gkq[t2_base + 0u][p1] = (t2_base + 0u < len && p1 < (t2_base + 1u) * 3u)
            ? (a0 * s_D[t1][t2_base + 0u]) : 0.0f;
        s_gkq[t2_base + 1u][p1] = (t2_base + 1u < len && p1 < (t2_base + 2u) * 3u)
            ? (a1 * s_D[t1][t2_base + 1u]) : 0.0f;
        s_gkq[t2_base + 2u][p1] = (t2_base + 2u < len && p1 < (t2_base + 3u) * 3u)
            ? (a2 * s_D[t1][t2_base + 2u]) : 0.0f;
        s_gkq[t2_base + 3u][p1] = (t2_base + 3u < len && p1 < (t2_base + 4u) * 3u)
            ? (a3 * s_D[t1][t2_base + 3u]) : 0.0f;
    }
    __syncthreads();

    if (tid < 48u) {
        u32 col = tid;
        for (u32 p = 0u; p < col; ++p) u_mem.W[p][col] = 0.0f;
        if (col < n_keys) {
            u_mem.W[col][col] = 1.0f;
            for (u32 p = col + 1u; p < n_keys; ++p) {
                float acc = 0.0f;
                for (u32 q = col; q < p; ++q) {
                    acc += s_L[p][q] * u_mem.W[q][col];
                }
                u_mem.W[p][col] = -acc;
            }
            for (u32 p = n_keys; p < 48u; ++p) u_mem.W[p][col] = 0.0f;
        } else {
            for (u32 p = col; p < 48u; ++p) u_mem.W[p][col] = 0.0f;
        }
    }
    __syncthreads();

    u64 gkk_base = (((u64)seq * n_heads + h) * n_chunks + c_idx) * (48ull * 48ull);
    u64 gkq_base = (((u64)seq * n_heads + h) * n_chunks + c_idx) * (48ull * 16ull);
    bool gkk_f4 = (((u64)gram_kk & 15ull) == 0ull);
    bool gkq_f4 = (((u64)gram_kq & 15ull) == 0ull);

    if (gkk_f4) {
        float4* dst4 = (float4*)(gram_kk + gkk_base);
        for (u32 idx4 = tid; idx4 < (48u * 48u) / 4u; idx4 += 256u) {
            u32 base = idx4 * 4u;
            u32 p = base / 48u;
            u32 q0 = base - p * 48u;
            float dp = (p < n_keys) ? s_D[p / 3u][len - 1u] : 0.0f;
            float4 v;
            v.x = (p < n_keys && q0 + 0u <= p) ? (u_mem.W[p][q0 + 0u] * dp * s_beta[q0 + 0u]) : 0.0f;
            v.y = (p < n_keys && q0 + 1u <= p) ? (u_mem.W[p][q0 + 1u] * dp * s_beta[q0 + 1u]) : 0.0f;
            v.z = (p < n_keys && q0 + 2u <= p) ? (u_mem.W[p][q0 + 2u] * dp * s_beta[q0 + 2u]) : 0.0f;
            v.w = (p < n_keys && q0 + 3u <= p) ? (u_mem.W[p][q0 + 3u] * dp * s_beta[q0 + 3u]) : 0.0f;
            dst4[idx4] = v;
        }
    } else {
        for (u32 idx = tid; idx < 48u * 48u; idx += 256u) {
            u32 p = idx / 48u;
            u32 q = idx - p * 48u;
            float val = (p < n_keys && q <= p)
                ? (u_mem.W[p][q] * s_D[p / 3u][len - 1u] * s_beta[q]) : 0.0f;
            gram_kk[gkk_base + idx] = val;
        }
    }

    if (gkq_f4) {
        float4* dst4 = (float4*)(gram_kq + gkq_base);
        for (u32 idx4 = tid; idx4 < (16u * 48u) / 4u; idx4 += 256u) {
            u32 base = idx4 * 4u;
            u32 ti = base / 48u;
            u32 q0 = base - ti * 48u;
            u32 lim = (ti + 1u) * 3u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (ti < len && q0 < lim) {
                for (u32 p = q0; p < lim; ++p) {
                    float g = s_gkq[ti][p];
                    a0 += g * u_mem.W[p][q0 + 0u];
                    a1 += g * u_mem.W[p][q0 + 1u];
                    a2 += g * u_mem.W[p][q0 + 2u];
                    a3 += g * u_mem.W[p][q0 + 3u];
                }
            }
            float4 v;
            v.x = (ti < len && q0 + 0u < lim) ? (a0 * s_beta[q0 + 0u]) : 0.0f;
            v.y = (ti < len && q0 + 1u < lim) ? (a1 * s_beta[q0 + 1u]) : 0.0f;
            v.z = (ti < len && q0 + 2u < lim) ? (a2 * s_beta[q0 + 2u]) : 0.0f;
            v.w = (ti < len && q0 + 3u < lim) ? (a3 * s_beta[q0 + 3u]) : 0.0f;
            dst4[idx4] = v;
        }
    } else {
        for (u32 idx = tid; idx < 16u * 48u; idx += 256u) {
            u32 ti = idx / 48u;
            u32 q = idx - ti * 48u;
            float acc = 0.0f;
            u32 lim = (ti + 1u) * 3u;
            if (ti < len && q < lim) {
                for (u32 p = q; p < lim; ++p) {
                    acc += s_gkq[ti][p] * u_mem.W[p][q];
                }
                acc *= s_beta[q];
            }
            gram_kq[gkq_base + idx] = acc;
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float dot2_f(float2 a, float2 b) {
    return a.x * b.x + a.y * b.y;
}

__device__ __forceinline__ void gdp_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 s = (u32)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr));
#else
    (void)smem_ptr;
    (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void gdp_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" :::);
}

__device__ __forceinline__ void gdp_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void reduce8_batch6(
    float& a0, float& a1, float& a2,
    float& b0, float& b1, float& b2
) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 4);
    a2 += __shfl_xor_sync(0xffffffffu, a2, 4);
    b0 += __shfl_xor_sync(0xffffffffu, b0, 4);
    b1 += __shfl_xor_sync(0xffffffffu, b1, 4);
    b2 += __shfl_xor_sync(0xffffffffu, b2, 4);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    a2 += __shfl_xor_sync(0xffffffffu, a2, 2);
    b0 += __shfl_xor_sync(0xffffffffu, b0, 2);
    b1 += __shfl_xor_sync(0xffffffffu, b1, 2);
    b2 += __shfl_xor_sync(0xffffffffu, b2, 2);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a2 += __shfl_xor_sync(0xffffffffu, a2, 1);
    b0 += __shfl_xor_sync(0xffffffffu, b0, 1);
    b1 += __shfl_xor_sync(0xffffffffu, b1, 1);
    b2 += __shfl_xor_sync(0xffffffffu, b2, 1);
}

__device__ __forceinline__ void reduce8_batch8(
    float& a0, float& a1, float& a2, float& a3,
    float& b0, float& b1, float& b2, float& b3
) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 4);
    a2 += __shfl_xor_sync(0xffffffffu, a2, 4);
    a3 += __shfl_xor_sync(0xffffffffu, a3, 4);
    b0 += __shfl_xor_sync(0xffffffffu, b0, 4);
    b1 += __shfl_xor_sync(0xffffffffu, b1, 4);
    b2 += __shfl_xor_sync(0xffffffffu, b2, 4);
    b3 += __shfl_xor_sync(0xffffffffu, b3, 4);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    a2 += __shfl_xor_sync(0xffffffffu, a2, 2);
    a3 += __shfl_xor_sync(0xffffffffu, a3, 2);
    b0 += __shfl_xor_sync(0xffffffffu, b0, 2);
    b1 += __shfl_xor_sync(0xffffffffu, b1, 2);
    b2 += __shfl_xor_sync(0xffffffffu, b2, 2);
    b3 += __shfl_xor_sync(0xffffffffu, b3, 2);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a2 += __shfl_xor_sync(0xffffffffu, a2, 1);
    a3 += __shfl_xor_sync(0xffffffffu, a3, 1);
    b0 += __shfl_xor_sync(0xffffffffu, b0, 1);
    b1 += __shfl_xor_sync(0xffffffffu, b1, 1);
    b2 += __shfl_xor_sync(0xffffffffu, b2, 1);
    b3 += __shfl_xor_sync(0xffffffffu, b3, 1);
}

extern "C" __global__ __launch_bounds__(64, 2) void gdp_scan_prompt(
    const float* q_normed,
    const float* k_normed,
    const float* v_in,
    const float* decay_in,
    const float* beta_in,
    const float* gram_kk,
    const float* gram_kq,
    float* s_state,
    const u64* s_state_ptrs,
    float* out,
    u32 batch,
    u32 tokens_per_seq,
    u32 n_heads,
    u32 qk_dim,
    u32 v_dim,
    u32 pdl
) {
    pdl_wait(pdl);
    (void)beta_in;
    u32 h = blockIdx.x;
    u32 v_blk = blockIdx.y;
    u32 seq = blockIdx.z;
    if (h >= n_heads || seq >= batch) return;
    u32 v_base = v_blk * 16u;
    if (v_base >= v_dim) return;

    u32 tid = threadIdx.x;
    u32 rg = tid >> 3;
    u32 cg = tid & 7u;
    u32 rl0 = rg * 2u;
    u32 r0 = v_base + rl0;
    bool act0 = (r0 < v_dim);
    bool act1 = (r0 + 1u < v_dim);

    float* S_head = (s_state_ptrs
        ? (float*)(s_state_ptrs[seq])
        : (s_state + (u64)seq * n_heads * v_dim * qk_dim))
        + (u64)h * v_dim * qk_dim;

    bool s_fast128 = (qk_dim == 128u) && (((u64)S_head & 15ull) == 0ull);
    bool k_fast128 = (qk_dim == 128u) && (((u64)k_normed & 15ull) == 0ull);
    bool q_fast128 = (qk_dim == 128u) && (((u64)q_normed & 15ull) == 0ull);
    bool v_fast16 = (v_base + 16u <= v_dim) && ((v_dim & 3u) == 0u) && (((u64)v_in & 15ull) == 0ull);
    bool gkk_fast = (((u64)gram_kk & 15ull) == 0ull);
    bool gkq_fast = (((u64)gram_kq & 15ull) == 0ull);
    bool out_fast4 = (v_base + 16u <= v_dim) && ((v_dim & 3u) == 0u) && (((u64)out & 15ull) == 0ull);

    float2 s0[8];
    float2 s1[8];
    if (s_fast128) {
        const float2* sr0 = (const float2*)(S_head + (u64)r0 * 128ull);
        const float2* sr1 = (const float2*)(S_head + (u64)(r0 + 1u) * 128ull);
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            s0[c] = act0 ? sr0[c * 8u + cg] : make_float2(0.0f, 0.0f);
            s1[c] = act1 ? sr1[c * 8u + cg] : make_float2(0.0f, 0.0f);
        }
    } else {
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            u32 d = (c * 8u + cg) * 2u;
            s0[c].x = (act0 && d < qk_dim) ? S_head[(u64)r0 * qk_dim + d] : 0.0f;
            s0[c].y = (act0 && d + 1u < qk_dim) ? S_head[(u64)r0 * qk_dim + d + 1u] : 0.0f;
            s1[c].x = (act1 && d < qk_dim) ? S_head[(u64)(r0 + 1u) * qk_dim + d] : 0.0f;
            s1[c].y = (act1 && d + 1u < qk_dim) ? S_head[(u64)(r0 + 1u) * qk_dim + d + 1u] : 0.0f;
        }
    }

    __shared__ __align__(16) float2 s_k2[48][64];
    union QOrW {
        float2 q2[16][64];
        struct {
            float wfin[48][48];
            float mout[16][48];
        } wy;
    };
    __shared__ __align__(16) QOrW s_qw;
    __shared__ __align__(16) float s_rhs[48][20];
    __shared__ float s_alpha[48][17];
    __shared__ float s_sdq[16][17];
    __shared__ float s_pinit[16];

    u64 head_base_t = ((u64)seq * n_heads + h) * tokens_per_seq;
    u32 n_chunks = (tokens_per_seq + 15u) >> 4;
    float q_scale = rsqrtf((float)qk_dim);

    for (u32 c_idx = 0u; c_idx < n_chunks; ++c_idx) {
        u32 t_start = c_idx * 16u;
        u32 len = tokens_per_seq - t_start;
        if (len > 16u) len = 16u;
        u32 n_keys = len * 3u;

        if (tid == 0u) {
            float p0 = 1.0f;
            for (u32 t2 = 0u; t2 < len; ++t2) {
                p0 *= decay_in[head_base_t + t_start + t2];
                s_pinit[t2] = p0;
            }
        }

        u64 k_chunk_base = (head_base_t * 3ull + (u64)t_start * 3ull) * qk_dim;
        u64 q_chunk_base = (head_base_t + t_start) * qk_dim;
        u64 v_chunk_base = (head_base_t * 3ull + (u64)t_start * 3ull) * v_dim;

        bool used_cp = false;
        if (k_fast128) {
            const float4* k4 = (const float4*)(k_normed + k_chunk_base);
            float4* sk4 = (float4*)&s_k2[0][0];
            for (u32 idx = tid; idx < n_keys * 32u; idx += 64u) {
                gdp_cp_async_16(sk4 + idx, k4 + idx);
            }
            used_cp = true;
        } else {
            for (u32 idx = tid; idx < n_keys * 64u; idx += 64u) {
                u32 p = idx >> 6;
                u32 col = idx & 63u;
                u32 d = col * 2u;
                const float* kr = k_normed + k_chunk_base + (u64)p * qk_dim;
                s_k2[p][col] = make_float2(
                    (d < qk_dim) ? kr[d] : 0.0f,
                    (d + 1u < qk_dim) ? kr[d + 1u] : 0.0f
                );
            }
        }
        if (q_fast128) {
            const float4* q4 = (const float4*)(q_normed + q_chunk_base);
            float4* sq4 = (float4*)&s_qw.q2[0][0];
            for (u32 idx = tid; idx < len * 32u; idx += 64u) {
                gdp_cp_async_16(sq4 + idx, q4 + idx);
            }
            used_cp = true;
        } else {
            for (u32 idx = tid; idx < len * 64u; idx += 64u) {
                u32 t = idx >> 6;
                u32 col = idx & 63u;
                u32 d = col * 2u;
                const float* qr = q_normed + q_chunk_base + (u64)t * qk_dim;
                s_qw.q2[t][col] = make_float2(
                    (d < qk_dim) ? qr[d] : 0.0f,
                    (d + 1u < qk_dim) ? qr[d + 1u] : 0.0f
                );
            }
        }
        if (v_fast16) {
            for (u32 idx = tid; idx < n_keys * 4u; idx += 64u) {
                u32 p = idx >> 2;
                u32 c4 = idx & 3u;
                gdp_cp_async_16(&s_rhs[p][c4 * 4u], v_in + v_chunk_base + (u64)p * v_dim + v_base + c4 * 4u);
            }
            used_cp = true;
        } else {
            for (u32 idx = tid; idx < n_keys * 16u; idx += 64u) {
                u32 p = idx >> 4;
                u32 rl = idx & 15u;
                s_rhs[p][rl] = (v_base + rl < v_dim)
                    ? v_in[v_chunk_base + (u64)p * v_dim + v_base + rl] : 0.0f;
            }
        }
        if (used_cp) {
            gdp_cp_async_commit();
            gdp_cp_async_wait_0();
        }
        __syncthreads();

        for (u32 ti = 0u; ti < len; ++ti) {
            float pi = s_pinit[ti];
            u32 pb = ti * 3u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                u32 col = c * 8u + cg;
                float2 k0 = s_k2[pb + 0u][col];
                float2 k1 = s_k2[pb + 1u][col];
                float2 k2 = s_k2[pb + 2u][col];
                a0 += dot2_f(s0[c], k0);
                a1 += dot2_f(s0[c], k1);
                a2 += dot2_f(s0[c], k2);
                b0 += dot2_f(s1[c], k0);
                b1 += dot2_f(s1[c], k1);
                b2 += dot2_f(s1[c], k2);
            }
            reduce8_batch6(a0, a1, a2, b0, b1, b2);
            if (cg == 0u) {
                s_rhs[pb + 0u][rl0] -= pi * a0;
                s_rhs[pb + 1u][rl0] -= pi * a1;
                s_rhs[pb + 2u][rl0] -= pi * a2;
                s_rhs[pb + 0u][rl0 + 1u] -= pi * b0;
                s_rhs[pb + 1u][rl0 + 1u] -= pi * b1;
                s_rhs[pb + 2u][rl0 + 1u] -= pi * b2;
            }
        }

        for (u32 q0 = 0u; q0 < len; q0 += 4u) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            bool h1 = (q0 + 1u < len);
            bool h2 = (q0 + 2u < len);
            bool h3 = (q0 + 3u < len);
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                u32 col = c * 8u + cg;
                float2 qv0 = s_qw.q2[q0 + 0u][col];
                a0 += dot2_f(s0[c], qv0);
                b0 += dot2_f(s1[c], qv0);
                if (h1) {
                    float2 qv1 = s_qw.q2[q0 + 1u][col];
                    a1 += dot2_f(s0[c], qv1);
                    b1 += dot2_f(s1[c], qv1);
                }
                if (h2) {
                    float2 qv2 = s_qw.q2[q0 + 2u][col];
                    a2 += dot2_f(s0[c], qv2);
                    b2 += dot2_f(s1[c], qv2);
                }
                if (h3) {
                    float2 qv3 = s_qw.q2[q0 + 3u][col];
                    a3 += dot2_f(s0[c], qv3);
                    b3 += dot2_f(s1[c], qv3);
                }
            }
            reduce8_batch8(a0, a1, a2, a3, b0, b1, b2, b3);
            if (cg == 0u) {
                s_sdq[q0 + 0u][rl0] = a0;
                s_sdq[q0 + 0u][rl0 + 1u] = b0;
                if (h1) {
                    s_sdq[q0 + 1u][rl0] = a1;
                    s_sdq[q0 + 1u][rl0 + 1u] = b1;
                }
                if (h2) {
                    s_sdq[q0 + 2u][rl0] = a2;
                    s_sdq[q0 + 2u][rl0 + 1u] = b2;
                }
                if (h3) {
                    s_sdq[q0 + 3u][rl0] = a3;
                    s_sdq[q0 + 3u][rl0 + 1u] = b3;
                }
            }
        }
        __syncthreads();

        u64 gkk_base = (((u64)seq * n_heads + h) * n_chunks + c_idx) * (48ull * 48ull);
        u64 gkq_base = (((u64)seq * n_heads + h) * n_chunks + c_idx) * (48ull * 16ull);
        bool used_cp_wy = false;
        if (gkk_fast) {
            const float4* wf4 = (const float4*)(gram_kk + gkk_base);
            float4* swf4 = (float4*)&s_qw.wy.wfin[0][0];
            for (u32 idx = tid; idx < 576u; idx += 64u) {
                gdp_cp_async_16(swf4 + idx, wf4 + idx);
            }
            used_cp_wy = true;
        } else {
            for (u32 idx = tid; idx < 48u * 48u; idx += 64u) {
                s_qw.wy.wfin[idx / 48u][idx % 48u] = gram_kk[gkk_base + idx];
            }
        }
        if (gkq_fast) {
            const float4* mo4 = (const float4*)(gram_kq + gkq_base);
            float4* smo4 = (float4*)&s_qw.wy.mout[0][0];
            for (u32 idx = tid; idx < 192u; idx += 64u) {
                gdp_cp_async_16(smo4 + idx, mo4 + idx);
            }
            used_cp_wy = true;
        } else {
            for (u32 idx = tid; idx < 16u * 48u; idx += 64u) {
                s_qw.wy.mout[idx / 48u][idx % 48u] = gram_kq[gkq_base + idx];
            }
        }
        if (used_cp_wy) {
            gdp_cp_async_commit();
            gdp_cp_async_wait_0();
        }
        __syncthreads();

        for (u32 idx = tid; idx < n_keys * 4u; idx += 64u) {
            u32 p = idx >> 2;
            u32 rl = (idx & 3u) * 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll 4
            for (u32 q = 0u; q <= p; ++q) {
                float w = s_qw.wy.wfin[p][q];
                a0 += w * s_rhs[q][rl + 0u];
                a1 += w * s_rhs[q][rl + 1u];
                a2 += w * s_rhs[q][rl + 2u];
                a3 += w * s_rhs[q][rl + 3u];
            }
            s_alpha[p][rl + 0u] = a0;
            s_alpha[p][rl + 1u] = a1;
            s_alpha[p][rl + 2u] = a2;
            s_alpha[p][rl + 3u] = a3;
        }
        for (u32 idx = tid; idx < len * 4u; idx += 64u) {
            u32 ti = idx >> 2;
            u32 rl = (idx & 3u) * 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            u32 lim = (ti + 1u) * 3u;
            #pragma unroll 4
            for (u32 q = 0u; q < lim; ++q) {
                float m = s_qw.wy.mout[ti][q];
                a0 += m * s_rhs[q][rl + 0u];
                a1 += m * s_rhs[q][rl + 1u];
                a2 += m * s_rhs[q][rl + 2u];
                a3 += m * s_rhs[q][rl + 3u];
            }
            float pi = s_pinit[ti];
            u32 global_t = seq * tokens_per_seq + t_start + ti;
            float* op = out + ((u64)global_t * n_heads + h) * v_dim + v_base + rl;
            float o0 = (pi * s_sdq[ti][rl + 0u] + a0) * q_scale;
            float o1 = (pi * s_sdq[ti][rl + 1u] + a1) * q_scale;
            float o2 = (pi * s_sdq[ti][rl + 2u] + a2) * q_scale;
            float o3 = (pi * s_sdq[ti][rl + 3u] + a3) * q_scale;
            if (out_fast4) {
                *(float4*)op = make_float4(o0, o1, o2, o3);
            } else {
                if (v_base + rl + 0u < v_dim) op[0] = o0;
                if (v_base + rl + 1u < v_dim) op[1] = o1;
                if (v_base + rl + 2u < v_dim) op[2] = o2;
                if (v_base + rl + 3u < v_dim) op[3] = o3;
            }
        }
        __syncthreads();

        float fs = s_pinit[len - 1u];
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            s0[c].x *= fs;
            s0[c].y *= fs;
            s1[c].x *= fs;
            s1[c].y *= fs;
        }
        for (u32 p0 = 0u; p0 < n_keys; p0 += 3u) {
            float a0 = s_alpha[p0 + 0u][rl0];
            float a1 = s_alpha[p0 + 1u][rl0];
            float a2 = s_alpha[p0 + 2u][rl0];
            float b0 = s_alpha[p0 + 0u][rl0 + 1u];
            float b1 = s_alpha[p0 + 1u][rl0 + 1u];
            float b2 = s_alpha[p0 + 2u][rl0 + 1u];
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                u32 col = c * 8u + cg;
                float2 k0 = s_k2[p0 + 0u][col];
                float2 k1 = s_k2[p0 + 1u][col];
                float2 k2 = s_k2[p0 + 2u][col];
                s0[c].x += a0 * k0.x + a1 * k1.x + a2 * k2.x;
                s0[c].y += a0 * k0.y + a1 * k1.y + a2 * k2.y;
                s1[c].x += b0 * k0.x + b1 * k1.x + b2 * k2.x;
                s1[c].y += b0 * k0.y + b1 * k1.y + b2 * k2.y;
            }
        }
        __syncthreads();
    }

    if (s_fast128) {
        float2* sw0 = (float2*)(S_head + (u64)r0 * 128ull);
        float2* sw1 = (float2*)(S_head + (u64)(r0 + 1u) * 128ull);
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            if (act0) sw0[c * 8u + cg] = s0[c];
            if (act1) sw1[c * 8u + cg] = s1[c];
        }
    } else {
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            u32 d = (c * 8u + cg) * 2u;
            if (act0 && d < qk_dim) S_head[(u64)r0 * qk_dim + d] = s0[c].x;
            if (act0 && d + 1u < qk_dim) S_head[(u64)r0 * qk_dim + d + 1u] = s0[c].y;
            if (act1 && d < qk_dim) S_head[(u64)(r0 + 1u) * qk_dim + d] = s1[c].x;
            if (act1 && d + 1u < qk_dim) S_head[(u64)(r0 + 1u) * qk_dim + d + 1u] = s1[c].y;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void gdp_gate_norm(
    const float* o,
    const float* z,
    const float* norm_weight,
    float* out,
    u32 num_tokens,
    u32 n_heads,
    u32 head_dim,
    u32 z_stride,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    u32 h = blockIdx.y;
    if (tok >= num_tokens || h >= n_heads) return;
    u32 lane = threadIdx.x;
    if (lane >= 32u) return;

    u64 o_base = ((u64)tok * n_heads + h) * head_dim;
    u64 z_base = (u64)tok * z_stride + (u64)h * head_dim;
    u64 w_base = (u64)h * head_dim;

    float t0 = 0.0f;
    float t1 = 0.0f;
    float sq = 0.0f;
    if (lane < head_dim) {
        t0 = o[o_base + lane] * silu_f(z[z_base + lane]);
        sq += t0 * t0;
    }
    if (lane + 32u < head_dim) {
        t1 = o[o_base + lane + 32u] * silu_f(z[z_base + lane + 32u]);
        sq += t1 * t1;
    }
    float inv = rsqrtf(warp_reduce_sum(sq) / (float)head_dim + eps);
    if (lane < head_dim) {
        out[o_base + lane] = (t0 * inv) * norm_weight[w_base + lane];
    }
    if (lane + 32u < head_dim) {
        out[o_base + lane + 32u] = (t1 * inv) * norm_weight[w_base + lane + 32u];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void layernorm_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    u32 rows,
    u32 cols,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    const float* xr = x + (u64)row * cols;
    float* yr = out + (u64)row * cols;

    float sum = 0.0f;
    for (u32 i = tid; i < cols; i += 256u) {
        sum += xr[i];
    }
    float mean = block_reduce_sum_256(sum, s_warp) / (float)cols;

    float var = 0.0f;
    for (u32 i = tid; i < cols; i += 256u) {
        float d = xr[i] - mean;
        var += d * d;
    }
    float inv = rsqrtf(block_reduce_sum_256(var, s_warp) / (float)cols + eps);

    for (u32 i = tid; i < cols; i += 256u) {
        float norm = (xr[i] - mean) * inv * weight[i];
        if (bias) norm += bias[i];
        yr[i] = norm;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void sdsa_kv_store(
    const float* k_in,
    const float* v_in,
    u8* kv_pages,
    const u32* block_tables,
    const u32* positions,
    const u32* seq_ids,
    u32 num_tokens,
    u32 k_stride,
    u32 v_stride,
    u32 head_dim,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 kv_offset_in_page,
    u32 block_table_stride,
    u32 is_bf16_kv,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) return;
    u32 tid = threadIdx.x;

    u32 seq = seq_ids ? seq_ids[tok] : 0u;
    u32 pos = positions[tok];
    u32 page_id = block_tables[(u64)seq * block_table_stride + (pos / tokens_per_page)];
    u32 tok_in_page = pos % tokens_per_page;
    u8* page_ptr = kv_pages + (u64)page_id * page_bytes + kv_offset_in_page;

    const float* kr = k_in + (u64)tok * k_stride;
    const float* vr = v_in + (u64)tok * v_stride;

    if (is_bf16_kv) {
        u16* dst = (u16*)(page_ptr + (u64)tok_in_page * (head_dim * 4ull));
        for (u32 d = tid; d < head_dim; d += blockDim.x) {
            dst[d] = f32_to_bf16(kr[d]);
            dst[head_dim + d] = f32_to_bf16(vr[d]);
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 row_bytes = head_dim * 2u + 16u;
    u8* dst = page_ptr + (u64)tok_in_page * row_bytes;
    u8* k_codes = dst;
    u8* v_codes = dst + head_dim;
    float* k_scales = (float*)(dst + head_dim * 2u);
    float* v_scales = k_scales + 2u;

    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    if (warp_id < 2u) {
        u32 g = warp_id;
        u32 g_off = g * 128u;
        float k_vals[4];
        float v_vals[4];
        float k_max = 0.0f;
        float v_max = 0.0f;
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = g_off + lane + c * 32u;
            float kv = (d < head_dim) ? kr[d] : 0.0f;
            float vv = (d < head_dim) ? vr[d] : 0.0f;
            k_vals[c] = kv;
            v_vals[c] = vv;
            k_max = fmaxf(k_max, fabsf(kv));
            v_max = fmaxf(v_max, fabsf(vv));
        }
        k_max = warp_reduce_max(k_max);
        v_max = warp_reduce_max(v_max);
        float ks = pow2_scale_amax(k_max);
        float vs = pow2_scale_amax(v_max);
        float inv_k = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        float inv_v = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
        if (lane == 0u) {
            k_scales[g] = ks;
            v_scales[g] = vs;
        }
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = g_off + lane + c * 32u;
            if (d < head_dim) {
                k_codes[d] = (ks > 0.0f) ? f32_to_fp8_e4m3(k_vals[c] * inv_k) : 0u;
                v_codes[d] = (vs > 0.0f) ? f32_to_fp8_e4m3(v_vals[c] * inv_v) : 0u;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void sdsa_idx_prepare(
    const float* q_idx_raw,
    const float* k_idx_raw,
    const float* w_raw,
    const float* idx_k_norm,
    const float* idx_k_norm_b,
    u8* kv_pages,
    const u32* block_tables,
    const u32* positions,
    const u32* seq_ids,
    float* qf_out,
    float* qw_out,
    u32 num_tokens,
    u32 idx_heads,
    u32 idx_dim,
    u32 k_stride,
    u32 w_stride,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 idx_offset_in_page,
    u32 block_table_stride,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) return;
    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    if (warp_id < idx_heads) {
        if (!q_idx_raw) {
            pdl_launch_dependents(pdl);
            return;
        }
        u32 h = warp_id;
        u64 base = ((u64)tok * idx_heads + h) * idx_dim;
        const float* qr = q_idx_raw + base;
        float* qf = qf_out + base;
        float q_vals[4];
        float amax = 0.0f;
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            float val = (d < idx_dim) ? qr[d] : 0.0f;
            q_vals[c] = val;
            amax = fmaxf(amax, fabsf(val));
        }
        amax = warp_reduce_max(amax);
        float s_q = pow2_scale_amax(amax);
        float inv_q = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            if (d < idx_dim) {
                qf[d] = (s_q > 0.0f) ? fp8_e4m3_to_f32(f32_to_fp8_e4m3(q_vals[c] * inv_q)) : 0.0f;
            }
        }
        if (lane == 0u) {
            float denom = sqrtf((float)idx_dim) * sqrtf((float)idx_heads);
            float w = w_raw[(u64)tok * w_stride + h];
            qw_out[(u64)tok * idx_heads + h] = (s_q > 0.0f) ? (w * s_q / denom) : 0.0f;
        }
    } else if (warp_id == idx_heads) {
        u32 seq = seq_ids ? seq_ids[tok] : 0u;
        u32 pos = positions[tok];
        u32 page_id = block_tables[(u64)seq * block_table_stride + (pos / tokens_per_page)];
        u32 tok_in_page = pos % tokens_per_page;
        u8* dst = kv_pages + (u64)page_id * page_bytes + idx_offset_in_page + (u64)tok_in_page * (idx_dim + 4u);

        const float* kr = k_idx_raw + (u64)tok * k_stride;
        float k_vals[4];
        float sum = 0.0f;
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            float val = (d < idx_dim) ? kr[d] : 0.0f;
            k_vals[c] = val;
            sum += val;
        }
        float mean = warp_reduce_sum(sum) / (float)idx_dim;
        float var = 0.0f;
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            if (d < idx_dim) {
                float diff = k_vals[c] - mean;
                k_vals[c] = diff;
                var += diff * diff;
            }
        }
        float inv_std = rsqrtf(warp_reduce_sum(var) / (float)idx_dim + eps);
        float amax = 0.0f;
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            if (d < idx_dim) {
                float kn = k_vals[c] * inv_std * idx_k_norm[d];
                if (idx_k_norm_b) kn += idx_k_norm_b[d];
                k_vals[c] = kn;
                amax = fmaxf(amax, fabsf(kn));
            }
        }
        amax = warp_reduce_max(amax);
        float s_k = pow2_scale_amax(amax);
        float inv_k = (s_k > 0.0f) ? (1.0f / s_k) : 0.0f;
        if (lane == 0u) {
            *((float*)(dst + idx_dim)) = s_k;
        }
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            if (d < idx_dim) {
                dst[d] = (s_k > 0.0f) ? f32_to_fp8_e4m3(k_vals[c] * inv_k) : 0u;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ void fast_divmod_tpp(
    u32 t,
    u32 tokens_per_page,
    bool tpp_pow2,
    u32 tpp_shift,
    u32 tpp_mask,
    bool tpp_384,
    u32& page_slot,
    u32& tok_in_page
) {
    if (tpp_pow2) {
        page_slot = t >> tpp_shift;
        tok_in_page = t & tpp_mask;
    } else if (tpp_384) {
        page_slot = __umulhi(t, 0xaaaaaaabu) >> 8u;
        tok_in_page = t - page_slot * 384u;
    } else {
        page_slot = t / tokens_per_page;
        tok_in_page = t - page_slot * tokens_per_page;
    }
}

extern "C" __global__ void sdsa_idx_scores(
    const float* qf,
    const float* qw,
    const u8* kv_pages,
    const u32* block_tables,
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    float* scores_out,
    u32 num_queries,
    u32 max_kv_len,
    u32 scores_stride,
    u32 idx_heads,
    u32 idx_dim,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 idx_offset_in_page,
    u32 block_table_stride,
    u32 causal,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tq = blockIdx.y;
    if (tq >= num_queries) return;
    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 t = blockIdx.x * 8u + warp_id;
    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 kv_len = kv_lens[seq];
    u32 q_pos = q_positions ? q_positions[tq] : (kv_len > 0u ? kv_len - 1u : 0u);
    u32 valid_end = kv_len;
    if (causal && q_pos + 1u < valid_end) valid_end = q_pos + 1u;

    if (blockIdx.x * 8u >= valid_end) {
        if (t < max_kv_len && lane == 0u && t < scores_stride) {
            scores_out[(u64)tq * scores_stride + t] = -3.402823466e+38f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    __shared__ float4 s_qf4[4][32];
    __shared__ float s_qw[4];
    bool use_smem_q = (idx_heads <= 4u) && (idx_dim == 128u);
    if (use_smem_q) {
        u32 n_q4 = idx_heads * 32u;
        if (tid < n_q4) {
            u32 h = tid >> 5;
            u32 l = tid & 31u;
            const float* qh = qf + ((u64)tq * idx_heads + h) * 128ull;
            s_qf4[h][l] = (((u64)qh & 15ull) == 0ull)
                ? ((const float4*)qh)[l]
                : make_float4(qh[l * 4u], qh[l * 4u + 1u], qh[l * 4u + 2u], qh[l * 4u + 3u]);
        }
        if (tid < idx_heads) {
            s_qw[tid] = qw[(u64)tq * idx_heads + tid];
        }
        __syncthreads();
    }

    if (t >= max_kv_len) return;

    if (t >= valid_end) {
        if (lane == 0u && t < scores_stride) {
            scores_out[(u64)tq * scores_stride + t] = -3.402823466e+38f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    bool tpp_pow2 = (tokens_per_page & (tokens_per_page - 1u)) == 0u;
    u32 tpp_shift = __ffs(tokens_per_page) - 1u;
    u32 tpp_mask = tokens_per_page - 1u;
    bool tpp_384 = (tokens_per_page == 384u);
    u32 page_slot, tok_in_page;
    fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page);

    u32 page_id = block_tables[(u64)seq * block_table_stride + page_slot];
    const u8* row = kv_pages + (u64)page_id * page_bytes + idx_offset_in_page + (u64)tok_in_page * (idx_dim + 4u);
    float s_k = *((const float*)(row + idx_dim));

    if (use_smem_q && (((u64)row & 3ull) == 0ull)) {
        u32 packed = ((const u32*)row)[lane];
        float4 kv;
        fp8x2_to_f32x2((u16)(packed & 0xffffu), kv.x, kv.y);
        fp8x2_to_f32x2((u16)(packed >> 16), kv.z, kv.w);
        float total = 0.0f;
        #pragma unroll
        for (u32 h = 0u; h < 4u; ++h) {
            if (h < idx_heads) {
                float dot = warp_reduce_sum(dot4_f(s_qf4[h][lane], kv));
                if (lane == 0u) {
                    total += s_qw[h] * fmaxf(dot, 0.0f);
                }
            }
        }
        if (lane == 0u && t < scores_stride) {
            scores_out[(u64)tq * scores_stride + t] = s_k * total;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    float k_val[4];
    for (u32 c = 0u; c < 4u; ++c) {
        u32 d = lane + c * 32u;
        k_val[c] = (d < idx_dim) ? fp8_e4m3_to_f32(row[d]) : 0.0f;
    }

    float total = 0.0f;
    for (u32 h = 0u; h < idx_heads; ++h) {
        const float* qh = qf + ((u64)tq * idx_heads + h) * idx_dim;
        float dot = 0.0f;
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            if (d < idx_dim) dot += qh[d] * k_val[c];
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0u) {
            total += qw[(u64)tq * idx_heads + h] * fmaxf(dot, 0.0f);
        }
    }
    if (lane == 0u && t < scores_stride) {
        scores_out[(u64)tq * scores_stride + t] = s_k * total;
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ u32 float_to_ordered(float f) {
    u32 b = __float_as_uint(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ void hist_add_warp(u32* s_hist, bool active, u32 bin, u32 lane) {
    if (!__any_sync(0xffffffffu, active)) return;
    u32 key = active ? bin : 4096u;
    u32 peers = __match_any_sync(0xffffffffu, key);
    if (active && (lane == (u32)(__ffs(peers) - 1))) {
        atomicAdd(&s_hist[bin], __popc(peers));
    }
}

__device__ __forceinline__ void emit_warp_atomic(
    u32* dst,
    u32* s_out_pos,
    u32 top_k,
    bool take,
    u32 idx,
    u32 lane
) {
    u32 mask = __ballot_sync(0xffffffffu, take);
    if (mask == 0u) return;
    u32 cnt = __popc(mask);
    u32 base = 0u;
    if (lane == 0u) base = atomicAdd(s_out_pos, cnt);
    base = __shfl_sync(0xffffffffu, base, 0);
    if (take) {
        u32 pos = base + __popc(mask & ((1u << lane) - 1u));
        if (pos < top_k) dst[pos] = idx;
    }
}

extern "C" __global__ __launch_bounds__(512, 3) void sdsa_idx_topk(
    const float* scores,
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    u32* out_indices,
    u32* out_counts,
    u32 num_queries,
    u32 scores_stride,
    u32 top_k,
    u32 causal,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tq = blockIdx.x;
    if (tq >= num_queries) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 kv_len = kv_lens[seq];
    u32 q_pos = q_positions ? q_positions[tq] : (kv_len > 0u ? kv_len - 1u : 0u);
    u32 valid_end = kv_len;
    if (causal && q_pos + 1u < valid_end) valid_end = q_pos + 1u;
    if (valid_end > scores_stride) valid_end = scores_stride;

    u32* dst = out_indices + (u64)tq * top_k;
    if (valid_end <= top_k) {
        if (tid == 0u) out_counts[tq] = valid_end;
        for (u32 i = tid; i < valid_end; i += 512u) {
            dst[i] = i;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const float* row = scores + (u64)tq * scores_stride;
    __shared__ u32 s_hist[2048];
    __shared__ u32 s_chosen_bin;
    __shared__ u32 s_chosen_cnt;
    __shared__ u32 s_rem_k;
    __shared__ u32 s_out_pos;
    __shared__ u32 s_warp_cnt[16];
    __shared__ u32 s_warp_off[16];
    __shared__ u32 s_block_total;

    u32 prefix_mask = 0u;
    u32 prefix_val = 0u;
    u32 rem_k = top_k;
    bool row_aligned16 = (((u64)row & 15ull) == 0ull);
    u32 n4 = row_aligned16 ? (valid_end >> 2) : 0u;
    u32 tail_start = n4 << 2;
    u32 n4_ceil = (n4 + 511u) & ~511u;
    u32 tail_len = valid_end - tail_start;
    u32 tail_ceil = (tail_len + 511u) & ~511u;
    bool exact_ge = false;

    for (u32 pass = 0u; pass < 3u; ++pass) {
        u32 shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
        u32 bmask = (pass < 2u) ? 2047u : 1023u;
        s_hist[tid] = 0u;
        s_hist[tid + 512u] = 0u;
        s_hist[tid + 1024u] = 0u;
        s_hist[tid + 1536u] = 0u;
        __syncthreads();

        if (n4 > 0u) {
            const float4* row4 = (const float4*)row;
            for (u32 i = tid; i < n4_ceil; i += 512u) {
                bool ok = (i < n4);
                float4 v = ok ? __ldg(row4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                u32 o0 = ok ? float_to_ordered(v.x) : 0u;
                u32 o1 = ok ? float_to_ordered(v.y) : 0u;
                u32 o2 = ok ? float_to_ordered(v.z) : 0u;
                u32 o3 = ok ? float_to_ordered(v.w) : 0u;
                hist_add_warp(s_hist, ok && ((o0 & prefix_mask) == prefix_val), (o0 >> shift) & bmask, lane);
                hist_add_warp(s_hist, ok && ((o1 & prefix_mask) == prefix_val), (o1 >> shift) & bmask, lane);
                hist_add_warp(s_hist, ok && ((o2 & prefix_mask) == prefix_val), (o2 >> shift) & bmask, lane);
                hist_add_warp(s_hist, ok && ((o3 & prefix_mask) == prefix_val), (o3 >> shift) & bmask, lane);
            }
        }
        for (u32 i = tid; i < tail_ceil; i += 512u) {
            u32 idx = tail_start + i;
            bool ok = (idx < valid_end);
            u32 ord = ok ? float_to_ordered(__ldg(row + idx)) : 0u;
            hist_add_warp(s_hist, ok && ((ord & prefix_mask) == prefix_val), (ord >> shift) & bmask, lane);
        }
        __syncthreads();

        u32 b3 = 2047u - tid * 4u;
        u32 ts = s_hist[b3] + s_hist[b3 - 1u] + s_hist[b3 - 2u] + s_hist[b3 - 3u];
        u32 wscan = ts;
        #pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1) {
            u32 v = __shfl_up_sync(0xffffffffu, wscan, off);
            if (lane >= off) wscan += v;
        }
        if (lane == 31u) s_warp_cnt[warp_id] = wscan;
        __syncthreads();

        if (warp_id == 0u) {
            u32 wc = (lane < 16u) ? s_warp_cnt[lane] : 0u;
            u32 bscan = wc;
            #pragma unroll
            for (u32 off = 1u; off < 16u; off <<= 1) {
                u32 v = __shfl_up_sync(0xffffffffu, bscan, off);
                if (lane >= off) bscan += v;
            }
            if (lane < 16u) s_warp_off[lane] = bscan - wc;
        }
        __syncthreads();

        u32 my_end = s_warp_off[warp_id] + wscan;
        u32 my_start = my_end - ts;
        if (my_start < rem_k && my_end >= rem_k) {
            u32 cum = my_start;
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                u32 b = b3 - j;
                u32 c = s_hist[b];
                if (cum + c >= rem_k) {
                    s_chosen_bin = b;
                    s_chosen_cnt = c;
                    s_rem_k = rem_k - cum;
                    break;
                }
                cum += c;
            }
        }
        __syncthreads();
        prefix_val |= (s_chosen_bin << shift);
        prefix_mask |= (bmask << shift);
        rem_k = s_rem_k;
        if (s_chosen_cnt == rem_k) {
            exact_ge = true;
            break;
        }
    }

    u32 key_thresh = prefix_val;
    if (tid == 0u) s_out_pos = 0u;
    __syncthreads();

    if (exact_ge) {
        if (n4 > 0u) {
            const float4* row4 = (const float4*)row;
            for (u32 i = tid; i < n4_ceil; i += 512u) {
                bool ok = (i < n4);
                float4 v = ok ? __ldg(row4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                u32 base_idx = i << 2;
                emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.x) >= key_thresh), base_idx, lane);
                emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.y) >= key_thresh), base_idx + 1u, lane);
                emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.z) >= key_thresh), base_idx + 2u, lane);
                emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.w) >= key_thresh), base_idx + 3u, lane);
            }
        }
        for (u32 i = tid; i < tail_ceil; i += 512u) {
            u32 idx = tail_start + i;
            bool ok = (idx < valid_end);
            emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(__ldg(row + idx)) >= key_thresh), idx, lane);
        }
        if (tid == 0u) out_counts[tq] = top_k;
        pdl_launch_dependents(pdl);
        return;
    }

    if (n4 > 0u) {
        const float4* row4 = (const float4*)row;
        for (u32 i = tid; i < n4_ceil; i += 512u) {
            bool ok = (i < n4);
            float4 v = ok ? __ldg(row4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            u32 base_idx = i << 2;
            emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.x) > key_thresh), base_idx, lane);
            emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.y) > key_thresh), base_idx + 1u, lane);
            emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.z) > key_thresh), base_idx + 2u, lane);
            emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.w) > key_thresh), base_idx + 3u, lane);
        }
    }
    for (u32 i = tid; i < tail_ceil; i += 512u) {
        u32 idx = tail_start + i;
        bool ok = (idx < valid_end);
        emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(__ldg(row + idx)) > key_thresh), idx, lane);
    }
    __syncthreads();

    u32 total_written = s_out_pos;
    __syncthreads();
    if (total_written < top_k) {
        if (s_chosen_cnt <= (top_k - total_written)) {
            if (n4 > 0u) {
                const float4* row4 = (const float4*)row;
                for (u32 i = tid; i < n4_ceil; i += 512u) {
                    bool ok = (i < n4);
                    float4 v = ok ? __ldg(row4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    u32 base_idx = i << 2;
                    emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.x) == key_thresh), base_idx, lane);
                    emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.y) == key_thresh), base_idx + 1u, lane);
                    emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.z) == key_thresh), base_idx + 2u, lane);
                    emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(v.w) == key_thresh), base_idx + 3u, lane);
                }
            }
            for (u32 i = tid; i < tail_ceil; i += 512u) {
                u32 idx = tail_start + i;
                bool ok = (idx < valid_end);
                emit_warp_atomic(dst, &s_out_pos, top_k, ok && (float_to_ordered(__ldg(row + idx)) == key_thresh), idx, lane);
            }
        } else {
            for (u32 base = 0u; base < valid_end && total_written < top_k; base += 512u) {
                u32 idx = base + tid;
                bool is_eq = (idx < valid_end) && (float_to_ordered(__ldg(row + idx)) == key_thresh);
                u32 mask = __ballot_sync(0xffffffffu, is_eq);
                u32 lane_off = __popc(mask & ((1u << lane) - 1u));
                if (lane == 0u) s_warp_cnt[warp_id] = __popc(mask);
                __syncthreads();

                if (warp_id == 0u) {
                    u32 wc = (lane < 16u) ? s_warp_cnt[lane] : 0u;
                    u32 scan = wc;
                    #pragma unroll
                    for (u32 off = 1u; off < 16u; off <<= 1) {
                        u32 v = __shfl_up_sync(0xffffffffu, scan, off);
                        if (lane >= off) scan += v;
                    }
                    if (lane < 16u) s_warp_off[lane] = scan - wc;
                    if (lane == 15u) s_block_total = scan;
                }
                __syncthreads();

                if (is_eq) {
                    u32 pos_out = total_written + s_warp_off[warp_id] + lane_off;
                    if (pos_out < top_k) dst[pos_out] = idx;
                }
                total_written += s_block_total;
                __syncthreads();
            }
        }
    }

    if (tid == 0u) out_counts[tq] = top_k;
    pdl_launch_dependents(pdl);
}

struct TopRadixShared1024 {
    u32 hist[2048];
    i32 wsum[32];
    i32 wt[32];
    u32 thr_bin;
    u32 need;
    u32 eq_total;
};

__device__ __forceinline__ void find_thr_bin_2048_1024(TopRadixShared1024& sm, u32 want) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 b0 = tid * 2u;
    u32 b1 = b0 + 1u;
    u32 c0 = sm.hist[b0];
    u32 c1 = sm.hist[b1];
    u32 pair_above = c0 + c1;
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1) {
        u32 y = __shfl_down_sync(0xffffffffu, pair_above, o);
        if (lane + o < 32u) pair_above += y;
    }
    if (lane == 0u) sm.wsum[warp] = (i32)pair_above;
    __syncthreads();
    u32 wv = (u32)sm.wsum[lane];
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1) {
        u32 y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32u) wv += y;
    }
    u32 hi_val = __shfl_sync(0xffffffffu, wv, (warp < 31u) ? (warp + 1u) : 31u);
    u32 hi_warps = (warp < 31u) ? hi_val : 0u;
    u32 above_b0 = pair_above + hi_warps;
    u32 above_b1 = above_b0 - c0;
    u32 strict_b1 = above_b1 - c1;
    if (above_b1 >= want && strict_b1 < want) {
        sm.thr_bin = b1;
        sm.need = want - strict_b1;
        sm.eq_total = c1;
    } else if (above_b0 >= want && above_b1 < want) {
        sm.thr_bin = b0;
        sm.need = want - above_b1;
        sm.eq_total = c0;
    }
    __syncthreads();
}

__device__ __forceinline__ void find_thr_bin_1024_1024(TopRadixShared1024& sm, u32 want) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 c0 = sm.hist[tid];
    u32 above = c0;
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1) {
        u32 y = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32u) above += y;
    }
    if (lane == 0u) sm.wsum[warp] = (i32)above;
    __syncthreads();
    u32 wv = (u32)sm.wsum[lane];
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1) {
        u32 y = __shfl_down_sync(0xffffffffu, wv, o);
        if (lane + o < 32u) wv += y;
    }
    u32 hi_val = __shfl_sync(0xffffffffu, wv, (warp < 31u) ? (warp + 1u) : 31u);
    u32 hi_warps = (warp < 31u) ? hi_val : 0u;
    u32 at_or_above = above + hi_warps;
    u32 strict_above = at_or_above - c0;
    if (at_or_above >= want && strict_above < want) {
        sm.thr_bin = tid;
        sm.need = want - strict_above;
        sm.eq_total = c0;
    }
    __syncthreads();
}

__device__ __forceinline__ i32 block_excl_scan_1024(i32* scratch, i32 cnt, i32& total) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    i32 inc = cnt;
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1) {
        i32 y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31u) scratch[warp] = inc;
    __syncthreads();
    i32 wv = scratch[lane];
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1) {
        i32 y = __shfl_up_sync(0xffffffffu, wv, o);
        if (lane >= o) wv += y;
    }
    total = __shfl_sync(0xffffffffu, wv, 31);
    i32 prev = __shfl_sync(0xffffffffu, wv, (warp > 0u) ? (i32)(warp - 1u) : 0);
    i32 before = (warp > 0u) ? prev : 0;
    return before + (inc - cnt);
}

__device__ __forceinline__ void emit_4x_cand_1024(
    TopRadixShared1024& sm,
    const u32 (&ks)[4],
    u8 vmask,
    u32 base_pos,
    u32 thr,
    u32 mask,
    u32 want_ties,
    i32& ties_taken,
    i32& out_base,
    u64* dst
) {
    u8 above_m = 0u;
    u8 tie_m = 0u;
    i32 n_tie = 0;
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        if ((vmask >> q) & 1u) {
            u32 km = ks[q] & mask;
            if (km > thr) {
                above_m |= (u8)(1u << q);
            } else if (km == thr) {
                tie_m |= (u8)(1u << q);
                ++n_tie;
            }
        }
    }
    i32 all_t = 0;
    i32 tie_off = block_excl_scan_1024(sm.wt, n_tie, all_t);
    u8 keep_m = above_m;
    i32 t_cur = ties_taken + tie_off;
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        if ((tie_m >> q) & 1u) {
            if (t_cur < (i32)want_ties) keep_m |= (u8)(1u << q);
            ++t_cur;
        }
    }
    i32 n_keep = __popc((u32)keep_m);
    i32 total_keep = 0;
    i32 out_off = block_excl_scan_1024(sm.wsum, n_keep, total_keep);
    i32 r_cur = out_base + out_off;
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        if ((keep_m >> q) & 1u) {
            dst[r_cur++] = ((u64)ks[q] << 32) | (u64)(base_pos + q);
        }
    }
    ties_taken += all_t;
    out_base += total_keep;
    __syncthreads();
}

__device__ __forceinline__ void emit_4x_from_cand_1024(
    TopRadixShared1024& sm,
    const u32 (&ks)[4],
    const u32 (&ps)[4],
    u8 vmask,
    u32 thr,
    u32 mask,
    u32 want_ties,
    i32& ties_taken,
    i32& out_base,
    u64* dst_u64,
    u32* dst_u32
) {
    u8 above_m = 0u;
    u8 tie_m = 0u;
    i32 n_tie = 0;
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        if ((vmask >> q) & 1u) {
            u32 km = ks[q] & mask;
            if (km > thr) {
                above_m |= (u8)(1u << q);
            } else if (km == thr) {
                tie_m |= (u8)(1u << q);
                ++n_tie;
            }
        }
    }
    i32 all_t = 0;
    i32 tie_off = block_excl_scan_1024(sm.wt, n_tie, all_t);
    u8 keep_m = above_m;
    i32 t_cur = ties_taken + tie_off;
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        if ((tie_m >> q) & 1u) {
            if (t_cur < (i32)want_ties) keep_m |= (u8)(1u << q);
            ++t_cur;
        }
    }
    i32 n_keep = __popc((u32)keep_m);
    i32 total_keep = 0;
    i32 out_off = block_excl_scan_1024(sm.wsum, n_keep, total_keep);
    i32 r_cur = out_base + out_off;
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        if ((keep_m >> q) & 1u) {
            if (dst_u64 != 0) {
                dst_u64[r_cur++] = ((u64)ks[q] << 32) | (u64)ps[q];
            } else {
                dst_u32[r_cur++] = ps[q];
            }
        }
    }
    ties_taken += all_t;
    out_base += total_keep;
    __syncthreads();
}

__device__ __forceinline__ void load4_cand_u64(
    const u64* cr,
    const uint4* cr4,
    bool aligned16,
    u32 n4,
    u32 total_valid,
    u32 i4,
    u32 bidx,
    u32 (&ks)[4],
    u32 (&ps)[4],
    u8& vm
) {
    if (aligned16 && i4 < n4) {
        uint4 a = __ldg(cr4 + 2u * i4);
        uint4 b = __ldg(cr4 + 2u * i4 + 1u);
        ps[0] = a.x; ks[0] = a.y;
        ps[1] = a.z; ks[1] = a.w;
        ps[2] = b.x; ks[2] = b.y;
        ps[3] = b.z; ks[3] = b.w;
        vm = 0xfu;
    } else {
        vm = 0u;
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            if (bidx + q < total_valid) {
                u64 v = __ldg(cr + bidx + q);
                ps[q] = (u32)(v & 0xffffffffull);
                ks[q] = (u32)(v >> 32);
                vm |= (u8)(1u << q);
            } else {
                ps[q] = 0u;
                ks[q] = 0u;
            }
        }
    }
}

__device__ __forceinline__ void top_select_cand_1024(
    TopRadixShared1024& sm,
    const u64* cr,
    u32 total_valid,
    u32 take,
    u64* dst_u64,
    u32* dst_u32
) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    bool aligned16 = (((u64)cr) & 15ull) == 0ull;
    const uint4* cr4 = (const uint4*)cr;
    u32 n4 = total_valid >> 2;

    if (total_valid <= 8192u) {
        u32 ks0[4];
        u32 ps0[4];
        u32 ks1[4];
        u32 ps1[4];
        u8 vm0 = 0u;
        u8 vm1 = 0u;
        u32 i4_0 = tid;
        u32 i4_1 = tid + 1024u;
        load4_cand_u64(cr, cr4, aligned16, n4, total_valid, i4_0, i4_0 << 2, ks0, ps0, vm0);
        load4_cand_u64(cr, cr4, aligned16, n4, total_valid, i4_1, i4_1 << 2, ks1, ps1, vm1);

        sm.hist[tid] = 0u;
        sm.hist[tid + 1024u] = 0u;
        __syncthreads();
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            bool ok0 = (((vm0 >> q) & 1u) != 0u);
            hist_add_warp(sm.hist, ok0, ok0 ? (ks0[q] >> 21) : 0u, lane);
        }
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            bool ok1 = (((vm1 >> q) & 1u) != 0u);
            hist_add_warp(sm.hist, ok1, ok1 ? (ks1[q] >> 21) : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_2048_1024(sm, take);
        u32 pre = sm.thr_bin << 21;
        u32 mask = 0xffe00000u;
        u32 want = sm.need;

        if (want < sm.eq_total) {
            sm.hist[tid] = 0u;
            sm.hist[tid + 1024u] = 0u;
            __syncthreads();
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((ks0[q] & mask) == pre);
                hist_add_warp(sm.hist, ok0, ok0 ? ((ks0[q] >> 10) & 0x7ffu) : 0u, lane);
            }
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((ks1[q] & mask) == pre);
                hist_add_warp(sm.hist, ok1, ok1 ? ((ks1[q] >> 10) & 0x7ffu) : 0u, lane);
            }
            __syncthreads();
            find_thr_bin_2048_1024(sm, want);
            pre |= sm.thr_bin << 10;
            mask |= 0x001ffc00u;
            want = sm.need;
        }

        if (want < sm.eq_total) {
            sm.hist[tid] = 0u;
            __syncthreads();
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((ks0[q] & mask) == pre);
                hist_add_warp(sm.hist, ok0, ok0 ? (ks0[q] & 0x3ffu) : 0u, lane);
            }
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((ks1[q] & mask) == pre);
                hist_add_warp(sm.hist, ok1, ok1 ? (ks1[q] & 0x3ffu) : 0u, lane);
            }
            __syncthreads();
            find_thr_bin_1024_1024(sm, want);
            pre |= sm.thr_bin;
            mask = 0xffffffffu;
            want = sm.need;
        }

        i32 ties_taken = 0;
        i32 out_base = 0;
        emit_4x_from_cand_1024(sm, ks0, ps0, vm0, pre, mask, want, ties_taken, out_base, dst_u64, dst_u32);
        if (total_valid > 4096u) {
            emit_4x_from_cand_1024(sm, ks1, ps1, vm1, pre, mask, want, ties_taken, out_base, dst_u64, dst_u32);
        }
        return;
    }

    sm.hist[tid] = 0u;
    sm.hist[tid + 1024u] = 0u;
    __syncthreads();
    for (u32 c0 = 0u; c0 < total_valid; c0 += 4096u) {
        u32 i4 = (c0 >> 2) + tid;
        u32 bidx = i4 << 2;
        u32 ks[4];
        u32 ps[4];
        u8 vm = 0u;
        load4_cand_u64(cr, cr4, aligned16, n4, total_valid, i4, bidx, ks, ps, vm);
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            bool ok = (((vm >> q) & 1u) != 0u);
            hist_add_warp(sm.hist, ok, ok ? (ks[q] >> 21) : 0u, lane);
        }
    }
    __syncthreads();
    find_thr_bin_2048_1024(sm, take);
    u32 pre = sm.thr_bin << 21;
    u32 mask = 0xffe00000u;
    u32 want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + 1024u] = 0u;
        __syncthreads();
        for (u32 c0 = 0u; c0 < total_valid; c0 += 4096u) {
            u32 i4 = (c0 >> 2) + tid;
            u32 bidx = i4 << 2;
            u32 ks[4];
            u32 ps[4];
            u8 vm = 0u;
            load4_cand_u64(cr, cr4, aligned16, n4, total_valid, i4, bidx, ks, ps, vm);
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & mask) == pre);
                hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> 10) & 0x7ffu) : 0u, lane);
            }
        }
        __syncthreads();
        find_thr_bin_2048_1024(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001ffc00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        for (u32 c0 = 0u; c0 < total_valid; c0 += 4096u) {
            u32 i4 = (c0 >> 2) + tid;
            u32 bidx = i4 << 2;
            u32 ks[4];
            u32 ps[4];
            u8 vm = 0u;
            load4_cand_u64(cr, cr4, aligned16, n4, total_valid, i4, bidx, ks, ps, vm);
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & mask) == pre);
                hist_add_warp(sm.hist, ok, ok ? (ks[q] & 0x3ffu) : 0u, lane);
            }
        }
        __syncthreads();
        find_thr_bin_1024_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xffffffffu;
        want = sm.need;
    }

    i32 ties_taken = 0;
    i32 out_base = 0;
    for (u32 c0 = 0u; c0 < total_valid; c0 += 4096u) {
        u32 i4 = (c0 >> 2) + tid;
        u32 bidx = i4 << 2;
        u32 ks[4];
        u32 ps[4];
        u8 vm = 0u;
        load4_cand_u64(cr, cr4, aligned16, n4, total_valid, i4, bidx, ks, ps, vm);
        emit_4x_from_cand_1024(sm, ks, ps, vm, pre, mask, want, ties_taken, out_base, dst_u64, dst_u32);
    }
}

extern "C" __global__ __launch_bounds__(1024, 1) void sdsa_idx_topk_chunk_reg8k(
    const float* scores,
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    u64* cand_out,
    u32* count_out,
    u32 num_queries,
    u32 scores_stride,
    u32 top_k,
    u32 chunk,
    u32 chunks,
    u32 causal,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 c = blockIdx.x;
    u32 tq = blockIdx.y;
    if (tq >= num_queries || c >= chunks) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 kv_len = kv_lens[seq];
    u32 q_pos = q_positions ? q_positions[tq] : (kv_len > 0u ? kv_len - 1u : 0u);
    u32 valid_end = kv_len;
    if (causal && q_pos + 1u < valid_end) valid_end = q_pos + 1u;
    if (valid_end > scores_stride) valid_end = scores_stride;
    u32 c0 = c * chunk;
    if (valid_end <= top_k || c0 >= valid_end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m = valid_end - c0;
    if (m > chunk) m = chunk;
    u32 take = (m < top_k) ? m : top_k;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    const float* s = scores + (u64)tq * scores_stride + c0;
    u64* o = cand_out + ((u64)tq * chunks + c) * top_k;
    if (tid == 0u) count_out[(u64)tq * chunks + c] = take;
    if (m <= take) {
        for (u32 i = tid; i < m; i += 1024u) {
            o[i] = ((u64)float_to_ordered(__ldg(s + i)) << 32) | (u64)(c0 + i);
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 rk0[4] = {0u, 0u, 0u, 0u};
    u32 rk1[4] = {0u, 0u, 0u, 0u};
    u8 vm0 = 0u;
    u8 vm1 = 0u;
    bool aligned16 = (((u64)s) & 15ull) == 0ull;
    u32 base0 = tid << 2;
    u32 base1 = (tid + 1024u) << 2;
    if (aligned16) {
        const float4* s4 = (const float4*)s;
        u32 n4 = m >> 2;
        if (tid < n4) {
            float4 fv = __ldg(s4 + tid);
            rk0[0] = float_to_ordered(fv.x);
            rk0[1] = float_to_ordered(fv.y);
            rk0[2] = float_to_ordered(fv.z);
            rk0[3] = float_to_ordered(fv.w);
            vm0 = 0xfu;
        } else {
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                if (base0 + q < m) {
                    rk0[q] = float_to_ordered(__ldg(s + base0 + q));
                    vm0 |= (u8)(1u << q);
                }
            }
        }
        if (tid + 1024u < n4) {
            float4 fv = __ldg(s4 + tid + 1024u);
            rk1[0] = float_to_ordered(fv.x);
            rk1[1] = float_to_ordered(fv.y);
            rk1[2] = float_to_ordered(fv.z);
            rk1[3] = float_to_ordered(fv.w);
            vm1 = 0xfu;
        } else {
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                if (base1 + q < m) {
                    rk1[q] = float_to_ordered(__ldg(s + base1 + q));
                    vm1 |= (u8)(1u << q);
                }
            }
        }
    } else {
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            if (base0 + q < m) {
                rk0[q] = float_to_ordered(__ldg(s + base0 + q));
                vm0 |= (u8)(1u << q);
            }
            if (base1 + q < m) {
                rk1[q] = float_to_ordered(__ldg(s + base1 + q));
                vm1 |= (u8)(1u << q);
            }
        }
    }

    __shared__ TopRadixShared1024 sm;
    sm.hist[tid] = 0u;
    sm.hist[tid + 1024u] = 0u;
    __syncthreads();
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        bool ok0 = ((vm0 >> q) & 1u) != 0u;
        hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] >> 21) : 0u, lane);
    }
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        bool ok1 = ((vm1 >> q) & 1u) != 0u;
        hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] >> 21) : 0u, lane);
    }
    __syncthreads();
    find_thr_bin_2048_1024(sm, take);
    u32 pre = sm.thr_bin << 21;
    u32 mask = 0xffe00000u;
    u32 want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + 1024u] = 0u;
        __syncthreads();
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
            hist_add_warp(sm.hist, ok0, ok0 ? ((rk0[q] >> 10) & 0x7ffu) : 0u, lane);
        }
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
            hist_add_warp(sm.hist, ok1, ok1 ? ((rk1[q] >> 10) & 0x7ffu) : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_2048_1024(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001ffc00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
            hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] & 0x3ffu) : 0u, lane);
        }
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
            hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] & 0x3ffu) : 0u, lane);
        }
        __syncthreads();
        find_thr_bin_1024_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xffffffffu;
        want = sm.need;
    }

    i32 ties_taken = 0;
    i32 out_base = 0;
    emit_4x_cand_1024(sm, rk0, vm0, c0 + base0, pre, mask, want, ties_taken, out_base, o);
    if (m > 4096u) {
        emit_4x_cand_1024(sm, rk1, vm1, c0 + base1, pre, mask, want, ties_taken, out_base, o);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(1024, 1) void sdsa_idx_topk_chunk(
    const float* scores,
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    u64* cand_out,
    u32* count_out,
    u32 num_queries,
    u32 scores_stride,
    u32 top_k,
    u32 chunk,
    u32 chunks,
    u32 causal,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 c = blockIdx.x;
    u32 tq = blockIdx.y;
    if (tq >= num_queries || c >= chunks) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 kv_len = kv_lens[seq];
    u32 q_pos = q_positions ? q_positions[tq] : (kv_len > 0u ? kv_len - 1u : 0u);
    u32 valid_end = kv_len;
    if (causal && q_pos + 1u < valid_end) valid_end = q_pos + 1u;
    if (valid_end > scores_stride) valid_end = scores_stride;
    u32 c0 = c * chunk;
    if (valid_end <= top_k || c0 >= valid_end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m = valid_end - c0;
    if (m > chunk) m = chunk;
    u32 take = (m < top_k) ? m : top_k;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    const float* s = scores + (u64)tq * scores_stride + c0;
    u64* o = cand_out + ((u64)tq * chunks + c) * top_k;
    if (tid == 0u) count_out[(u64)tq * chunks + c] = take;
    if (m <= take) {
        for (u32 i = tid; i < m; i += 1024u) {
            o[i] = ((u64)float_to_ordered(__ldg(s + i)) << 32) | (u64)(c0 + i);
        }
        pdl_launch_dependents(pdl);
        return;
    }

    __shared__ TopRadixShared1024 sm;
    bool aligned16 = (((u64)s) & 15ull) == 0ull;
    const float4* s4 = (const float4*)s;
    u32 n4 = m >> 2;

    sm.hist[tid] = 0u;
    sm.hist[tid + 1024u] = 0u;
    __syncthreads();
    for (u32 off = 0u; off < m; off += 4096u) {
        u32 i4 = (off >> 2) + tid;
        u32 bidx = i4 << 2;
        u32 ks[4] = {0u, 0u, 0u, 0u};
        u8 vm = 0u;
        if (aligned16 && i4 < n4) {
            float4 fv = __ldg(s4 + i4);
            ks[0] = float_to_ordered(fv.x);
            ks[1] = float_to_ordered(fv.y);
            ks[2] = float_to_ordered(fv.z);
            ks[3] = float_to_ordered(fv.w);
            vm = 0xfu;
        } else {
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                if (bidx + q < m) {
                    ks[q] = float_to_ordered(__ldg(s + bidx + q));
                    vm |= (u8)(1u << q);
                }
            }
        }
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            bool ok = (((vm >> q) & 1u) != 0u);
            hist_add_warp(sm.hist, ok, ok ? (ks[q] >> 21) : 0u, lane);
        }
    }
    __syncthreads();
    find_thr_bin_2048_1024(sm, take);
    u32 pre = sm.thr_bin << 21;
    u32 mask = 0xffe00000u;
    u32 want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + 1024u] = 0u;
        __syncthreads();
        for (u32 off = 0u; off < m; off += 4096u) {
            u32 i4 = (off >> 2) + tid;
            u32 bidx = i4 << 2;
            u32 ks[4] = {0u, 0u, 0u, 0u};
            u8 vm = 0u;
            if (aligned16 && i4 < n4) {
                float4 fv = __ldg(s4 + i4);
                ks[0] = float_to_ordered(fv.x);
                ks[1] = float_to_ordered(fv.y);
                ks[2] = float_to_ordered(fv.z);
                ks[3] = float_to_ordered(fv.w);
                vm = 0xfu;
            } else {
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    if (bidx + q < m) {
                        ks[q] = float_to_ordered(__ldg(s + bidx + q));
                        vm |= (u8)(1u << q);
                    }
                }
            }
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & mask) == pre);
                hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> 10) & 0x7ffu) : 0u, lane);
            }
        }
        __syncthreads();
        find_thr_bin_2048_1024(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001ffc00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        __syncthreads();
        for (u32 off = 0u; off < m; off += 4096u) {
            u32 i4 = (off >> 2) + tid;
            u32 bidx = i4 << 2;
            u32 ks[4] = {0u, 0u, 0u, 0u};
            u8 vm = 0u;
            if (aligned16 && i4 < n4) {
                float4 fv = __ldg(s4 + i4);
                ks[0] = float_to_ordered(fv.x);
                ks[1] = float_to_ordered(fv.y);
                ks[2] = float_to_ordered(fv.z);
                ks[3] = float_to_ordered(fv.w);
                vm = 0xfu;
            } else {
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    if (bidx + q < m) {
                        ks[q] = float_to_ordered(__ldg(s + bidx + q));
                        vm |= (u8)(1u << q);
                    }
                }
            }
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & mask) == pre);
                hist_add_warp(sm.hist, ok, ok ? (ks[q] & 0x3ffu) : 0u, lane);
            }
        }
        __syncthreads();
        find_thr_bin_1024_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xffffffffu;
        want = sm.need;
    }

    i32 ties_taken = 0;
    i32 out_base = 0;
    for (u32 off = 0u; off < m; off += 4096u) {
        u32 i4 = (off >> 2) + tid;
        u32 bidx = i4 << 2;
        u32 ks[4] = {0u, 0u, 0u, 0u};
        u8 vm = 0u;
        if (aligned16 && i4 < n4) {
            float4 fv = __ldg(s4 + i4);
            ks[0] = float_to_ordered(fv.x);
            ks[1] = float_to_ordered(fv.y);
            ks[2] = float_to_ordered(fv.z);
            ks[3] = float_to_ordered(fv.w);
            vm = 0xfu;
        } else {
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                if (bidx + q < m) {
                    ks[q] = float_to_ordered(__ldg(s + bidx + q));
                    vm |= (u8)(1u << q);
                }
            }
        }
        emit_4x_cand_1024(sm, ks, vm, c0 + bidx, pre, mask, want, ties_taken, out_base, o);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(1024, 1) void sdsa_idx_topk_group(
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    const u64* cand_in,
    const u32* count_in,
    u64* gcand_out,
    u32* gcount_out,
    u32 num_queries,
    u32 scores_stride,
    u32 top_k,
    u32 chunk,
    u32 chunks,
    u32 groups,
    u32 causal,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 g = blockIdx.x;
    u32 tq = blockIdx.y;
    if (tq >= num_queries || g >= groups) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 kv_len = kv_lens[seq];
    u32 q_pos = q_positions ? q_positions[tq] : (kv_len > 0u ? kv_len - 1u : 0u);
    u32 valid_end = kv_len;
    if (causal && q_pos + 1u < valid_end) valid_end = q_pos + 1u;
    if (valid_end > scores_stride) valid_end = scores_stride;
    if (valid_end <= top_k) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 used = (valid_end + chunk - 1u) / chunk;
    u32 c0 = g * 8u;
    if (c0 >= used) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 c1 = c0 + 8u;
    if (c1 > used) c1 = used;
    const u64* cr = cand_in + ((u64)tq * chunks + c0) * top_k;
    u32 total_valid = (c1 - c0 - 1u) * top_k + count_in[(u64)tq * chunks + (c1 - 1u)];
    u32 take = (total_valid < top_k) ? total_valid : top_k;
    u32 tid = threadIdx.x;
    u64* o = gcand_out + ((u64)tq * groups + g) * top_k;
    if (tid == 0u) gcount_out[(u64)tq * groups + g] = take;
    if (total_valid <= take) {
        for (u32 i = tid; i < total_valid; i += 1024u) {
            o[i] = cr[i];
        }
        pdl_launch_dependents(pdl);
        return;
    }
    __shared__ TopRadixShared1024 sm;
    top_select_cand_1024(sm, cr, total_valid, take, o, 0);
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(1024, 1) void sdsa_idx_topk_merge(
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    const u64* cand_in,
    const u32* count_in,
    u32* out_indices,
    u32* out_counts,
    u32 num_queries,
    u32 scores_stride,
    u32 top_k,
    u32 effective_chunk,
    u32 src_slots,
    u32 causal,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tq = blockIdx.x;
    if (tq >= num_queries) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 kv_len = kv_lens[seq];
    u32 q_pos = q_positions ? q_positions[tq] : (kv_len > 0u ? kv_len - 1u : 0u);
    u32 valid_end = kv_len;
    if (causal && q_pos + 1u < valid_end) valid_end = q_pos + 1u;
    if (valid_end > scores_stride) valid_end = scores_stride;

    u32* dst = out_indices + (u64)tq * top_k;
    if (valid_end <= top_k) {
        if (tid == 0u) out_counts[tq] = valid_end;
        for (u32 i = tid; i < valid_end; i += 1024u) {
            dst[i] = i;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 used = (valid_end + effective_chunk - 1u) / effective_chunk;
    const u64* cr = cand_in + (u64)tq * src_slots * top_k;
    u32 total_valid = (used - 1u) * top_k + count_in[(u64)tq * src_slots + (used - 1u)];
    if (total_valid <= top_k) {
        if (tid == 0u) out_counts[tq] = total_valid;
        for (u32 i = tid; i < total_valid; i += 1024u) {
            dst[i] = (u32)(cr[i] & 0xffffffffull);
        }
        pdl_launch_dependents(pdl);
        return;
    }
    __shared__ TopRadixShared1024 sm;
    top_select_cand_1024(sm, cr, total_valid, top_k, 0, dst);
    if (tid == 0u) out_counts[tq] = top_k;
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void sdsa_attend_grouped4(
    const float* q,
    const u8* kv_pages,
    const u32* block_tables,
    const u32* sel_indices,
    const u32* sel_counts,
    const u32* seq_ids,
    float* out,
    u32 num_queries,
    u32 q_stride,
    u32 top_k_stride,
    u32 num_q_heads,
    u32 head_dim,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 kv_offset_in_page,
    u32 block_table_stride,
    float scale,
    u32 is_bf16_kv,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 qh_base = blockIdx.x * 4u;
    u32 tq = blockIdx.y;
    if (qh_base >= num_q_heads || tq >= num_queries) return;

    u32 tid = threadIdx.x;
    u32 num_warps = blockDim.x >> 5;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 k_sel = sel_counts[tq];
    const u32* sel_row = sel_indices + (u64)tq * top_k_stride;
    const u32* bt = block_tables + (u64)seq * block_table_stride;

    bool tpp_pow2 = (tokens_per_page & (tokens_per_page - 1u)) == 0u;
    u32 tpp_shift = __ffs(tokens_per_page) - 1u;
    u32 tpp_mask = tokens_per_page - 1u;
    bool tpp_384 = (tokens_per_page == 384u);

    extern __shared__ float sm_buf[];
    float* sm_m = sm_buf;
    float* sm_l = sm_buf + 32u;
    float* sm_o = sm_buf + 64u;

    u32 d0 = lane * 8u;
    float qr[4][8];
    float oa[4][8];
    float mw[4];
    float lw[4];
    #pragma unroll
    for (u32 hi = 0u; hi < 4u; ++hi) {
        const float* qp = q + (u64)tq * q_stride + (u64)(qh_base + hi) * 256ull + d0;
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            qr[hi][j] = qp[j] * scale;
            oa[hi][j] = 0.0f;
        }
        mw[hi] = -3.402823466e+38f;
        lw[hi] = 0.0f;
    }

    bool base_aligned8 = (((u64)(kv_pages + kv_offset_in_page) & 7ull) == 0ull) && ((page_bytes & 7u) == 0u);
    u32 scale_idx = (lane < 16u) ? 0u : 1u;
    for (u32 idx = warp_id; idx < k_sel; idx += num_warps) {
        u32 t = sel_row[idx];
        u32 page_slot, tok_in_page;
        fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page);
        u32 page_id = bt[page_slot];
        const u8* row = kv_pages + (u64)page_id * page_bytes + kv_offset_in_page + (u64)tok_in_page * 528ull;

        uint2 k_u2;
        uint2 v_u2;
        if (base_aligned8) {
            k_u2 = ((const uint2*)row)[lane];
            v_u2 = ((const uint2*)(row + 256u))[lane];
        } else {
            const u8* kp = row + d0;
            const u8* vp = row + 256u + d0;
            k_u2.x = (u32)kp[0] | ((u32)kp[1] << 8) | ((u32)kp[2] << 16) | ((u32)kp[3] << 24);
            k_u2.y = (u32)kp[4] | ((u32)kp[5] << 8) | ((u32)kp[6] << 16) | ((u32)kp[7] << 24);
            v_u2.x = (u32)vp[0] | ((u32)vp[1] << 8) | ((u32)vp[2] << 16) | ((u32)vp[3] << 24);
            v_u2.y = (u32)vp[4] | ((u32)vp[5] << 8) | ((u32)vp[6] << 16) | ((u32)vp[7] << 24);
        }
        const float* scales = (const float*)(row + 512u);
        float ks = scales[scale_idx];
        float vs = scales[2u + scale_idx];

        float kf[8];
        float vf[8];
        fp8x2_to_f32x2((u16)(k_u2.x & 0xffffu), kf[0], kf[1]);
        fp8x2_to_f32x2((u16)(k_u2.x >> 16), kf[2], kf[3]);
        fp8x2_to_f32x2((u16)(k_u2.y & 0xffffu), kf[4], kf[5]);
        fp8x2_to_f32x2((u16)(k_u2.y >> 16), kf[6], kf[7]);
        fp8x2_to_f32x2((u16)(v_u2.x & 0xffffu), vf[0], vf[1]);
        fp8x2_to_f32x2((u16)(v_u2.x >> 16), vf[2], vf[3]);
        fp8x2_to_f32x2((u16)(v_u2.y & 0xffffu), vf[4], vf[5]);
        fp8x2_to_f32x2((u16)(v_u2.y >> 16), vf[6], vf[7]);

        #pragma unroll
        for (u32 hi = 0u; hi < 4u; ++hi) {
            float dot = (qr[hi][0] * kf[0] + qr[hi][1] * kf[1] + qr[hi][2] * kf[2] + qr[hi][3] * kf[3]
                + qr[hi][4] * kf[4] + qr[hi][5] * kf[5] + qr[hi][6] * kf[6] + qr[hi][7] * kf[7]) * ks;
            float score = warp_reduce_sum(dot);
            float m_new = fmaxf(mw[hi], score);
            float alpha = (lw[hi] > 0.0f) ? __expf(mw[hi] - m_new) : 0.0f;
            float p = __expf(score - m_new);
            lw[hi] = lw[hi] * alpha + p;
            float p_vs = p * vs;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                oa[hi][j] = oa[hi][j] * alpha + p_vs * vf[j];
            }
            mw[hi] = m_new;
        }
    }

    #pragma unroll
    for (u32 hi = 0u; hi < 4u; ++hi) {
        if (lane == 0u) {
            sm_m[warp_id] = mw[hi];
            sm_l[warp_id] = lw[hi];
        }
        float4* swo = (float4*)(sm_o + warp_id * 256u);
        swo[lane * 2u] = make_float4(oa[hi][0], oa[hi][1], oa[hi][2], oa[hi][3]);
        swo[lane * 2u + 1u] = make_float4(oa[hi][4], oa[hi][5], oa[hi][6], oa[hi][7]);
        __syncthreads();

        float* out_ptr = out + ((u64)tq * num_q_heads + qh_base + hi) * 256ull;
        if (tid < 256u) {
            float m_glob = -3.402823466e+38f;
            for (u32 w = 0u; w < num_warps; ++w) {
                if (sm_l[w] > 0.0f) m_glob = fmaxf(m_glob, sm_m[w]);
            }
            float l_glob = 0.0f;
            float o_glob = 0.0f;
            for (u32 w = 0u; w < num_warps; ++w) {
                if (sm_l[w] > 0.0f) {
                    float c = __expf(sm_m[w] - m_glob);
                    l_glob += sm_l[w] * c;
                    o_glob += sm_o[w * 256u + tid] * c;
                }
            }
            out_ptr[tid] = (l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f;
        }
        __syncthreads();
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 2) void sdsa_attend_grouped4_splitk(
    const float* q,
    const u8* kv_pages,
    const u32* block_tables,
    const u32* sel_indices,
    const u32* sel_counts,
    const u32* seq_ids,
    float2* partial_ml,
    float* partial_o,
    u32 num_queries,
    u32 q_stride,
    u32 top_k_stride,
    u32 num_q_heads,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 kv_offset_in_page,
    u32 block_table_stride,
    u32 splits,
    float scale,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 qh_base = blockIdx.x * 4u;
    u32 tq = blockIdx.y;
    u32 split = blockIdx.z;
    if (qh_base >= num_q_heads || tq >= num_queries || split >= splits) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 k_sel = sel_counts[tq];
    u32 per_split = (k_sel + splits - 1u) / splits;
    u32 k_start = split * per_split;
    u32 k_end = k_start + per_split;
    if (k_end > k_sel) k_end = k_sel;

    if (k_start >= k_end) {
        if (tid < 4u) {
            partial_ml[((u64)tq * num_q_heads + qh_base + tid) * splits + split] =
                make_float2(-3.402823466e+38f, 0.0f);
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const u32* sel_row = sel_indices + (u64)tq * top_k_stride;
    const u32* bt = block_tables + (u64)seq * block_table_stride;

    bool tpp_pow2 = (tokens_per_page & (tokens_per_page - 1u)) == 0u;
    u32 tpp_shift = __ffs(tokens_per_page) - 1u;
    u32 tpp_mask = tokens_per_page - 1u;
    bool tpp_384 = (tokens_per_page == 384u);

    __shared__ float sm_m[4][4];
    __shared__ float sm_l[4][4];
    __shared__ float sm_o[4][4][256];

    u32 d0 = lane * 8u;
    float qr[4][8];
    float oa[4][8];
    float mw[4];
    float lw[4];
    #pragma unroll
    for (u32 hi = 0u; hi < 4u; ++hi) {
        const float* qp = q + (u64)tq * q_stride + (u64)(qh_base + hi) * 256ull + d0;
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            qr[hi][j] = qp[j] * scale;
            oa[hi][j] = 0.0f;
        }
        mw[hi] = -3.402823466e+38f;
        lw[hi] = 0.0f;
    }

    bool base_aligned8 = (((u64)(kv_pages + kv_offset_in_page) & 7ull) == 0ull) && ((page_bytes & 7u) == 0u);
    u32 scale_idx = (lane < 16u) ? 0u : 1u;
    for (u32 idx = k_start + warp_id; idx < k_end; idx += 4u) {
        u32 t = sel_row[idx];
        u32 page_slot, tok_in_page;
        fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page);
        u32 page_id = bt[page_slot];
        const u8* row = kv_pages + (u64)page_id * page_bytes + kv_offset_in_page + (u64)tok_in_page * 528ull;

        uint2 k_u2;
        uint2 v_u2;
        if (base_aligned8) {
            k_u2 = ((const uint2*)row)[lane];
            v_u2 = ((const uint2*)(row + 256u))[lane];
        } else {
            const u8* kp = row + d0;
            const u8* vp = row + 256u + d0;
            k_u2.x = (u32)kp[0] | ((u32)kp[1] << 8) | ((u32)kp[2] << 16) | ((u32)kp[3] << 24);
            k_u2.y = (u32)kp[4] | ((u32)kp[5] << 8) | ((u32)kp[6] << 16) | ((u32)kp[7] << 24);
            v_u2.x = (u32)vp[0] | ((u32)vp[1] << 8) | ((u32)vp[2] << 16) | ((u32)vp[3] << 24);
            v_u2.y = (u32)vp[4] | ((u32)vp[5] << 8) | ((u32)vp[6] << 16) | ((u32)vp[7] << 24);
        }
        const float* scales = (const float*)(row + 512u);
        float ks = scales[scale_idx];
        float vs = scales[2u + scale_idx];

        float kf[8];
        float vf[8];
        fp8x2_to_f32x2((u16)(k_u2.x & 0xffffu), kf[0], kf[1]);
        fp8x2_to_f32x2((u16)(k_u2.x >> 16), kf[2], kf[3]);
        fp8x2_to_f32x2((u16)(k_u2.y & 0xffffu), kf[4], kf[5]);
        fp8x2_to_f32x2((u16)(k_u2.y >> 16), kf[6], kf[7]);
        fp8x2_to_f32x2((u16)(v_u2.x & 0xffffu), vf[0], vf[1]);
        fp8x2_to_f32x2((u16)(v_u2.x >> 16), vf[2], vf[3]);
        fp8x2_to_f32x2((u16)(v_u2.y & 0xffffu), vf[4], vf[5]);
        fp8x2_to_f32x2((u16)(v_u2.y >> 16), vf[6], vf[7]);

        #pragma unroll
        for (u32 hi = 0u; hi < 4u; ++hi) {
            float dot = (qr[hi][0] * kf[0] + qr[hi][1] * kf[1] + qr[hi][2] * kf[2] + qr[hi][3] * kf[3]
                + qr[hi][4] * kf[4] + qr[hi][5] * kf[5] + qr[hi][6] * kf[6] + qr[hi][7] * kf[7]) * ks;
            float score = warp_reduce_sum(dot);
            float m_new = fmaxf(mw[hi], score);
            float alpha = (lw[hi] > 0.0f) ? __expf(mw[hi] - m_new) : 0.0f;
            float p = __expf(score - m_new);
            lw[hi] = lw[hi] * alpha + p;
            float p_vs = p * vs;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                oa[hi][j] = oa[hi][j] * alpha + p_vs * vf[j];
            }
            mw[hi] = m_new;
        }
    }

    #pragma unroll
    for (u32 hi = 0u; hi < 4u; ++hi) {
        if (lane == 0u) {
            sm_m[hi][warp_id] = mw[hi];
            sm_l[hi][warp_id] = lw[hi];
        }
        float4* swo = (float4*)(&sm_o[hi][warp_id][0]);
        swo[lane * 2u] = make_float4(oa[hi][0], oa[hi][1], oa[hi][2], oa[hi][3]);
        swo[lane * 2u + 1u] = make_float4(oa[hi][4], oa[hi][5], oa[hi][6], oa[hi][7]);
    }
    __syncthreads();

    u32 hi = warp_id;
    float m_cta = -3.402823466e+38f;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        if (sm_l[hi][w] > 0.0f) m_cta = fmaxf(m_cta, sm_m[hi][w]);
    }
    float cw[4];
    float l_cta = 0.0f;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        float lw_v = sm_l[hi][w];
        float c = (lw_v > 0.0f) ? __expf(sm_m[hi][w] - m_cta) : 0.0f;
        cw[w] = c;
        l_cta += lw_v * c;
    }
    u64 part_idx = ((u64)tq * num_q_heads + qh_base + hi) * splits + split;
    if (lane == 0u) {
        partial_ml[part_idx] = make_float2(m_cta, l_cta);
    }
    if (l_cta > 0.0f) {
        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {
            if (cw[w] > 0.0f) {
                const float4* src4 = (const float4*)(&sm_o[hi][w][0]);
                float4 v0 = src4[lane * 2u];
                float4 v1 = src4[lane * 2u + 1u];
                acc0.x += v0.x * cw[w];
                acc0.y += v0.y * cw[w];
                acc0.z += v0.z * cw[w];
                acc0.w += v0.w * cw[w];
                acc1.x += v1.x * cw[w];
                acc1.y += v1.y * cw[w];
                acc1.z += v1.z * cw[w];
                acc1.w += v1.w * cw[w];
            }
        }
        float4* dst4 = (float4*)(partial_o + part_idx * 256ull);
        dst4[lane * 2u] = acc0;
        dst4[lane * 2u + 1u] = acc1;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 4) void sdsa_attend_splitk_reduce(
    const float2* partial_ml,
    const float* partial_o,
    float* out,
    u32 num_queries,
    u32 num_q_heads,
    u32 splits,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 qh = blockIdx.x;
    u32 tq = blockIdx.y;
    if (qh >= num_q_heads || tq >= num_queries) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u64 base_part = ((u64)tq * num_q_heads + qh) * splits;

    __shared__ float sm_c[32];
    __shared__ u8 sm_active[32];
    __shared__ float sm_inv_l;

    if (tid < 32u) {
        float2 ml = (tid < splits) ? partial_ml[base_part + tid] : make_float2(-3.402823466e+38f, 0.0f);
        bool active = (tid < splits) && (ml.y > 0.0f);
        float mv = active ? ml.x : -3.402823466e+38f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
        }
        float c = active ? __expf(ml.x - mv) : 0.0f;
        float lv = active ? (ml.y * c) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lv += __shfl_xor_sync(0xffffffffu, lv, off);
        }
        sm_active[tid] = active ? 1u : 0u;
        sm_c[tid] = c;
        if (tid == 0u) {
            sm_inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        }
    }
    __syncthreads();

    float* out_ptr = out + ((u64)tq * num_q_heads + qh) * 256ull;
    float inv_l = sm_inv_l;
    if (inv_l == 0.0f) {
        out_ptr[tid] = 0.0f;
        pdl_launch_dependents(pdl);
        return;
    }

    float acc = 0.0f;
    for (u32 s = 0u; s < splits; ++s) {
        if (sm_active[s]) {
            acc += partial_o[(base_part + s) * 256ull + tid] * sm_c[s];
        }
    }
    out_ptr[tid] = acc * inv_l;
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void sdsa_attend(
    const float* q,
    const u8* kv_pages,
    const u32* block_tables,
    const u32* sel_indices,
    const u32* sel_counts,
    const u32* seq_ids,
    float* out,
    u32 num_queries,
    u32 q_stride,
    u32 top_k_stride,
    u32 num_q_heads,
    u32 head_dim,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 kv_offset_in_page,
    u32 block_table_stride,
    float scale,
    u32 is_bf16_kv,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 qh = blockIdx.x;
    u32 tq = blockIdx.y;
    if (qh >= num_q_heads || tq >= num_queries) return;

    u32 tid = threadIdx.x;
    u32 num_warps = blockDim.x >> 5;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 k_sel = sel_counts[tq];
    const u32* sel_row = sel_indices + (u64)tq * top_k_stride;
    const u32* bt = block_tables + (u64)seq * block_table_stride;

    bool tpp_pow2 = (tokens_per_page & (tokens_per_page - 1u)) == 0u;
    u32 tpp_shift = __ffs(tokens_per_page) - 1u;
    u32 tpp_mask = tokens_per_page - 1u;
    bool tpp_384 = (tokens_per_page == 384u);

    extern __shared__ float sm_buf[];
    float* sm_m = sm_buf;
    float* sm_l = sm_buf + 32u;
    float* sm_o = sm_buf + 64u;

    const float* q_ptr = q + (u64)tq * q_stride + (u64)qh * head_dim;

    if (head_dim == 256u) {
        u32 d0 = lane * 8u;
        float q0 = q_ptr[d0] * scale;
        float q1 = q_ptr[d0 + 1u] * scale;
        float q2 = q_ptr[d0 + 2u] * scale;
        float q3 = q_ptr[d0 + 3u] * scale;
        float q4 = q_ptr[d0 + 4u] * scale;
        float q5 = q_ptr[d0 + 5u] * scale;
        float q6 = q_ptr[d0 + 6u] * scale;
        float q7 = q_ptr[d0 + 7u] * scale;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        float m_w = -3.402823466e+38f;
        float l_w = 0.0f;

        if (!is_bf16_kv) {
            bool base_aligned8 = (((u64)(kv_pages + kv_offset_in_page) & 7ull) == 0ull) && ((page_bytes & 7u) == 0u);
            u32 scale_idx = (lane < 16u) ? 0u : 1u;
            for (u32 idx = warp_id; idx < k_sel; idx += num_warps) {
                u32 t = sel_row[idx];
                u32 page_slot, tok_in_page;
                fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page);
                u32 page_id = bt[page_slot];
                const u8* row = kv_pages + (u64)page_id * page_bytes + kv_offset_in_page + (u64)tok_in_page * 528ull;

                uint2 k_u2;
                uint2 v_u2;
                if (base_aligned8) {
                    k_u2 = ((const uint2*)row)[lane];
                    v_u2 = ((const uint2*)(row + 256u))[lane];
                } else {
                    const u8* kp = row + d0;
                    const u8* vp = row + 256u + d0;
                    k_u2.x = (u32)kp[0] | ((u32)kp[1] << 8) | ((u32)kp[2] << 16) | ((u32)kp[3] << 24);
                    k_u2.y = (u32)kp[4] | ((u32)kp[5] << 8) | ((u32)kp[6] << 16) | ((u32)kp[7] << 24);
                    v_u2.x = (u32)vp[0] | ((u32)vp[1] << 8) | ((u32)vp[2] << 16) | ((u32)vp[3] << 24);
                    v_u2.y = (u32)vp[4] | ((u32)vp[5] << 8) | ((u32)vp[6] << 16) | ((u32)vp[7] << 24);
                }
                const float* scales = (const float*)(row + 512u);
                float ks = scales[scale_idx];
                float vs = scales[2u + scale_idx];

                float kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7;
                fp8x2_to_f32x2((u16)(k_u2.x & 0xffffu), kf0, kf1);
                fp8x2_to_f32x2((u16)(k_u2.x >> 16), kf2, kf3);
                fp8x2_to_f32x2((u16)(k_u2.y & 0xffffu), kf4, kf5);
                fp8x2_to_f32x2((u16)(k_u2.y >> 16), kf6, kf7);
                float dot = (q0 * kf0 + q1 * kf1 + q2 * kf2 + q3 * kf3
                    + q4 * kf4 + q5 * kf5 + q6 * kf6 + q7 * kf7) * ks;
                float score = warp_reduce_sum(dot);
                float m_new = fmaxf(m_w, score);
                float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
                float p = __expf(score - m_new);
                l_w = l_w * alpha + p;
                float p_vs = p * vs;

                float vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7;
                fp8x2_to_f32x2((u16)(v_u2.x & 0xffffu), vf0, vf1);
                fp8x2_to_f32x2((u16)(v_u2.x >> 16), vf2, vf3);
                fp8x2_to_f32x2((u16)(v_u2.y & 0xffffu), vf4, vf5);
                fp8x2_to_f32x2((u16)(v_u2.y >> 16), vf6, vf7);
                o0 = o0 * alpha + p_vs * vf0;
                o1 = o1 * alpha + p_vs * vf1;
                o2 = o2 * alpha + p_vs * vf2;
                o3 = o3 * alpha + p_vs * vf3;
                o4 = o4 * alpha + p_vs * vf4;
                o5 = o5 * alpha + p_vs * vf5;
                o6 = o6 * alpha + p_vs * vf6;
                o7 = o7 * alpha + p_vs * vf7;
                m_w = m_new;
            }
        } else {
            bool base_aligned16 = (((u64)(kv_pages + kv_offset_in_page) & 15ull) == 0ull) && ((page_bytes & 15u) == 0u);
            for (u32 idx = warp_id; idx < k_sel; idx += num_warps) {
                u32 t = sel_row[idx];
                u32 page_slot, tok_in_page;
                fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page);
                u32 page_id = bt[page_slot];
                const u16* row = (const u16*)(kv_pages + (u64)page_id * page_bytes + kv_offset_in_page + (u64)tok_in_page * 1024ull);

                float dot;
                uint4 vu;
                if (base_aligned16) {
                    uint4 ku = ((const uint4*)row)[lane];
                    vu = ((const uint4*)(row + 256u))[lane];
                    dot = q0 * bf16_to_f32((u16)(ku.x & 0xffffu))
                        + q1 * bf16_to_f32((u16)(ku.x >> 16))
                        + q2 * bf16_to_f32((u16)(ku.y & 0xffffu))
                        + q3 * bf16_to_f32((u16)(ku.y >> 16))
                        + q4 * bf16_to_f32((u16)(ku.z & 0xffffu))
                        + q5 * bf16_to_f32((u16)(ku.z >> 16))
                        + q6 * bf16_to_f32((u16)(ku.w & 0xffffu))
                        + q7 * bf16_to_f32((u16)(ku.w >> 16));
                } else {
                    dot = q0 * bf16_to_f32(row[d0]) + q1 * bf16_to_f32(row[d0 + 1u])
                        + q2 * bf16_to_f32(row[d0 + 2u]) + q3 * bf16_to_f32(row[d0 + 3u])
                        + q4 * bf16_to_f32(row[d0 + 4u]) + q5 * bf16_to_f32(row[d0 + 5u])
                        + q6 * bf16_to_f32(row[d0 + 6u]) + q7 * bf16_to_f32(row[d0 + 7u]);
                }
                float score = warp_reduce_sum(dot);
                float m_new = fmaxf(m_w, score);
                float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
                float p = __expf(score - m_new);
                l_w = l_w * alpha + p;

                if (base_aligned16) {
                    o0 = o0 * alpha + p * bf16_to_f32((u16)(vu.x & 0xffffu));
                    o1 = o1 * alpha + p * bf16_to_f32((u16)(vu.x >> 16));
                    o2 = o2 * alpha + p * bf16_to_f32((u16)(vu.y & 0xffffu));
                    o3 = o3 * alpha + p * bf16_to_f32((u16)(vu.y >> 16));
                    o4 = o4 * alpha + p * bf16_to_f32((u16)(vu.z & 0xffffu));
                    o5 = o5 * alpha + p * bf16_to_f32((u16)(vu.z >> 16));
                    o6 = o6 * alpha + p * bf16_to_f32((u16)(vu.w & 0xffffu));
                    o7 = o7 * alpha + p * bf16_to_f32((u16)(vu.w >> 16));
                } else {
                    const u16* vr = row + 256u + d0;
                    o0 = o0 * alpha + p * bf16_to_f32(vr[0]);
                    o1 = o1 * alpha + p * bf16_to_f32(vr[1]);
                    o2 = o2 * alpha + p * bf16_to_f32(vr[2]);
                    o3 = o3 * alpha + p * bf16_to_f32(vr[3]);
                    o4 = o4 * alpha + p * bf16_to_f32(vr[4]);
                    o5 = o5 * alpha + p * bf16_to_f32(vr[5]);
                    o6 = o6 * alpha + p * bf16_to_f32(vr[6]);
                    o7 = o7 * alpha + p * bf16_to_f32(vr[7]);
                }
                m_w = m_new;
            }
        }

        if (lane == 0u) {
            sm_m[warp_id] = m_w;
            sm_l[warp_id] = l_w;
        }
        float4* swo = (float4*)(sm_o + warp_id * 256u);
        swo[lane * 2u] = make_float4(o0, o1, o2, o3);
        swo[lane * 2u + 1u] = make_float4(o4, o5, o6, o7);
        __syncthreads();

        float* out_ptr = out + ((u64)tq * num_q_heads + qh) * 256ull;
        if (tid < 256u) {
            float m_glob = -3.402823466e+38f;
            for (u32 w = 0u; w < num_warps; ++w) {
                if (sm_l[w] > 0.0f) m_glob = fmaxf(m_glob, sm_m[w]);
            }
            float l_glob = 0.0f;
            float o_glob = 0.0f;
            for (u32 w = 0u; w < num_warps; ++w) {
                if (sm_l[w] > 0.0f) {
                    float c = __expf(sm_m[w] - m_glob);
                    l_glob += sm_l[w] * c;
                    o_glob += sm_o[w * 256u + tid] * c;
                }
            }
            out_ptr[tid] = (l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? (q_ptr[d] * scale) : 0.0f;
        o_acc[j] = 0.0f;
    }

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;

    for (u32 idx = warp_id; idx < k_sel; idx += num_warps) {
        u32 t = sel_row[idx];
        u32 page_slot, tok_in_page;
        fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page);
        u32 page_id = bt[page_slot];
        const u8* page_ptr = kv_pages + (u64)page_id * page_bytes + kv_offset_in_page;

        if (is_bf16_kv) {
            const u16* row = (const u16*)(page_ptr + (u64)tok_in_page * (head_dim * 4ull));
            float dot = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) dot += q_reg[j] * bf16_to_f32(row[d]);
            }
            float score = warp_reduce_sum(dot);
            float m_new = fmaxf(m_w, score);
            float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l_w = l_w * alpha + p;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) {
                    o_acc[j] = o_acc[j] * alpha + p * bf16_to_f32(row[head_dim + d]);
                }
            }
            m_w = m_new;
        } else {
            u32 row_bytes = head_dim * 2u + 16u;
            const u8* row = page_ptr + (u64)tok_in_page * row_bytes;
            const u8* k_codes = row;
            const u8* v_codes = row + head_dim;
            const float* k_scales = (const float*)(row + head_dim * 2u);
            const float* v_scales = k_scales + 2u;
            float ks0 = k_scales[0];
            float ks1 = k_scales[1];
            float vs0 = v_scales[0];
            float vs1 = v_scales[1];

            float dot = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) {
                    float ks = (d < 128u) ? ks0 : ks1;
                    dot += q_reg[j] * (fp8_e4m3_to_f32(k_codes[d]) * ks);
                }
            }
            float score = warp_reduce_sum(dot);
            float m_new = fmaxf(m_w, score);
            float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
            float p = __expf(score - m_new);
            l_w = l_w * alpha + p;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 d = lane + j * 32u;
                if (d < head_dim) {
                    float vs = (d < 128u) ? vs0 : vs1;
                    o_acc[j] = o_acc[j] * alpha + p * (fp8_e4m3_to_f32(v_codes[d]) * vs);
                }
            }
            m_w = m_new;
        }
    }

    if (lane == 0u) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        if (d < head_dim) sm_o[warp_id * head_dim + d] = o_acc[j];
    }
    __syncthreads();

    float* out_ptr = out + ((u64)tq * num_q_heads + qh) * head_dim;
    for (u32 d = tid; d < head_dim; d += blockDim.x) {
        float m_glob = -3.402823466e+38f;
        for (u32 w = 0u; w < num_warps; ++w) {
            if (sm_l[w] > 0.0f) m_glob = fmaxf(m_glob, sm_m[w]);
        }
        float l_glob = 0.0f;
        float o_glob = 0.0f;
        for (u32 w = 0u; w < num_warps; ++w) {
            if (sm_l[w] > 0.0f) {
                float c = __expf(sm_m[w] - m_glob);
                l_glob += sm_l[w] * c;
                o_glob += sm_o[w * head_dim + d] * c;
            }
        }
        out_ptr[d] = (l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void moe_router_sigmoid_top10(
    const float* logits,
    const float* bias,
    u32* out_ids,
    float* out_weights,
    u32 num_tokens,
    u32 num_experts,
    u32 top_k,
    float routed_scale,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) return;
    u32 tid = threadIdx.x;

    __shared__ float s_raw[1024];
    __shared__ float s_sel[1024];
    __shared__ float s_max_v[8];
    __shared__ u32 s_max_i[8];
    __shared__ u32 s_chosen_ids[32];
    __shared__ float s_chosen_raw[32];
    __shared__ u32 s_kill;

    const float* lr = logits + (u64)tok * num_experts;
    if (num_experts <= 512u && top_k <= 32u) {
        u32 e0 = tid;
        u32 e1 = tid + 256u;
        float sel0 = -3.402823466e+38f;
        float sel1 = -3.402823466e+38f;
        if (e0 < num_experts) {
            float sig0 = sigmoid_f(lr[e0]);
            s_raw[e0] = sig0;
            sel0 = sig0 + (bias ? __ldg(bias + e0) : 0.0f);
        }
        if (e1 < num_experts) {
            float sig1 = sigmoid_f(lr[e1]);
            s_raw[e1] = sig1;
            sel1 = sig1 + (bias ? __ldg(bias + e1) : 0.0f);
        }
        u32 warp_id = tid >> 5;
        u32 lane = tid & 31u;
        for (u32 k = 0u; k < top_k; ++k) {
            float best_v = sel0;
            u32 best_i = e0;
            if (sel1 > best_v) {
                best_v = sel1;
                best_i = e1;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                u32 oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u) {
                s_max_v[warp_id] = best_v;
                s_max_i[warp_id] = best_i;
            }
            __syncthreads();
            if (warp_id == 0u) {
                float gv = (lane < 8u) ? s_max_v[lane] : -3.402823466e+38f;
                u32 gi = (lane < 8u) ? s_max_i[lane] : 0xffffffffu;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, gv, off);
                    u32 oi = __shfl_xor_sync(0xffffffffu, gi, off);
                    if (ov > gv || (ov == gv && oi < gi)) {
                        gv = ov;
                        gi = oi;
                    }
                }
                if (lane == 0u) {
                    s_chosen_ids[k] = gi;
                    s_chosen_raw[k] = s_raw[gi];
                    s_kill = gi;
                }
            }
            __syncthreads();
            u32 ki = s_kill;
            if (e0 == ki) sel0 = -3.402823466e+38f;
            if (e1 == ki) sel1 = -3.402823466e+38f;
        }
        if (tid == 0u) {
            float sum = 0.0f;
            for (u32 k = 0u; k < top_k; ++k) sum += s_chosen_raw[k];
            float inv = routed_scale / (sum + 1e-20f);
            u32* id_dst = out_ids + (u64)tok * top_k;
            float* w_dst = out_weights + (u64)tok * top_k;
            for (u32 k = 0u; k < top_k; ++k) {
                id_dst[k] = s_chosen_ids[k];
                w_dst[k] = s_chosen_raw[k] * inv;
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    for (u32 e = tid; e < num_experts; e += 256u) {
        float sig = sigmoid_f(lr[e]);
        s_raw[e] = sig;
        s_sel[e] = sig + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    for (u32 k = 0u; k < top_k; ++k) {
        float best_v = -3.402823466e+38f;
        u32 best_i = 0xffffffffu;
        for (u32 e = tid; e < num_experts; e += 256u) {
            float v = s_sel[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            u32 oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if ((tid & 31u) == 0u) {
            s_max_v[tid >> 5] = best_v;
            s_max_i[tid >> 5] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_max_v[0];
            u32 gi = s_max_i[0];
            for (u32 w = 1u; w < 8u; ++w) {
                if (s_max_v[w] > gv || (s_max_v[w] == gv && s_max_i[w] < gi)) {
                    gv = s_max_v[w];
                    gi = s_max_i[w];
                }
            }
            s_chosen_ids[k] = gi;
            s_chosen_raw[k] = s_raw[gi];
            s_sel[gi] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float sum = 0.0f;
        for (u32 k = 0u; k < top_k; ++k) sum += s_chosen_raw[k];
        float inv = routed_scale / (sum + 1e-20f);
        u32* id_dst = out_ids + (u64)tok * top_k;
        float* w_dst = out_weights + (u64)tok * top_k;
        for (u32 k = 0u; k < top_k; ++k) {
            id_dst[k] = s_chosen_ids[k];
            w_dst[k] = s_chosen_raw[k] * inv;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 4) void moe_router_sigmoid_top10_w32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    u32* __restrict__ out_ids,
    float* __restrict__ out_weights,
    u32 num_tokens,
    u32 num_experts,
    u32 top_k,
    float routed_scale,
    u32 pdl
) {
    pdl_wait(pdl);
    logits = pdl_coherent(logits);
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 tok = blockIdx.x * 8u + warp;
    if (tok >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }

    const float* lr = logits + (u64)tok * (u64)num_experts;
    float raw[16];
    float sel[16];
    #pragma unroll
    for (u32 j = 0u; j < 16u; ++j) {
        u32 e = j * 32u + lane;
        if (e < num_experts) {
            float sig = sigmoid_f(lr[e]);
            raw[j] = sig;
            sel[j] = sig + (bias ? __ldg(bias + e) : 0.0f);
        } else {
            raw[j] = 0.0f;
            sel[j] = -3.402823466e+38f;
        }
    }

    u32* id_dst = out_ids + (u64)tok * (u64)top_k;
    float* w_dst = out_weights + (u64)tok * (u64)top_k;
    float chosen_raw_lane = 0.0f;
    u32 chosen_id_lane = 0u;

    for (u32 k = 0u; k < top_k; ++k) {
        float best_v = -3.402823466e+38f;
        u32 best_i = 0xffffffffu;
        #pragma unroll
        for (u32 j = 0u; j < 16u; ++j) {
            float v = sel[j];
            u32 e = j * 32u + lane;
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        #pragma unroll
        for (i32 off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            u32 oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        u32 gi = best_i;
        float gr_local = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 16u; ++j) {
            if (j * 32u + lane == gi) {
                gr_local = raw[j];
                sel[j] = -3.402823466e+38f;
            }
        }
        float gr = __shfl_sync(0xffffffffu, gr_local, (i32)(gi & 31u));
        if (lane == k) {
            chosen_id_lane = gi;
            chosen_raw_lane = gr;
        }
    }

    float sum = (lane < top_k) ? chosen_raw_lane : 0.0f;
    #pragma unroll
    for (i32 off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane < top_k) {
        float inv = routed_scale / (sum + 1e-20f);
        id_dst[lane] = chosen_id_lane;
        w_dst[lane] = chosen_raw_lane * inv;
    }
    pdl_launch_dependents(pdl);
}

struct BellExpertTaskDev {
    u32 expert_id;
    u32 batch_count;
    u32 lat_offset_elems;
    u32 out_offset_elems;
    float weight;
    u32 flags;
    u32 status;
    u32 reserved;
};

struct __align__(64) BellControlBlockDev {
    u32 doorbell;
    u32 done_seq;
    u32 stop;
    u32 layer;
    u32 num_tasks;
    u32 latent_dim;
    u32 hidden_dim;
    float clamp;
    u32 status;
    u32 executed_cpu_count;
    u32 bypassed_gpu_count;
    u32 disk_fallback_count;
    u32 _pad[4];
    BellExpertTaskDev tasks[80];
};

static_assert(sizeof(BellExpertTaskDev) == 32, "BellExpertTaskDev must be 32 bytes");
static_assert(__builtin_offsetof(BellControlBlockDev, tasks) == 64, "tasks offset must be 64");
static_assert(sizeof(BellControlBlockDev) == 2624, "BellControlBlockDev must be 2624 bytes");

extern "C" __global__ void moe_ring(
    const float* lat,
    const u32* expert_ids,
    const float* weights,
    const u64* expert_table,
    BellControlBlockDev* ctrl,
    float* payload,
    i32* task_cpu_slot,
    u32* seq_counter,
    u32 batch,
    u32 top_k,
    u32 layer,
    u32 latent_dim,
    u32 hidden_dim,
    float clamp,
    u32 ring_flags,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    bool ring_empty = (ring_flags & 1u) != 0u;
    bool allow_multi = (ring_flags & 2u) != 0u;
    bool dedup_cold = (ring_flags & 4u) != 0u;
    u32 max_tasks = dedup_cold ? 80u : 32u;
    u32 total_tasks = batch * top_k;
    if (total_tasks > max_tasks) total_tasks = max_tasks;

    __shared__ i32 s_cpu_slot[80];
    __shared__ u32 s_tok_map[80];
    __shared__ u32 s_n_slots;
    __shared__ u32 s_n_bell;

    if (tid == 0u) {
        if (dedup_cold) {
            for (u32 i = 0u; i < total_tasks; ++i) {
                s_cpu_slot[i] = -1;
            }
            u32 n_bell = 0u;
            u32 n_slots = 0u;
            for (u32 i = 0u; i < total_tasks; ++i) {
                if (s_cpu_slot[i] != -1) continue;
                u32 eid = expert_ids[i];
                if (expert_table[eid] != 0ull) continue;
                if (n_bell >= 80u || n_slots >= 80u) continue;
                u32 start_slot = n_slots;
                u32 bc = 0u;
                for (u32 j = i; j < total_tasks; ++j) {
                    if (s_cpu_slot[j] == -1 && expert_ids[j] == eid && n_slots < 80u) {
                        s_cpu_slot[j] = (i32)n_slots;
                        s_tok_map[n_slots] = j / top_k;
                        n_slots += 1u;
                        bc += 1u;
                    }
                }
                ctrl->tasks[n_bell].expert_id = eid;
                ctrl->tasks[n_bell].batch_count = bc;
                ctrl->tasks[n_bell].lat_offset_elems = start_slot * latent_dim;
                ctrl->tasks[n_bell].out_offset_elems = (80u + start_slot) * latent_dim;
                ctrl->tasks[n_bell].weight = 1.0f;
                ctrl->tasks[n_bell].flags = 2u;
                ctrl->tasks[n_bell].status = 0u;
                ctrl->tasks[n_bell].reserved = 0u;
                n_bell += 1u;
            }
            s_n_slots = n_slots;
            s_n_bell = n_bell;
        } else {
            u32 n_cpu = 0u;
            for (u32 i = 0u; i < total_tasks; ++i) {
                u32 eid = expert_ids[i];
                if (expert_table[eid] != 0ull) {
                    s_cpu_slot[i] = -1;
                    continue;
                }
                u32 cnt = 0u;
                for (u32 j = 0u; j < total_tasks; ++j) {
                    if (expert_ids[j] == eid) cnt += 1u;
                }
                if ((cnt == 1u || allow_multi) && n_cpu < 32u) {
                    u32 slot = n_cpu;
                    n_cpu += 1u;
                    s_cpu_slot[i] = (i32)slot;
                    s_tok_map[slot] = i / top_k;
                    ctrl->tasks[slot].expert_id = eid;
                    ctrl->tasks[slot].batch_count = 1u;
                    ctrl->tasks[slot].lat_offset_elems = slot * latent_dim;
                    ctrl->tasks[slot].out_offset_elems = (32u + slot) * latent_dim;
                    ctrl->tasks[slot].weight = weights[i];
                    ctrl->tasks[slot].flags = (cnt > 1u) ? 2u : 0u;
                    ctrl->tasks[slot].status = 0u;
                    ctrl->tasks[slot].reserved = 0u;
                } else {
                    s_cpu_slot[i] = -1;
                }
            }
            s_n_slots = n_cpu;
            s_n_bell = n_cpu;
        }
    }
    __syncthreads();

    for (u32 i = tid; i < total_tasks; i += blockDim.x) {
        if (task_cpu_slot) task_cpu_slot[i] = s_cpu_slot[i];
    }

    u32 n_slots = s_n_slots;
    if (((latent_dim & 3u) == 0u) && ((((u64)lat | (u64)payload) & 15ull) == 0ull)) {
        u32 lat_v4 = latent_dim >> 2;
        for (u32 slot = 0u; slot < n_slots; ++slot) {
            u32 tok = s_tok_map[slot];
            const float4* src4 = (const float4*)(lat + (u64)tok * latent_dim);
            float4* dst4 = (float4*)(payload + (u64)slot * latent_dim);
            for (u32 d = tid; d < lat_v4; d += blockDim.x) {
                dst4[d] = src4[d];
            }
        }
    } else {
        for (u32 slot = 0u; slot < n_slots; ++slot) {
            u32 tok = s_tok_map[slot];
            const float* src = lat + (u64)tok * latent_dim;
            float* dst = payload + (u64)slot * latent_dim;
            for (u32 d = tid; d < latent_dim; d += blockDim.x) {
                dst[d] = src[d];
            }
        }
    }
    __syncthreads();

    u32 n_bell = s_n_bell;
    if (tid == 0u && (n_bell > 0u || ring_empty)) {
        ctrl->layer = layer;
        ctrl->num_tasks = n_bell;
        ctrl->latent_dim = latent_dim;
        ctrl->hidden_dim = hidden_dim;
        ctrl->clamp = clamp;
        ctrl->status = 0u;
        u32 next_seq = seq_counter ? (atomicAdd(seq_counter, 1u) + 1u) : (ctrl->doorbell + 1u);
        __threadfence_system();
        volatile u32* db = &ctrl->doorbell;
        *db = next_seq;
        __threadfence_system();
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void moe_merge(
    const float* gpu_out,
    const BellControlBlockDev* ctrl,
    const float* payload,
    const i32* task_cpu_slot,
    const float* task_weights,
    float* lat_sum_out,
    u32 batch,
    u32 top_k,
    u32 latent_dim,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.y;
    u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= batch || d >= latent_dim) return;

    float sum = 0.0f;
    u32 base = tok * top_k;
    for (u32 j = 0u; j < top_k; ++j) {
        u32 task_idx = base + j;
        i32 cpu_slot = task_cpu_slot ? task_cpu_slot[task_idx] : -1;
        if (cpu_slot >= 0) {
            if (task_weights) {
                sum += payload[(u64)(80u + (u32)cpu_slot) * latent_dim + d] * task_weights[task_idx];
            } else {
                u32 out_off = ctrl->tasks[cpu_slot].out_offset_elems;
                sum += payload[(u64)out_off + d];
            }
        } else {
            sum += gpu_out[(u64)task_idx * latent_dim + d];
        }
    }
    lat_sum_out[(u64)tok * latent_dim + d] = sum;
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void moe_group_hot_small(
    const u32* expert_ids,
    const u64* expert_table,
    u32* group_eids,
    u32* group_offs,
    u32* sorted_tids,
    u32 total_tasks,
    u32 num_experts,
    u32 max_groups,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 l = threadIdx.x;
    u32 n_t = (total_tasks <= 80u) ? total_tasks : 80u;
    u32 e0 = 0xffffffffu;
    u32 e1 = 0xffffffffu;
    u32 e2 = 0xffffffffu;
    bool h0 = false;
    bool h1 = false;
    bool h2 = false;
    if (l < n_t) {
        e0 = expert_ids[l];
        h0 = (e0 < num_experts && expert_table[e0] != 0ull);
    }
    if (l + 32u < n_t) {
        e1 = expert_ids[l + 32u];
        h1 = (e1 < num_experts && expert_table[e1] != 0ull);
    }
    if (l + 64u < n_t) {
        e2 = expert_ids[l + 64u];
        h2 = (e2 < num_experts && expert_table[e2] != 0ull);
    }
    u32 rem0 = __ballot_sync(0xffffffffu, h0);
    u32 rem1 = __ballot_sync(0xffffffffu, h1);
    u32 rem2 = __ballot_sync(0xffffffffu, h2);
    u32 lt_mask = (1u << l) - 1u;
    u32 ng = 0u;
    u32 out_pos = 0u;
    if (l == 0u) {
        group_offs[0] = 0u;
    }
    while ((rem0 | rem1 | rem2) != 0u && ng < max_groups) {
        u32 target;
        if (rem0 != 0u) {
            u32 src = (u32)(__ffs((int)rem0) - 1);
            target = __shfl_sync(0xffffffffu, e0, src);
        } else if (rem1 != 0u) {
            u32 src = (u32)(__ffs((int)rem1) - 1);
            target = __shfl_sync(0xffffffffu, e1, src);
        } else {
            u32 src = (u32)(__ffs((int)rem2) - 1);
            target = __shfl_sync(0xffffffffu, e2, src);
        }
        bool hit0 = ((rem0 >> l) & 1u) != 0u && e0 == target;
        bool hit1 = ((rem1 >> l) & 1u) != 0u && e1 == target;
        bool hit2 = ((rem2 >> l) & 1u) != 0u && e2 == target;
        u32 m0 = __ballot_sync(0xffffffffu, hit0);
        u32 m1 = __ballot_sync(0xffffffffu, hit1);
        u32 m2 = __ballot_sync(0xffffffffu, hit2);
        u32 c0 = (u32)__popc(m0);
        u32 c1 = (u32)__popc(m1);
        u32 c2 = (u32)__popc(m2);
        if (hit0) sorted_tids[out_pos + (u32)__popc(m0 & lt_mask)] = l;
        if (hit1) sorted_tids[out_pos + c0 + (u32)__popc(m1 & lt_mask)] = l + 32u;
        if (hit2) sorted_tids[out_pos + c0 + c1 + (u32)__popc(m2 & lt_mask)] = l + 64u;
        out_pos += c0 + c1 + c2;
        if (l == 0u) {
            group_eids[ng] = target;
            group_offs[ng + 1u] = out_pos;
        }
        ng += 1u;
        rem0 &= ~m0;
        rem1 &= ~m1;
        rem2 &= ~m2;
    }
    for (u32 g = ng + l; g < max_groups; g += 32u) {
        group_eids[g] = 0u;
        group_offs[g + 1u] = out_pos;
    }
    for (u32 t = out_pos + l; t < n_t; t += 32u) {
        sorted_tids[t] = 0xffffffffu;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void relu2_q8_1(
    const float* x,
    u8* out_q8_1,
    float* out_f32,
    u32 rows,
    u32 cols,
    float clamp,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y;
    u32 n_blocks = cols >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 blk = blockIdx.x * 8u + warp_id;
    if (row >= rows || blk >= n_blocks) return;

    u64 elem_idx = (u64)row * cols + (u64)blk * 32ull + lane;
    float v = relu2_clamped_f(x[elem_idx], clamp);
    if (out_f32) {
        out_f32[elem_idx] = v;
    }
    if (out_q8_1) {
        float amax = warp_reduce_max(fabsf(v));
        float d = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        i32 qi = __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f));
        float sum_q = warp_reduce_sum((float)qi) * d;
        u8* dst = out_q8_1 + ((u64)row * n_blocks + blk) * 36ull;
        if (lane == 0u) {
            u16 d16 = f32_to_f16(d);
            u16 s16 = f32_to_f16(sum_q);
            dst[0] = (u8)(d16 & 0xffu);
            dst[1] = (u8)(d16 >> 8);
            dst[2] = (u8)(s16 & 0xffu);
            dst[3] = (u8)(s16 >> 8);
        }
        dst[4u + lane] = (u8)((i8)qi);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void latent_combine(
    const float* inputs,
    const float* weights,
    const float* norm_weight,
    float* out,
    u16* out_bf16,
    u32 rows,
    u32 num_items,
    u32 cols,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    extern __shared__ float s_acc[];

    float sq = 0.0f;
    for (u32 c = tid; c < cols; c += 256u) {
        float sum = 0.0f;
        for (u32 j = 0u; j < num_items; ++j) {
            float v = inputs[((u64)row * num_items + j) * cols + c];
            float w = weights ? weights[(u64)row * num_items + j] : 1.0f;
            sum += w * v;
        }
        if (cols <= 8192u) s_acc[c] = sum;
        sq += sum * sum;
    }

    float inv = 1.0f;
    if (norm_weight) {
        float tot = block_reduce_sum_256(sq, s_warp);
        inv = rsqrtf(tot / (float)cols + eps);
    } else if (cols <= 8192u) {
        __syncthreads();
    }

    float* dst = out ? (out + (u64)row * cols) : 0;
    u16* dst_bf16 = out_bf16 ? (out_bf16 + (u64)row * cols) : 0;
    if (!dst && dst_bf16 && cols <= 8192u && ((cols & 3u) == 0u) && (((u64)dst_bf16 & 7ull) == 0ull)) {
        u32 cols4 = cols >> 2;
        const float4* s_acc4 = (const float4*)s_acc;
        uint2* dst4 = (uint2*)dst_bf16;
        bool nw_aligned = norm_weight && (((u64)norm_weight & 15ull) == 0ull);
        const float4* nw4 = (const float4*)norm_weight;
        for (u32 i = tid; i < cols4; i += 256u) {
            float4 v = s_acc4[i];
            if (norm_weight) {
                float4 nw = nw_aligned
                    ? nw4[i]
                    : make_float4(
                        norm_weight[(i << 2) + 0u],
                        norm_weight[(i << 2) + 1u],
                        norm_weight[(i << 2) + 2u],
                        norm_weight[(i << 2) + 3u]
                    );
                v.x = (v.x * inv) * nw.x;
                v.y = (v.y * inv) * nw.y;
                v.z = (v.z * inv) * nw.z;
                v.w = (v.w * inv) * nw.w;
            }
            uint2 packed;
            packed.x = f32x2_to_bf16x2(v.x, v.y);
            packed.y = f32x2_to_bf16x2(v.z, v.w);
            dst4[i] = packed;
        }
    } else {
        for (u32 c = tid; c < cols; c += 256u) {
            float val;
            if (cols <= 8192u) {
                val = s_acc[c];
            } else {
                val = 0.0f;
                for (u32 j = 0u; j < num_items; ++j) {
                    float v = inputs[((u64)row * num_items + j) * cols + c];
                    float w = weights ? weights[(u64)row * num_items + j] : 1.0f;
                    val += w * v;
                }
            }
            float res = norm_weight ? (val * inv * norm_weight[c]) : val;
            if (dst) dst[c] = res;
            if (dst_bf16) dst_bf16[c] = f32_to_bf16(res);
        }
    }
    pdl_launch_dependents(pdl);
}

struct Abl4VramHeaderDev {
    u32 hidden_size;
    u32 num_layers;
    u32 max_rank;
    float scale;
};

extern "C" __global__ void abl4_full_rxr_rows(
    float* y,
    const u8* abl_slot,
    u32 layer_index,
    u32 site,
    u32 rows,
    u32 hidden_size,
    float scale_override,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows || !abl_slot) return;

    const Abl4VramHeaderDev* hdr = (const Abl4VramHeaderDev*)abl_slot;
    float scale = hdr->scale * scale_override;
    if (layer_index >= hdr->num_layers || scale == 0.0f || hdr->hidden_size != hidden_size) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 kmax = hdr->max_rank;
    u64 layer_stride = 4ull + (2ull * kmax * kmax + (u64)hidden_size * kmax) * 4ull;
    const u8* layer_ptr = abl_slot + 16ull + (u64)layer_index * layer_stride;
    u32 kl = *((const u32*)layer_ptr);
    if (kl == 0u || kl > kmax || kmax > 64u) {
        pdl_launch_dependents(pdl);
        return;
    }

    const float* attn_mat = (const float*)(layer_ptr + 4ull);
    const float* mlp_mat = attn_mat + (u64)kmax * kmax;
    const float* mat = (site == 0u) ? attn_mat : mlp_mat;
    const float* basis = mlp_mat + (u64)kmax * kmax;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    __shared__ float s_warp[8];
    __shared__ float s_c_part[8][8];
    __shared__ float s_c[64];
    __shared__ float s_t[64];

    float* y_row = y + (u64)row * hidden_size;
    if (kl <= 8u) {
        float c[8];
        #pragma unroll
        for (u32 q = 0u; q < 8u; ++q) {
            c[q] = 0.0f;
        }
        for (u32 i = tid; i < hidden_size; i += 256u) {
            float yi = y_row[i];
            const float* brow = basis + (u64)i * kmax;
            for (u32 q = 0u; q < kl; ++q) {
                c[q] = fmaf(yi, __ldg(brow + q), c[q]);
            }
        }
        for (u32 q = 0u; q < kl; ++q) {
            float wsum = warp_reduce_sum(c[q]);
            if (lane == 0u) {
                s_c_part[warp_id][q] = wsum;
            }
        }
        __syncthreads();

        if (warp_id == 0u) {
            if (lane < kl) {
                float sum = 0.0f;
                #pragma unroll
                for (u32 w = 0u; w < 8u; ++w) {
                    sum += s_c_part[w][lane];
                }
                s_c[lane] = sum;
            }
            __syncwarp();
            if (lane < kl) {
                float t = 0.0f;
                for (u32 q = 0u; q < kl; ++q) {
                    t = fmaf(mat[(u64)lane * kmax + q] * scale, s_c[q], t);
                }
                s_t[lane] = t;
            }
        }
        __syncthreads();

        float tr[8];
        for (u32 j = 0u; j < kl; ++j) {
            tr[j] = s_t[j];
        }
        for (u32 i = tid; i < hidden_size; i += 256u) {
            const float* brow = basis + (u64)i * kmax;
            float acc = 0.0f;
            for (u32 j = 0u; j < kl; ++j) {
                acc = fmaf(tr[j], __ldg(brow + j), acc);
            }
            y_row[i] -= acc;
        }
    } else {
        for (u32 q = 0u; q < kl; ++q) {
            float dot = 0.0f;
            for (u32 i = tid; i < hidden_size; i += 256u) {
                dot += y_row[i] * basis[(u64)i * kmax + q];
            }
            dot = block_reduce_sum_256(dot, s_warp);
            if (tid == 0u) s_c[q] = dot;
            __syncthreads();
        }

        if (tid < kl) {
            u32 j = tid;
            float t = 0.0f;
            for (u32 q = 0u; q < kl; ++q) {
                t = fmaf(mat[(u64)j * kmax + q] * scale, s_c[q], t);
            }
            s_t[j] = t;
        }
        __syncthreads();

        for (u32 i = tid; i < hidden_size; i += 256u) {
            float acc = 0.0f;
            for (u32 j = 0u; j < kl; ++j) {
                acc = fmaf(s_t[j], basis[(u64)i * kmax + j], acc);
            }
            y_row[i] -= acc;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void wide_residual_step_abl4(
    float* streams,
    const float* update,
    const float* update2,
    const float* write_logits,
    const float* retain_logits,
    const float* read1_logits,
    const float* norm1,
    float* out1,
    const float* read2_logits,
    const float* norm2,
    float* out2,
    const u8* abl_slot,
    u32 abl_layer,
    u32 abl_site,
    float abl_scale_override,
    u32 rows,
    u32 hidden_size,
    float max_forget,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    __shared__ float s_warp1[8];
    __shared__ float s_warp1_lo[8];
    __shared__ float s_warp2[8];
    __shared__ float s_warp2_lo[8];
    __shared__ float s_c_part[8][8];
    __shared__ float s_c[64];
    __shared__ float s_t[64];

    bool do_write = (update != 0 && write_logits != 0 && retain_logits != 0);
    bool do_read1 = (out1 != 0 && read1_logits != 0 && norm1 != 0);
    bool do_read2 = (out2 != 0 && read2_logits != 0 && norm2 != 0);

    bool do_abl4 = false;
    u32 kl = 0u;
    u32 kmax = 0u;
    float abl_scale = 0.0f;
    const float* abl_mat = 0;
    const float* abl_basis = 0;
    if (do_write && abl_slot != 0) {
        const Abl4VramHeaderDev* hdr = (const Abl4VramHeaderDev*)abl_slot;
        float sc = hdr->scale * abl_scale_override;
        if (abl_layer < hdr->num_layers && sc != 0.0f && hdr->hidden_size == hidden_size) {
            u32 km = hdr->max_rank;
            u64 lstride = 4ull + (2ull * km * km + (u64)hidden_size * km) * 4ull;
            const u8* lptr = abl_slot + 16ull + (u64)abl_layer * lstride;
            u32 k_l = *((const u32*)lptr);
            if (k_l > 0u && k_l <= km && km <= 64u) {
                do_abl4 = true;
                kl = k_l;
                kmax = km;
                abl_scale = sc;
                const float* attn_mat = (const float*)(lptr + 4ull);
                const float* mlp_mat = attn_mat + (u64)km * km;
                abl_mat = (abl_site == 0u) ? attn_mat : mlp_mat;
                abl_basis = mlp_mat + (u64)km * km;
            }
        }
    }

    float wr0 = 0.0f, wr1 = 0.0f, wr2 = 0.0f;
    float rt0 = 1.0f, rt1 = 1.0f, rt2 = 1.0f;
    float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f;
    float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f;
    if (do_write) {
        wr0 = 2.0f * sigmoid_f(__ldg(write_logits + 0u));
        wr1 = 2.0f * sigmoid_f(__ldg(write_logits + 1u));
        wr2 = 2.0f * sigmoid_f(__ldg(write_logits + 2u));
        rt0 = 1.0f - max_forget * sigmoid_f(-__ldg(retain_logits + 0u));
        rt1 = 1.0f - max_forget * sigmoid_f(-__ldg(retain_logits + 1u));
        rt2 = 1.0f - max_forget * sigmoid_f(-__ldg(retain_logits + 2u));
    }
    if (do_read1) {
        r10 = sigmoid_f(__ldg(read1_logits + 0u));
        r11 = sigmoid_f(__ldg(read1_logits + 1u));
        r12 = sigmoid_f(__ldg(read1_logits + 2u));
    }
    if (do_read2) {
        r20 = sigmoid_f(__ldg(read2_logits + 0u));
        r21 = sigmoid_f(__ldg(read2_logits + 1u));
        r22 = sigmoid_f(__ldg(read2_logits + 2u));
    }

    float* st_base = streams + (u64)row * 3ull * hidden_size;
    float* st0 = st_base;
    float* st1 = st_base + hidden_size;
    float* st2 = st_base + 2ull * hidden_size;
    const float* u1_row = update ? (update + (u64)row * hidden_size) : 0;
    const float* u2_row = update2 ? (update2 + (u64)row * hidden_size) : 0;
    float* o1_row = out1 ? (out1 + (u64)row * hidden_size) : 0;
    float* o2_row = out2 ? (out2 + (u64)row * hidden_size) : 0;

    bool fast4 = ((hidden_size & 3u) == 0u)
        && (hidden_size <= 4096u)
        && ((((u64)st0 | (u64)st1 | (u64)st2) & 15ull) == 0ull)
        && (!do_write || ((((u64)u1_row | (u64)u2_row) & 15ull) == 0ull))
        && (!do_read1 || ((((u64)o1_row | (u64)norm1) & 15ull) == 0ull))
        && (!do_read2 || ((((u64)o2_row | (u64)norm2) & 15ull) == 0ull));

    Df2 sq1 = {0.0f, 0.0f};
    Df2 sq2 = {0.0f, 0.0f};

    if (fast4 && (!do_abl4 || kl <= 8u)) {
        u32 n4 = hidden_size >> 2;
        float4* st0_4 = (float4*)st0;
        float4* st1_4 = (float4*)st1;
        float4* st2_4 = (float4*)st2;
        const float4* u1_4 = (const float4*)u1_row;
        const float4* u2_4 = (const float4*)u2_row;

        float4 u_reg[4];
        if (do_write) {
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                u32 idx = tid + k * 256u;
                if (idx < n4) {
                    float4 u = u1_4[idx];
                    if (u2_4) {
                        float4 u2 = u2_4[idx];
                        u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
                    }
                    u_reg[k] = u;
                } else {
                    u_reg[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            if (do_abl4) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
                #pragma unroll
                for (u32 k = 0u; k < 4u; ++k) {
                    u32 idx = tid + k * 256u;
                    if (idx < n4) {
                        u32 i0 = idx << 2;
                        float4 u = u_reg[k];
                        const float* b0 = abl_basis + (u64)i0 * kmax;
                        const float* b1 = b0 + kmax;
                        const float* b2 = b1 + kmax;
                        const float* b3 = b2 + kmax;
                        if (kl > 0u) c0 = fmaf(u.x, __ldg(b0 + 0u), fmaf(u.y, __ldg(b1 + 0u), fmaf(u.z, __ldg(b2 + 0u), fmaf(u.w, __ldg(b3 + 0u), c0))));
                        if (kl > 1u) c1 = fmaf(u.x, __ldg(b0 + 1u), fmaf(u.y, __ldg(b1 + 1u), fmaf(u.z, __ldg(b2 + 1u), fmaf(u.w, __ldg(b3 + 1u), c1))));
                        if (kl > 2u) c2 = fmaf(u.x, __ldg(b0 + 2u), fmaf(u.y, __ldg(b1 + 2u), fmaf(u.z, __ldg(b2 + 2u), fmaf(u.w, __ldg(b3 + 2u), c2))));
                        if (kl > 3u) c3 = fmaf(u.x, __ldg(b0 + 3u), fmaf(u.y, __ldg(b1 + 3u), fmaf(u.z, __ldg(b2 + 3u), fmaf(u.w, __ldg(b3 + 3u), c3))));
                        if (kl > 4u) c4 = fmaf(u.x, __ldg(b0 + 4u), fmaf(u.y, __ldg(b1 + 4u), fmaf(u.z, __ldg(b2 + 4u), fmaf(u.w, __ldg(b3 + 4u), c4))));
                        if (kl > 5u) c5 = fmaf(u.x, __ldg(b0 + 5u), fmaf(u.y, __ldg(b1 + 5u), fmaf(u.z, __ldg(b2 + 5u), fmaf(u.w, __ldg(b3 + 5u), c5))));
                        if (kl > 6u) c6 = fmaf(u.x, __ldg(b0 + 6u), fmaf(u.y, __ldg(b1 + 6u), fmaf(u.z, __ldg(b2 + 6u), fmaf(u.w, __ldg(b3 + 6u), c6))));
                        if (kl > 7u) c7 = fmaf(u.x, __ldg(b0 + 7u), fmaf(u.y, __ldg(b1 + 7u), fmaf(u.z, __ldg(b2 + 7u), fmaf(u.w, __ldg(b3 + 7u), c7))));
                    }
                }
                if (kl > 0u) { float w = warp_reduce_sum(c0); if (lane == 0u) s_c_part[warp_id][0] = w; }
                if (kl > 1u) { float w = warp_reduce_sum(c1); if (lane == 0u) s_c_part[warp_id][1] = w; }
                if (kl > 2u) { float w = warp_reduce_sum(c2); if (lane == 0u) s_c_part[warp_id][2] = w; }
                if (kl > 3u) { float w = warp_reduce_sum(c3); if (lane == 0u) s_c_part[warp_id][3] = w; }
                if (kl > 4u) { float w = warp_reduce_sum(c4); if (lane == 0u) s_c_part[warp_id][4] = w; }
                if (kl > 5u) { float w = warp_reduce_sum(c5); if (lane == 0u) s_c_part[warp_id][5] = w; }
                if (kl > 6u) { float w = warp_reduce_sum(c6); if (lane == 0u) s_c_part[warp_id][6] = w; }
                if (kl > 7u) { float w = warp_reduce_sum(c7); if (lane == 0u) s_c_part[warp_id][7] = w; }
                __syncthreads();
                if (warp_id == 0u) {
                    if (lane < kl) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (u32 w = 0u; w < 8u; ++w) sum += s_c_part[w][lane];
                        s_c[lane] = sum;
                    }
                    __syncwarp();
                    if (lane < kl) {
                        float t = 0.0f;
                        for (u32 q = 0u; q < kl; ++q) {
                            t = fmaf(abl_mat[(u64)lane * kmax + q] * abl_scale, s_c[q], t);
                        }
                        s_t[lane] = t;
                    }
                }
                __syncthreads();
                float t0 = (kl > 0u) ? s_t[0] : 0.0f;
                float t1 = (kl > 1u) ? s_t[1] : 0.0f;
                float t2 = (kl > 2u) ? s_t[2] : 0.0f;
                float t3 = (kl > 3u) ? s_t[3] : 0.0f;
                float t4 = (kl > 4u) ? s_t[4] : 0.0f;
                float t5 = (kl > 5u) ? s_t[5] : 0.0f;
                float t6 = (kl > 6u) ? s_t[6] : 0.0f;
                float t7 = (kl > 7u) ? s_t[7] : 0.0f;
                #pragma unroll
                for (u32 k = 0u; k < 4u; ++k) {
                    u32 idx = tid + k * 256u;
                    if (idx < n4) {
                        u32 i0 = idx << 2;
                        const float* b0 = abl_basis + (u64)i0 * kmax;
                        const float* b1 = b0 + kmax;
                        const float* b2 = b1 + kmax;
                        const float* b3 = b2 + kmax;
                        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
                        if (kl > 0u) { ax = fmaf(t0, __ldg(b0 + 0u), ax); ay = fmaf(t0, __ldg(b1 + 0u), ay); az = fmaf(t0, __ldg(b2 + 0u), az); aw = fmaf(t0, __ldg(b3 + 0u), aw); }
                        if (kl > 1u) { ax = fmaf(t1, __ldg(b0 + 1u), ax); ay = fmaf(t1, __ldg(b1 + 1u), ay); az = fmaf(t1, __ldg(b2 + 1u), az); aw = fmaf(t1, __ldg(b3 + 1u), aw); }
                        if (kl > 2u) { ax = fmaf(t2, __ldg(b0 + 2u), ax); ay = fmaf(t2, __ldg(b1 + 2u), ay); az = fmaf(t2, __ldg(b2 + 2u), az); aw = fmaf(t2, __ldg(b3 + 2u), aw); }
                        if (kl > 3u) { ax = fmaf(t3, __ldg(b0 + 3u), ax); ay = fmaf(t3, __ldg(b1 + 3u), ay); az = fmaf(t3, __ldg(b2 + 3u), az); aw = fmaf(t3, __ldg(b3 + 3u), aw); }
                        if (kl > 4u) { ax = fmaf(t4, __ldg(b0 + 4u), ax); ay = fmaf(t4, __ldg(b1 + 4u), ay); az = fmaf(t4, __ldg(b2 + 4u), az); aw = fmaf(t4, __ldg(b3 + 4u), aw); }
                        if (kl > 5u) { ax = fmaf(t5, __ldg(b0 + 5u), ax); ay = fmaf(t5, __ldg(b1 + 5u), ay); az = fmaf(t5, __ldg(b2 + 5u), az); aw = fmaf(t5, __ldg(b3 + 5u), aw); }
                        if (kl > 6u) { ax = fmaf(t6, __ldg(b0 + 6u), ax); ay = fmaf(t6, __ldg(b1 + 6u), ay); az = fmaf(t6, __ldg(b2 + 6u), az); aw = fmaf(t6, __ldg(b3 + 6u), aw); }
                        if (kl > 7u) { ax = fmaf(t7, __ldg(b0 + 7u), ax); ay = fmaf(t7, __ldg(b1 + 7u), ay); az = fmaf(t7, __ldg(b2 + 7u), az); aw = fmaf(t7, __ldg(b3 + 7u), aw); }
                        u_reg[k].x -= ax;
                        u_reg[k].y -= ay;
                        u_reg[k].z -= az;
                        u_reg[k].w -= aw;
                    }
                }
            }
        }

        float4 o1_reg[4];
        float4 o2_reg[4];

        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            u32 idx = tid + k * 256u;
            if (idx < n4) {
                float4 v0 = st0_4[idx];
                float4 v1 = st1_4[idx];
                float4 v2 = st2_4[idx];
                if (do_write) {
                    float4 u = u_reg[k];
                    v0.x = v0.x * rt0 + u.x * wr0;
                    v0.y = v0.y * rt0 + u.y * wr0;
                    v0.z = v0.z * rt0 + u.z * wr0;
                    v0.w = v0.w * rt0 + u.w * wr0;
                    v1.x = v1.x * rt1 + u.x * wr1;
                    v1.y = v1.y * rt1 + u.y * wr1;
                    v1.z = v1.z * rt1 + u.z * wr1;
                    v1.w = v1.w * rt1 + u.w * wr1;
                    v2.x = v2.x * rt2 + u.x * wr2;
                    v2.y = v2.y * rt2 + u.y * wr2;
                    v2.z = v2.z * rt2 + u.z * wr2;
                    v2.w = v2.w * rt2 + u.w * wr2;
                    st0_4[idx] = v0;
                    st1_4[idx] = v1;
                    st2_4[idx] = v2;
                }
                if (do_read1) {
                    float4 o1;
                    o1.x = r10 * v0.x + r11 * v1.x + r12 * v2.x;
                    o1.y = r10 * v0.y + r11 * v1.y + r12 * v2.y;
                    o1.z = r10 * v0.z + r11 * v1.z + r12 * v2.z;
                    o1.w = r10 * v0.w + r11 * v1.w + r12 * v2.w;
                    o1_reg[k] = o1;
                    sq1 = df2_sqr_add(sq1, o1.x);
                    sq1 = df2_sqr_add(sq1, o1.y);
                    sq1 = df2_sqr_add(sq1, o1.z);
                    sq1 = df2_sqr_add(sq1, o1.w);
                }
                if (do_read2) {
                    float4 o2;
                    o2.x = r20 * v0.x + r21 * v1.x + r22 * v2.x;
                    o2.y = r20 * v0.y + r21 * v1.y + r22 * v2.y;
                    o2.z = r20 * v0.z + r21 * v1.z + r22 * v2.z;
                    o2.w = r20 * v0.w + r21 * v1.w + r22 * v2.w;
                    o2_reg[k] = o2;
                    sq2 = df2_sqr_add(sq2, o2.x);
                    sq2 = df2_sqr_add(sq2, o2.y);
                    sq2 = df2_sqr_add(sq2, o2.z);
                    sq2 = df2_sqr_add(sq2, o2.w);
                }
            }
        }

        if (do_read1 || do_read2) {
            Df2 w1 = do_read1 ? warp_reduce_sum_df2(sq1) : Df2{0.0f, 0.0f};
            Df2 w2 = do_read2 ? warp_reduce_sum_df2(sq2) : Df2{0.0f, 0.0f};
            if (lane == 0u) {
                s_warp1[warp_id] = w1.hi;
                s_warp1_lo[warp_id] = w1.lo;
                s_warp2[warp_id] = w2.hi;
                s_warp2_lo[warp_id] = w2.lo;
            }
            __syncthreads();
            if (tid == 0u) {
                double a1 = 0.0;
                double a2 = 0.0;
                #pragma unroll
                for (u32 w = 0u; w < 8u; ++w) {
                    a1 += (double)s_warp1[w] + (double)s_warp1_lo[w];
                    a2 += (double)s_warp2[w] + (double)s_warp2_lo[w];
                }
                s_warp1[0] = (float)(1.0 / sqrt(a1 / (double)hidden_size + (double)eps));
                s_warp2[0] = (float)(1.0 / sqrt(a2 / (double)hidden_size + (double)eps));
            }
            __syncthreads();
            float inv1 = s_warp1[0];
            float inv2 = s_warp2[0];
            const float4* n1_4 = (const float4*)norm1;
            const float4* n2_4 = (const float4*)norm2;
            float4* o1_4 = (float4*)o1_row;
            float4* o2_4 = (float4*)o2_row;

            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                u32 idx = tid + k * 256u;
                if (idx < n4) {
                    if (do_read1) {
                        float4 nw = n1_4[idx];
                        float4 o1 = o1_reg[k];
                        o1.x = (o1.x * inv1) * nw.x;
                        o1.y = (o1.y * inv1) * nw.y;
                        o1.z = (o1.z * inv1) * nw.z;
                        o1.w = (o1.w * inv1) * nw.w;
                        o1_4[idx] = o1;
                    }
                    if (do_read2) {
                        float4 nw = n2_4[idx];
                        float4 o2 = o2_reg[k];
                        o2.x = (o2.x * inv2) * nw.x;
                        o2.y = (o2.y * inv2) * nw.y;
                        o2.z = (o2.z * inv2) * nw.z;
                        o2.w = (o2.w * inv2) * nw.w;
                        o2_4[idx] = o2;
                    }
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    if (do_abl4) {
        for (u32 q = 0u; q < kl; ++q) {
            float dot = 0.0f;
            for (u32 i = tid; i < hidden_size; i += 256u) {
                float u = u1_row[i] + (u2_row ? u2_row[i] : 0.0f);
                dot += u * abl_basis[(u64)i * kmax + q];
            }
            dot = block_reduce_sum_256(dot, s_warp1);
            if (tid == 0u) s_c[q] = dot;
            __syncthreads();
        }
        if (tid < kl) {
            float t = 0.0f;
            for (u32 q = 0u; q < kl; ++q) {
                t = fmaf(abl_mat[(u64)tid * kmax + q] * abl_scale, s_c[q], t);
            }
            s_t[tid] = t;
        }
        __syncthreads();
    }

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float v0 = st0[i];
        float v1 = st1[i];
        float v2 = st2[i];
        if (do_write) {
            float u = u1_row[i] + (u2_row ? u2_row[i] : 0.0f);
            if (do_abl4) {
                float acc = 0.0f;
                for (u32 j = 0u; j < kl; ++j) {
                    acc = fmaf(s_t[j], abl_basis[(u64)i * kmax + j], acc);
                }
                u -= acc;
            }
            v0 = v0 * rt0 + u * wr0;
            v1 = v1 * rt1 + u * wr1;
            v2 = v2 * rt2 + u * wr2;
            st0[i] = v0;
            st1[i] = v1;
            st2[i] = v2;
        }
        if (do_read1) {
            float o1 = r10 * v0 + r11 * v1 + r12 * v2;
            sq1 = df2_sqr_add(sq1, o1);
        }
        if (do_read2) {
            float o2 = r20 * v0 + r21 * v1 + r22 * v2;
            sq2 = df2_sqr_add(sq2, o2);
        }
    }

    float inv1 = 0.0f;
    float inv2 = 0.0f;
    if (do_read1) {
        Df2 w = warp_reduce_sum_df2(sq1);
        if (lane == 0u) {
            s_warp1[warp_id] = w.hi;
            s_warp1_lo[warp_id] = w.lo;
        }
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) tot += (double)s_warp1[k] + (double)s_warp1_lo[k];
            s_warp1[0] = (float)(1.0 / sqrt(tot / (double)hidden_size + (double)eps));
        }
        __syncthreads();
        inv1 = s_warp1[0];
    }
    if (do_read2) {
        Df2 w = warp_reduce_sum_df2(sq2);
        if (lane == 0u) {
            s_warp2[warp_id] = w.hi;
            s_warp2_lo[warp_id] = w.lo;
        }
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) tot += (double)s_warp2[k] + (double)s_warp2_lo[k];
            s_warp2[0] = (float)(1.0 / sqrt(tot / (double)hidden_size + (double)eps));
        }
        __syncthreads();
        inv2 = s_warp2[0];
    }

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float v0 = st0[i];
        float v1 = st1[i];
        float v2 = st2[i];
        if (do_read1) {
            float o1 = r10 * v0 + r11 * v1 + r12 * v2;
            o1_row[i] = (o1 * inv1) * norm1[i];
        }
        if (do_read2) {
            float o2 = r20 * v0 + r21 * v1 + r22 * v2;
            o2_row[i] = (o2 * inv2) * norm2[i];
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ u16 m5_f32x2_to_fp8x2_e4m3(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
#else
    return (u16)f32_to_fp8_e4m3(lo) | ((u16)f32_to_fp8_e4m3(hi) << 8);
#endif
}

__device__ __forceinline__ u8 m5_block_scale_e4m3(float amax, float& inv) {
    u8 sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        float ratio = amax * (1.0f / 448.0f);
        u32 bits = __float_as_uint(ratio);
        i32 e = (i32)((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (u8)(e + 127);
        inv = (sb == 0u) ? __uint_as_float(0x7f000000u) : __uint_as_float((u32)(254u - (u32)sb) << 23);
    }
    return sb;
}

__device__ __forceinline__ void m5_store_mxfp8_4(
    float4 v,
    u64 r,
    u64 cols,
    u32 g,
    u32 lane,
    u8* codes,
    u8* scales
) {
    u64 col = ((u64)g << 7) + ((u64)lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int m = 4; m >= 1; m >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }
    float inv;
    u8 sb = m5_block_scale_e4m3(amax, inv);
    u16 p0 = m5_f32x2_to_fp8x2_e4m3(v.x * inv, v.y * inv);
    u16 p1 = m5_f32x2_to_fp8x2_e4m3(v.z * inv, v.w * inv);
    *(u32*)(codes + r * cols + col) = (u32)p0 | ((u32)p1 << 16);
    u32 s0 = __shfl_sync(0xffffffffu, (u32)sb, 0);
    u32 s1 = __shfl_sync(0xffffffffu, (u32)sb, 8);
    u32 s2 = __shfl_sync(0xffffffffu, (u32)sb, 16);
    u32 s3 = __shfl_sync(0xffffffffu, (u32)sb, 24);
    if (lane == 0u) {
        *(u32*)(scales + r * (cols >> 5) + ((u64)g << 2)) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

template <bool WITH_ABL4>
__device__ __forceinline__ void wide_residual_step_prefill_fused_impl(
    float* streams,
    const float* update,
    const float* update2,
    const float* write_logits,
    const float* retain_logits,
    const float* read1_logits,
    const float* norm1,
    float* out1,
    u16* out1_bf16,
    u8* out1_codes,
    u8* out1_scales,
    const float* read2_logits,
    const float* norm2,
    float* out2,
    u16* out2_bf16,
    const u8* abl_slot,
    u32 abl_layer,
    u32 abl_site,
    float abl_scale_override,
    u32 rows,
    u32 hidden_size,
    float max_forget,
    float eps,
    u32 pdl,
    float* s_warp1,
    float* s_warp1_lo,
    float* s_warp2,
    float* s_warp2_lo,
    float (*s_c_part)[8],
    float* s_c,
    float* s_t
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    bool has_out1_mx = (out1_codes != 0 && out1_scales != 0 && ((hidden_size & 127u) == 0u));
    bool do_write = (update != 0 && write_logits != 0 && retain_logits != 0);
    bool do_read1 = (read1_logits != 0 && norm1 != 0 && (out1 != 0 || out1_bf16 != 0 || has_out1_mx));
    bool do_read2 = (read2_logits != 0 && norm2 != 0 && (out2 != 0 || out2_bf16 != 0));

    bool do_abl4 = false;
    u32 kl = 0u;
    u32 kmax = 0u;
    float abl_scale = 0.0f;
    const float* abl_mat = 0;
    const float* abl_basis = 0;
    if (WITH_ABL4 && do_write && abl_slot != 0) {
        const Abl4VramHeaderDev* hdr = (const Abl4VramHeaderDev*)abl_slot;
        float sc = hdr->scale * abl_scale_override;
        if (abl_layer < hdr->num_layers && sc != 0.0f && hdr->hidden_size == hidden_size) {
            u32 km = hdr->max_rank;
            u64 lstride = 4ull + (2ull * km * km + (u64)hidden_size * km) * 4ull;
            const u8* lptr = abl_slot + 16ull + (u64)abl_layer * lstride;
            u32 k_l = *((const u32*)lptr);
            if (k_l > 0u && k_l <= km && km <= 64u) {
                do_abl4 = true;
                kl = k_l;
                kmax = km;
                abl_scale = sc;
                const float* attn_mat = (const float*)(lptr + 4ull);
                const float* mlp_mat = attn_mat + (u64)km * km;
                abl_mat = (abl_site == 0u) ? attn_mat : mlp_mat;
                abl_basis = mlp_mat + (u64)km * km;
            }
        }
    }

    float wr0 = 0.0f, wr1 = 0.0f, wr2 = 0.0f;
    float rt0 = 1.0f, rt1 = 1.0f, rt2 = 1.0f;
    float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f;
    float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f;
    if (do_write) {
        wr0 = 2.0f * sigmoid_f(__ldg(write_logits + 0u));
        wr1 = 2.0f * sigmoid_f(__ldg(write_logits + 1u));
        wr2 = 2.0f * sigmoid_f(__ldg(write_logits + 2u));
        rt0 = 1.0f - max_forget * sigmoid_f(-__ldg(retain_logits + 0u));
        rt1 = 1.0f - max_forget * sigmoid_f(-__ldg(retain_logits + 1u));
        rt2 = 1.0f - max_forget * sigmoid_f(-__ldg(retain_logits + 2u));
    }
    if (do_read1) {
        r10 = sigmoid_f(__ldg(read1_logits + 0u));
        r11 = sigmoid_f(__ldg(read1_logits + 1u));
        r12 = sigmoid_f(__ldg(read1_logits + 2u));
    }
    if (do_read2) {
        r20 = sigmoid_f(__ldg(read2_logits + 0u));
        r21 = sigmoid_f(__ldg(read2_logits + 1u));
        r22 = sigmoid_f(__ldg(read2_logits + 2u));
    }

    float* st_base = streams + (u64)row * 3ull * hidden_size;
    float* st0 = st_base;
    float* st1 = st_base + hidden_size;
    float* st2 = st_base + 2ull * hidden_size;
    const float* u1_row = update ? (update + (u64)row * hidden_size) : 0;
    const float* u2_row = update2 ? (update2 + (u64)row * hidden_size) : 0;
    float* o1_row = out1 ? (out1 + (u64)row * hidden_size) : 0;
    float* o2_row = out2 ? (out2 + (u64)row * hidden_size) : 0;
    u16* o1_bf16_row = out1_bf16 ? (out1_bf16 + (u64)row * hidden_size) : 0;
    u16* o2_bf16_row = out2_bf16 ? (out2_bf16 + (u64)row * hidden_size) : 0;

    bool fast4 = ((hidden_size & 3u) == 0u)
        && (hidden_size <= 4096u)
        && ((((u64)st0 | (u64)st1 | (u64)st2) & 15ull) == 0ull)
        && (!do_write || ((((u64)u1_row | (u64)u2_row) & 15ull) == 0ull))
        && (!do_read1 || (((((u64)o1_row | (u64)norm1) & 15ull) == 0ull)
            && (((u64)o1_bf16_row & 7ull) == 0ull)
            && (!has_out1_mx || ((((u64)out1_codes | (u64)out1_scales) & 3ull) == 0ull))))
        && (!do_read2 || (((((u64)o2_row | (u64)norm2) & 15ull) == 0ull)
            && (((u64)o2_bf16_row & 7ull) == 0ull)));

    Df2 sq1 = {0.0f, 0.0f};
    Df2 sq2 = {0.0f, 0.0f};

    if (fast4 && (!do_abl4 || kl <= 8u)) {
        u32 n4 = hidden_size >> 2;
        float4* st0_4 = (float4*)st0;
        float4* st1_4 = (float4*)st1;
        float4* st2_4 = (float4*)st2;
        const float4* u1_4 = (const float4*)u1_row;
        const float4* u2_4 = (const float4*)u2_row;

        float4 u_reg[4];
        if (WITH_ABL4 && do_write) {
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                u32 idx = tid + k * 256u;
                if (idx < n4) {
                    float4 u = u1_4[idx];
                    if (u2_4) {
                        float4 u2 = u2_4[idx];
                        u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
                    }
                    u_reg[k] = u;
                } else {
                    u_reg[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            if (do_abl4) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
                #pragma unroll
                for (u32 k = 0u; k < 4u; ++k) {
                    u32 idx = tid + k * 256u;
                    if (idx < n4) {
                        u32 i0 = idx << 2;
                        float4 u = u_reg[k];
                        const float* b0 = abl_basis + (u64)i0 * kmax;
                        const float* b1 = b0 + kmax;
                        const float* b2 = b1 + kmax;
                        const float* b3 = b2 + kmax;
                        if (kl > 0u) c0 = fmaf(u.x, __ldg(b0 + 0u), fmaf(u.y, __ldg(b1 + 0u), fmaf(u.z, __ldg(b2 + 0u), fmaf(u.w, __ldg(b3 + 0u), c0))));
                        if (kl > 1u) c1 = fmaf(u.x, __ldg(b0 + 1u), fmaf(u.y, __ldg(b1 + 1u), fmaf(u.z, __ldg(b2 + 1u), fmaf(u.w, __ldg(b3 + 1u), c1))));
                        if (kl > 2u) c2 = fmaf(u.x, __ldg(b0 + 2u), fmaf(u.y, __ldg(b1 + 2u), fmaf(u.z, __ldg(b2 + 2u), fmaf(u.w, __ldg(b3 + 2u), c2))));
                        if (kl > 3u) c3 = fmaf(u.x, __ldg(b0 + 3u), fmaf(u.y, __ldg(b1 + 3u), fmaf(u.z, __ldg(b2 + 3u), fmaf(u.w, __ldg(b3 + 3u), c3))));
                        if (kl > 4u) c4 = fmaf(u.x, __ldg(b0 + 4u), fmaf(u.y, __ldg(b1 + 4u), fmaf(u.z, __ldg(b2 + 4u), fmaf(u.w, __ldg(b3 + 4u), c4))));
                        if (kl > 5u) c5 = fmaf(u.x, __ldg(b0 + 5u), fmaf(u.y, __ldg(b1 + 5u), fmaf(u.z, __ldg(b2 + 5u), fmaf(u.w, __ldg(b3 + 5u), c5))));
                        if (kl > 6u) c6 = fmaf(u.x, __ldg(b0 + 6u), fmaf(u.y, __ldg(b1 + 6u), fmaf(u.z, __ldg(b2 + 6u), fmaf(u.w, __ldg(b3 + 6u), c6))));
                        if (kl > 7u) c7 = fmaf(u.x, __ldg(b0 + 7u), fmaf(u.y, __ldg(b1 + 7u), fmaf(u.z, __ldg(b2 + 7u), fmaf(u.w, __ldg(b3 + 7u), c7))));
                    }
                }
                if (kl > 0u) { float w = warp_reduce_sum(c0); if (lane == 0u) s_c_part[warp_id][0] = w; }
                if (kl > 1u) { float w = warp_reduce_sum(c1); if (lane == 0u) s_c_part[warp_id][1] = w; }
                if (kl > 2u) { float w = warp_reduce_sum(c2); if (lane == 0u) s_c_part[warp_id][2] = w; }
                if (kl > 3u) { float w = warp_reduce_sum(c3); if (lane == 0u) s_c_part[warp_id][3] = w; }
                if (kl > 4u) { float w = warp_reduce_sum(c4); if (lane == 0u) s_c_part[warp_id][4] = w; }
                if (kl > 5u) { float w = warp_reduce_sum(c5); if (lane == 0u) s_c_part[warp_id][5] = w; }
                if (kl > 6u) { float w = warp_reduce_sum(c6); if (lane == 0u) s_c_part[warp_id][6] = w; }
                if (kl > 7u) { float w = warp_reduce_sum(c7); if (lane == 0u) s_c_part[warp_id][7] = w; }
                __syncthreads();
                if (warp_id == 0u) {
                    if (lane < kl) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (u32 w = 0u; w < 8u; ++w) sum += s_c_part[w][lane];
                        s_c[lane] = sum;
                    }
                    __syncwarp();
                    if (lane < kl) {
                        float t = 0.0f;
                        for (u32 q = 0u; q < kl; ++q) {
                            t = fmaf(abl_mat[(u64)lane * kmax + q] * abl_scale, s_c[q], t);
                        }
                        s_t[lane] = t;
                    }
                }
                __syncthreads();
                float t0 = (kl > 0u) ? s_t[0] : 0.0f;
                float t1 = (kl > 1u) ? s_t[1] : 0.0f;
                float t2 = (kl > 2u) ? s_t[2] : 0.0f;
                float t3 = (kl > 3u) ? s_t[3] : 0.0f;
                float t4 = (kl > 4u) ? s_t[4] : 0.0f;
                float t5 = (kl > 5u) ? s_t[5] : 0.0f;
                float t6 = (kl > 6u) ? s_t[6] : 0.0f;
                float t7 = (kl > 7u) ? s_t[7] : 0.0f;
                #pragma unroll
                for (u32 k = 0u; k < 4u; ++k) {
                    u32 idx = tid + k * 256u;
                    if (idx < n4) {
                        u32 i0 = idx << 2;
                        const float* b0 = abl_basis + (u64)i0 * kmax;
                        const float* b1 = b0 + kmax;
                        const float* b2 = b1 + kmax;
                        const float* b3 = b2 + kmax;
                        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
                        if (kl > 0u) { ax = fmaf(t0, __ldg(b0 + 0u), ax); ay = fmaf(t0, __ldg(b1 + 0u), ay); az = fmaf(t0, __ldg(b2 + 0u), az); aw = fmaf(t0, __ldg(b3 + 0u), aw); }
                        if (kl > 1u) { ax = fmaf(t1, __ldg(b0 + 1u), ax); ay = fmaf(t1, __ldg(b1 + 1u), ay); az = fmaf(t1, __ldg(b2 + 1u), az); aw = fmaf(t1, __ldg(b3 + 1u), aw); }
                        if (kl > 2u) { ax = fmaf(t2, __ldg(b0 + 2u), ax); ay = fmaf(t2, __ldg(b1 + 2u), ay); az = fmaf(t2, __ldg(b2 + 2u), az); aw = fmaf(t2, __ldg(b3 + 2u), aw); }
                        if (kl > 3u) { ax = fmaf(t3, __ldg(b0 + 3u), ax); ay = fmaf(t3, __ldg(b1 + 3u), ay); az = fmaf(t3, __ldg(b2 + 3u), az); aw = fmaf(t3, __ldg(b3 + 3u), aw); }
                        if (kl > 4u) { ax = fmaf(t4, __ldg(b0 + 4u), ax); ay = fmaf(t4, __ldg(b1 + 4u), ay); az = fmaf(t4, __ldg(b2 + 4u), az); aw = fmaf(t4, __ldg(b3 + 4u), aw); }
                        if (kl > 5u) { ax = fmaf(t5, __ldg(b0 + 5u), ax); ay = fmaf(t5, __ldg(b1 + 5u), ay); az = fmaf(t5, __ldg(b2 + 5u), az); aw = fmaf(t5, __ldg(b3 + 5u), aw); }
                        if (kl > 6u) { ax = fmaf(t6, __ldg(b0 + 6u), ax); ay = fmaf(t6, __ldg(b1 + 6u), ay); az = fmaf(t6, __ldg(b2 + 6u), az); aw = fmaf(t6, __ldg(b3 + 6u), aw); }
                        if (kl > 7u) { ax = fmaf(t7, __ldg(b0 + 7u), ax); ay = fmaf(t7, __ldg(b1 + 7u), ay); az = fmaf(t7, __ldg(b2 + 7u), az); aw = fmaf(t7, __ldg(b3 + 7u), aw); }
                        u_reg[k].x -= ax;
                        u_reg[k].y -= ay;
                        u_reg[k].z -= az;
                        u_reg[k].w -= aw;
                    }
                }
            }
        }

        float4 o1_reg[4];
        float4 o2_reg[4];

        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            u32 idx = tid + k * 256u;
            if (idx < n4) {
                float4 v0 = st0_4[idx];
                float4 v1 = st1_4[idx];
                float4 v2 = st2_4[idx];
                if (do_write) {
                    float4 u;
                    if (WITH_ABL4) {
                        u = u_reg[k];
                    } else {
                        u = u1_4[idx];
                        if (u2_4) {
                            float4 u2 = u2_4[idx];
                            u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
                        }
                    }
                    v0.x = v0.x * rt0 + u.x * wr0;
                    v0.y = v0.y * rt0 + u.y * wr0;
                    v0.z = v0.z * rt0 + u.z * wr0;
                    v0.w = v0.w * rt0 + u.w * wr0;
                    v1.x = v1.x * rt1 + u.x * wr1;
                    v1.y = v1.y * rt1 + u.y * wr1;
                    v1.z = v1.z * rt1 + u.z * wr1;
                    v1.w = v1.w * rt1 + u.w * wr1;
                    v2.x = v2.x * rt2 + u.x * wr2;
                    v2.y = v2.y * rt2 + u.y * wr2;
                    v2.z = v2.z * rt2 + u.z * wr2;
                    v2.w = v2.w * rt2 + u.w * wr2;
                    st0_4[idx] = v0;
                    st1_4[idx] = v1;
                    st2_4[idx] = v2;
                }
                if (do_read1) {
                    float4 o1;
                    o1.x = r10 * v0.x + r11 * v1.x + r12 * v2.x;
                    o1.y = r10 * v0.y + r11 * v1.y + r12 * v2.y;
                    o1.z = r10 * v0.z + r11 * v1.z + r12 * v2.z;
                    o1.w = r10 * v0.w + r11 * v1.w + r12 * v2.w;
                    o1_reg[k] = o1;
                    sq1 = df2_sqr_add(sq1, o1.x);
                    sq1 = df2_sqr_add(sq1, o1.y);
                    sq1 = df2_sqr_add(sq1, o1.z);
                    sq1 = df2_sqr_add(sq1, o1.w);
                }
                if (do_read2) {
                    float4 o2;
                    o2.x = r20 * v0.x + r21 * v1.x + r22 * v2.x;
                    o2.y = r20 * v0.y + r21 * v1.y + r22 * v2.y;
                    o2.z = r20 * v0.z + r21 * v1.z + r22 * v2.z;
                    o2.w = r20 * v0.w + r21 * v1.w + r22 * v2.w;
                    o2_reg[k] = o2;
                    sq2 = df2_sqr_add(sq2, o2.x);
                    sq2 = df2_sqr_add(sq2, o2.y);
                    sq2 = df2_sqr_add(sq2, o2.z);
                    sq2 = df2_sqr_add(sq2, o2.w);
                }
            }
        }

        if (do_read1 || do_read2) {
            Df2 w1 = do_read1 ? warp_reduce_sum_df2(sq1) : Df2{0.0f, 0.0f};
            Df2 w2 = do_read2 ? warp_reduce_sum_df2(sq2) : Df2{0.0f, 0.0f};
            if (lane == 0u) {
                s_warp1[warp_id] = w1.hi;
                s_warp1_lo[warp_id] = w1.lo;
                s_warp2[warp_id] = w2.hi;
                s_warp2_lo[warp_id] = w2.lo;
            }
            __syncthreads();
            if (tid == 0u) {
                double a1 = 0.0;
                double a2 = 0.0;
                #pragma unroll
                for (u32 w = 0u; w < 8u; ++w) {
                    a1 += (double)s_warp1[w] + (double)s_warp1_lo[w];
                    a2 += (double)s_warp2[w] + (double)s_warp2_lo[w];
                }
                s_warp1[0] = (float)(1.0 / sqrt(a1 / (double)hidden_size + (double)eps));
                s_warp2[0] = (float)(1.0 / sqrt(a2 / (double)hidden_size + (double)eps));
            }
            __syncthreads();
            float inv1 = s_warp1[0];
            float inv2 = s_warp2[0];
            const float4* n1_4 = (const float4*)norm1;
            const float4* n2_4 = (const float4*)norm2;
            float4* o1_4 = (float4*)o1_row;
            float4* o2_4 = (float4*)o2_row;
            uint2* o1_bf16_4 = (uint2*)o1_bf16_row;
            uint2* o2_bf16_4 = (uint2*)o2_bf16_row;

            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                u32 idx = tid + k * 256u;
                if (idx < n4) {
                    if (do_read1) {
                        float4 nw = n1_4[idx];
                        float4 o1 = o1_reg[k];
                        o1.x = (o1.x * inv1) * nw.x;
                        o1.y = (o1.y * inv1) * nw.y;
                        o1.z = (o1.z * inv1) * nw.z;
                        o1.w = (o1.w * inv1) * nw.w;
                        if (o1_4) {
                            o1_4[idx] = o1;
                        }
                        if (o1_bf16_4) {
                            uint2 p;
                            p.x = f32x2_to_bf16x2(o1.x, o1.y);
                            p.y = f32x2_to_bf16x2(o1.z, o1.w);
                            o1_bf16_4[idx] = p;
                        }
                        if (has_out1_mx) {
                            u32 g = k * 8u + warp_id;
                            m5_store_mxfp8_4(o1, (u64)row, (u64)hidden_size, g, lane, out1_codes, out1_scales);
                        }
                    }
                    if (do_read2) {
                        float4 nw = n2_4[idx];
                        float4 o2 = o2_reg[k];
                        o2.x = (o2.x * inv2) * nw.x;
                        o2.y = (o2.y * inv2) * nw.y;
                        o2.z = (o2.z * inv2) * nw.z;
                        o2.w = (o2.w * inv2) * nw.w;
                        if (o2_4) {
                            o2_4[idx] = o2;
                        }
                        if (o2_bf16_4) {
                            uint2 p;
                            p.x = f32x2_to_bf16x2(o2.x, o2.y);
                            p.y = f32x2_to_bf16x2(o2.z, o2.w);
                            o2_bf16_4[idx] = p;
                        }
                    }
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    if (WITH_ABL4 && do_abl4) {
        for (u32 q = 0u; q < kl; ++q) {
            float dot = 0.0f;
            for (u32 i = tid; i < hidden_size; i += 256u) {
                float u = u1_row[i] + (u2_row ? u2_row[i] : 0.0f);
                dot += u * abl_basis[(u64)i * kmax + q];
            }
            dot = block_reduce_sum_256(dot, s_warp1);
            if (tid == 0u) s_c[q] = dot;
            __syncthreads();
        }
        if (tid < kl) {
            float t = 0.0f;
            for (u32 q = 0u; q < kl; ++q) {
                t = fmaf(abl_mat[(u64)tid * kmax + q] * abl_scale, s_c[q], t);
            }
            s_t[tid] = t;
        }
        __syncthreads();
    }

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float v0 = st0[i];
        float v1 = st1[i];
        float v2 = st2[i];
        if (do_write) {
            float u = u1_row[i] + (u2_row ? u2_row[i] : 0.0f);
            if (WITH_ABL4 && do_abl4) {
                float acc = 0.0f;
                for (u32 j = 0u; j < kl; ++j) {
                    acc = fmaf(s_t[j], abl_basis[(u64)i * kmax + j], acc);
                }
                u -= acc;
            }
            v0 = v0 * rt0 + u * wr0;
            v1 = v1 * rt1 + u * wr1;
            v2 = v2 * rt2 + u * wr2;
            st0[i] = v0;
            st1[i] = v1;
            st2[i] = v2;
        }
        if (do_read1) {
            float o1 = r10 * v0 + r11 * v1 + r12 * v2;
            sq1 = df2_sqr_add(sq1, o1);
        }
        if (do_read2) {
            float o2 = r20 * v0 + r21 * v1 + r22 * v2;
            sq2 = df2_sqr_add(sq2, o2);
        }
    }

    float inv1 = 0.0f;
    float inv2 = 0.0f;
    if (do_read1) {
        Df2 w = warp_reduce_sum_df2(sq1);
        if (lane == 0u) {
            s_warp1[warp_id] = w.hi;
            s_warp1_lo[warp_id] = w.lo;
        }
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) tot += (double)s_warp1[k] + (double)s_warp1_lo[k];
            s_warp1[0] = (float)(1.0 / sqrt(tot / (double)hidden_size + (double)eps));
        }
        __syncthreads();
        inv1 = s_warp1[0];
    }
    if (do_read2) {
        Df2 w = warp_reduce_sum_df2(sq2);
        if (lane == 0u) {
            s_warp2[warp_id] = w.hi;
            s_warp2_lo[warp_id] = w.lo;
        }
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) tot += (double)s_warp2[k] + (double)s_warp2_lo[k];
            s_warp2[0] = (float)(1.0 / sqrt(tot / (double)hidden_size + (double)eps));
        }
        __syncthreads();
        inv2 = s_warp2[0];
    }

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float v0 = st0[i];
        float v1 = st1[i];
        float v2 = st2[i];
        if (do_read1 && (o1_row || o1_bf16_row)) {
            float y1 = ((r10 * v0 + r11 * v1 + r12 * v2) * inv1) * norm1[i];
            if (o1_row) o1_row[i] = y1;
            if (o1_bf16_row) o1_bf16_row[i] = f32_to_bf16(y1);
        }
        if (do_read2 && (o2_row || o2_bf16_row)) {
            float y2 = ((r20 * v0 + r21 * v1 + r22 * v2) * inv2) * norm2[i];
            if (o2_row) o2_row[i] = y2;
            if (o2_bf16_row) o2_bf16_row[i] = f32_to_bf16(y2);
        }
    }
    if (do_read1 && has_out1_mx) {
        u32 gpr = hidden_size >> 7;
        for (u32 g = warp_id; g < gpr; g += 8u) {
            u32 col = (g << 7) + (lane << 2);
            float4 o1;
            o1.x = ((r10 * st0[col + 0u] + r11 * st1[col + 0u] + r12 * st2[col + 0u]) * inv1) * norm1[col + 0u];
            o1.y = ((r10 * st0[col + 1u] + r11 * st1[col + 1u] + r12 * st2[col + 1u]) * inv1) * norm1[col + 1u];
            o1.z = ((r10 * st0[col + 2u] + r11 * st1[col + 2u] + r12 * st2[col + 2u]) * inv1) * norm1[col + 2u];
            o1.w = ((r10 * st0[col + 3u] + r11 * st1[col + 3u] + r12 * st2[col + 3u]) * inv1) * norm1[col + 3u];
            m5_store_mxfp8_4(o1, (u64)row, (u64)hidden_size, g, lane, out1_codes, out1_scales);
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void wide_residual_step_prefill_fused(
    float* streams,
    const float* update,
    const float* update2,
    const float* write_logits,
    const float* retain_logits,
    const float* read1_logits,
    const float* norm1,
    float* out1,
    u16* out1_bf16,
    u8* out1_codes,
    u8* out1_scales,
    const float* read2_logits,
    const float* norm2,
    float* out2,
    u16* out2_bf16,
    u32 rows,
    u32 hidden_size,
    float max_forget,
    float eps,
    u32 pdl
) {
    __shared__ float s_warp1[8];
    __shared__ float s_warp1_lo[8];
    __shared__ float s_warp2[8];
    __shared__ float s_warp2_lo[8];
    wide_residual_step_prefill_fused_impl<false>(
        streams,
        update,
        update2,
        write_logits,
        retain_logits,
        read1_logits,
        norm1,
        out1,
        out1_bf16,
        out1_codes,
        out1_scales,
        read2_logits,
        norm2,
        out2,
        out2_bf16,
        0,
        0u,
        0u,
        1.0f,
        rows,
        hidden_size,
        max_forget,
        eps,
        pdl,
        s_warp1,
        s_warp1_lo,
        s_warp2,
        s_warp2_lo,
        0,
        0,
        0
    );
}

extern "C" __global__ void wide_residual_step_abl4_prefill_fused(
    float* streams,
    const float* update,
    const float* update2,
    const float* write_logits,
    const float* retain_logits,
    const float* read1_logits,
    const float* norm1,
    float* out1,
    u16* out1_bf16,
    u8* out1_codes,
    u8* out1_scales,
    const float* read2_logits,
    const float* norm2,
    float* out2,
    u16* out2_bf16,
    const u8* abl_slot,
    u32 abl_layer,
    u32 abl_site,
    float abl_scale_override,
    u32 rows,
    u32 hidden_size,
    float max_forget,
    float eps,
    u32 pdl
) {
    __shared__ float s_warp1[8];
    __shared__ float s_warp1_lo[8];
    __shared__ float s_warp2[8];
    __shared__ float s_warp2_lo[8];
    __shared__ float s_c_part[8][8];
    __shared__ float s_c[64];
    __shared__ float s_t[64];
    wide_residual_step_prefill_fused_impl<true>(
        streams,
        update,
        update2,
        write_logits,
        retain_logits,
        read1_logits,
        norm1,
        out1,
        out1_bf16,
        out1_codes,
        out1_scales,
        read2_logits,
        norm2,
        out2,
        out2_bf16,
        abl_slot,
        abl_layer,
        abl_site,
        abl_scale_override,
        rows,
        hidden_size,
        max_forget,
        eps,
        pdl,
        s_warp1,
        s_warp1_lo,
        s_warp2,
        s_warp2_lo,
        s_c_part,
        s_c,
        s_t
    );
}

struct LoraSlotDescDev {
    u64 a_ptr;
    u64 b_ptr;
    u32 in_features;
    u32 out_features;
    u32 rank;
    float scale;
};

extern "C" __global__ void lora_apply_gemv(
    const float* x,
    float* y,
    const LoraSlotDescDev* descs,
    u32 slot_idx,
    u32 rows,
    u32 in_features,
    u32 out_features,
    float extra_scale,
    u32 pdl
) {
    pdl_wait(pdl);
    if (!descs) {
        pdl_launch_dependents(pdl);
        return;
    }
    LoraSlotDescDev d = descs[slot_idx];
    float eff_scale = d.scale * extra_scale;
    if (d.rank == 0u || eff_scale == 0.0f || d.a_ptr == 0ull || d.b_ptr == 0ull) {
        pdl_launch_dependents(pdl);
        return;
    }
    if (d.in_features != in_features || d.out_features != out_features) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 row = blockIdx.y;
    u32 n = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const float* A = (const float*)d.a_ptr;
    const float* B = (const float*)d.b_ptr;
    const float* x_row = x + (u64)row * in_features;
    float* y_row = y + (u64)row * out_features;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    __shared__ float s_h[64];

    float acc = 0.0f;
    for (u32 r_off = 0u; r_off < d.rank; r_off += 64u) {
        u32 tile_r = d.rank - r_off;
        if (tile_r > 64u) tile_r = 64u;
        for (u32 ri = warp_id; ri < tile_r; ri += 8u) {
            const float* a_row = A + (u64)(r_off + ri) * in_features;
            float dot = 0.0f;
            for (u32 k = lane; k < in_features; k += 32u) {
                dot += a_row[k] * x_row[k];
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0u) s_h[ri] = dot;
        }
        __syncthreads();
        if (n < out_features) {
            const float* b_row = B + (u64)n * d.rank + r_off;
            for (u32 ri = 0u; ri < tile_r; ++ri) {
                acc += b_row[ri] * s_h[ri];
            }
        }
        __syncthreads();
    }

    if (n < out_features) {
        y_row[n] += eff_scale * acc;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void embed_gather_dev_bf16(
    const u16* table,
    const u32* token_ids,
    u16* out,
    u32 token_offset,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 id = token_ids[token_offset + tok];
    u16* dst = out + (u64)tok * hidden_size;
    bool valid = (id < vocab_size);
    const u16* src = valid ? (table + (u64)id * hidden_size) : 0;
    bool vec_ok = ((hidden_size & 7u) == 0u)
        && (((u64)dst & 15ull) == 0ull)
        && (!valid || (((u64)src & 15ull) == 0ull));
    if (vec_ok) {
        u32 vec_n = hidden_size >> 3;
        uint4* dst4 = (uint4*)dst;
        const uint4* src4 = (const uint4*)src;
        for (u32 i = threadIdx.x; i < vec_n; i += blockDim.x) {
            dst4[i] = valid ? src4[i] : make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        for (u32 i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            dst[i] = valid ? src[i] : 0u;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void embed_gather_dev_bf16_to_f32(
    const u16* table,
    const u32* token_ids,
    float* out,
    u32 token_offset,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 id = token_ids[token_offset + tok];
    float* dst = out + (u64)tok * hidden_size;
    bool valid = (id < vocab_size);
    const u16* src = valid ? (table + (u64)id * hidden_size) : 0;
    bool vec_ok = ((hidden_size & 7u) == 0u)
        && (((u64)dst & 15ull) == 0ull)
        && (!valid || (((u64)src & 15ull) == 0ull));
    if (vec_ok) {
        u32 vec_n = hidden_size >> 3;
        float4* dst4 = (float4*)dst;
        const uint4* src4 = (const uint4*)src;
        for (u32 i = threadIdx.x; i < vec_n; i += blockDim.x) {
            if (valid) {
                uint4 v = src4[i];
                dst4[2u * i] = make_float4(
                    bf16_to_f32((u16)(v.x & 0xffffu)),
                    bf16_to_f32((u16)(v.x >> 16)),
                    bf16_to_f32((u16)(v.y & 0xffffu)),
                    bf16_to_f32((u16)(v.y >> 16))
                );
                dst4[2u * i + 1u] = make_float4(
                    bf16_to_f32((u16)(v.z & 0xffffu)),
                    bf16_to_f32((u16)(v.z >> 16)),
                    bf16_to_f32((u16)(v.w & 0xffffu)),
                    bf16_to_f32((u16)(v.w >> 16))
                );
            } else {
                dst4[2u * i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                dst4[2u * i + 1u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    } else {
        for (u32 i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            dst[i] = valid ? bf16_to_f32(src[i]) : 0.0f;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void embed_gather_dev_f32(
    const float* table,
    const u32* token_ids,
    float* out,
    u32 token_offset,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 id = token_ids[token_offset + tok];
    float* dst = out + (u64)tok * hidden_size;
    bool valid = (id < vocab_size);
    const float* src = valid ? (table + (u64)id * hidden_size) : 0;
    bool vec_ok = ((hidden_size & 3u) == 0u)
        && (((u64)dst & 15ull) == 0ull)
        && (!valid || (((u64)src & 15ull) == 0ull));
    if (vec_ok) {
        u32 vec_n = hidden_size >> 2;
        float4* dst4 = (float4*)dst;
        const float4* src4 = (const float4*)src;
        for (u32 i = threadIdx.x; i < vec_n; i += blockDim.x) {
            dst4[i] = valid ? src4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (u32 i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            dst[i] = valid ? src[i] : 0.0f;
        }
    }
    pdl_launch_dependents(pdl);
}

struct Q81BlockGen {
    u32 ds;
    i8 qs[32];
};

static_assert(sizeof(Q81BlockGen) == 36, "Q81BlockGen must be 36 bytes");

struct __align__(4) AuxQ8Block36Gen {
    float d;
    i8 q[32];
};

static_assert(sizeof(AuxQ8Block36Gen) == 36, "AuxQ8Block36Gen must be 36 bytes");

__device__ __forceinline__ float q8_1_finite_gen(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ u32 vcmpeq4_u32(u32 a, u32 b) {
    u32 x = ~(a ^ b);
    x &= (x >> 4);
    x &= (x >> 2);
    x &= (x >> 1);
    return (x & 0x01010101u) * 0xffu;
}

__device__ __forceinline__ float ue8m0_to_f32_finite(u8 e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 0xffu) return 0.0f;
    return __uint_as_float(((u32)e) << 23);
}

extern "C" __global__ void l2_discard_kernel(const void* ptr, u64 bytes, u32 pdl) {
    pdl_wait(pdl);
    l2_discard_range_cta(ptr, bytes);
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp8_quantize_x_q8_1_kernel(
    const float* __restrict__ x,
    Q81BlockGen* __restrict__ out_q,
    u32 rows,
    u32 cols,
    u32 pdl
) {
    pdl_wait(pdl);
    x = pdl_coherent(x);
    u32 row = blockIdx.y;
    u32 n_blocks = cols >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 blk = blockIdx.x * 8u + warp_id;
    if (row < rows && blk < n_blocks) {
        float v = x[(u64)row * (u64)cols + (u64)blk * 32ull + (u64)lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = q8_1_finite_gen(amax * (1.0f / 127.0f));
        i32 qi = 0;
        if (amax > 0.0f && d > 0.0f) {
            qi = __float2int_rn(__fdiv_rn(v, d));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
        }
        i32 qsum = qi;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        float s = q8_1_finite_gen(d * (float)qsum);
        Q81BlockGen* dst = out_q + (u64)row * (u64)n_blocks + (u64)blk;
        dst->qs[lane] = (i8)qi;
        if (lane == 0u) {
            u16 d16 = f32_to_f16(d);
            u16 s16 = f32_to_f16(s);
            dst->ds = (u32)d16 | ((u32)s16 << 16);
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp8_pair_layout_pack_kernel(
    const u8* __restrict__ src,
    u8* __restrict__ dst,
    u32* __restrict__ invalid,
    u32 n_out,
    u32 n_in,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 nb = n_in >> 5;
    u32 row = 16u * blockIdx.x;
    u32 u = 8u * blockIdx.y + (threadIdx.x >> 5);
    u32 lane = threadIdx.x & 31u;
    if (row >= n_out || u >= nb) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 g = lane & 7u;
    u32 t = lane >> 3;
    u64 stride = (u64)(n_in >> 7) * 132ull;
    const u8* a = src + (u64)(row + g) * stride + (u64)(u >> 2) * 132ull;
    const u8* b = a + 8ull * stride;
    u8* tile = dst + (u64)row * stride;
    u32 bad = 0u;
    u8 sa = a[u & 3u];
    u8 sb = b[u & 3u];
    if (sa == 0xffu || sb == 0xffu) bad = 1u;
    if (t == 0u) {
        ((u16*)(tile + 512ull * (u64)nb))[8u * u + g] = (u16)((u16)sa | ((u16)sb << 8));
    }
    u32* word = (u32*)(tile + 512ull * (u64)u) + lane;
    #pragma unroll
    for (u32 j = 0u; j < 2u; ++j) {
        u32 k = 4u + 32u * (u & 3u) + 4u * t + 16u * j;
        u32 lo = *(const u32*)(a + k);
        u32 hi = *(const u32*)(b + k);
        bad |= vcmpeq4_u32(lo & 0x7f7f7f7fu, 0x7f7f7f7fu);
        bad |= vcmpeq4_u32(hi & 0x7f7f7f7fu, 0x7f7f7f7fu);
        word[64u * j] = __byte_perm(lo, hi, 0x5410u);
        word[64u * j + 32u] = __byte_perm(lo, hi, 0x7632u);
    }
    if (bad != 0u && invalid != 0) {
        atomicOr(invalid, 1u);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_pair_decode_gemv_f32_kernel(
    const float* __restrict__ x,
    const u8* __restrict__ w_paired,
    float* __restrict__ y,
    u64 ld_y,
    u32 m,
    u32 n_out,
    u32 n_in,
    u32 pdl
) {
    pdl_wait(pdl);
    x = pdl_coherent(x);
    u32 tile_idx = blockIdx.x;
    u32 tok = blockIdx.y;
    u32 row0 = tile_idx * 16u;
    if (row0 >= n_out || tok >= m) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 nb = n_in >> 5;
    u32 wp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 g = lane & 7u;
    u32 t = lane >> 3;
    const u8* tile = w_paired + (u64)tile_idx * (u64)nb * 528ull;
    const u16* sc_base = (const u16*)(tile + (u64)nb * 512ull);
    const float* xr = x + (u64)tok * (u64)n_in;
    float acc_lo = 0.0f;
    float acc_hi = 0.0f;
    for (u32 u = wp; u < nb; u += 8u) {
        u16 s16 = sc_base[8u * u + g];
        float da = ue8m0_to_f32_finite((u8)(s16 & 0xffu));
        float db = ue8m0_to_f32_finite((u8)(s16 >> 8));
        const u32* w = (const u32*)(tile + (u64)u * 512ull) + lane;
        #pragma unroll
        for (u32 j = 0u; j < 2u; ++j) {
            u32 w0 = w[64u * j];
            u32 w1 = w[64u * j + 32u];
            float a0, a1, a2, a3;
            float b0, b1, b2, b3;
            fp8x2_to_f32x2((u16)(w0 & 0xffffu), a0, a1);
            fp8x2_to_f32x2((u16)(w1 & 0xffffu), a2, a3);
            fp8x2_to_f32x2((u16)(w0 >> 16), b0, b1);
            fp8x2_to_f32x2((u16)(w1 >> 16), b2, b3);
            const float* xp = xr + (u64)u * 32ull + (u64)(16u * j + 4u * t);
            float4 xv = *(const float4*)xp;
            acc_lo += da * (a0 * xv.x + a1 * xv.y + a2 * xv.z + a3 * xv.w);
            acc_hi += db * (b0 * xv.x + b1 * xv.y + b2 * xv.z + b3 * xv.w);
        }
    }
    #pragma unroll
    for (int off = 16; off >= 8; off >>= 1) {
        acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, off);
        acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, off);
    }
    __shared__ float s_red[8][16];
    if (t == 0u) {
        s_red[wp][g] = acc_lo;
        s_red[wp][g + 8u] = acc_hi;
    }
    __syncthreads();
    if (threadIdx.x < 16u && row0 + threadIdx.x < n_out) {
        float sum = 0.0f;
        #pragma unroll
        for (u32 w_i = 0u; w_i < 8u; ++w_i) sum += s_red[w_i][threadIdx.x];
        y[(u64)tok * ld_y + (u64)(row0 + threadIdx.x)] = sum;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void moe_router_early_3072_bf16_g2(
    const float* __restrict__ x,
    const u16* __restrict__ gate,
    float* __restrict__ logits,
    u32 n_tokens,
    u32 n_expert,
    u32 pdl
) {
    __shared__ float red[2][8 * 8];
    u32 r0 = blockIdx.x * 2u;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    uint2 w[2][3];
    #pragma unroll
    for (u32 g = 0u; g < 2u; ++g) {
        const uint2* gr = (const uint2*)(gate + (u64)(r0 + g) * 3072ull);
        #pragma unroll
        for (u32 c = 0u; c < 3u; ++c) {
            const uint2* p = gr + tid + c * 256u;
            asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(w[g][c].x), "=r"(w[g][c].y) : "l"(p) : "memory");
        }
    }
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    x = pdl_coherent(x);
    for (u32 t = 0u; t < n_tokens; ++t) {
        const float4* xv = (const float4*)(x + (u64)t * 3072ull);
        float4 v0 = xv[tid];
        float4 v1 = xv[tid + 256u];
        float4 v2 = xv[tid + 512u];
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        acc0 = fmaf(__uint_as_float(w[0][0].x << 16), v0.x, acc0);
        acc0 = fmaf(__uint_as_float(w[0][0].x & 0xffff0000u), v0.y, acc0);
        acc0 = fmaf(__uint_as_float(w[0][0].y << 16), v0.z, acc0);
        acc0 = fmaf(__uint_as_float(w[0][0].y & 0xffff0000u), v0.w, acc0);
        acc1 = fmaf(__uint_as_float(w[1][0].x << 16), v0.x, acc1);
        acc1 = fmaf(__uint_as_float(w[1][0].x & 0xffff0000u), v0.y, acc1);
        acc1 = fmaf(__uint_as_float(w[1][0].y << 16), v0.z, acc1);
        acc1 = fmaf(__uint_as_float(w[1][0].y & 0xffff0000u), v0.w, acc1);

        acc0 = fmaf(__uint_as_float(w[0][1].x << 16), v1.x, acc0);
        acc0 = fmaf(__uint_as_float(w[0][1].x & 0xffff0000u), v1.y, acc0);
        acc0 = fmaf(__uint_as_float(w[0][1].y << 16), v1.z, acc0);
        acc0 = fmaf(__uint_as_float(w[0][1].y & 0xffff0000u), v1.w, acc0);
        acc1 = fmaf(__uint_as_float(w[1][1].x << 16), v1.x, acc1);
        acc1 = fmaf(__uint_as_float(w[1][1].x & 0xffff0000u), v1.y, acc1);
        acc1 = fmaf(__uint_as_float(w[1][1].y << 16), v1.z, acc1);
        acc1 = fmaf(__uint_as_float(w[1][1].y & 0xffff0000u), v1.w, acc1);

        acc0 = fmaf(__uint_as_float(w[0][2].x << 16), v2.x, acc0);
        acc0 = fmaf(__uint_as_float(w[0][2].x & 0xffff0000u), v2.y, acc0);
        acc0 = fmaf(__uint_as_float(w[0][2].y << 16), v2.z, acc0);
        acc0 = fmaf(__uint_as_float(w[0][2].y & 0xffff0000u), v2.w, acc0);
        acc1 = fmaf(__uint_as_float(w[1][2].x << 16), v2.x, acc1);
        acc1 = fmaf(__uint_as_float(w[1][2].x & 0xffff0000u), v2.y, acc1);
        acc1 = fmaf(__uint_as_float(w[1][2].y << 16), v2.z, acc1);
        acc1 = fmaf(__uint_as_float(w[1][2].y & 0xffff0000u), v2.w, acc1);

        float s0 = warp_reduce_sum(acc0);
        float s1 = warp_reduce_sum(acc1);
        if (lane == 0u) {
            red[0][t * 8u + warp] = s0;
            red[1][t * 8u + warp] = s1;
        }
    }
    __syncthreads();
    u32 g = tid >> 3;
    u32 t = tid & 7u;
    if (g < 2u && t < n_tokens && r0 + g < n_expert) {
        float s = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s += red[g][t * 8u + i];
        logits[(u64)t * (u64)n_expert + (u64)(r0 + g)] = s;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void moe_router_early_general_bf16(
    const float* __restrict__ x,
    const u16* __restrict__ gate,
    float* __restrict__ logits,
    u32 n_tokens,
    u32 n_expert,
    u32 hidden_size,
    u32 pdl
) {
    __shared__ float red[8 * 8];
    u32 row = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 n4 = hidden_size >> 2;
    const uint2* gr = (row < n_expert) ? (const uint2*)(gate + (u64)row * (u64)hidden_size) : 0;
    uint2 w_pre[3];
    #pragma unroll
    for (u32 c = 0u; c < 3u; ++c) {
        u32 idx = tid + c * 256u;
        if (gr != 0 && idx < n4 && (((u64)(gr + idx)) & 7ull) == 0ull) {
            asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(w_pre[c].x), "=r"(w_pre[c].y) : "l"(gr + idx) : "memory");
        } else {
            w_pre[c] = make_uint2(0u, 0u);
        }
    }
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    if (row >= n_expert) return;
    x = pdl_coherent(x);
    bool aligned4 = ((hidden_size & 3u) == 0u) && (((u64)gr & 7ull) == 0ull) && (((u64)x & 15ull) == 0ull);
    for (u32 t = 0u; t < n_tokens; ++t) {
        const float* xr = x + (u64)t * (u64)hidden_size;
        float acc = 0.0f;
        if (aligned4) {
            const float4* xv = (const float4*)xr;
            #pragma unroll
            for (u32 c = 0u; c < 3u; ++c) {
                u32 idx = tid + c * 256u;
                if (idx < n4) {
                    float4 v = xv[idx];
                    acc = fmaf(__uint_as_float(w_pre[c].x << 16), v.x, acc);
                    acc = fmaf(__uint_as_float(w_pre[c].x & 0xffff0000u), v.y, acc);
                    acc = fmaf(__uint_as_float(w_pre[c].y << 16), v.z, acc);
                    acc = fmaf(__uint_as_float(w_pre[c].y & 0xffff0000u), v.w, acc);
                }
            }
            for (u32 idx = tid + 768u; idx < n4; idx += 256u) {
                uint2 wu = gr[idx];
                float4 v = xv[idx];
                acc = fmaf(__uint_as_float(wu.x << 16), v.x, acc);
                acc = fmaf(__uint_as_float(wu.x & 0xffff0000u), v.y, acc);
                acc = fmaf(__uint_as_float(wu.y << 16), v.z, acc);
                acc = fmaf(__uint_as_float(wu.y & 0xffff0000u), v.w, acc);
            }
        } else {
            const u16* wr = gate + (u64)row * (u64)hidden_size;
            for (u32 i = tid; i < hidden_size; i += 256u) {
                acc = fmaf(bf16_to_f32(wr[i]), xr[i], acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) red[t * 8u + warp] = acc;
    }
    __syncthreads();
    if (tid < n_tokens) {
        float s = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) s += red[tid * 8u + i];
        logits[(u64)tid * (u64)n_expert + (u64)row] = s;
    }
}

__device__ __forceinline__ void moe_select_sigmoid_block512(
    const float* __restrict__ lr,
    const float* __restrict__ bias,
    u32* __restrict__ id_dst,
    float* __restrict__ w_dst,
    u32 num_experts,
    u32 top_k,
    float routed_scale,
    float* __restrict__ s_raw,
    float* __restrict__ s_sel,
    float* __restrict__ s_max_v,
    u32* __restrict__ s_max_i,
    u32* __restrict__ s_chosen_ids,
    float* __restrict__ s_chosen_raw,
    u32& s_kill
) {
    u32 tid = threadIdx.x;
    if (num_experts <= 512u && top_k <= 32u) {
        float sel0 = -3.402823466e+38f;
        float sel1 = -3.402823466e+38f;
        u32 e0 = tid;
        u32 e1 = tid + 256u;
        if (tid < 256u) {
            if (e0 < num_experts) {
                float sig0 = sigmoid_f(lr[e0]);
                s_raw[e0] = sig0;
                sel0 = sig0 + (bias ? __ldg(bias + e0) : 0.0f);
            }
            if (e1 < num_experts) {
                float sig1 = sigmoid_f(lr[e1]);
                s_raw[e1] = sig1;
                sel1 = sig1 + (bias ? __ldg(bias + e1) : 0.0f);
            }
        }
        u32 warp_id = tid >> 5;
        u32 lane = tid & 31u;
        for (u32 k = 0u; k < top_k; ++k) {
            if (tid < 256u) {
                float best_v = sel0;
                u32 best_i = e0;
                if (sel1 > best_v) {
                    best_v = sel1;
                    best_i = e1;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                    u32 oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                    if (ov > best_v || (ov == best_v && oi < best_i)) {
                        best_v = ov;
                        best_i = oi;
                    }
                }
                if (lane == 0u) {
                    s_max_v[warp_id] = best_v;
                    s_max_i[warp_id] = best_i;
                }
            }
            __syncthreads();
            if (warp_id == 0u) {
                float gv = (lane < 8u) ? s_max_v[lane] : -3.402823466e+38f;
                u32 gi = (lane < 8u) ? s_max_i[lane] : 0xffffffffu;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, gv, off);
                    u32 oi = __shfl_xor_sync(0xffffffffu, gi, off);
                    if (ov > gv || (ov == gv && oi < gi)) {
                        gv = ov;
                        gi = oi;
                    }
                }
                if (lane == 0u) {
                    s_chosen_ids[k] = gi;
                    s_chosen_raw[k] = s_raw[gi];
                    s_kill = gi;
                }
            }
            __syncthreads();
            if (tid < 256u) {
                u32 ki = s_kill;
                if (e0 == ki) sel0 = -3.402823466e+38f;
                if (e1 == ki) sel1 = -3.402823466e+38f;
            }
        }
        if (tid == 0u) {
            float sum = 0.0f;
            for (u32 k = 0u; k < top_k; ++k) sum += s_chosen_raw[k];
            float inv = routed_scale / (sum + 1e-20f);
            for (u32 k = 0u; k < top_k; ++k) {
                id_dst[k] = s_chosen_ids[k];
                w_dst[k] = s_chosen_raw[k] * inv;
            }
        }
        return;
    }

    for (u32 e = tid; e < num_experts; e += 512u) {
        float sig = sigmoid_f(lr[e]);
        s_raw[e] = sig;
        s_sel[e] = sig + (bias ? __ldg(bias + e) : 0.0f);
    }
    __syncthreads();
    for (u32 k = 0u; k < top_k; ++k) {
        if (tid < 256u) {
            float best_v = -3.402823466e+38f;
            u32 best_i = 0xffffffffu;
            for (u32 e = tid; e < num_experts; e += 256u) {
                float v = s_sel[e];
                if (v > best_v || (v == best_v && e < best_i)) {
                    best_v = v;
                    best_i = e;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                u32 oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if ((tid & 31u) == 0u) {
                s_max_v[tid >> 5] = best_v;
                s_max_i[tid >> 5] = best_i;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_max_v[0];
            u32 gi = s_max_i[0];
            for (u32 w = 1u; w < 8u; ++w) {
                if (s_max_v[w] > gv || (s_max_v[w] == gv && s_max_i[w] < gi)) {
                    gv = s_max_v[w];
                    gi = s_max_i[w];
                }
            }
            s_chosen_ids[k] = gi;
            s_chosen_raw[k] = s_raw[gi];
            s_sel[gi] = -3.402823466e+38f;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float sum = 0.0f;
        for (u32 k = 0u; k < top_k; ++k) sum += s_chosen_raw[k];
        float inv = routed_scale / (sum + 1e-20f);
        for (u32 k = 0u; k < top_k; ++k) {
            id_dst[k] = s_chosen_ids[k];
            w_dst[k] = s_chosen_raw[k] * inv;
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 2) void moe_router_latent_top10_3072(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ x,
    const u16* __restrict__ w_lat,
    u32* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_lat,
    u32 n_tokens,
    u32 num_experts,
    u32 top_k,
    u32 latent_dim,
    float routed_scale,
    u32 pdl
) {
    union LatentSelectSmem {
        struct {
            float raw[1024];
            float sel[1024];
            float max_v[8];
            u32 max_i[8];
            u32 chosen_ids[32];
            float chosen_raw[32];
            u32 kill;
        } s;
        float part[2][2 * 8][9];
    };
    __shared__ LatentSelectSmem sm;

    u32 b = blockIdx.x;
    if (b < n_tokens) {
        pdl_wait(pdl);
        logits = pdl_coherent(logits);
        moe_select_sigmoid_block512(
            logits + (u64)b * (u64)num_experts,
            bias,
            out_ids + (u64)b * (u64)top_k,
            out_weights + (u64)b * (u64)top_k,
            num_experts,
            top_k,
            routed_scale,
            sm.s.raw,
            sm.s.sel,
            sm.s.max_v,
            sm.s.max_i,
            sm.s.chosen_ids,
            sm.s.chosen_raw,
            sm.s.kill
        );
        pdl_launch_dependents(pdl);
        return;
    }

    u32 half = threadIdx.x >> 8;
    u32 t = threadIdx.x & 255u;
    u32 lane = t & 31u;
    u32 r0 = ((b - n_tokens) * 2u + half) * 2u;
    uint2 wd[2][3];
    #pragma unroll
    for (u32 r = 0u; r < 2u; ++r) {
        const uint2* wr = (r0 + r < latent_dim) ? (const uint2*)(w_lat + (u64)(r0 + r) * 3072ull) : 0;
        #pragma unroll
        for (u32 c = 0u; c < 3u; ++c) {
            if (wr != 0) {
                const uint2* p = wr + t + c * 256u;
                asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(wd[r][c].x), "=r"(wd[r][c].y) : "l"(p) : "memory");
            } else {
                wd[r][c] = make_uint2(0u, 0u);
            }
        }
    }
    pdl_wait(pdl);
    x = pdl_coherent(x);

    for (u32 k = 0u; k < n_tokens; ++k) {
        const float4* xv = (const float4*)(x + (u64)k * 3072ull);
        float4 v0 = xv[t];
        float4 v1 = xv[t + 256u];
        float4 v2 = xv[t + 512u];
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        acc0 = fmaf(__uint_as_float(wd[0][0].x << 16), v0.x, acc0);
        acc0 = fmaf(__uint_as_float(wd[0][0].x & 0xffff0000u), v0.y, acc0);
        acc0 = fmaf(__uint_as_float(wd[0][0].y << 16), v0.z, acc0);
        acc0 = fmaf(__uint_as_float(wd[0][0].y & 0xffff0000u), v0.w, acc0);
        acc1 = fmaf(__uint_as_float(wd[1][0].x << 16), v0.x, acc1);
        acc1 = fmaf(__uint_as_float(wd[1][0].x & 0xffff0000u), v0.y, acc1);
        acc1 = fmaf(__uint_as_float(wd[1][0].y << 16), v0.z, acc1);
        acc1 = fmaf(__uint_as_float(wd[1][0].y & 0xffff0000u), v0.w, acc1);

        acc0 = fmaf(__uint_as_float(wd[0][1].x << 16), v1.x, acc0);
        acc0 = fmaf(__uint_as_float(wd[0][1].x & 0xffff0000u), v1.y, acc0);
        acc0 = fmaf(__uint_as_float(wd[0][1].y << 16), v1.z, acc0);
        acc0 = fmaf(__uint_as_float(wd[0][1].y & 0xffff0000u), v1.w, acc0);
        acc1 = fmaf(__uint_as_float(wd[1][1].x << 16), v1.x, acc1);
        acc1 = fmaf(__uint_as_float(wd[1][1].x & 0xffff0000u), v1.y, acc1);
        acc1 = fmaf(__uint_as_float(wd[1][1].y << 16), v1.z, acc1);
        acc1 = fmaf(__uint_as_float(wd[1][1].y & 0xffff0000u), v1.w, acc1);

        acc0 = fmaf(__uint_as_float(wd[0][2].x << 16), v2.x, acc0);
        acc0 = fmaf(__uint_as_float(wd[0][2].x & 0xffff0000u), v2.y, acc0);
        acc0 = fmaf(__uint_as_float(wd[0][2].y << 16), v2.z, acc0);
        acc0 = fmaf(__uint_as_float(wd[0][2].y & 0xffff0000u), v2.w, acc0);
        acc1 = fmaf(__uint_as_float(wd[1][2].x << 16), v2.x, acc1);
        acc1 = fmaf(__uint_as_float(wd[1][2].x & 0xffff0000u), v2.y, acc1);
        acc1 = fmaf(__uint_as_float(wd[1][2].y << 16), v2.z, acc1);
        acc1 = fmaf(__uint_as_float(wd[1][2].y & 0xffff0000u), v2.w, acc1);

        float s0 = warp_reduce_sum(acc0);
        float s1 = warp_reduce_sum(acc1);
        if (lane == 0u) {
            sm.part[half][0u * 8u + k][t >> 5] = s0;
            sm.part[half][1u * 8u + k][t >> 5] = s1;
        }
    }
    __syncthreads();
    u32 r_loc = t >> 3;
    u32 tok = t & 7u;
    if (r_loc < 2u && tok < n_tokens && r0 + r_loc < latent_dim) {
        const float* p = sm.part[half][r_loc * 8u + tok];
        float sum = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
        out_lat[(u64)tok * (u64)latent_dim + (u64)(r0 + r_loc)] = sum;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(512, 2) void moe_router_latent_top10_general(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ x,
    const u16* __restrict__ w_lat,
    u32* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_lat,
    u32 n_tokens,
    u32 num_experts,
    u32 top_k,
    u32 hidden_size,
    u32 latent_dim,
    float routed_scale,
    u32 pdl
) {
    union LatentSelectGenSmem {
        struct {
            float raw[1024];
            float sel[1024];
            float max_v[8];
            u32 max_i[8];
            u32 chosen_ids[32];
            float chosen_raw[32];
            u32 kill;
        } s;
        float part[2][8][9];
    };
    __shared__ LatentSelectGenSmem sm;

    u32 b = blockIdx.x;
    if (b < n_tokens) {
        pdl_wait(pdl);
        logits = pdl_coherent(logits);
        moe_select_sigmoid_block512(
            logits + (u64)b * (u64)num_experts,
            bias,
            out_ids + (u64)b * (u64)top_k,
            out_weights + (u64)b * (u64)top_k,
            num_experts,
            top_k,
            routed_scale,
            sm.s.raw,
            sm.s.sel,
            sm.s.max_v,
            sm.s.max_i,
            sm.s.chosen_ids,
            sm.s.chosen_raw,
            sm.s.kill
        );
        pdl_launch_dependents(pdl);
        return;
    }

    u32 half = threadIdx.x >> 8;
    u32 t = threadIdx.x & 255u;
    u32 lane = t & 31u;
    u32 row = (b - n_tokens) * 2u + half;
    u32 n4 = hidden_size >> 2;
    const uint2* wr4 = (row < latent_dim && (hidden_size & 3u) == 0u && (((u64)(w_lat + (u64)row * (u64)hidden_size)) & 7ull) == 0ull)
        ? (const uint2*)(w_lat + (u64)row * (u64)hidden_size)
        : 0;
    uint2 w_pre[3];
    #pragma unroll
    for (u32 c = 0u; c < 3u; ++c) {
        u32 idx = t + c * 256u;
        if (wr4 != 0 && idx < n4) {
            asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(w_pre[c].x), "=r"(w_pre[c].y) : "l"(wr4 + idx) : "memory");
        } else {
            w_pre[c] = make_uint2(0u, 0u);
        }
    }
    pdl_wait(pdl);
    x = pdl_coherent(x);

    if (row < latent_dim) {
        bool aligned4 = (wr4 != 0) && (((u64)x & 15ull) == 0ull);
        const u16* wr = w_lat + (u64)row * (u64)hidden_size;
        for (u32 k = 0u; k < n_tokens; ++k) {
            const float* xr = x + (u64)k * (u64)hidden_size;
            float acc = 0.0f;
            if (aligned4) {
                const float4* xv = (const float4*)xr;
                #pragma unroll
                for (u32 c = 0u; c < 3u; ++c) {
                    u32 idx = t + c * 256u;
                    if (idx < n4) {
                        float4 v = xv[idx];
                        acc = fmaf(__uint_as_float(w_pre[c].x << 16), v.x, acc);
                        acc = fmaf(__uint_as_float(w_pre[c].x & 0xffff0000u), v.y, acc);
                        acc = fmaf(__uint_as_float(w_pre[c].y << 16), v.z, acc);
                        acc = fmaf(__uint_as_float(w_pre[c].y & 0xffff0000u), v.w, acc);
                    }
                }
                for (u32 idx = t + 768u; idx < n4; idx += 256u) {
                    uint2 wu = wr4[idx];
                    float4 v = xv[idx];
                    acc = fmaf(__uint_as_float(wu.x << 16), v.x, acc);
                    acc = fmaf(__uint_as_float(wu.x & 0xffff0000u), v.y, acc);
                    acc = fmaf(__uint_as_float(wu.y << 16), v.z, acc);
                    acc = fmaf(__uint_as_float(wu.y & 0xffff0000u), v.w, acc);
                }
            } else {
                for (u32 i = t; i < hidden_size; i += 256u) {
                    acc = fmaf(bf16_to_f32(wr[i]), xr[i], acc);
                }
            }
            float s = warp_reduce_sum(acc);
            if (lane == 0u) sm.part[half][k][t >> 5] = s;
        }
    }
    __syncthreads();
    if (t < n_tokens && row < latent_dim) {
        const float* p = sm.part[half][t];
        float sum = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
        out_lat[(u64)t * (u64)latent_dim + (u64)row] = sum;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void moe_plan_q8_1_kernel(
    const float* __restrict__ lat_f32,
    Q81BlockGen* __restrict__ out_lat_q8,
    const u32* __restrict__ expert_ids,
    const u64* __restrict__ expert_table,
    u32* __restrict__ group_eids,
    u32* __restrict__ group_offs,
    u32* __restrict__ sorted_tids,
    u32 batch,
    u32 latent_dim,
    u32 total_tasks,
    u32 num_experts,
    u32 max_groups,
    u32 pdl
) {
    pdl_wait(pdl);
    lat_f32 = pdl_coherent(lat_f32);
    expert_ids = pdl_coherent(expert_ids);
    if (blockIdx.x == 0u) {
        if (threadIdx.x < 32u) {
            u32 l = threadIdx.x;
            u32 n_t = (total_tasks <= 80u) ? total_tasks : 80u;
            u32 e0 = 0xffffffffu, e1 = 0xffffffffu, e2 = 0xffffffffu;
            bool h0 = false, h1 = false, h2 = false;
            if (l < n_t) {
                e0 = expert_ids[l];
                h0 = (e0 < num_experts && expert_table[e0] != 0ull);
            }
            if (l + 32u < n_t) {
                e1 = expert_ids[l + 32u];
                h1 = (e1 < num_experts && expert_table[e1] != 0ull);
            }
            if (l + 64u < n_t) {
                e2 = expert_ids[l + 64u];
                h2 = (e2 < num_experts && expert_table[e2] != 0ull);
            }
            u32 rem0 = __ballot_sync(0xffffffffu, h0);
            u32 rem1 = __ballot_sync(0xffffffffu, h1);
            u32 rem2 = __ballot_sync(0xffffffffu, h2);
            u32 lt_mask = (1u << l) - 1u;
            u32 ng = 0u;
            u32 out_pos = 0u;
            if (l == 0u) group_offs[0] = 0u;
            while ((rem0 | rem1 | rem2) != 0u && ng < max_groups) {
                u32 target;
                if (rem0 != 0u) {
                    u32 src = (u32)(__ffs((int)rem0) - 1);
                    target = __shfl_sync(0xffffffffu, e0, src);
                } else if (rem1 != 0u) {
                    u32 src = (u32)(__ffs((int)rem1) - 1);
                    target = __shfl_sync(0xffffffffu, e1, src);
                } else {
                    u32 src = (u32)(__ffs((int)rem2) - 1);
                    target = __shfl_sync(0xffffffffu, e2, src);
                }
                bool hit0 = ((rem0 >> l) & 1u) != 0u && e0 == target;
                bool hit1 = ((rem1 >> l) & 1u) != 0u && e1 == target;
                bool hit2 = ((rem2 >> l) & 1u) != 0u && e2 == target;
                u32 m0 = __ballot_sync(0xffffffffu, hit0);
                u32 m1 = __ballot_sync(0xffffffffu, hit1);
                u32 m2 = __ballot_sync(0xffffffffu, hit2);
                u32 c0 = (u32)__popc(m0);
                u32 c1 = (u32)__popc(m1);
                u32 c2 = (u32)__popc(m2);
                if (hit0) sorted_tids[out_pos + (u32)__popc(m0 & lt_mask)] = l;
                if (hit1) sorted_tids[out_pos + c0 + (u32)__popc(m1 & lt_mask)] = l + 32u;
                if (hit2) sorted_tids[out_pos + c0 + c1 + (u32)__popc(m2 & lt_mask)] = l + 64u;
                out_pos += c0 + c1 + c2;
                if (l == 0u) {
                    group_eids[ng] = target;
                    group_offs[ng + 1u] = out_pos;
                }
                ng += 1u;
                rem0 &= ~m0;
                rem1 &= ~m1;
                rem2 &= ~m2;
            }
            for (u32 g = ng + l; g < max_groups; g += 32u) {
                group_eids[g] = 0u;
                group_offs[g + 1u] = out_pos;
            }
            for (u32 t = out_pos + l; t < n_t; t += 32u) {
                sorted_tids[t] = 0xffffffffu;
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 row = blockIdx.x - 1u;
    u32 n_blocks = latent_dim >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    if (row < batch) {
        for (u32 blk = warp_id; blk < n_blocks; blk += 8u) {
            float v = lat_f32[(u64)row * (u64)latent_dim + (u64)blk * 32ull + (u64)lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = q8_1_finite_gen(amax * (1.0f / 127.0f));
            i32 qi = 0;
            if (amax > 0.0f && d > 0.0f) {
                qi = __float2int_rn(__fdiv_rn(v, d));
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
            }
            i32 qsum = qi;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            float s = q8_1_finite_gen(d * (float)qsum);
            Q81BlockGen* dst = out_lat_q8 + (u64)row * (u64)n_blocks + (u64)blk;
            dst->qs[lane] = (i8)qi;
            if (lane == 0u) {
                u16 d16 = f32_to_f16(d);
                u16 s16 = f32_to_f16(s);
                dst->ds = (u32)d16 | ((u32)s16 << 16);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float mxfp4_e8m0_half_scale(u8 e) {
    u32 bits = (e < 2u) ? (0x00200000u << e) : (((u32)(e - 1u)) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ u32 mxfp4_decode_nibble4(u32 x) {
    const u32 t0 = 0x03020100u;
    const u32 t1 = 0x0c080604u;
    const u32 t2 = 0xfdfeff00u;
    const u32 t3 = 0xf4f8fafcu;
    u32 pos = __byte_perm(t0, t1, x);
    u32 neg = __byte_perm(t2, t3, x);
    return __byte_perm(pos, neg, 0x3210u | ((x & 0x8888u) >> 1));
}

__device__ __forceinline__ int2 mxfp4_signed_pair_word(u32 q4) {
    u32 lo = mxfp4_decode_nibble4(q4 & 0xffffu);
    u32 hi = mxfp4_decode_nibble4(q4 >> 16);
    return make_int2((i32)__byte_perm(lo, hi, 0x6420u), (i32)__byte_perm(lo, hi, 0x7531u));
}

__device__ __forceinline__ i32 dp4a_s8_gen(i32 a, i32 b, i32 c) {
    i32 d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ void cp_async_ca_16_l2_128(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 s = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(s), "l"(src));
#else
    uint4 v = __ldg((const uint4*)src);
    *(uint4*)dst = v;
#endif
}

__device__ __forceinline__ void cp_async_commit_gen() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait0_gen() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

struct Mxfp4SplitHalfW {
    int2 v0;
    int2 v1;
    float dw;
};

__device__ __forceinline__ Mxfp4SplitHalfW mxfp4_load_pair24_smem(const u8* s_base, u32 kbx, u32 iqs) {
    u32 blk_off = kbx * 17u;
    u8 e = s_base[blk_off];
    u32 p_off = blk_off + 1u + 4u * iqs;
    u32 rem = p_off & 3u;
    const u32* wp = (const u32*)(s_base + (p_off & ~3u));
    u32 q0;
    u32 q1;
    if (rem == 0u) {
        q0 = wp[0];
        q1 = wp[1];
    } else {
        u32 sh = rem * 8u;
        u32 w0 = wp[0];
        u32 w1 = wp[1];
        u32 w2 = wp[2];
        q0 = __funnelshift_r(w0, w1, sh);
        q1 = __funnelshift_r(w1, w2, sh);
    }
    Mxfp4SplitHalfW r;
    r.v0 = mxfp4_signed_pair_word(q0);
    r.v1 = mxfp4_signed_pair_word(q1);
    r.dw = mxfp4_e8m0_half_scale(e);
    return r;
}

extern "C" __global__ __launch_bounds__(512) void mxfp4_moe_up_q8_1_pair24_kernel(
    const Q81BlockGen* __restrict__ lat_q8,
    const u64* __restrict__ expert_table,
    const u32* __restrict__ group_eids,
    const u32* __restrict__ group_offs,
    const u32* __restrict__ sorted_tids,
    const u32* __restrict__ task_token_ids,
    AuxQ8Block36Gen* __restrict__ out_aux_q8,
    u32* __restrict__ out_masks,
    float* __restrict__ out_f32,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 top_k,
    u32 n_ff,
    float relu2_clamp,
    u32 out_indexed_by_pos,
    u32 pdl
) {
    __shared__ __align__(16) u8 sw[16 * 816];
    __shared__ float s_y[8][33];
    __shared__ u32 s_tok_off[8];
    __shared__ u32 s_tids[8];

    pdl_wait(pdl);
    lat_q8 = pdl_coherent(lat_q8);
    group_eids = pdl_coherent(group_eids);
    group_offs = pdl_coherent(group_offs);
    if (sorted_tids) sorted_tids = pdl_coherent(sorted_tids);

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 blk_x = blockIdx.x;
    u32 row_base = blk_x * 32u;
    u32 row0 = row_base + warp * 2u;
    if (row_base >= n_ff) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 ng_ff = n_ff >> 5;
    u8* sw_w = sw + warp * 816u;
    u32 kbx_l = lane >> 1;
    u32 iqs = (lane & 1u) << 1;

    for (u32 g = blockIdx.y; g < num_groups; g += gridDim.y) {
        u32 e0 = group_offs[g];
        u32 e1 = group_offs[g + 1u];
        if (e0 >= e1) continue;
        u32 eid = group_eids[g];
        u64 exp_base = (eid < num_experts) ? expert_table[eid] : 0ull;
        if (exp_base == 0ull) continue;

        if (row0 < n_ff) {
            const u8* wpair = (const u8*)(exp_base + blob_offset_bytes) + (u64)row0 * 408ull;
            __syncwarp();
            for (u32 u = lane; u < 51u; u += 32u) {
                cp_async_ca_16_l2_128(sw_w + u * 16u, wpair + u * 16u);
            }
            cp_async_commit_gen();
            cp_async_wait0_gen();
            __syncwarp();
        }

        for (u32 e = e0; e < e1; e += 8u) {
            u32 n_ent = (e1 - e < 8u) ? (e1 - e) : 8u;
            if (tid < 8u) {
                u32 idx_c = (tid < n_ent) ? (e + tid) : e;
                u32 t_id = sorted_tids ? sorted_tids[idx_c] : idx_c;
                u32 tok = (t_id < num_tasks)
                    ? (task_token_ids ? task_token_ids[t_id] : (t_id / top_k))
                    : 0u;
                s_tok_off[tid] = tok * 24u;
                s_tids[tid] = t_id;
            }
            __syncthreads();
            if (row0 < n_ff) {
                float s0[8];
                float s1[8];
                #pragma unroll
                for (u32 c = 0u; c < 8u; ++c) {
                    s0[c] = 0.0f;
                    s1[c] = 0.0f;
                }
                #pragma unroll
                for (u32 p = 0u; p < 2u; ++p) {
                    u32 kbx = p * 16u + kbx_l;
                    if (kbx < 24u) {
                        Mxfp4SplitHalfW w0 = mxfp4_load_pair24_smem(sw_w, kbx, iqs);
                        Mxfp4SplitHalfW w1 = mxfp4_load_pair24_smem(sw_w + 408u, kbx, iqs);
                        #pragma unroll
                        for (u32 c = 0u; c < 8u; ++c) {
                            if (c < n_ent) {
                                const Q81BlockGen* bq = lat_q8 + s_tok_off[c] + kbx;
                                const i32* q8 = (const i32*)bq->qs + iqs;
                                i32 x0 = q8[0];
                                i32 x1 = q8[1];
                                i32 x4 = q8[4];
                                i32 x5 = q8[5];
                                float dx = f16_to_f32_gen((u16)(bq->ds & 0xffffu));
                                i32 sum0 = 0;
                                sum0 = dp4a_s8_gen(w0.v0.x, x0, sum0);
                                sum0 = dp4a_s8_gen(w0.v0.y, x4, sum0);
                                sum0 = dp4a_s8_gen(w0.v1.x, x1, sum0);
                                sum0 = dp4a_s8_gen(w0.v1.y, x5, sum0);
                                s0[c] += (w0.dw * dx) * (float)sum0;
                                i32 sum1 = 0;
                                sum1 = dp4a_s8_gen(w1.v0.x, x0, sum1);
                                sum1 = dp4a_s8_gen(w1.v0.y, x4, sum1);
                                sum1 = dp4a_s8_gen(w1.v1.x, x1, sum1);
                                sum1 = dp4a_s8_gen(w1.v1.y, x5, sum1);
                                s1[c] += (w1.dw * dx) * (float)sum1;
                            }
                        }
                    }
                }
                #pragma unroll
                for (u32 c = 0u; c < 8u; ++c) {
                    if (c < n_ent) {
                        float v0 = warp_reduce_sum(s0[c]);
                        float v1 = warp_reduce_sum(s1[c]);
                        if (lane == 0u) s_y[c][warp * 2u + 0u] = relu2_clamped_f(v0, relu2_clamp);
                        if (lane == 1u) s_y[c][warp * 2u + 1u] = relu2_clamped_f(v1, relu2_clamp);
                    }
                }
            }
            __syncthreads();
            if (warp < n_ent) {
                u32 pos = e + warp;
                u32 t_id = s_tids[warp];
                if (t_id < num_tasks) {
                    u32 q_entry = out_indexed_by_pos ? pos : t_id;
                    float r = s_y[warp][lane];
                    if (out_f32) {
                        out_f32[(u64)q_entry * (u64)n_ff + (u64)row_base + (u64)lane] = r;
                    }
                    float a = warp_reduce_max(fabsf(r));
                    AuxQ8Block36Gen* dst = out_aux_q8 + (u64)q_entry * (u64)ng_ff + (u64)blk_x;
                    if (a == 0.0f) {
                        dst->q[lane] = 0;
                        if (lane == 0u) {
                            dst->d = 0.0f;
                            out_masks[(u64)q_entry * (u64)ng_ff + (u64)blk_x] = 0u;
                        }
                    } else {
                        float d = a * (1.0f / 127.0f);
                        float inv = 127.0f / a;
                        i32 qi = __float2int_rn(r * inv);
                        if (qi > 127) qi = 127;
                        if (qi < -127) qi = -127;
                        dst->q[lane] = (i8)qi;
                        u32 mask = __ballot_sync(0xffffffffu, qi != 0);
                        if (lane == 0u) {
                            dst->d = d;
                            out_masks[(u64)q_entry * (u64)ng_ff + (u64)blk_x] = mask;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    pdl_launch_dependents(pdl);
}

struct GdpLayerWeightsDev {
    u64 conv_w;
    u64 a_log;
    u64 dt_bias;
};

struct GdpCommit2dKernelArgs {
    u64 saved_proj_base;
    u64 saved_ab_base;
    u64 proj_layer_stride_elems;
    u64 ab_layer_stride_elems;
    u64 proj_batch_stride_elems;
    u64 ab_batch_stride_elems;
    u64 s_state_base;
    u64 s_state_layer_stride_bytes;
    u64 conv_state_offset_bytes;
    u64 s_state_batch_stride_bytes;
    u64 s_state_ptrs;
    u64 conv_state_ptrs;
    u64 layer_weights_dev;
    GdpLayerWeightsDev inline_layers[32];
    u32 ptr_layer_stride;
    u32 n_gdp;
    u32 batch;
    u32 accepted_tokens;
    u32 n_heads;
    u32 qk_dim;
    u32 v_dim;
    u32 num_householder;
    u32 conv_cols;
    u32 proj_stride;
    u32 ab_stride;
    u32 pdl;
};

static_assert(sizeof(GdpCommit2dKernelArgs) == 920, "GdpCommit2dKernelArgs must be 920 bytes");

extern "C" __global__ __launch_bounds__(256, 2) void gdp_commit_2d_kernel(const GdpCommit2dKernelArgs a) {
    pdl_wait(a.pdl);
    u32 h = blockIdx.x;
    u32 gdp_idx = blockIdx.y;
    u32 seq = blockIdx.z;
    if (h >= a.n_heads || gdp_idx >= a.n_gdp || seq >= a.batch || a.accepted_tokens == 0u) {
        pdl_launch_dependents(a.pdl);
        return;
    }

    GdpLayerWeightsDev lw = (a.layer_weights_dev != 0ull)
        ? ((const GdpLayerWeightsDev*)a.layer_weights_dev)[gdp_idx]
        : a.inline_layers[gdp_idx];
    const float* conv_w = (const float*)lw.conv_w;
    const float* a_log = (const float*)lw.a_log;
    const float* dt_bias = (const float*)lw.dt_bias;

    u32 ptr_stride = (a.ptr_layer_stride != 0u) ? a.ptr_layer_stride : a.batch;
    float* s_layer = (a.s_state_ptrs != 0ull)
        ? (float*)(((const u64*)a.s_state_ptrs)[(u64)gdp_idx * (u64)ptr_stride + (u64)seq])
        : (float*)(a.s_state_base
            + (u64)seq * a.s_state_batch_stride_bytes
            + (u64)gdp_idx * a.s_state_layer_stride_bytes);
    float* conv_st = (a.conv_state_ptrs != 0ull)
        ? (float*)(((const u64*)a.conv_state_ptrs)[(u64)gdp_idx * (u64)ptr_stride + (u64)seq])
        : (float*)((u8*)s_layer + a.conv_state_offset_bytes);

    u64 p_bstride = (a.proj_batch_stride_elems != 0ull)
        ? a.proj_batch_stride_elems
        : ((u64)a.accepted_tokens * (u64)a.proj_stride);
    u64 ab_bstride = (a.ab_batch_stride_elems != 0ull)
        ? a.ab_batch_stride_elems
        : ((u64)a.accepted_tokens * (u64)a.ab_stride);
    const float* proj_seq = pdl_coherent((const float*)a.saved_proj_base)
        + (u64)gdp_idx * a.proj_layer_stride_elems
        + (u64)seq * p_bstride;
    const float* ab_seq = pdl_coherent((const float*)a.saved_ab_base)
        + (u64)gdp_idx * a.ab_layer_stride_elems
        + (u64)seq * ab_bstride;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 r = tid >> 2;
    u32 g = tid & 3u;
    bool active_r = (r < a.v_dim);

    float* S_head = s_layer + (u64)h * (u64)a.v_dim * (u64)a.qk_dim;
    bool s_fast128 = (a.qk_dim == 128u) && (((u64)S_head & 15ull) == 0ull);
    float4 s_reg[8];
    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        if (active_r) {
            s_reg[c] = load_f4_safe(S_head + (u64)r * (u64)a.qk_dim, c * 4u + g, a.qk_dim, s_fast128);
        } else {
            s_reg[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    u32 k_off = a.n_heads * a.qk_dim;
    u32 v_off = k_off + a.n_heads * a.num_householder * a.qk_dim;

    bool has_qk_warp = (warp_id <= a.num_householder);
    u32 qk_base_col = (warp_id == 0u)
        ? (h * a.qk_dim)
        : (k_off + (h * a.num_householder + (warp_id - 1u)) * a.qk_dim);
    float qk_s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qk_s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qk_s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 qk_w[4];
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32 d = lane * 4u + i;
        if (has_qk_warp && d < a.qk_dim) {
            u32 col = qk_base_col + d;
            qk_s0[i] = conv_st[col];
            qk_s1[i] = conv_st[(u64)a.conv_cols + col];
            qk_s2[i] = conv_st[2ull * (u64)a.conv_cols + col];
            const float* wp = conv_w + (u64)col * 4ull;
            qk_w[i] = make_float4(wp[0], wp[1], wp[2], wp[3]);
        } else {
            qk_w[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    u32 total_v = a.num_householder * a.v_dim;
    bool has_v_chan = (tid < total_v);
    u32 v_j = has_v_chan ? (tid / a.v_dim) : 0u;
    u32 v_d = has_v_chan ? (tid - v_j * a.v_dim) : 0u;
    u32 v_col = v_off + (h * a.num_householder + v_j) * a.v_dim + v_d;
    float vs0 = has_v_chan ? conv_st[v_col] : 0.0f;
    float vs1 = has_v_chan ? conv_st[(u64)a.conv_cols + v_col] : 0.0f;
    float vs2 = has_v_chan ? conv_st[2ull * (u64)a.conv_cols + v_col] : 0.0f;
    float4 vw = has_v_chan
        ? make_float4(
            conv_w[(u64)v_col * 4ull + 0ull],
            conv_w[(u64)v_col * 4ull + 1ull],
            conv_w[(u64)v_col * 4ull + 2ull],
            conv_w[(u64)v_col * 4ull + 3ull]
        )
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    __shared__ float4 s_k4[4][32];
    __shared__ float s_v[4][64];
    __shared__ float s_beta[4];
    __shared__ float s_decay;

    float alog_exp = expf(a_log[h]);
    float dt_b = dt_bias[h];

    for (u32 t = 0u; t < a.accepted_tokens; ++t) {
        const float* pr = proj_seq + (u64)t * (u64)a.proj_stride;
        const float* ab_row = ab_seq + (u64)t * (u64)a.ab_stride;

        if (has_qk_warp) {
            float cy[4];
            #pragma unroll
            for (u32 i = 0u; i < 4u; ++i) {
                u32 d = lane * 4u + i;
                if (d < a.qk_dim) {
                    float x = pr[qk_base_col + d];
                    float acc = qk_w[i].x * qk_s0[i] + qk_w[i].y * qk_s1[i] + qk_w[i].z * qk_s2[i] + qk_w[i].w * x;
                    cy[i] = silu_f(acc);
                    qk_s0[i] = qk_s1[i];
                    qk_s1[i] = qk_s2[i];
                    qk_s2[i] = x;
                } else {
                    cy[i] = 0.0f;
                }
            }
            if (warp_id >= 1u) {
                u32 j = warp_id - 1u;
                float4 kv = make_float4(cy[0], cy[1], cy[2], cy[3]);
                float inv = rsqrtf(warp_reduce_sum(dot4_f(kv, kv)) + 1e-6f);
                s_k4[j][lane] = make_float4(kv.x * inv, kv.y * inv, kv.z * inv, kv.w * inv);
            }
        }
        if (has_v_chan) {
            float vx = pr[v_col];
            float vacc = vw.x * vs0 + vw.y * vs1 + vw.z * vs2 + vw.w * vx;
            s_v[v_j][v_d] = silu_f(vacc);
            vs0 = vs1;
            vs1 = vs2;
            vs2 = vx;
        }
        if (tid == 0u) {
            s_decay = expf(-(alog_exp * softplus_f(ab_row[h] + dt_b)));
        }
        if (tid < a.num_householder) {
            s_beta[tid] = sigmoid_f(ab_row[a.n_heads + h * a.num_householder + tid]);
        }
        __syncthreads();

        float decay = s_decay;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            s_reg[c].x *= decay;
            s_reg[c].y *= decay;
            s_reg[c].z *= decay;
            s_reg[c].w *= decay;
        }

        for (u32 j = 0u; j < a.num_householder; ++j) {
            float sk = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                sk += dot4_f(s_reg[c], s_k4[j][c * 4u + g]);
            }
            sk = reduce4_sum(sk);
            float delta = active_r ? (s_beta[j] * (s_v[j][r] - sk)) : 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                float4 kv = s_k4[j][c * 4u + g];
                s_reg[c].x += delta * kv.x;
                s_reg[c].y += delta * kv.y;
                s_reg[c].z += delta * kv.z;
                s_reg[c].w += delta * kv.w;
            }
        }
        __syncthreads();
    }

    if (has_qk_warp) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; ++i) {
            u32 d = lane * 4u + i;
            if (d < a.qk_dim) {
                u32 col = qk_base_col + d;
                conv_st[col] = qk_s0[i];
                conv_st[(u64)a.conv_cols + col] = qk_s1[i];
                conv_st[2ull * (u64)a.conv_cols + col] = qk_s2[i];
            }
        }
    }
    if (has_v_chan) {
        conv_st[v_col] = vs0;
        conv_st[(u64)a.conv_cols + v_col] = vs1;
        conv_st[2ull * (u64)a.conv_cols + v_col] = vs2;
    }
    if (active_r) {
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            store_f4_safe(S_head + (u64)r * (u64)a.qk_dim, c * 4u + g, a.qk_dim, s_fast128, s_reg[c]);
        }
    }
    pdl_launch_dependents(a.pdl);
}

__device__ __forceinline__ float e2m1_nib_to_f32(u32 nib) {
    u32 mag = nib & 7u;
    float v = (mag <= 4u)
        ? ((float)mag * 0.5f)
        : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f));
    return __int_as_float(__float_as_int(v) | ((nib & 8u) << 28));
}

extern "C" __global__ __launch_bounds__(128, 4) void mxfp8_decode_gemv_general(
    const float* __restrict__ x,
    const u8* __restrict__ w,
    float* __restrict__ y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    u32 tok0 = blockIdx.y * 4u;
    if (row >= n || tok0 >= m) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 cur_m = (m - tok0 < 4u) ? (m - tok0) : 4u;
    u32 n_chunks = k >> 7;
    u32 g = lane >> 3;
    const u8* w_row = w + (u64)row * (u64)n_chunks * 132ull;
    const float* x0_row = x + (u64)tok0 * (u64)k;
    bool x_al = ((((u64)x0_row | (u64)(k * 4u)) & 15ull) == 0ull);
    bool w_al = (((u64)w_row & 3ull) == 0ull);

    if (cur_m == 1u && x_al && w_al) {
        float acc0 = 0.0f;
        for (u32 ch = 0u; ch < n_chunks; ++ch) {
            const u8* blk = w_row + (u64)ch * 132ull;
            float scale = e8m0_to_f32(__ldg(blk + g));
            u32 packed = __ldg((const u32*)(blk + 4u + lane * 4u));
            float f0, f1, f2, f3;
            fp8x2_to_f32x2((u16)(packed & 0xffffu), f0, f1);
            fp8x2_to_f32x2((u16)(packed >> 16), f2, f3);
            float4 v0 = *((const float4*)(x0_row + (u64)ch * 128ull + lane * 4u));
            acc0 += scale * (f0 * v0.x + f1 * v0.y + f2 * v0.z + f3 * v0.w);
        }
        acc0 = warp_reduce_sum(acc0);
        if (lane == 0u) {
            y[(u64)tok0 * (u64)n + row] = acc0;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const float* x1_row = (cur_m > 1u) ? (x0_row + k) : x0_row;
    const float* x2_row = (cur_m > 2u) ? (x0_row + (u64)k * 2ull) : x0_row;
    const float* x3_row = (cur_m > 3u) ? (x0_row + (u64)k * 3ull) : x0_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    if (cur_m == 4u && x_al && w_al) {
        for (u32 ch = 0u; ch < n_chunks; ++ch) {
            const u8* blk = w_row + (u64)ch * 132ull;
            float scale = e8m0_to_f32(__ldg(blk + g));
            u32 packed = __ldg((const u32*)(blk + 4u + lane * 4u));
            float f0, f1, f2, f3;
            fp8x2_to_f32x2((u16)(packed & 0xffffu), f0, f1);
            fp8x2_to_f32x2((u16)(packed >> 16), f2, f3);
            f0 *= scale;
            f1 *= scale;
            f2 *= scale;
            f3 *= scale;
            u64 x_off = (u64)ch * 128ull + lane * 4u;
            float4 v0 = *((const float4*)(x0_row + x_off));
            float4 v1 = *((const float4*)(x1_row + x_off));
            float4 v2 = *((const float4*)(x2_row + x_off));
            float4 v3 = *((const float4*)(x3_row + x_off));
            acc0 += f0 * v0.x + f1 * v0.y + f2 * v0.z + f3 * v0.w;
            acc1 += f0 * v1.x + f1 * v1.y + f2 * v1.z + f3 * v1.w;
            acc2 += f0 * v2.x + f1 * v2.y + f2 * v2.z + f3 * v2.w;
            acc3 += f0 * v3.x + f1 * v3.y + f2 * v3.z + f3 * v3.w;
        }
    } else {
        for (u32 ch = 0u; ch < n_chunks; ++ch) {
            const u8* blk = w_row + (u64)ch * 132ull;
            float scale = e8m0_to_f32(__ldg(blk + g));
            const u8* bp = blk + 4u + lane * 4u;
            u32 packed;
            if (w_al) {
                packed = __ldg((const u32*)bp);
            } else {
                packed = (u32)__ldg(bp)
                    | ((u32)__ldg(bp + 1u) << 8)
                    | ((u32)__ldg(bp + 2u) << 16)
                    | ((u32)__ldg(bp + 3u) << 24);
            }
            float f0, f1, f2, f3;
            fp8x2_to_f32x2((u16)(packed & 0xffffu), f0, f1);
            fp8x2_to_f32x2((u16)(packed >> 16), f2, f3);
            f0 *= scale;
            f1 *= scale;
            f2 *= scale;
            f3 *= scale;

            u64 x_off = (u64)ch * 128ull + lane * 4u;
            if (x_al) {
                float4 v0 = *((const float4*)(x0_row + x_off));
                acc0 += f0 * v0.x + f1 * v0.y + f2 * v0.z + f3 * v0.w;
                if (cur_m > 1u) {
                    float4 v1 = *((const float4*)(x1_row + x_off));
                    acc1 += f0 * v1.x + f1 * v1.y + f2 * v1.z + f3 * v1.w;
                }
                if (cur_m > 2u) {
                    float4 v2 = *((const float4*)(x2_row + x_off));
                    acc2 += f0 * v2.x + f1 * v2.y + f2 * v2.z + f3 * v2.w;
                }
                if (cur_m > 3u) {
                    float4 v3 = *((const float4*)(x3_row + x_off));
                    acc3 += f0 * v3.x + f1 * v3.y + f2 * v3.z + f3 * v3.w;
                }
            } else {
                const float* p0 = x0_row + x_off;
                acc0 += f0 * p0[0] + f1 * p0[1] + f2 * p0[2] + f3 * p0[3];
                if (cur_m > 1u) {
                    const float* p1 = x1_row + x_off;
                    acc1 += f0 * p1[0] + f1 * p1[1] + f2 * p1[2] + f3 * p1[3];
                }
                if (cur_m > 2u) {
                    const float* p2 = x2_row + x_off;
                    acc2 += f0 * p2[0] + f1 * p2[1] + f2 * p2[2] + f3 * p2[3];
                }
                if (cur_m > 3u) {
                    const float* p3 = x3_row + x_off;
                    acc3 += f0 * p3[0] + f1 * p3[1] + f2 * p3[2] + f3 * p3[3];
                }
            }
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (cur_m > 1u) acc1 = warp_reduce_sum(acc1);
    if (cur_m > 2u) acc2 = warp_reduce_sum(acc2);
    if (cur_m > 3u) acc3 = warp_reduce_sum(acc3);
    if (lane == 0u) {
        y[(u64)tok0 * (u64)n + row] = acc0;
        if (cur_m > 1u) y[(u64)(tok0 + 1u) * (u64)n + row] = acc1;
        if (cur_m > 2u) y[(u64)(tok0 + 2u) * (u64)n + row] = acc2;
        if (cur_m > 3u) y[(u64)(tok0 + 3u) * (u64)n + row] = acc3;
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ void e2m1x4_lo_to_f32x4(
    u32 p,
    float& f0,
    float& f1,
    float& f2,
    float& f3
) {
    u32 m = p & 0x07070707u;
    u32 t = (m | (m >> 4)) & 0x00ff00ffu;
    u32 sel = t | (t >> 8);
    u32 hb = __byte_perm(0x3e3c3800u, 0x46444240u, sel);
    hb |= (p & 0x08080808u) << 4;
    u32 h01 = __byte_perm(hb, 0u, 0x1404u);
    u32 h23 = __byte_perm(hb, 0u, 0x3424u);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"((u16)(h01 & 0xffffu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"((u16)(h01 >> 16)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f2) : "h"((u16)(h23 & 0xffffu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f3) : "h"((u16)(h23 >> 16)));
}

__device__ __forceinline__ void e2m1x4_lo_to_h2x2(u32 p, u32& h01, u32& h23) {
    u32 m = p & 0x07070707u;
    u32 t = (m | (m >> 4)) & 0x00ff00ffu;
    u32 sel = t | (t >> 8);
    u32 hb = __byte_perm(0x3e3c3800u, 0x46444240u, sel);
    hb |= (p & 0x08080808u) << 4;
    h01 = __byte_perm(hb, 0u, 0x1404u);
    h23 = __byte_perm(hb, 0u, 0x3424u);
}

extern "C" __global__ __launch_bounds__(128, 4) void mxfp4_moe_prefill_tc16_general(
    const float* __restrict__ x,
    const u64* __restrict__ expert_table,
    const u32* __restrict__ task_expert_ids,
    const u32* __restrict__ task_token_ids,
    const float* __restrict__ task_weights,
    const u32* __restrict__ group_expert_ids,
    const u32* __restrict__ group_offsets,
    const u32* __restrict__ sorted_task_ids,
    float* __restrict__ y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 n_base = blockIdx.x * 64u;
    u32 g = blockIdx.y;
    u32 m_tile = blockIdx.z;
    if (n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 start;
    u32 end;
    u32 eid;
    if (group_offsets && group_expert_ids) {
        if (g >= num_groups) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = __ldg(group_offsets + g);
        end = __ldg(group_offsets + g + 1u);
        eid = __ldg(group_expert_ids + g);
    } else {
        if (g >= num_tasks || m_tile > 0u) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = g;
        end = g + 1u;
        eid = __ldg(task_expert_ids + g);
    }

    u32 tile_start = start + m_tile * 16u;
    if (tile_start >= end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tile_len = (end - tile_start < 16u) ? (end - tile_start) : 16u;
    u32 tid = threadIdx.x;

    u64 base_ptr = (eid < num_experts) ? __ldg(expert_table + eid) : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing && tid < 64u && n_base + tid < n) {
            for (u32 mi = 0u; mi < tile_len; ++mi) {
                u32 ti = sorted_task_ids ? __ldg(sorted_task_ids + tile_start + mi) : (tile_start + mi);
                y[(u64)ti * (u64)n + n_base + tid] = 0.0f;
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    __shared__ u32 s_tid[16];
    __shared__ u32 s_tok[16];
    __shared__ float s_wt[16];
    __shared__ __align__(16) u16 s_a[16][36];

    if (tid < tile_len) {
        u32 ti = sorted_task_ids ? __ldg(sorted_task_ids + tile_start + tid) : (tile_start + tid);
        s_tid[tid] = ti;
        s_tok[tid] = task_token_ids ? __ldg(task_token_ids + ti) : ti;
        s_wt[tid] = task_weights ? __ldg(task_weights + ti) : 1.0f;
    }
    __syncthreads();

    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 lg = lane >> 2;
    u32 lt = lane & 3u;
    u32 m_row = tid >> 3;
    u32 k_grp = tid & 7u;
    u32 n_blocks = k >> 5;
    const u8* w_base = (const u8*)(base_ptr + blob_offset_bytes);
    bool x_al = ((((u64)x | (u64)(k * 4u)) & 15ull) == 0ull);
    const float* x_m = (m_row < tile_len) ? (x + (u64)s_tok[m_row] * (u64)k) : x;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 r_w0 = n_base + warp_id * 16u + lg;
    u32 r_w1 = r_w0 + 8u;
    const u8* w_row0 = (r_w0 < n) ? (w_base + (u64)r_w0 * (u64)n_blocks * 17ull) : 0;
    const u8* w_row1 = (r_w1 < n) ? (w_base + (u64)r_w1 * (u64)n_blocks * 17ull) : 0;

    for (u32 blk = 0u; blk < n_blocks; ++blk) {
        u32 a_lo = 0u;
        u32 a_hi = 0u;
        if (m_row < tile_len) {
            u64 k_off = (u64)blk * 32ull + (u64)k_grp * 4ull;
            float4 xv;
            if (x_al) {
                xv = __ldg((const float4*)(x_m + k_off));
            } else {
                const float* xp = x_m + k_off;
                xv = make_float4(__ldg(xp), __ldg(xp + 1u), __ldg(xp + 2u), __ldg(xp + 3u));
            }
            asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(a_lo) : "f"(xv.y), "f"(xv.x));
            asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(a_hi) : "f"(xv.w), "f"(xv.z));
        }
        *(u32*)(&s_a[m_row][k_grp * 4u]) = a_lo;
        *(u32*)(&s_a[m_row][k_grp * 4u + 2u]) = a_hi;
        __syncthreads();

        u32 a0_0 = *(const u32*)(&s_a[lg][lt * 2u]);
        u32 a0_1 = *(const u32*)(&s_a[lg + 8u][lt * 2u]);
        u32 a0_2 = *(const u32*)(&s_a[lg][lt * 2u + 8u]);
        u32 a0_3 = *(const u32*)(&s_a[lg + 8u][lt * 2u + 8u]);
        u32 a1_0 = *(const u32*)(&s_a[lg][16u + lt * 2u]);
        u32 a1_1 = *(const u32*)(&s_a[lg + 8u][16u + lt * 2u]);
        u32 a1_2 = *(const u32*)(&s_a[lg][16u + lt * 2u + 8u]);
        u32 a1_3 = *(const u32*)(&s_a[lg + 8u][16u + lt * 2u + 8u]);

        {
            float sc_f = 0.0f;
            u32 p = 0u;
            if (w_row0 != 0) {
                const u8* bp = w_row0 + (u64)blk * 17ull;
                sc_f = e8m0_to_f32(__ldg(bp));
                p = (u32)__ldg(bp + 1u + 2u * lt)
                    | ((u32)__ldg(bp + 2u + 2u * lt) << 8)
                    | ((u32)__ldg(bp + 9u + 2u * lt) << 16)
                    | ((u32)__ldg(bp + 10u + 2u * lt) << 24);
            }
            u32 b0_0, b0_1, b1_0, b1_1;
            e2m1x4_lo_to_h2x2(p, b0_0, b0_1);
            e2m1x4_lo_to_h2x2(p >> 4, b1_0, b1_1);
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a0_0), "r"(a0_1), "r"(a0_2), "r"(a0_3), "r"(b0_0), "r"(b0_1)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a1_0), "r"(a1_1), "r"(a1_2), "r"(a1_3), "r"(b1_0), "r"(b1_1)
            );
            float sc0 = __shfl_sync(0xffffffffu, sc_f, (int)(lt << 3));
            float sc1 = __shfl_sync(0xffffffffu, sc_f, (int)((lt << 3) + 4u));
            acc0[0] = fmaf(t0, sc0, acc0[0]);
            acc0[1] = fmaf(t1, sc1, acc0[1]);
            acc0[2] = fmaf(t2, sc0, acc0[2]);
            acc0[3] = fmaf(t3, sc1, acc0[3]);
        }

        {
            float sc_f = 0.0f;
            u32 p = 0u;
            if (w_row1 != 0) {
                const u8* bp = w_row1 + (u64)blk * 17ull;
                sc_f = e8m0_to_f32(__ldg(bp));
                p = (u32)__ldg(bp + 1u + 2u * lt)
                    | ((u32)__ldg(bp + 2u + 2u * lt) << 8)
                    | ((u32)__ldg(bp + 9u + 2u * lt) << 16)
                    | ((u32)__ldg(bp + 10u + 2u * lt) << 24);
            }
            u32 b0_0, b0_1, b1_0, b1_1;
            e2m1x4_lo_to_h2x2(p, b0_0, b0_1);
            e2m1x4_lo_to_h2x2(p >> 4, b1_0, b1_1);
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a0_0), "r"(a0_1), "r"(a0_2), "r"(a0_3), "r"(b0_0), "r"(b0_1)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                : "r"(a1_0), "r"(a1_1), "r"(a1_2), "r"(a1_3), "r"(b1_0), "r"(b1_1)
            );
            float sc0 = __shfl_sync(0xffffffffu, sc_f, (int)(lt << 3));
            float sc1 = __shfl_sync(0xffffffffu, sc_f, (int)((lt << 3) + 4u));
            acc1[0] = fmaf(t0, sc0, acc1[0]);
            acc1[1] = fmaf(t1, sc1, acc1[1]);
            acc1[2] = fmaf(t2, sc0, acc1[2]);
            acc1[3] = fmaf(t3, sc1, acc1[3]);
        }
        __syncthreads();
    }

    u32 col0 = n_base + warp_id * 16u + 2u * lt;
    u32 col1 = col0 + 8u;
    if (lg < tile_len) {
        u32 ti = s_tid[lg];
        float wt = s_wt[lg];
        u64 y_row = (u64)ti * (u64)n;
        if (col0 < n) {
            float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(acc0[0], relu2_clamp) : acc0[0];
            y[y_row + col0] = v * wt;
        }
        if (col0 + 1u < n) {
            float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(acc0[1], relu2_clamp) : acc0[1];
            y[y_row + col0 + 1u] = v * wt;
        }
        if (col1 < n) {
            float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(acc1[0], relu2_clamp) : acc1[0];
            y[y_row + col1] = v * wt;
        }
        if (col1 + 1u < n) {
            float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(acc1[1], relu2_clamp) : acc1[1];
            y[y_row + col1 + 1u] = v * wt;
        }
    }
    if (lg + 8u < tile_len) {
        u32 ti = s_tid[lg + 8u];
        float wt = s_wt[lg + 8u];
        u64 y_row = (u64)ti * (u64)n;
        if (col0 < n) {
            float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(acc0[2], relu2_clamp) : acc0[2];
            y[y_row + col0] = v * wt;
        }
        if (col0 + 1u < n) {
            float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(acc0[3], relu2_clamp) : acc0[3];
            y[y_row + col0 + 1u] = v * wt;
        }
        if (col1 < n) {
            float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(acc1[2], relu2_clamp) : acc1[2];
            y[y_row + col1] = v * wt;
        }
        if (col1 + 1u < n) {
            float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(acc1[3], relu2_clamp) : acc1[3];
            y[y_row + col1 + 1u] = v * wt;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 4) void mxfp4_moe_grouped_gemv_general(
    const float* __restrict__ x,
    const u64* __restrict__ expert_table,
    const u32* __restrict__ task_expert_ids,
    const u32* __restrict__ task_token_ids,
    const float* __restrict__ task_weights,
    float* __restrict__ y,
    u64 blob_offset_bytes,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 task_idx = blockIdx.y;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (task_idx >= num_tasks || row >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 eid = task_expert_ids[task_idx];
    u64 base_ptr = (eid < num_experts) ? expert_table[eid] : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing && lane == 0u) {
            y[(u64)task_idx * (u64)n + row] = 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 n_blocks = k >> 5;
    const u8* w_row = (const u8*)(base_ptr + blob_offset_bytes) + (u64)row * (u64)n_blocks * 17ull;
    u32 tok_id = task_token_ids ? task_token_ids[task_idx] : task_idx;
    float weight = task_weights ? task_weights[task_idx] : 1.0f;
    const float* x_row = x + (u64)tok_id * (u64)k;

    float acc = 0.0f;
    u32 blk = 0u;
    bool w_al = (((u64)w_row & 3ull) == 0ull);
    bool x_al = (((u64)x_row & 15ull) == 0ull);

    if (w_al && x_al && n_blocks >= 8u) {
        u32 b = lane >> 2;
        u32 sub = lane & 3u;
        u32 sc_byte = 17u * b;
        u32 sc_widx = sc_byte >> 2;
        u32 sc_sh = (sc_byte & 3u) << 3;
        u32 d_off = sc_byte + 1u + (sub << 2);
        u32 w_lo_idx = d_off >> 2;
        u32 w_hi_idx = w_lo_idx + 1u;
        u32 bit_sh = (d_off & 3u) << 3;
        u32 x_lane_off = (b << 5) + (sub << 2);

        for (; blk + 8u <= n_blocks; blk += 8u) {
            const u8* src8 = w_row + (u64)blk * 17ull;
            u32 raw0 = __ldg((const u32*)(src8 + (lane << 2)));
            u32 raw1 = (lane < 2u) ? __ldg((const u32*)(src8 + 128u + (lane << 2))) : 0u;
            u32 sc_w = __shfl_sync(0xffffffffu, raw0, sc_widx);
            float scale = e8m0_to_f32((sc_w >> sc_sh) & 0xffu);
            u32 lo0 = __shfl_sync(0xffffffffu, raw0, w_lo_idx & 31u);
            u32 lo1 = __shfl_sync(0xffffffffu, raw1, w_lo_idx & 1u);
            u32 lo = (w_lo_idx < 32u) ? lo0 : lo1;
            u32 hi = __shfl_sync(0xffffffffu, raw0, w_hi_idx & 31u);
            u32 packed = (bit_sh == 0u) ? lo : __funnelshift_r(lo, hi, bit_sh);

            float w0, w1, w2, w3, w4, w5, w6, w7;
            e2m1x4_lo_to_f32x4(packed, w0, w1, w2, w3);
            e2m1x4_lo_to_f32x4(packed >> 4, w4, w5, w6, w7);

            u64 xb = (u64)blk * 32ull + (u64)x_lane_off;
            float4 xl = __ldg((const float4*)(x_row + xb));
            float4 xh = __ldg((const float4*)(x_row + xb + 16ull));

            float dot = w0 * xl.x;
            dot = fmaf(w1, xl.y, dot);
            dot = fmaf(w2, xl.z, dot);
            dot = fmaf(w3, xl.w, dot);
            dot = fmaf(w4, xh.x, dot);
            dot = fmaf(w5, xh.y, dot);
            dot = fmaf(w6, xh.z, dot);
            dot = fmaf(w7, xh.w, dot);
            acc = fmaf(dot, scale, acc);
        }
    }

    u32 byte_idx = 1u + (lane & 15u);
    bool hi_nib = (lane >= 16u);
    for (; blk < n_blocks; ++blk) {
        const u8* src = w_row + (u64)blk * 17ull;
        float scale = e8m0_to_f32(__ldg(src));
        u8 packed = __ldg(src + byte_idx);
        u32 nib = hi_nib ? ((u32)packed >> 4) : ((u32)packed & 0x0fu);
        acc += (e2m1_nib_to_f32(nib) * scale) * x_row[(u64)blk * 32ull + lane];
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (relu2_clamp > 0.0f) {
            acc = relu2_clamped_f(acc, relu2_clamp);
        }
        y[(u64)task_idx * (u64)n + row] = acc * weight;
    }
    pdl_launch_dependents(pdl);
}

#define MXFP4_UNPACK_8B_PREP(W_ROW, BLK, SC_WIDX, SC_SH, W_LO_IDX, W_HI_IDX, BIT_SH) \
    const u8* src8 = (W_ROW) + (u64)(BLK) * 17ull; \
    u32 raw0 = __ldg((const u32*)(src8 + (lane << 2))); \
    u32 raw1 = (lane < 2u) ? __ldg((const u32*)(src8 + 128u + (lane << 2))) : 0u; \
    u32 sc_w = __shfl_sync(0xffffffffu, raw0, (SC_WIDX)); \
    float scale = e8m0_to_f32((sc_w >> (SC_SH)) & 0xffu); \
    u32 lo0 = __shfl_sync(0xffffffffu, raw0, (W_LO_IDX) & 31u); \
    u32 lo1 = __shfl_sync(0xffffffffu, raw1, (W_LO_IDX) & 1u); \
    u32 lo = ((W_LO_IDX) < 32u) ? lo0 : lo1; \
    u32 hi = __shfl_sync(0xffffffffu, raw0, (W_HI_IDX) & 31u); \
    u32 packed = ((BIT_SH) == 0u) ? lo : __funnelshift_r(lo, hi, (BIT_SH)); \
    float w0, w1, w2, w3, w4, w5, w6, w7; \
    e2m1x4_lo_to_f32x4(packed, w0, w1, w2, w3); \
    e2m1x4_lo_to_f32x4(packed >> 4, w4, w5, w6, w7);

#define MXFP4_DOT8_ACC(XPTR, XB, ACC) do { \
    float4 xl = __ldg((const float4*)((XPTR) + (XB))); \
    float4 xh = __ldg((const float4*)((XPTR) + (XB) + 16ull)); \
    float d = w0 * xl.x; \
    d = fmaf(w1, xl.y, d); \
    d = fmaf(w2, xl.z, d); \
    d = fmaf(w3, xl.w, d); \
    d = fmaf(w4, xh.x, d); \
    d = fmaf(w5, xh.y, d); \
    d = fmaf(w6, xh.z, d); \
    d = fmaf(w7, xh.w, d); \
    (ACC) = fmaf(d, scale, (ACC)); \
} while (0)

extern "C" __global__ __launch_bounds__(128, 6) void mxfp4_moe_prefill_grouped_gemm_general(
    const float* __restrict__ x,
    const u64* __restrict__ expert_table,
    const u32* __restrict__ task_expert_ids,
    const u32* __restrict__ task_token_ids,
    const float* __restrict__ task_weights,
    const u32* __restrict__ group_expert_ids,
    const u32* __restrict__ group_offsets,
    const u32* __restrict__ sorted_task_ids,
    float* __restrict__ y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    u32 g = blockIdx.y;
    u32 m_tile = blockIdx.z;
    if (row >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 start;
    u32 end;
    u32 eid;
    if (group_offsets && group_expert_ids) {
        if (g >= num_groups) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = __ldg(group_offsets + g);
        end = __ldg(group_offsets + g + 1u);
        eid = __ldg(group_expert_ids + g);
    } else {
        if (g >= num_tasks || m_tile > 0u) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = g;
        end = g + 1u;
        eid = __ldg(task_expert_ids + g);
    }

    u32 tile_start = start + m_tile * 4u;
    if (tile_start >= end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tile_len = (end - tile_start < 4u) ? (end - tile_start) : 4u;

    u64 base_ptr = (eid < num_experts) ? __ldg(expert_table + eid) : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing && lane < tile_len) {
            u32 ti = sorted_task_ids ? __ldg(sorted_task_ids + tile_start + lane) : (tile_start + lane);
            y[(u64)ti * (u64)n + row] = 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 my_tid = (lane < tile_len)
        ? (sorted_task_ids ? __ldg(sorted_task_ids + tile_start + lane) : (tile_start + lane))
        : 0u;
    u32 my_tok = (lane < tile_len)
        ? (task_token_ids ? __ldg(task_token_ids + my_tid) : my_tid)
        : 0u;
    float my_wt = (lane < tile_len)
        ? (task_weights ? __ldg(task_weights + my_tid) : 1.0f)
        : 1.0f;

    u32 tok0 = __shfl_sync(0xffffffffu, my_tok, 0);
    u32 tok1 = __shfl_sync(0xffffffffu, my_tok, 1);
    u32 tok2 = __shfl_sync(0xffffffffu, my_tok, 2);
    u32 tok3 = __shfl_sync(0xffffffffu, my_tok, 3);

    u32 n_blocks = k >> 5;
    const u8* w_row = (const u8*)(base_ptr + blob_offset_bytes) + (u64)row * (u64)n_blocks * 17ull;
    bool w_al = (((u64)w_row & 3ull) == 0ull);
    bool x_al = ((((u64)x | (u64)(k * 4u)) & 15ull) == 0ull);

    const float* x0 = x + (u64)tok0 * (u64)k;
    const float* x1 = (tile_len > 1u) ? (x + (u64)tok1 * (u64)k) : x0;
    const float* x2 = (tile_len > 2u) ? (x + (u64)tok2 * (u64)k) : x0;
    const float* x3 = (tile_len > 3u) ? (x + (u64)tok3 * (u64)k) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    u32 blk = 0u;
    if (w_al && x_al && n_blocks >= 8u) {
        u32 b = lane >> 2;
        u32 sub = lane & 3u;
        u32 sc_byte = 17u * b;
        u32 sc_widx = sc_byte >> 2;
        u32 sc_sh = (sc_byte & 3u) << 3;
        u32 d_off = sc_byte + 1u + (sub << 2);
        u32 w_lo_idx = d_off >> 2;
        u32 w_hi_idx = w_lo_idx + 1u;
        u32 bit_sh = (d_off & 3u) << 3;
        u32 x_lane_off = (b << 5) + (sub << 2);

        if (tile_len == 1u) {
            for (; blk + 8u <= n_blocks; blk += 8u) {
                MXFP4_UNPACK_8B_PREP(w_row, blk, sc_widx, sc_sh, w_lo_idx, w_hi_idx, bit_sh)
                u64 xb = (u64)blk * 32ull + (u64)x_lane_off;
                MXFP4_DOT8_ACC(x0, xb, a0);
            }
        } else if (tile_len == 2u) {
            for (; blk + 8u <= n_blocks; blk += 8u) {
                MXFP4_UNPACK_8B_PREP(w_row, blk, sc_widx, sc_sh, w_lo_idx, w_hi_idx, bit_sh)
                u64 xb = (u64)blk * 32ull + (u64)x_lane_off;
                MXFP4_DOT8_ACC(x0, xb, a0);
                MXFP4_DOT8_ACC(x1, xb, a1);
            }
        } else if (tile_len == 3u) {
            for (; blk + 8u <= n_blocks; blk += 8u) {
                MXFP4_UNPACK_8B_PREP(w_row, blk, sc_widx, sc_sh, w_lo_idx, w_hi_idx, bit_sh)
                u64 xb = (u64)blk * 32ull + (u64)x_lane_off;
                MXFP4_DOT8_ACC(x0, xb, a0);
                MXFP4_DOT8_ACC(x1, xb, a1);
                MXFP4_DOT8_ACC(x2, xb, a2);
            }
        } else {
            for (; blk + 8u <= n_blocks; blk += 8u) {
                MXFP4_UNPACK_8B_PREP(w_row, blk, sc_widx, sc_sh, w_lo_idx, w_hi_idx, bit_sh)
                u64 xb = (u64)blk * 32ull + (u64)x_lane_off;
                MXFP4_DOT8_ACC(x0, xb, a0);
                MXFP4_DOT8_ACC(x1, xb, a1);
                MXFP4_DOT8_ACC(x2, xb, a2);
                MXFP4_DOT8_ACC(x3, xb, a3);
            }
        }
    }

    u32 byte_idx = 1u + (lane & 15u);
    bool hi_nib = (lane >= 16u);
    for (; blk < n_blocks; ++blk) {
        const u8* src = w_row + (u64)blk * 17ull;
        float scale = e8m0_to_f32(__ldg(src));
        u8 packed = __ldg(src + byte_idx);
        u32 nib = hi_nib ? ((u32)packed >> 4) : ((u32)packed & 0x0fu);
        float wv = e2m1_nib_to_f32(nib) * scale;
        u32 k_off = blk * 32u + lane;
        a0 += wv * __ldg(x0 + k_off);
        if (tile_len > 1u) a1 += wv * __ldg(x1 + k_off);
        if (tile_len > 2u) a2 += wv * __ldg(x2 + k_off);
        if (tile_len > 3u) a3 += wv * __ldg(x3 + k_off);
    }

    a0 = warp_reduce_sum(a0);
    if (tile_len > 1u) a1 = warp_reduce_sum(a1);
    if (tile_len > 2u) a2 = warp_reduce_sum(a2);
    if (tile_len > 3u) a3 = warp_reduce_sum(a3);

    if (lane < tile_len) {
        float v = (lane == 0u) ? a0 : ((lane == 1u) ? a1 : ((lane == 2u) ? a2 : a3));
        if (relu2_clamp > 0.0f) {
            v = relu2_clamped_f(v, relu2_clamp);
        }
        y[(u64)my_tid * (u64)n + row] = v * my_wt;
    }
    pdl_launch_dependents(pdl);
}

#undef MXFP4_UNPACK_8B_PREP
#undef MXFP4_DOT8_ACC

__device__ __forceinline__ float f16_to_f32(u16 x) {
    return f16_to_f32_gen(x);
}

__device__ __forceinline__ u32 f32x2_to_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float ue8m0_to_f32(u8 u) {
    return e8m0_to_f32(u);
}

__device__ __forceinline__ uint4 ld_nc_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ u32 mx_e4m3x2_half2(u32 w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((u16)(w & 0xffffu)));
    return h2;
#else
    float f0 = fp8_e4m3_to_f32((u8)(w & 0xffu));
    float f1 = fp8_e4m3_to_f32((u8)((w >> 8) & 0xffu));
    return f32x2_to_f16x2(f0, f1);
#endif
}

__device__ __forceinline__ void mx_s8x4_half2(u32 w, u32& lo, u32& hi) {
    u32 shifted = w ^ 0x80808080u;
    u32 p0 = __byte_perm(shifted, 0x6464u, 0x5140u);
    u32 p1 = __byte_perm(shifted, 0x6464u, 0x5342u);
    const u32 bias = 0x64806480u;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(lo) : "r"(p0), "r"(bias));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(hi) : "r"(p1), "r"(bias));
}

__device__ __forceinline__ void mx_mma_f16_k16(
    float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1, const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
#endif
}

__device__ __forceinline__ void mma_s8_16832(
    i32 (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

struct Q81Block {
    u32 ds;
    i8 qs[32];
};

static_assert(sizeof(Q81Block) == 36, "Q81Block size must be 36");

union VHeadLseUnion {
    struct {
        double s[8][168];
        float m[8][168];
        u32 _pad[64];
    } score;
    struct {
        double ap_s[8][128];
        float ex_m[8][128];
        float ex_s[8][128];
    } rescore;
};

static_assert(sizeof(VHeadLseUnion) == 16384, "VHeadLseUnion must be 16384 bytes");

struct VHeadScratch {
    u32 hist_pair[8][512];
    VHeadLseUnion lse;
    float thr[8];
    float col_max[8];
    float col_min[8];
    u64 exact_best_packed[8];
    float max_abs_err[8];
    float sum_sq_err[8];
    float col_x_hat_sq[8];
    float col_dx_sq[8];
    float col_xs_err_sq[8];
    float max_row_s_sq;
    u32 rescored_cnt[8];
    u32 uncertain_mask;
    u32 done_score;
    u32 done_rescore;
    double approx_sum[8];
    float approx_ref[8];
    u32 _pad[12];
};

static_assert(sizeof(VHeadScratch) == 33280, "VHeadScratch size must be 33280");
#ifndef offsetof
#define offsetof(t, m) __builtin_offsetof(t, m)
#endif
static_assert(offsetof(VHeadScratch, thr) == 32768, "VHeadScratch thr offset must be 32768");
static_assert(offsetof(VHeadScratch, rescored_cnt) == 33092, "VHeadScratch rescored_cnt offset must be 33092");
static_assert(offsetof(VHeadScratch, uncertain_mask) == 33124, "VHeadScratch uncertain_mask offset must be 33124");

__device__ __forceinline__ void atomic_max_f32_nonneg(float* addr, float val) {
    u32* uaddr = (u32*)addr;
    u32 uval = __float_as_uint(val);
    atomicMax(uaddr, uval);
}

__device__ __forceinline__ u32 f32_to_ordered_u32(float v) {
    u32 u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(u32 o) {
    u32 u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ void atomic_max_f32_ordered(u32* addr, float val) {
    atomicMax(addr, f32_to_ordered_u32(val));
}

__device__ __forceinline__ void atomic_min_f32_ordered(u32* addr, float val) {
    atomicMin(addr, f32_to_ordered_u32(val));
}

__device__ __forceinline__ void mx_head_proxy_pack_row_2bit(
    const u8* __restrict__ head_mxfp8,
    u32 row,
    u32 n_rows,
    u32 chunk,
    u32 n_chunks,
    u32 lane,
    u32& lv_packed,
    float& sc_f
) {
    if (row >= n_rows) {
        lv_packed = 0u;
        sc_f = 0.0f;
        return;
    }
    const u8* blk = head_mxfp8 + ((u64)row * (u64)n_chunks + (u64)chunk) * 132ull;
    u32 sub = lane >> 3;
    float d = ue8m0_to_f32(blk[sub]);
    u32 q4 = *(const u32*)(blk + 4u + lane * 4u);
    float w0, w1, w2, w3;
    fp8x2_to_f32x2((u16)(q4 & 0xffffu), w0, w1);
    fp8x2_to_f32x2((u16)(q4 >> 16), w2, w3);
    w0 *= d;
    w1 *= d;
    w2 *= d;
    w3 *= d;

    float amax = fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3)));
#pragma unroll
    for (i32 o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float am = fmaxf(amax, 1e-9f);
    float best_s = am * (1.0f / 1.5f);
    float best_e = __int_as_float(0x7f800000);
#pragma unroll
    for (i32 ti = 0; ti < 6; ++ti) {
        float s = am * (1.0f / 1.5f) * (1.0f - 0.1f * (float)ti);
        float sh = f16_to_f32(f32_to_f16(s));
        float inv_sh = (sh > 0.0f) ? (1.0f / sh) : 0.0f;
        float e = 0.0f;
        if (sh > 0.0f) {
            i32 q0 = (i32)floorf(w0 * inv_sh + 2.0f); q0 = q0 < 0 ? 0 : (q0 > 3 ? 3 : q0);
            i32 q1 = (i32)floorf(w1 * inv_sh + 2.0f); q1 = q1 < 0 ? 0 : (q1 > 3 ? 3 : q1);
            i32 q2 = (i32)floorf(w2 * inv_sh + 2.0f); q2 = q2 < 0 ? 0 : (q2 > 3 ? 3 : q2);
            i32 q3 = (i32)floorf(w3 * inv_sh + 2.0f); q3 = q3 < 0 ? 0 : (q3 > 3 ? 3 : q3);
            float r0 = ((float)q0 - 1.5f) * sh - w0;
            float r1 = ((float)q1 - 1.5f) * sh - w1;
            float r2 = ((float)q2 - 1.5f) * sh - w2;
            float r3 = ((float)q3 - 1.5f) * sh - w3;
            e = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
        } else {
            e = w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3;
        }
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    float sh = f16_to_f32(f32_to_f16(best_s));
    float inv_sh = (sh > 0.0f) ? (1.0f / sh) : 0.0f;
    i32 q0 = (sh > 0.0f) ? (i32)floorf(w0 * inv_sh + 2.0f) : 0; q0 = q0 < 0 ? 0 : (q0 > 3 ? 3 : q0);
    i32 q1 = (sh > 0.0f) ? (i32)floorf(w1 * inv_sh + 2.0f) : 0; q1 = q1 < 0 ? 0 : (q1 > 3 ? 3 : q1);
    i32 q2 = (sh > 0.0f) ? (i32)floorf(w2 * inv_sh + 2.0f) : 0; q2 = q2 < 0 ? 0 : (q2 > 3 ? 3 : q2);
    i32 q3 = (sh > 0.0f) ? (i32)floorf(w3 * inv_sh + 2.0f) : 0; q3 = q3 < 0 ? 0 : (q3 > 3 ? 3 : q3);
    float ww = w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3;
    float wr = w0 * (((float)q0 - 1.5f) * sh)
             + w1 * (((float)q1 - 1.5f) * sh)
             + w2 * (((float)q2 - 1.5f) * sh)
             + w3 * (((float)q3 - 1.5f) * sh);
#pragma unroll
    for (i32 o = 4; o > 0; o >>= 1) {
        ww += __shfl_xor_sync(0xffffffffu, ww, o);
        wr += __shfl_xor_sync(0xffffffffu, wr, o);
    }
    sc_f = (amax > 0.0f && sh > 0.0f) ? ((wr > 0.0f) ? (sh * sqrtf(ww / wr)) : sh) : 0.0f;
    sc_f = fminf(sc_f, 65504.0f);
    float s_chk = f16_to_f32(f32_to_f16(sc_f));
    float dr0 = w0 - ((float)q0 - 1.5f) * s_chk;
    float dr1 = w1 - ((float)q1 - 1.5f) * s_chk;
    float dr2 = w2 - ((float)q2 - 1.5f) * s_chk;
    float dr3 = w3 - ((float)q3 - 1.5f) * s_chk;
    float err_sq = dr0 * dr0 + dr1 * dr1 + dr2 * dr2 + dr3 * dr3;
#pragma unroll
    for (i32 o = 4; o > 0; o >>= 1) {
        err_sq += __shfl_xor_sync(0xffffffffu, err_sq, o);
    }
    if (amax > 0.0f && !(err_sq <= 12.0f * s_chk * s_chk && ww <= 96.0f * s_chk * s_chk)) {
        float req = fmaxf(amax * (1.0f / 2.5f), fmaxf(sqrtf(ww * (1.0f / 95.0f)), 6.0e-8f));
        sc_f = fminf(req, 65504.0f);
        float s_fix = f16_to_f32(f32_to_f16(sc_f));
        if (s_fix < req && sc_f < 65504.0f) {
            sc_f = fminf(req * 1.01f + 6.0e-8f, 65504.0f);
            s_fix = f16_to_f32(f32_to_f16(sc_f));
        }
        float inv_fix = (s_fix > 0.0f) ? (1.0f / s_fix) : 0.0f;
        q0 = (s_fix > 0.0f) ? (i32)floorf(w0 * inv_fix + 2.0f) : 0; q0 = q0 < 0 ? 0 : (q0 > 3 ? 3 : q0);
        q1 = (s_fix > 0.0f) ? (i32)floorf(w1 * inv_fix + 2.0f) : 0; q1 = q1 < 0 ? 0 : (q1 > 3 ? 3 : q1);
        q2 = (s_fix > 0.0f) ? (i32)floorf(w2 * inv_fix + 2.0f) : 0; q2 = q2 < 0 ? 0 : (q2 > 3 ? 3 : q2);
        q3 = (s_fix > 0.0f) ? (i32)floorf(w3 * inv_fix + 2.0f) : 0; q3 = q3 < 0 ? 0 : (q3 > 3 ? 3 : q3);
    }
    lv_packed = (u32)q0 | ((u32)q1 << 8) | ((u32)q2 << 16) | ((u32)q3 << 24);
}

__device__ __forceinline__ void mx_head_proxy_emit_tile_2bit(
    uint4* __restrict__ wq_out,
    uint4* __restrict__ sc_out,
    u64 tc_idx,
    u32 g,
    u32 lane,
    u32 lv0,
    u32 lv1,
    float sc0,
    float sc1
) {
    u32 v = lv0 | (lv1 << 2);
    u32 wp = v | (__shfl_xor_sync(0xffffffffu, v, 4) << 4);
    u32 t = lane & 3u;
    u32 w0 = wp;
    u32 w1 = __shfl_sync(0xffffffffu, wp, 8 + (i32)t);
    u32 w2 = __shfl_sync(0xffffffffu, wp, 16 + (i32)t);
    u32 w3 = __shfl_sync(0xffffffffu, wp, 24 + (i32)t);

    u32 sc_u32 = f32x2_to_f16x2(sc0, sc1);
    u32 s0 = sc_u32;
    u32 s1 = __shfl_sync(0xffffffffu, sc_u32, 8);
    u32 s2 = __shfl_sync(0xffffffffu, sc_u32, 16);
    u32 s3 = __shfl_sync(0xffffffffu, sc_u32, 24);

    if (lane < 4u) {
        wq_out[tc_idx * 32ull + (u64)(g * 4u + lane)] = make_uint4(w0, w1, w2, w3);
    }
    if (lane == 0u) {
        sc_out[tc_idx * 8ull + (u64)g] = make_uint4(s0, s1, s2, s3);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_head_proxy_pack(
    const u8* __restrict__ head_mxfp8,
    uint4* __restrict__ wq_out,
    uint4* __restrict__ sc_out,
    u32 n_rows,
    u32 n_chunks,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 chunk = blockIdx.x;
    u32 tile = blockIdx.y;
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 g = warp;
    u32 row0 = tile * 16u + g;
    u32 row1 = row0 + 8u;

    u32 lv0, lv1;
    float sc0, sc1;
    mx_head_proxy_pack_row_2bit(head_mxfp8, row0, n_rows, chunk, n_chunks, lane, lv0, sc0);
    mx_head_proxy_pack_row_2bit(head_mxfp8, row1, n_rows, chunk, n_chunks, lane, lv1, sc1);

    u64 tc_idx = (u64)tile * (u64)n_chunks + (u64)chunk;
    mx_head_proxy_emit_tile_2bit(wq_out, sc_out, tc_idx, g, lane, lv0, lv1, sc0, sc1);
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_head_proxy_pack_subset(
    const u8* __restrict__ head_mxfp8,
    const u32* __restrict__ vocab_ids,
    uint4* __restrict__ wq_out,
    uint4* __restrict__ sc_out,
    u32 row_offset,
    u32 row_count,
    u32 total_rows,
    u32 full_vocab,
    u32 n_chunks,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 chunk = blockIdx.x;
    u32 n_sub_tiles = (row_count + 15u) >> 4;
    u32 tile = (row_offset >> 4) + blockIdx.y;
    u32 n_total_tiles = (total_rows + 15u) >> 4;
    if (chunk >= n_chunks || blockIdx.y >= n_sub_tiles || tile >= n_total_tiles) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 g = warp;
    u32 sub_row0 = tile * 16u + g;
    u32 sub_row1 = sub_row0 + 8u;
    u32 orig_row0 = (sub_row0 < total_rows) ? __ldg(vocab_ids + sub_row0) : 0xffffffffu;
    u32 orig_row1 = (sub_row1 < total_rows) ? __ldg(vocab_ids + sub_row1) : 0xffffffffu;

    u32 lv0, lv1;
    float sc0, sc1;
    mx_head_proxy_pack_row_2bit(head_mxfp8, orig_row0, full_vocab, chunk, n_chunks, lane, lv0, sc0);
    mx_head_proxy_pack_row_2bit(head_mxfp8, orig_row1, full_vocab, chunk, n_chunks, lane, lv1, sc1);

    u64 tc_idx = (u64)tile * (u64)n_chunks + (u64)chunk;
    mx_head_proxy_emit_tile_2bit(wq_out, sc_out, tc_idx, g, lane, lv0, lv1, sc0, sc1);
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mx_quantize_x_q8_1_and_reset(
    const float* __restrict__ x,
    Q81Block* __restrict__ out_q,
    VHeadScratch* __restrict__ vs,
    u32 m,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 col = blockIdx.y;
    u32 n_blks = k >> 5;
    u32 tid = threadIdx.x;

    if (vs && blockIdx.x == 0u && col == 0u) {
        for (u32 i = tid; i < 8u * 512u; i += blockDim.x) {
            ((u32*)vs->hist_pair)[i] = 0u;
        }
        if (tid < 8u) {
            vs->thr[tid] = __int_as_float(0xff800000);
            *(u32*)(&vs->col_max[tid]) = f32_to_ordered_u32(__int_as_float(0xff800000));
            *(u32*)(&vs->col_min[tid]) = f32_to_ordered_u32(__int_as_float(0x7f800000));
            vs->exact_best_packed[tid] = ((u64)f32_to_ordered_u32(__int_as_float(0xff800000)) << 32);
            vs->max_abs_err[tid] = 0.0f;
            vs->sum_sq_err[tid] = 0.0f;
            vs->col_x_hat_sq[tid] = 0.0f;
            vs->col_dx_sq[tid] = 0.0f;
            vs->col_xs_err_sq[tid] = 0.0f;
            vs->rescored_cnt[tid] = 0u;
            vs->approx_sum[tid] = 0.0;
            vs->approx_ref[tid] = __int_as_float(0xff800000);
        }
        if (tid == 0u) {
            vs->max_row_s_sq = 0.0f;
            vs->uncertain_mask = 0u;
            vs->done_score = 0u;
            vs->done_rescore = 0u;
        }
    }

    u32 blk = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    u32 lane = tid & 31u;
    if (col < m && blk < n_blks) {
        float v = x[(u64)col * (u64)k + (u64)blk * 32ull + (u64)lane];
        float amax = fabsf(v);
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax * (1.0f / 127.0f);
        float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        i32 qi = __float2int_rn(v * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        i32 qsum = qi;
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        Q81Block* dst = out_q + (u64)col * (u64)n_blks + (u64)blk;
        dst->qs[lane] = (i8)qi;
        if (lane == 0u) {
            dst->ds = f32x2_to_f16x2(d, d * (float)qsum);
        }
    }
    pdl_launch_dependents(pdl);
}

template <int WARPS, int MAX_CH>
__device__ __forceinline__ void mx_screen_p0_impl(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8,
    const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals,
    u32* __restrict__ cand_ids,
    float2* __restrict__ cta_lse,
    u32 n_rows,
    u32 full_vocab,
    u32 n_chunks,
    u32 m,
    u32 pdl
) {
    constexpr i32 THREADS = WARPS * 32;
    constexpr i32 TOPK = 4;
    pdl_wait(pdl);

    u32 n_blks = n_chunks * 4u;
    extern __shared__ __align__(16) u8 smem_raw[];
    float4* xf = (float4*)smem_raw;
    float* red = (float*)(xf + n_blks * 4u);
    float* top_v = red + WARPS * 16 * 9;
    u32* top_i = (u32*)(top_v + 8 * TOPK);

    i32 tid = (i32)threadIdx.x;
    i32 warp = tid >> 5;
    i32 lane = tid & 31;
    i32 g = lane >> 2;
    i32 t = lane & 3;
    u32 n_tiles = (n_rows + 15u) >> 4;

    for (u32 idx = (u32)tid; idx < n_blks * 4u; idx += (u32)THREADS) {
        u32 blk = idx >> 2;
        u32 pair = idx & 3u;
        u32 c0 = pair * 2u;
        u32 c1 = c0 + 1u;
        float d0 = 0.0f, d1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
        if (c0 < m) {
            u32 ds = x_q8[(u64)c0 * (u64)n_blks + (u64)blk].ds;
            d0 = f16_to_f32((u16)(ds & 0xffffu));
            xs0 = -1.5f * f16_to_f32((u16)(ds >> 16));
        }
        if (c1 < m) {
            u32 ds = x_q8[(u64)c1 * (u64)n_blks + (u64)blk].ds;
            d1 = f16_to_f32((u16)(ds & 0xffffu));
            xs1 = -1.5f * f16_to_f32((u16)(ds >> 16));
        }
        xf[idx] = make_float4(d0, d1, xs0, xs1);
    }

    if (tid < 8 * TOPK) {
        top_v[tid] = __int_as_float(0xff800000);
        top_i[tid] = 0u;
    }
    __syncthreads();

    u32 bf0[MAX_CH * 4];
    u32 bf1[MAX_CH * 4];
    i32 my_chunks = 0;
    for (u32 c = (u32)warp; c < n_chunks && my_chunks < MAX_CH; c += (u32)WARPS, ++my_chunks) {
#pragma unroll
        for (i32 k = 0; k < 4; ++k) {
            u32 blk = c * 4u + (u32)k;
            if ((u32)g < m) {
                const i32* q = (const i32*)x_q8[(u64)g * (u64)n_blks + (u64)blk].qs;
                bf0[my_chunks * 4 + k] = (u32)__ldg(q + t);
                bf1[my_chunks * 4 + k] = (u32)__ldg(q + 4 + t);
            } else {
                bf0[my_chunks * 4 + k] = 0u;
                bf1[my_chunks * 4 + k] = 0u;
            }
        }
    }

    u32 tile = blockIdx.x;
    uint4 cw[MAX_CH];
    uint4 cs[MAX_CH];
    if (tile < n_tiles) {
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
            cw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
            cs[ci] = ld_nc_u4(sc + tc * 8ull + (u64)g);
        }
    }

    i32 orow = tid & 15;
    i32 ocol = tid >> 4;
    float min_top = __int_as_float(0xff800000);
    float lse_m = __int_as_float(0xff800000);
    float lse_s = 0.0f;

    for (; tile < n_tiles; tile += gridDim.x) {
        u32 nt = tile + gridDim.x;
        uint4 nw[MAX_CH];
        uint4 ns[MAX_CH];
        if (nt < n_tiles) {
            for (i32 ci = 0; ci < my_chunks; ++ci) {
                u32 c = (u32)warp + (u32)ci * (u32)WARPS;
                u64 tc = (u64)nt * (u64)n_chunks + (u64)c;
                nw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                ns[ci] = ld_nc_u4(sc + tc * 8ull + (u64)g);
            }
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u32 ww[4] = {cw[ci].x, cw[ci].y, cw[ci].z, cw[ci].w};
            u32 ss[4] = {cs[ci].x, cs[ci].y, cs[ci].z, cs[ci].w};
#pragma unroll
            for (i32 k = 0; k < 4; ++k) {
                u32 a[4] = {
                    ww[k] & 0x03030303u,
                    (ww[k] >> 2) & 0x03030303u,
                    (ww[k] >> 4) & 0x03030303u,
                    (ww[k] >> 6) & 0x03030303u
                };
                i32 cc[4];
                mma_s8_16832(cc, a, bf0[ci * 4 + k], bf1[ci * 4 + k]);
                u32 blk = c * 4u + (u32)k;
                float4 f = xf[blk * 4u + (u32)t];
                float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                float s1 = f16_to_f32((u16)(ss[k] >> 16));
                acc[0] = fmaf(s0, fmaf(f.x, (float)cc[0], f.z), acc[0]);
                acc[1] = fmaf(s0, fmaf(f.y, (float)cc[1], f.w), acc[1]);
                acc[2] = fmaf(s1, fmaf(f.x, (float)cc[2], f.z), acc[2]);
                acc[3] = fmaf(s1, fmaf(f.y, (float)cc[3], f.w), acc[3]);
            }
        }

        if (n_chunks > (u32)(WARPS * MAX_CH)) {
            for (u32 c = (u32)warp + (u32)(WARPS * MAX_CH); c < n_chunks; c += (u32)WARPS) {
                u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
                uint4 wqv = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                uint4 scv = ld_nc_u4(sc + tc * 8ull + (u64)g);
                u32 ww[4] = {wqv.x, wqv.y, wqv.z, wqv.w};
                u32 ss[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
                for (i32 k = 0; k < 4; ++k) {
                    u32 blk = c * 4u + (u32)k;
                    u32 b0 = 0u;
                    u32 b1 = 0u;
                    if ((u32)g < m) {
                        const i32* q = (const i32*)x_q8[(u64)g * (u64)n_blks + (u64)blk].qs;
                        b0 = (u32)__ldg(q + t);
                        b1 = (u32)__ldg(q + 4 + t);
                    }
                    u32 a[4] = {
                        ww[k] & 0x03030303u,
                        (ww[k] >> 2) & 0x03030303u,
                        (ww[k] >> 4) & 0x03030303u,
                        (ww[k] >> 6) & 0x03030303u
                    };
                    i32 cc[4];
                    mma_s8_16832(cc, a, b0, b1);
                    float4 f = xf[blk * 4u + (u32)t];
                    float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                    float s1 = f16_to_f32((u16)(ss[k] >> 16));
                    acc[0] = fmaf(s0, fmaf(f.x, (float)cc[0], f.z), acc[0]);
                    acc[1] = fmaf(s0, fmaf(f.y, (float)cc[1], f.w), acc[1]);
                    acc[2] = fmaf(s1, fmaf(f.x, (float)cc[2], f.z), acc[2]);
                    acc[3] = fmaf(s1, fmaf(f.y, (float)cc[3], f.w), acc[3]);
                }
            }
        }

        red[(warp * 16 + g) * 9 + 2 * t] = acc[0];
        red[(warp * 16 + g) * 9 + 2 * t + 1] = acc[1];
        red[(warp * 16 + g + 8) * 9 + 2 * t] = acc[2];
        red[(warp * 16 + g + 8) * 9 + 2 * t + 1] = acc[3];
        __syncthreads();

        if (ocol < (i32)m) {
            u32 hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
            i32 hbase = lane & 16;
            u32 row_id = tile * 16u + (u32)orow;
            bool row_valid = (row_id < n_rows);
            if (row_valid && vocab_ids != nullptr) {
                row_valid = (__ldg(vocab_ids + row_id) < full_vocab);
            }
            float v = __int_as_float(0xff800000);
            if (row_valid) {
                v = red[orow * 9 + ocol];
#pragma unroll
                for (i32 w = 1; w < WARPS; ++w) v += red[(w * 16 + orow) * 9 + ocol];
            }
            float tmax = v;
#pragma unroll
            for (i32 o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, o));
            if (cta_lse) {
                float te = row_valid ? __expf(v - tmax) : 0.0f;
#pragma unroll
                for (i32 o = 8; o > 0; o >>= 1) te += __shfl_xor_sync(hmask, te, o);
                if (orow == 0 && tmax > __int_as_float(0xff800000)) {
                    if (tmax > lse_m) {
                        lse_s = (lse_s > 0.0f ? lse_s * __expf(lse_m - tmax) : 0.0f) + te;
                        lse_m = tmax;
                    } else {
                        lse_s += te * __expf(tmax - lse_m);
                    }
                }
            }
            if (tmax > min_top) {
                for (i32 rep = 0; rep < 2; ++rep) {
                    float bv = v;
                    u32 bi = row_id;
#pragma unroll
                    for (i32 o = 8; o > 0; o >>= 1) {
                        float ov = __shfl_xor_sync(hmask, bv, o);
                        u32 oi = __shfl_xor_sync(hmask, bi, o);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (orow == 0 && bv > top_v[ocol * TOPK + TOPK - 1]) {
                        i32 pos = TOPK - 1;
                        while (pos > 0 && bv > top_v[ocol * TOPK + pos - 1]) {
                            top_v[ocol * TOPK + pos] = top_v[ocol * TOPK + pos - 1];
                            top_i[ocol * TOPK + pos] = top_i[ocol * TOPK + pos - 1];
                            --pos;
                        }
                        top_v[ocol * TOPK + pos] = bv;
                        top_i[ocol * TOPK + pos] = bi;
                    }
                    if (row_id == bi) v = __int_as_float(0xff800000);
                }
                float new_min = (orow == 0) ? top_v[ocol * TOPK + TOPK - 1] : 0.0f;
                min_top = __shfl_sync(hmask, new_min, hbase);
            }
        }
        __syncthreads();

        for (i32 ci = 0; ci < my_chunks; ++ci) {
            cw[ci] = nw[ci];
            cs[ci] = ns[ci];
        }
    }

    if (tid < (i32)m * TOPK) {
        u32 col = (u32)(tid / TOPK);
        u32 k = (u32)(tid % TOPK);
        u64 off = (u64)col * (u64)gridDim.x * (u64)TOPK + (u64)blockIdx.x * (u64)TOPK + (u64)k;
        cand_vals[off] = top_v[col * TOPK + k];
        cand_ids[off] = top_i[col * TOPK + k];
    }
    if (cta_lse && ocol < (i32)m && orow == 0) {
        cta_lse[(u64)ocol * (u64)gridDim.x + (u64)blockIdx.x] = make_float2(lse_m, lse_s);
    }
    pdl_launch_dependents(pdl);
}

template <int WARPS, int MAX_CH>
__device__ __forceinline__ void mx_screen_p0_m1_impl(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8,
    const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals,
    u32* __restrict__ cand_ids,
    float2* __restrict__ cta_lse,
    u32 n_rows,
    u32 full_vocab,
    u32 n_chunks,
    u32 pdl
) {
    constexpr i32 THREADS = WARPS * 32;
    constexpr i32 TOPK = 4;
    pdl_wait(pdl);

    u32 n_blks = n_chunks * 4u;
    extern __shared__ __align__(16) u8 smem_raw[];
    float* xf_d = (float*)smem_raw;
    float* xf_s = xf_d + n_blks;
    float* red = xf_s + n_blks;
    float* top_v = red + 2 * WARPS * 16;
    u32* top_i = (u32*)(top_v + TOPK);

    i32 tid = (i32)threadIdx.x;
    i32 warp = tid >> 5;
    i32 lane = tid & 31;
    i32 g = lane >> 2;
    i32 t = lane & 3;
    u32 n_tiles = (n_rows + 15u) >> 4;

    for (u32 blk = (u32)tid; blk < n_blks; blk += (u32)THREADS) {
        u32 ds = x_q8[blk].ds;
        xf_d[blk] = f16_to_f32((u16)(ds & 0xffffu));
        xf_s[blk] = -1.5f * f16_to_f32((u16)(ds >> 16));
    }
    if (tid < TOPK) {
        top_v[tid] = __int_as_float(0xff800000);
        top_i[tid] = 0u;
    }
    __syncthreads();

    u32 bf0[MAX_CH * 4];
    u32 bf1[MAX_CH * 4];
    i32 my_chunks = 0;
    for (u32 c = (u32)warp; c < n_chunks && my_chunks < MAX_CH; c += (u32)WARPS, ++my_chunks) {
#pragma unroll
        for (i32 k = 0; k < 4; ++k) {
            u32 blk = c * 4u + (u32)k;
            if (g == 0) {
                const i32* q = (const i32*)x_q8[blk].qs;
                bf0[my_chunks * 4 + k] = (u32)__ldg(q + t);
                bf1[my_chunks * 4 + k] = (u32)__ldg(q + 4 + t);
            } else {
                bf0[my_chunks * 4 + k] = 0u;
                bf1[my_chunks * 4 + k] = 0u;
            }
        }
    }

    u32 tile = blockIdx.x;
    uint4 cw[MAX_CH];
    uint4 cs[MAX_CH];
    if (tile < n_tiles) {
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
            cw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
            cs[ci] = ld_nc_u4(sc + tc * 8ull + (u64)g);
        }
    }

    float min_top = __int_as_float(0xff800000);
    float lse_m = __int_as_float(0xff800000);
    float lse_s = 0.0f;
    i32 buf = 0;

    for (; tile < n_tiles; tile += gridDim.x, buf ^= 1) {
        u32 nt = tile + gridDim.x;
        uint4 nw[MAX_CH];
        uint4 ns[MAX_CH];
        if (nt < n_tiles) {
            for (i32 ci = 0; ci < my_chunks; ++ci) {
                u32 c = (u32)warp + (u32)ci * (u32)WARPS;
                u64 tc = (u64)nt * (u64)n_chunks + (u64)c;
                nw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                ns[ci] = ld_nc_u4(sc + tc * 8ull + (u64)g);
            }
        }

        float acc0 = 0.0f;
        float acc2 = 0.0f;
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u32 ww[4] = {cw[ci].x, cw[ci].y, cw[ci].z, cw[ci].w};
            u32 ss[4] = {cs[ci].x, cs[ci].y, cs[ci].z, cs[ci].w};
#pragma unroll
            for (i32 k = 0; k < 4; ++k) {
                u32 a[4] = {
                    ww[k] & 0x03030303u,
                    (ww[k] >> 2) & 0x03030303u,
                    (ww[k] >> 4) & 0x03030303u,
                    (ww[k] >> 6) & 0x03030303u
                };
                i32 cc[4];
                mma_s8_16832(cc, a, bf0[ci * 4 + k], bf1[ci * 4 + k]);
                if (t == 0) {
                    u32 blk = c * 4u + (u32)k;
                    float d0 = xf_d[blk];
                    float xs0 = xf_s[blk];
                    float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                    float s1 = f16_to_f32((u16)(ss[k] >> 16));
                    acc0 = fmaf(s0, fmaf(d0, (float)cc[0], xs0), acc0);
                    acc2 = fmaf(s1, fmaf(d0, (float)cc[2], xs0), acc2);
                }
            }
        }

        if (n_chunks > (u32)(WARPS * MAX_CH)) {
            for (u32 c = (u32)warp + (u32)(WARPS * MAX_CH); c < n_chunks; c += (u32)WARPS) {
                u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
                uint4 wqv = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                uint4 scv = ld_nc_u4(sc + tc * 8ull + (u64)g);
                u32 ww[4] = {wqv.x, wqv.y, wqv.z, wqv.w};
                u32 ss[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
                for (i32 k = 0; k < 4; ++k) {
                    u32 blk = c * 4u + (u32)k;
                    u32 b0 = 0u;
                    u32 b1 = 0u;
                    if (g == 0) {
                        const i32* q = (const i32*)x_q8[blk].qs;
                        b0 = (u32)__ldg(q + t);
                        b1 = (u32)__ldg(q + 4 + t);
                    }
                    u32 a[4] = {
                        ww[k] & 0x03030303u,
                        (ww[k] >> 2) & 0x03030303u,
                        (ww[k] >> 4) & 0x03030303u,
                        (ww[k] >> 6) & 0x03030303u
                    };
                    i32 cc[4];
                    mma_s8_16832(cc, a, b0, b1);
                    if (t == 0) {
                        float d0 = xf_d[blk];
                        float xs0 = xf_s[blk];
                        float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                        float s1 = f16_to_f32((u16)(ss[k] >> 16));
                        acc0 = fmaf(s0, fmaf(d0, (float)cc[0], xs0), acc0);
                        acc2 = fmaf(s1, fmaf(d0, (float)cc[2], xs0), acc2);
                    }
                }
            }
        }

        float* rbuf = red + buf * WARPS * 16;
        if (t == 0) {
            rbuf[warp * 16 + g] = acc0;
            rbuf[warp * 16 + g + 8] = acc2;
        }
        __syncthreads();

        if (tid < 16) {
            u32 row_id = tile * 16u + (u32)tid;
            bool row_valid = (row_id < n_rows);
            if (row_valid && vocab_ids != nullptr) {
                row_valid = (__ldg(vocab_ids + row_id) < full_vocab);
            }
            float v = __int_as_float(0xff800000);
            if (row_valid) {
                v = rbuf[tid];
#pragma unroll
                for (i32 w = 1; w < WARPS; ++w) v += rbuf[w * 16 + tid];
            }
            float tmax = v;
#pragma unroll
            for (i32 o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0x0000ffffu, tmax, o));
            if (cta_lse) {
                float te = row_valid ? __expf(v - tmax) : 0.0f;
#pragma unroll
                for (i32 o = 8; o > 0; o >>= 1) te += __shfl_xor_sync(0x0000ffffu, te, o);
                if (tid == 0 && tmax > __int_as_float(0xff800000)) {
                    if (tmax > lse_m) {
                        lse_s = (lse_s > 0.0f ? lse_s * __expf(lse_m - tmax) : 0.0f) + te;
                        lse_m = tmax;
                    } else {
                        lse_s += te * __expf(tmax - lse_m);
                    }
                }
            }
            if (tmax > min_top) {
                for (i32 rep = 0; rep < 2; ++rep) {
                    float bv = v;
                    u32 bi = row_id;
#pragma unroll
                    for (i32 o = 8; o > 0; o >>= 1) {
                        float ov = __shfl_xor_sync(0x0000ffffu, bv, o);
                        u32 oi = __shfl_xor_sync(0x0000ffffu, bi, o);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (tid == 0 && bv > top_v[TOPK - 1]) {
                        i32 pos = TOPK - 1;
                        while (pos > 0 && bv > top_v[pos - 1]) {
                            top_v[pos] = top_v[pos - 1];
                            top_i[pos] = top_i[pos - 1];
                            --pos;
                        }
                        top_v[pos] = bv;
                        top_i[pos] = bi;
                    }
                    if (row_id == bi) v = __int_as_float(0xff800000);
                }
                float new_min = (tid == 0) ? top_v[TOPK - 1] : 0.0f;
                min_top = __shfl_sync(0x0000ffffu, new_min, 0);
            }
        }

        for (i32 ci = 0; ci < my_chunks; ++ci) {
            cw[ci] = nw[ci];
            cs[ci] = ns[ci];
        }
    }

    __syncthreads();
    if (tid < TOPK) {
        u64 off = (u64)blockIdx.x * (u64)TOPK + (u64)tid;
        cand_vals[off] = top_v[tid];
        cand_ids[off] = top_i[tid];
    }
    if (tid == 0 && cta_lse) {
        cta_lse[blockIdx.x] = make_float2(lse_m, lse_s);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(192, 2) void mx_screen_p0_m1_w6(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals, u32* __restrict__ cand_ids, float2* __restrict__ cta_lse,
    u32 n_rows, u32 full_vocab, u32 n_chunks, u32 pdl
) {
    mx_screen_p0_m1_impl<6, 4>(wq, sc, x_q8, vocab_ids, cand_vals, cand_ids, cta_lse, n_rows, full_vocab, n_chunks, pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_screen_p0_m1_w8(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals, u32* __restrict__ cand_ids, float2* __restrict__ cta_lse,
    u32 n_rows, u32 full_vocab, u32 n_chunks, u32 pdl
) {
    mx_screen_p0_m1_impl<8, 3>(wq, sc, x_q8, vocab_ids, cand_vals, cand_ids, cta_lse, n_rows, full_vocab, n_chunks, pdl);
}

extern "C" __global__ __launch_bounds__(192, 2) void mx_screen_p0_score_w6(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals, u32* __restrict__ cand_ids, float2* __restrict__ cta_lse,
    u32 n_rows, u32 full_vocab, u32 n_chunks, u32 m, u32 pdl
) {
    mx_screen_p0_impl<6, 4>(wq, sc, x_q8, vocab_ids, cand_vals, cand_ids, cta_lse, n_rows, full_vocab, n_chunks, m, pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_screen_p0_score_w8(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals, u32* __restrict__ cand_ids, float2* __restrict__ cta_lse,
    u32 n_rows, u32 full_vocab, u32 n_chunks, u32 m, u32 pdl
) {
    mx_screen_p0_impl<8, 3>(wq, sc, x_q8, vocab_ids, cand_vals, cand_ids, cta_lse, n_rows, full_vocab, n_chunks, m, pdl);
}

__device__ __forceinline__ float exact_mxfp8_dot_warp(
    const u8* __restrict__ w_mxfp8,
    const float* __restrict__ x_row,
    u32 row,
    u32 n_chunks,
    u32 lane,
    u32* __restrict__ my_s,
    bool fast_sup
) {
    const u8* row_ptr = w_mxfp8 + (u64)row * (u64)n_chunks * 132ull;
    float sum = 0.0f;
    u32 sub = lane >> 3;
    if (fast_sup) {
        u32 n_sup = n_chunks >> 2;
        for (u32 sup = 0u; sup < n_sup; ++sup) {
            const u8* sp = row_ptr + (u64)sup * 528ull;
            ((uint4*)my_s)[lane] = ld_nc_u4(sp + (u64)lane * 16ull);
            if (lane == 0u) {
                ((uint4*)my_s)[32u] = ld_nc_u4(sp + 512ull);
            }
            __syncwarp();
#pragma unroll
            for (u32 ci = 0u; ci < 4u; ++ci) {
                u32 c = sup * 4u + ci;
                u32 sc_word = my_s[ci * 33u];
                float d = ue8m0_to_f32((sc_word >> (sub * 8u)) & 0xffu);
                u32 q4 = my_s[ci * 33u + 1u + lane];
                float4 xv = __ldg((const float4*)(x_row + (u64)c * 128ull + (u64)lane * 4ull));
                float w0, w1, w2, w3;
                fp8x2_to_f32x2((u16)(q4 & 0xffffu), w0, w1);
                fp8x2_to_f32x2((u16)(q4 >> 16), w2, w3);
                float part = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
                sum = fmaf(d, part, sum);
            }
            __syncwarp();
        }
    } else {
        for (u32 c = 0u; c < n_chunks; ++c) {
            const u8* blk = row_ptr + (u64)c * 132ull;
            float d = ue8m0_to_f32(__ldg(blk + sub));
            u32 q4 = __ldg((const u32*)(blk + 4u + lane * 4u));
            float4 xv = __ldg((const float4*)(x_row + (u64)c * 128ull + (u64)lane * 4ull));
            float w0, w1, w2, w3;
            fp8x2_to_f32x2((u16)(q4 & 0xffffu), w0, w1);
            fp8x2_to_f32x2((u16)(q4 >> 16), w2, w3);
            float part = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
            sum = fmaf(d, part, sum);
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_screen_exact_block(
    const u8* __restrict__ w_mxfp8,
    const float* __restrict__ x,
    const u32* __restrict__ vocab_ids,
    const float* __restrict__ cand_vals,
    const u32* __restrict__ cand_ids,
    float* __restrict__ blk_vals,
    u32* __restrict__ blk_ids,
    float2* __restrict__ blk_ex_lse,
    float2* __restrict__ blk_ap_lse,
    u32 n_cands,
    u32 n_rows,
    u32 full_vocab,
    u32 n_chunks,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    __shared__ __align__(16) u32 s_ex[8][132];
    u32 col = blockIdx.y;
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    const float* x_row = x + (u64)col * (u64)k;
    const float* cv = cand_vals + (u64)col * (u64)n_cands;
    const u32* ci = cand_ids + (u64)col * (u64)n_cands;
    bool fast_sup = (((u64)w_mxfp8 & 15ull) == 0ull) && ((n_chunks & 3u) == 0u);
    u32* my_s = s_ex[warp];

    float best_v = __int_as_float(0xff800000);
    u32 best_i = 0xffffffffu;
    float ex_m = __int_as_float(0xff800000);
    float ex_s = 0.0f;
    float ap_m = __int_as_float(0xff800000);
    float ap_s = 0.0f;
    u32 total_warps = gridDim.x * 8u;
    u32 gw = blockIdx.x * 8u + warp;

    for (u32 idx = gw; idx < n_cands; idx += total_warps) {
        float approx = cv[idx];
        u32 row = ci[idx];
        if (approx > __int_as_float(0xff800000) && row < n_rows) {
            u32 orig = (vocab_ids != nullptr) ? __ldg(vocab_ids + row) : row;
            u32 lim = (vocab_ids != nullptr) ? full_vocab : n_rows;
            if (orig < lim) {
                float dot = exact_mxfp8_dot_warp(w_mxfp8, x_row, orig, n_chunks, lane, my_s, fast_sup);
                if (dot > best_v || (dot == best_v && orig < best_i)) {
                    best_v = dot;
                    best_i = orig;
                }
                if (lane == 0u && blk_ex_lse) {
                    if (dot > ex_m) {
                        ex_s = (ex_s > 0.0f ? ex_s * __expf(ex_m - dot) : 0.0f) + 1.0f;
                        ex_m = dot;
                    } else {
                        ex_s += __expf(dot - ex_m);
                    }
                    if (approx > ap_m) {
                        ap_s = (ap_s > 0.0f ? ap_s * __expf(ap_m - approx) : 0.0f) + 1.0f;
                        ap_m = approx;
                    } else {
                        ap_s += __expf(approx - ap_m);
                    }
                }
            }
        }
    }

    __shared__ float sv[8];
    __shared__ u32 si[8];
    __shared__ float sem[8];
    __shared__ float ses[8];
    __shared__ float sam[8];
    __shared__ float sas[8];
    if (lane == 0u) {
        sv[warp] = best_v;
        si[warp] = best_i;
        sem[warp] = ex_m;
        ses[warp] = ex_s;
        sam[warp] = ap_m;
        sas[warp] = ap_s;
    }
    __syncthreads();
    if (warp == 0u) {
        float bv = (lane < 8u) ? sv[lane] : __int_as_float(0xff800000);
        u32 bi = (lane < 8u) ? si[lane] : 0xffffffffu;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float em = (lane < 8u) ? sem[lane] : __int_as_float(0xff800000);
        float am = (lane < 8u) ? sam[lane] : __int_as_float(0xff800000);
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            em = fmaxf(em, __shfl_xor_sync(0xffffffffu, em, o));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        }
        float es = (lane < 8u && ses[lane] > 0.0f) ? (ses[lane] * __expf(sem[lane] - em)) : 0.0f;
        float as_v = (lane < 8u && sas[lane] > 0.0f) ? (sas[lane] * __expf(sam[lane] - am)) : 0.0f;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            es += __shfl_xor_sync(0xffffffffu, es, o);
            as_v += __shfl_xor_sync(0xffffffffu, as_v, o);
        }
        if (lane == 0u) {
            u64 off = (u64)col * (u64)gridDim.x + (u64)blockIdx.x;
            blk_vals[off] = bv;
            blk_ids[off] = bi;
            if (blk_ex_lse) {
                blk_ex_lse[off] = make_float2(em, es);
                blk_ap_lse[off] = make_float2(am, as_v);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 1) void mx_screen_final_reduce(
    const float* __restrict__ blk_vals,
    const u32* __restrict__ blk_ids,
    const float2* __restrict__ cta_lse,
    const float2* __restrict__ blk_ex_lse,
    const float2* __restrict__ blk_ap_lse,
    u32* __restrict__ out_token_ids,
    float* __restrict__ out_values,
    float* __restrict__ out_probs,
    u32 n_blocks,
    u32 n_p0_blocks,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 col = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    const float* bv_ptr = blk_vals + (u64)col * (u64)n_blocks;
    const u32* bi_ptr = blk_ids + (u64)col * (u64)n_blocks;

    float bv = __int_as_float(0xff800000);
    u32 bi = 0xffffffffu;
    for (u32 i = tid; i < n_blocks; i += blockDim.x) {
        float v = bv_ptr[i];
        u32 id = bi_ptr[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[4];
    __shared__ u32 si[4];
    __shared__ float s_rv;
    __shared__ u32 s_ri;
    if (lane == 0u) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0u) {
        float rv = (lane < 4u) ? sv[lane] : __int_as_float(0xff800000);
        u32 ri = (lane < 4u) ? si[lane] : 0xffffffffu;
#pragma unroll
        for (i32 o = 2; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0u) {
            out_token_ids[col] = (ri == 0xffffffffu) ? 0u : ri;
            if (out_values) out_values[col] = rv;
            s_rv = rv;
            s_ri = ri;
        }
    }
    if (out_probs) {
        __syncthreads();
        float best_v = s_rv;
        u32 best_id = s_ri;
        float s_all = 0.0f;
        float s_ex = 0.0f;
        float s_ap = 0.0f;
        if (best_id != 0xffffffffu) {
            const float2* cl = cta_lse + (u64)col * (u64)n_p0_blocks;
            for (u32 i = tid; i < n_p0_blocks; i += blockDim.x) {
                float2 p = cl[i];
                if (p.y > 0.0f) s_all += p.y * __expf(p.x - best_v);
            }
            const float2* el = blk_ex_lse + (u64)col * (u64)n_blocks;
            const float2* al = blk_ap_lse + (u64)col * (u64)n_blocks;
            for (u32 i = tid; i < n_blocks; i += blockDim.x) {
                float2 pe = el[i];
                if (pe.y > 0.0f) s_ex += pe.y * __expf(pe.x - best_v);
                float2 pa = al[i];
                if (pa.y > 0.0f) s_ap += pa.y * __expf(pa.x - best_v);
            }
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) {
            s_all += __shfl_xor_sync(0xffffffffu, s_all, o);
            s_ex += __shfl_xor_sync(0xffffffffu, s_ex, o);
            s_ap += __shfl_xor_sync(0xffffffffu, s_ap, o);
        }
        __shared__ float sa[4];
        __shared__ float se[4];
        __shared__ float sp[4];
        if (lane == 0u) {
            sa[warp] = s_all;
            se[warp] = s_ex;
            sp[warp] = s_ap;
        }
        __syncthreads();
        if (warp == 0u) {
            float ta = (lane < 4u) ? sa[lane] : 0.0f;
            float te = (lane < 4u) ? se[lane] : 0.0f;
            float tp = (lane < 4u) ? sp[lane] : 0.0f;
#pragma unroll
            for (i32 o = 2; o > 0; o >>= 1) {
                ta += __shfl_xor_sync(0xffffffffu, ta, o);
                te += __shfl_xor_sync(0xffffffffu, te, o);
                tp += __shfl_xor_sync(0xffffffffu, tp, o);
            }
            if (lane == 0u) {
                float tail = fmaxf(0.0f, ta - tp);
                float denom = fmaxf(1.0f, te + tail);
                out_probs[col] = (best_id == 0xffffffffu) ? 1.0f : (1.0f / denom);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

template <int WARPS, int MAX_CH>
__device__ __forceinline__ void mx_vhead_score_2bit_impl(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8,
    float* __restrict__ y,
    VHeadScratch* __restrict__ vs,
    u32 n_rows,
    u32 n_chunks,
    u32 m,
    u64 ld_y,
    u32 compute_pmax,
    u32 pdl
) {
    constexpr i32 THREADS = WARPS * 32;
    constexpr i32 VHIST = 1024;
    constexpr float VBIN = 8.0f;
    constexpr i32 VKEEP = 64;
    constexpr i32 VTARGET = 2048;

    pdl_wait(pdl);

    u32 n_blks = n_chunks * 4u;
    extern __shared__ __align__(16) u8 smem_raw[];
    float4* xf = (float4*)smem_raw;
    float* red = (float*)(xf + n_blks * 4u);

    i32 tid = (i32)threadIdx.x;
    i32 warp = tid >> 5;
    i32 lane = tid & 31;
    i32 g = lane >> 2;
    i32 t = lane & 3;
    u32 n_tiles = (n_rows + 15u) >> 4;

    if (blockIdx.x == 0u) {
        u32 total_cb = m * n_blks;
        for (u32 cb = (u32)warp; cb < total_cb; cb += (u32)WARPS) {
            u32 col_i = cb / n_blks;
            u32 blk_i = cb % n_blks;
            const Q81Block& qb = x_q8[(u64)col_i * (u64)n_blks + (u64)blk_i];
            float d_f = f16_to_f32((u16)(qb.ds & 0xffffu));
            float s_f = f16_to_f32((u16)(qb.ds >> 16));
            i32 qv = (i32)qb.qs[lane];
            i32 qsum_i = qv;
            i32 qsq_i = qv * qv;
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) {
                qsum_i += __shfl_xor_sync(0xffffffffu, qsum_i, o);
                qsq_i += __shfl_xor_sync(0xffffffffu, qsq_i, o);
            }
            if (lane == 0) {
                float xh_sq = d_f * d_f * (float)qsq_i;
                float dx_sq = 10.5f * d_f * d_f + 1.0e-10f;
                float xs_diff = s_f - d_f * (float)qsum_i;
                float xs_sq = 2.25f * xs_diff * xs_diff;
                atomicAdd(&vs->col_x_hat_sq[col_i], xh_sq);
                atomicAdd(&vs->col_dx_sq[col_i], dx_sq);
                atomicAdd(&vs->col_xs_err_sq[col_i], xs_sq);
            }
        }
    }

    for (u32 idx = (u32)tid; idx < n_blks * 4u; idx += (u32)THREADS) {
        u32 blk = idx >> 2;
        u32 pair = idx & 3u;
        u32 c0 = pair * 2u;
        u32 c1 = c0 + 1u;
        float d0 = 0.0f, d1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
        if (c0 < m) {
            u32 ds = x_q8[(u64)c0 * (u64)n_blks + (u64)blk].ds;
            d0 = f16_to_f32((u16)(ds & 0xffffu));
            xs0 = -1.5f * f16_to_f32((u16)(ds >> 16));
        }
        if (c1 < m) {
            u32 ds = x_q8[(u64)c1 * (u64)n_blks + (u64)blk].ds;
            d1 = f16_to_f32((u16)(ds & 0xffffu));
            xs1 = -1.5f * f16_to_f32((u16)(ds >> 16));
        }
        xf[idx] = make_float4(d0, d1, xs0, xs1);
    }
    __syncthreads();

    u32 bf0[MAX_CH * 4];
    u32 bf1[MAX_CH * 4];
    i32 my_chunks = 0;
    for (u32 c = (u32)warp; c < n_chunks && my_chunks < MAX_CH; c += (u32)WARPS, ++my_chunks) {
#pragma unroll
        for (i32 k = 0; k < 4; ++k) {
            u32 blk = c * 4u + (u32)k;
            if ((u32)g < m) {
                const i32* q = (const i32*)x_q8[(u64)g * (u64)n_blks + (u64)blk].qs;
                bf0[my_chunks * 4 + k] = (u32)__ldg(q + t);
                bf1[my_chunks * 4 + k] = (u32)__ldg(q + 4 + t);
            } else {
                bf0[my_chunks * 4 + k] = 0u;
                bf1[my_chunks * 4 + k] = 0u;
            }
        }
    }

    u32 tile = blockIdx.x;
    uint4 cw[MAX_CH];
    if (tile < n_tiles) {
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
            cw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
        }
    }

    i32 orow = tid & 15;
    i32 ocol = tid >> 4;
    i32 chunk_sz = (i32)(n_tiles / (u32)VTARGET);
    if (chunk_sz < 1) chunk_sz = 1;
    i32 sub = 0;
    float vmax = __int_as_float(0xff800000);
    float cmax = __int_as_float(0xff800000);
    float cmin = __int_as_float(0x7f800000);
    float max_row_ssq = 0.0f;
    float lse_m = __int_as_float(0xff800000);
    double lse_s = 0.0;

    auto emit_max = [&]() {
        float vm = vmax;
#pragma unroll
        for (i32 o = 8; o > 0; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        if ((lane & 15) == 0 && ocol < (i32)m && vm > __int_as_float(0xff800000)) {
            i32 bin = (i32)floorf(vm * VBIN) + VHIST / 2;
            if (bin < 0) bin = 0;
            if (bin >= VHIST) bin = VHIST - 1;
            atomicAdd(&vs->hist_pair[ocol][bin >> 1], (bin & 1) ? 0x00010000u : 1u);
        }
        vmax = __int_as_float(0xff800000);
    };

    for (; tile < n_tiles; tile += gridDim.x) {
        u32 nt = tile + gridDim.x;
        uint4 nw[MAX_CH];
        if (nt < n_tiles) {
            for (i32 ci = 0; ci < my_chunks; ++ci) {
                u32 c = (u32)warp + (u32)ci * (u32)WARPS;
                u64 tc = (u64)nt * (u64)n_chunks + (u64)c;
                nw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
            }
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s0_sq = 0.0f;
        float s1_sq = 0.0f;
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
            uint4 scv = ld_nc_u4(sc + tc * 8ull + (u64)g);
            u32 ww[4] = {cw[ci].x, cw[ci].y, cw[ci].z, cw[ci].w};
            u32 ss[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
            for (i32 k = 0; k < 4; ++k) {
                u32 a[4] = {
                    ww[k] & 0x03030303u,
                    (ww[k] >> 2) & 0x03030303u,
                    (ww[k] >> 4) & 0x03030303u,
                    (ww[k] >> 6) & 0x03030303u
                };
                i32 cc[4];
                mma_s8_16832(cc, a, bf0[ci * 4 + k], bf1[ci * 4 + k]);
                u32 blk = c * 4u + (u32)k;
                float4 f = xf[blk * 4u + (u32)t];
                float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                float s1 = f16_to_f32((u16)(ss[k] >> 16));
                acc[0] = fmaf(s0, fmaf(f.x, (float)cc[0], f.z), acc[0]);
                acc[1] = fmaf(s0, fmaf(f.y, (float)cc[1], f.w), acc[1]);
                acc[2] = fmaf(s1, fmaf(f.x, (float)cc[2], f.z), acc[2]);
                acc[3] = fmaf(s1, fmaf(f.y, (float)cc[3], f.w), acc[3]);
                if (t == 0) {
                    s0_sq = fmaf(s0, s0, s0_sq);
                    s1_sq = fmaf(s1, s1, s1_sq);
                }
            }
        }

        if (n_chunks > (u32)(WARPS * MAX_CH)) {
            for (u32 c = (u32)warp + (u32)(WARPS * MAX_CH); c < n_chunks; c += (u32)WARPS) {
                u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
                uint4 wqv = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                uint4 scv = ld_nc_u4(sc + tc * 8ull + (u64)g);
                u32 ww[4] = {wqv.x, wqv.y, wqv.z, wqv.w};
                u32 ss[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
                for (i32 k = 0; k < 4; ++k) {
                    u32 blk = c * 4u + (u32)k;
                    u32 b0 = 0u;
                    u32 b1 = 0u;
                    if ((u32)g < m) {
                        const i32* q = (const i32*)x_q8[(u64)g * (u64)n_blks + (u64)blk].qs;
                        b0 = (u32)__ldg(q + t);
                        b1 = (u32)__ldg(q + 4 + t);
                    }
                    u32 a[4] = {
                        ww[k] & 0x03030303u,
                        (ww[k] >> 2) & 0x03030303u,
                        (ww[k] >> 4) & 0x03030303u,
                        (ww[k] >> 6) & 0x03030303u
                    };
                    i32 cc[4];
                    mma_s8_16832(cc, a, b0, b1);
                    float4 f = xf[blk * 4u + (u32)t];
                    float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                    float s1 = f16_to_f32((u16)(ss[k] >> 16));
                    acc[0] = fmaf(s0, fmaf(f.x, (float)cc[0], f.z), acc[0]);
                    acc[1] = fmaf(s0, fmaf(f.y, (float)cc[1], f.w), acc[1]);
                    acc[2] = fmaf(s1, fmaf(f.x, (float)cc[2], f.z), acc[2]);
                    acc[3] = fmaf(s1, fmaf(f.y, (float)cc[3], f.w), acc[3]);
                    if (t == 0) {
                        s0_sq = fmaf(s0, s0, s0_sq);
                        s1_sq = fmaf(s1, s1, s1_sq);
                    }
                }
            }
        }

        red[(warp * 16 + g) * 9 + 2 * t] = acc[0];
        red[(warp * 16 + g) * 9 + 2 * t + 1] = acc[1];
        red[(warp * 16 + g + 8) * 9 + 2 * t] = acc[2];
        red[(warp * 16 + g + 8) * 9 + 2 * t + 1] = acc[3];
        if (t == 0) {
            red[(warp * 16 + g) * 9 + 8] = s0_sq;
            red[(warp * 16 + g + 8) * 9 + 8] = s1_sq;
        }
        __syncthreads();

        if (ocol < (i32)m) {
            u32 row_id = tile * 16u + (u32)orow;
            float tv = __int_as_float(0xff800000);
            if (row_id < n_rows) {
                float v = red[orow * 9 + ocol];
#pragma unroll
                for (i32 w = 1; w < WARPS; ++w) v += red[(w * 16 + orow) * 9 + ocol];
                y[(u64)ocol * ld_y + (u64)row_id] = v;
                vmax = fmaxf(vmax, v);
                cmax = fmaxf(cmax, v);
                cmin = fminf(cmin, v);
                tv = v;
            }
            if (compute_pmax) {
                u32 hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
                float tmax = tv;
#pragma unroll
                for (i32 o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, o));
                if (tmax > __int_as_float(0xff800000)) {
                    float te = (row_id < n_rows) ? expf(tv - tmax) : 0.0f;
#pragma unroll
                    for (i32 o = 8; o > 0; o >>= 1) te += __shfl_xor_sync(hmask, te, o);
                    if (orow == 0) {
                        if (tmax > lse_m) {
                            lse_s = (lse_s > 0.0 ? lse_s * exp((double)lse_m - (double)tmax) : 0.0) + (double)te;
                            lse_m = tmax;
                        } else {
                            lse_s += (double)te * exp((double)tmax - (double)lse_m);
                        }
                    }
                }
            }
        }
        if (tid < 16) {
            u32 row_id = tile * 16u + (u32)tid;
            if (row_id < n_rows) {
                float rsq = red[tid * 9 + 8];
#pragma unroll
                for (i32 w = 1; w < WARPS; ++w) rsq += red[(w * 16 + tid) * 9 + 8];
                max_row_ssq = fmaxf(max_row_ssq, rsq);
            }
        }
        __syncthreads();

        for (i32 ci = 0; ci < my_chunks; ++ci) {
            cw[ci] = nw[ci];
        }
        if (++sub == chunk_sz) {
            emit_max();
            sub = 0;
        }
    }
    if (sub > 0) emit_max();

    float cm = cmax;
    float cn = cmin;
#pragma unroll
    for (i32 o = 8; o > 0; o >>= 1) {
        cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, o));
        cn = fminf(cn, __shfl_xor_sync(0xffffffffu, cn, o));
    }
    if ((lane & 15) == 0 && ocol < (i32)m) {
        if (cm > __int_as_float(0xff800000)) atomic_max_f32_ordered((u32*)&vs->col_max[ocol], cm);
        if (cn < __int_as_float(0x7f800000)) atomic_min_f32_ordered((u32*)&vs->col_min[ocol], cn);
        if (compute_pmax && blockIdx.x < 168u) {
            vs->lse.score.m[ocol][blockIdx.x] = lse_m;
            vs->lse.score.s[ocol][blockIdx.x] = lse_s;
        }
    }
    if (tid < 16) {
        float rss = max_row_ssq;
#pragma unroll
        for (i32 o = 8; o > 0; o >>= 1) rss = fmaxf(rss, __shfl_xor_sync(0x0000ffffu, rss, o));
        if (tid == 0 && rss > 0.0f) atomic_max_f32_nonneg(&vs->max_row_s_sq, rss);
    }

    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = (atomicAdd(&vs->done_score, 1u) == gridDim.x - 1u);
    }
    __syncthreads();
    if (!last) {
        pdl_launch_dependents(pdl);
        return;
    }
    __threadfence();

    for (u32 c = (u32)warp; c < m; c += (u32)WARPS) {
        u32 run = 0u;
        u32 row_v = 0u;
        i32 row = -1;
        for (i32 i = (VHIST / 32) - 1; i >= 0; --i) {
            u32 pw = __ldcg(&vs->hist_pair[c][i * 16 + (lane >> 1)]);
            u32 vi = (lane & 1) ? (pw >> 16) : (pw & 0xffffu);
            u32 ti = __reduce_add_sync(0xffffffffu, vi);
            if (run + ti >= (u32)VKEEP) {
                row = i;
                row_v = vi;
                break;
            }
            run += ti;
        }
        i32 bin = -1;
        if (row >= 0) {
            u32 suf = row_v;
#pragma unroll
            for (i32 o = 1; o < 32; o <<= 1) {
                u32 u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            u32 bm = __ballot_sync(0xffffffffu, run + suf >= (u32)VKEEP);
            bin = row * 32 + 31 - __clz((i32)bm);
        }
        if (lane == 0) {
            float gmax = ordered_u32_to_f32(__ldcg((const u32*)&vs->col_max[c]));
            float gmin = ordered_u32_to_f32(__ldcg((const u32*)&vs->col_min[c]));
            float spread = fmaxf(0.0f, gmax - gmin);
            float delta = (spread < 4.0f) ? fmaxf(0.5f * spread, 1.0f) : 4.0f;
            float base_thr = (bin > 0 && bin < VHIST - 1) ? ((float)(bin - VHIST / 2) / VBIN) : gmax;
            vs->thr[c] = (bin > 0 && bin < VHIST - 1) ? (base_thr - delta) : __int_as_float(0xff800000);
        }
        if (compute_pmax) {
            u32 nb_cta = gridDim.x < 168u ? gridDim.x : 168u;
            float ref_m = __int_as_float(0xff800000);
            for (u32 b = (u32)lane; b < nb_cta; b += 32u) {
                ref_m = fmaxf(ref_m, __ldcg(&vs->lse.score.m[c][b]));
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) ref_m = fmaxf(ref_m, __shfl_xor_sync(0xffffffffu, ref_m, o));
            double tot_s = 0.0;
            if (isfinite(ref_m)) {
                for (u32 b = (u32)lane; b < nb_cta; b += 32u) {
                    float bm = __ldcg(&vs->lse.score.m[c][b]);
                    double bs = __ldcg(&vs->lse.score.s[c][b]);
                    if (bs > 0.0 && isfinite(bm)) {
                        tot_s += bs * exp((double)bm - (double)ref_m);
                    }
                }
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) {
                u32 lo = __double2loint(tot_s);
                u32 hi = __double2hiint(tot_s);
                lo = __shfl_xor_sync(0xffffffffu, lo, o);
                hi = __shfl_xor_sync(0xffffffffu, hi, o);
                tot_s += __hiloint2double(hi, lo);
            }
            if (lane == 0) {
                vs->approx_ref[c] = ref_m;
                vs->approx_sum[c] = tot_s;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(192, 2) void mx_vhead_score_2bit_w6(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, float* __restrict__ y, VHeadScratch* __restrict__ vs,
    u32 n_rows, u32 n_chunks, u32 m, u64 ld_y, u32 compute_pmax, u32 pdl
) {
    mx_vhead_score_2bit_impl<6, 4>(wq, sc, x_q8, y, vs, n_rows, n_chunks, m, ld_y, compute_pmax, pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_vhead_score_2bit_w8(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, float* __restrict__ y, VHeadScratch* __restrict__ vs,
    u32 n_rows, u32 n_chunks, u32 m, u64 ld_y, u32 compute_pmax, u32 pdl
) {
    mx_vhead_score_2bit_impl<8, 3>(wq, sc, x_q8, y, vs, n_rows, n_chunks, m, ld_y, compute_pmax, pdl);
}

__device__ __forceinline__ double shfl_xor_f64_dev(double v, i32 off) {
    u32 lo = __double2loint(v);
    u32 hi = __double2hiint(v);
    lo = __shfl_xor_sync(0xffffffffu, lo, off);
    hi = __shfl_xor_sync(0xffffffffu, hi, off);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ void mx_rescore_group16(
    const u8* __restrict__ w_mxfp8,
    const u32* __restrict__ x_u32,
    float* __restrict__ y,
    u64 ld_y,
    u32 m,
    u32 k,
    const u32* __restrict__ list,
    u32 grp,
    u32 n_items,
    u32 tid,
    u64 pol,
    float* __restrict__ s_part,
    const float* __restrict__ s_approx_ref,
    bool do_pmax,
    u64& local_best_packed,
    float& local_max_err,
    float& local_sum_sq_err,
    u32& local_cnt,
    double& local_ap_s,
    float& local_ex_m,
    double& local_ex_s
) {
    u32 wp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 wp_lo = wp & 7u;
    u32 wp_hi = wp >> 3;
    u32 nb = k >> 5;
    u32 xwords = nb * 9u;
    u64 rb = (u64)(k >> 7) * 132ull;
    u32 base = grp * 16u;
    u32 ia = base + g;
    u32 ib = ia + 8u;
    u32 row_a = list[ia < n_items ? ia : (n_items - 1u)] & 0x00ffffffu;
    u32 row_b = list[ib < n_items ? ib : (n_items - 1u)] & 0x00ffffffu;
    const u8* wra = w_mxfp8 + (u64)row_a * rb;
    const u8* wrb = w_mxfp8 + (u64)row_b * rb;
    const u32* xg = (g < m) ? (x_u32 + (u64)g * (u64)xwords) : 0;
    const u32* x0 = (2u * t < m) ? (x_u32 + (u64)(2u * t) * (u64)xwords) : 0;
    const u32* x1 = (2u * t + 1u < m) ? (x_u32 + (u64)(2u * t + 1u) * (u64)xwords) : 0;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 steps = (nb + 15u) >> 4;
    for (u32 mi = 0u; mi < steps; ++mi) {
        u32 u = wp + 16u * mi;
        if (u >= nb) break;
        const u8* ba = wra + (u64)(u >> 2) * 132ull;
        const u8* qa = ba + 4u + 32u * (u & 3u) + 4u * t;
        u32 wa0 = ld_stream_ef_u32(qa, pol);
        u32 wa1 = ld_stream_ef_u32(qa + 16u, pol);
        const u8* bb = wrb + (u64)(u >> 2) * 132ull;
        const u8* qb = bb + 4u + 32u * (u & 3u) + 4u * t;
        u32 wb0 = ld_stream_ef_u32(qb, pol);
        u32 wb1 = ld_stream_ef_u32(qb + 16u, pol);
        u32 a0[4] = {
            mx_e4m3x2_half2(wa0),
            mx_e4m3x2_half2(wb0),
            mx_e4m3x2_half2(wa0 >> 16),
            mx_e4m3x2_half2(wb0 >> 16)
        };
        u32 a1[4] = {
            mx_e4m3x2_half2(wa1),
            mx_e4m3x2_half2(wb1),
            mx_e4m3x2_half2(wa1 >> 16),
            mx_e4m3x2_half2(wb1 >> 16)
        };
        float dwa = ue8m0_to_f32(__ldg(ba + (u & 3u)));
        float dwb = ue8m0_to_f32(__ldg(bb + (u & 3u)));
        u32 q0 = xg ? xg[9u * u + 1u + t] : 0u;
        u32 q1 = xg ? xg[9u * u + 5u + t] : 0u;
        float d0 = x0 ? f16_to_f32((u16)(x0[9u * u] & 0xffffu)) : 0.0f;
        float d1 = x1 ? f16_to_f32((u16)(x1[9u * u] & 0xffffu)) : 0.0f;
        u32 b00, b01, b10, b11;
        mx_s8x4_half2(q0, b00, b01);
        mx_s8x4_half2(q1, b10, b11);
        float c[4];
        mx_mma_f16_k16(c, a0, b00, b01, kZero);
        mx_mma_f16_k16(c, a1, b10, b11, c);
        if ((mi & 1u) == 0u) {
            acc0[0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc0[0]);
            acc0[1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc0[1]);
            acc0[2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc0[2]);
            acc0[3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc0[3]);
        } else {
            acc1[0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc1[0]);
            acc1[1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc1[1]);
            acc1[2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc1[2]);
            acc1[3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc1[3]);
        }
    }
#pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        u32 col = 2u * t + (q & 1u);
        u32 row = 8u * (q >> 1) + g;
        s_part[(col * 16u + row) * 17u + wp_hi * 8u + wp_lo] = __fadd_rn(acc0[q], acc1[q]);
    }
    __syncthreads();
    if (tid < 128u) {
        u32 row_l = tid & 15u;
        u32 col = tid >> 4;
        u32 idx = base + row_l;
        if (col < m && idx < n_items) {
            u32 entry = list[idx];
            if ((entry >> 24) & (1u << col)) {
                const float* p = s_part + (col * 16u + row_l) * 17u;
                float wv[8];
#pragma unroll
                for (u32 w = 0u; w < 8u; ++w) wv[w] = __fadd_rn(p[w], p[8u + w]);
                float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
                float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
                float exact = __fadd_rn(r0, r1);
                u32 row = entry & 0x00ffffffu;
                float* yp = y + (u64)col * ld_y + (u64)row;
                float approx = *yp;
                *yp = exact;
                float err = fabsf(exact - approx);
                local_max_err = fmaxf(local_max_err, err);
                local_sum_sq_err += err * err;
                local_cnt += 1u;
                u64 cur_p = ((u64)f32_to_ordered_u32(exact) << 32) | (u64)(0xffffffffu - row);
                if (cur_p > local_best_packed) local_best_packed = cur_p;
                if (do_pmax) {
                    float ref_m = s_approx_ref[col];
                    if (isfinite(ref_m) && isfinite(approx)) {
                        local_ap_s += exp((double)approx - (double)ref_m);
                    }
                    if (isfinite(exact)) {
                        if (exact > local_ex_m) {
                            local_ex_s = (local_ex_s > 0.0 ? local_ex_s * exp((double)local_ex_m - (double)exact) : 0.0) + 1.0;
                            local_ex_m = exact;
                        } else {
                            local_ex_s += exp((double)exact - (double)local_ex_m);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(512, 2) void mx_vhead_rescore_exact(
    const u8* __restrict__ w_mxfp8,
    const Q81Block* __restrict__ x_q8,
    float* __restrict__ y,
    VHeadScratch* __restrict__ vs,
    u32* __restrict__ out_token_ids,
    float* __restrict__ out_pmax,
    u32 n_rows,
    u32 n_chunks,
    u32 m,
    u32 k,
    u64 ld_y,
    u32 pdl
) {
    (void)n_chunks;
    constexpr u32 VLIST = 3072u;
    constexpr u32 STEP = 512u;
    constexpr u32 MAX_CTA_RESCORE = 1024u;

    u64 pol = l2_evict_first_policy();
    pdl_wait(pdl);
    const u32* x_u32 = pdl_coherent((const u32*)x_q8);
    y = pdl_coherent(y);

    __shared__ u32 list[VLIST];
    __shared__ float s_part[8 * 16 * 17];
    __shared__ float thr[8];
    __shared__ float s_approx_ref[8];
    __shared__ u32 count;
    __shared__ u32 cta_cnt[8];
    __shared__ u32 cta_uncertain;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    bool do_pmax = (out_pmax != 0);

    if (tid < 8u) {
        thr[tid] = (tid < m) ? __ldcg(&vs->thr[tid]) : __int_as_float(0x7f800000);
        s_approx_ref[tid] = (do_pmax && tid < m) ? __ldcg(&vs->approx_ref[tid]) : __int_as_float(0xff800000);
        cta_cnt[tid] = 0u;
    }
    if (tid == 0u) {
        count = 0u;
        cta_uncertain = 0u;
    }
    __syncthreads();

    u64 local_best_packed = ((u64)f32_to_ordered_u32(__int_as_float(0xff800000)) << 32);
    float local_max_err = 0.0f;
    float local_sum_sq_err = 0.0f;
    u32 local_cnt = 0u;
    double local_ap_s = 0.0;
    float local_ex_m = __int_as_float(0xff800000);
    double local_ex_s = 0.0;

    u32 n4 = (n_rows + 3u) >> 2;
    for (u32 i0 = blockIdx.x * STEP; i0 < n4; i0 += gridDim.x * STEP) {
        u32 r4 = i0 + tid;
        u32 cm0 = 0u, cm1 = 0u, cm2 = 0u, cm3 = 0u;
        u32 skip_mask = cta_uncertain;
        if (r4 < n4) {
            u32 base_r = r4 << 2;
            u32 probe_mask = (i0 == blockIdx.x * STEP && tid == 0u) ? (((1u << m) - 1u) & ~skip_mask) : 0u;
            if (probe_mask != 0u) {
                if (base_r + 0u < n_rows) cm0 |= probe_mask;
                if (base_r + 1u < n_rows) cm1 |= probe_mask;
                if (base_r + 2u < n_rows) cm2 |= probe_mask;
                if (base_r + 3u < n_rows) cm3 |= probe_mask;
            }
            for (u32 col = 0u; col < m; ++col) {
                if (skip_mask & (1u << col)) continue;
                float th = thr[col];
                u32 bit = 1u << col;
                if (base_r + 3u < n_rows) {
                    float4 v = __ldcg((const float4*)(y + (u64)col * ld_y) + r4);
                    if (v.x >= th) cm0 |= bit;
                    if (v.y >= th) cm1 |= bit;
                    if (v.z >= th) cm2 |= bit;
                    if (v.w >= th) cm3 |= bit;
                } else {
                    const float* yc = y + (u64)col * ld_y;
                    if (base_r + 0u < n_rows && yc[base_r + 0u] >= th) cm0 |= bit;
                    if (base_r + 1u < n_rows && yc[base_r + 1u] >= th) cm1 |= bit;
                    if (base_r + 2u < n_rows && yc[base_r + 2u] >= th) cm2 |= bit;
                }
            }
        }
        u32 cnt_t = (cm0 != 0u) + (cm1 != 0u) + (cm2 != 0u) + (cm3 != 0u);
        u32 pre = cnt_t;
#pragma unroll
        for (u32 o = 1u; o < 32u; o <<= 1) {
            u32 u = __shfl_up_sync(0xffffffffu, pre, o);
            if (lane >= o) pre += u;
        }
        u32 wtot = __shfl_sync(0xffffffffu, pre, 31);
        bool full = false;
        if (wtot > 0u) {
            u32 base = 0u;
            if (lane == 31u) base = atomicAdd(&count, wtot);
            base = __shfl_sync(0xffffffffu, base, 31);
            full = (base + wtot > VLIST - 4u * STEP);
            base += pre - cnt_t;
            if (cm0 != 0u && base < VLIST) list[base++] = (cm0 << 24) | (4u * r4 + 0u);
            if (cm1 != 0u && base < VLIST) list[base++] = (cm1 << 24) | (4u * r4 + 1u);
            if (cm2 != 0u && base < VLIST) list[base++] = (cm2 << 24) | (4u * r4 + 2u);
            if (cm3 != 0u && base < VLIST) list[base++] = (cm3 << 24) | (4u * r4 + 3u);
        }
        if (__syncthreads_or(full) || (i0 + gridDim.x * STEP >= n4)) {
            u32 n_items = count;
            if (n_items > VLIST) {
                if (tid == 0u) atomicOr(&cta_uncertain, (1u << m) - 1u);
                n_items = VLIST;
            }
            u32 ng = (n_items + 15u) >> 4;
            for (u32 grp = 0u; grp < ng; ++grp) {
                mx_rescore_group16(
                    w_mxfp8, x_u32, y, ld_y, m, k, list, grp, n_items, tid, pol, s_part, s_approx_ref, do_pmax,
                    local_best_packed, local_max_err, local_sum_sq_err, local_cnt, local_ap_s, local_ex_m, local_ex_s
                );
            }
            if (tid < 128u) {
                u32 hmask = (lane < 16u) ? 0x0000ffffu : 0xffff0000u;
                u32 csum = local_cnt;
#pragma unroll
                for (i32 o = 8; o > 0; o >>= 1) csum += __shfl_xor_sync(hmask, csum, o);
                if ((tid & 15u) == 0u) {
                    u32 col = tid >> 4;
                    cta_cnt[col] = csum;
                    if (col < m && csum > MAX_CTA_RESCORE) {
                        atomicOr(&cta_uncertain, 1u << col);
                    }
                }
            }
            if (tid == 0u) count = 0u;
            __syncthreads();
        }
    }

    if (tid < 128u) {
        u32 hmask = (lane < 16u) ? 0x0000ffffu : 0xffff0000u;
        u32 col = tid >> 4;
        u32 csum = local_cnt;
        float merr = local_max_err;
        float ssq = local_sum_sq_err;
        u64 bp = local_best_packed;
#pragma unroll
        for (i32 o = 8; o > 0; o >>= 1) {
            csum += __shfl_xor_sync(hmask, csum, o);
            merr = fmaxf(merr, __shfl_xor_sync(hmask, merr, o));
            ssq += __shfl_xor_sync(hmask, ssq, o);
            u32 bp_lo = __shfl_xor_sync(hmask, (u32)(bp & 0xffffffffull), o);
            u32 bp_hi = __shfl_xor_sync(hmask, (u32)(bp >> 32), o);
            u64 obp = ((u64)bp_hi << 32) | (u64)bp_lo;
            if (obp > bp) bp = obp;
        }
        double aps = local_ap_s;
        float exm = local_ex_m;
        double exs = local_ex_s;
        if (do_pmax) {
#pragma unroll
            for (i32 o = 8; o > 0; o >>= 1) {
                aps += shfl_xor_f64_dev(aps, o);
                float om = __shfl_xor_sync(hmask, exm, o);
                double os = shfl_xor_f64_dev(exs, o);
                if (om > exm) {
                    exs = (exs > 0.0 ? exs * exp((double)exm - (double)om) : 0.0) + os;
                    exm = om;
                } else if (os > 0.0 && isfinite(om)) {
                    exs += os * exp((double)om - (double)exm);
                }
            }
        }
        if ((tid & 15u) == 0u && col < m) {
            atomicAdd(&vs->rescored_cnt[col], csum);
            atomic_max_f32_nonneg(&vs->max_abs_err[col], merr);
            atomicAdd(&vs->sum_sq_err[col], ssq);
            atomicMax((unsigned long long*)&vs->exact_best_packed[col], (unsigned long long)bp);
            if (cta_uncertain & (1u << col)) {
                atomicOr(&vs->uncertain_mask, 1u << col);
            }
            if (do_pmax && blockIdx.x < 128u) {
                vs->lse.rescore.ap_s[col][blockIdx.x] = aps;
                vs->lse.rescore.ex_m[col][blockIdx.x] = exm;
                vs->lse.rescore.ex_s[col][blockIdx.x] = (float)exs;
            }
        }
    }

    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        last = (atomicAdd(&vs->done_rescore, 1u) == gridDim.x - 1u);
    }
    __syncthreads();
    if (!last) {
        pdl_launch_dependents(pdl);
        return;
    }
    __threadfence();

    if (warp < m) {
        u32 c = warp;
        u64 best_p = (u64)__ldcg((const unsigned long long*)&vs->exact_best_packed[c]);
        float best_ex = ordered_u32_to_f32((u32)(best_p >> 32));
        u32 best_id = 0xffffffffu - (u32)(best_p & 0xffffffffull);
        float th = __ldcg(&vs->thr[c]);
        float merr = __ldcg(&vs->max_abs_err[c]);
        u32 rc = __ldcg(&vs->rescored_cnt[c]);
        u32 um = __ldcg(&vs->uncertain_mask);
        float max_row_s_sq = __ldcg(&vs->max_row_s_sq);
        float xh_sq = __ldcg(&vs->col_x_hat_sq[c]);
        float dx_sq = __ldcg(&vs->col_dx_sq[c]);
        float xs_sq = __ldcg(&vs->col_xs_err_sq[c]);
        float sum_sq = __ldcg(&vs->sum_sq_err[c]);
        float cs_bound = sqrtf(fmaxf(0.0f, max_row_s_sq)) * (
            sqrtf(12.01f * fmaxf(0.0f, xh_sq))
            + sqrtf(96.01f * fmaxf(0.0f, dx_sq))
            + sqrtf(fmaxf(0.0f, xs_sq))
        );
        float sigma_sq = (rc > 0u) ? (sum_sq / (float)rc) : 0.0f;
        float sigma_err = sqrtf(fmaxf(0.0f, sigma_sq));
        float emp_bound = fmaxf(1.5f * merr, 5.5f * sigma_err);
        float err_bound = fminf(cs_bound, emp_bound);
        bool finite_ok = isfinite(best_ex) && isfinite(th) && isfinite(merr) && isfinite(sum_sq)
            && isfinite(max_row_s_sq) && isfinite(xh_sq) && isfinite(dx_sq) && isfinite(xs_sq)
            && isfinite(cs_bound) && isfinite(emp_bound);
        bool emp_ok = (rc >= 64u) && (merr > 0.0f) && (sigma_err > 0.0f) && (best_ex > th + err_bound);
        bool sound = (rc > 0u) && (
            (rc >= n_rows)
            || (finite_ok && ((best_ex > th + cs_bound) || emp_ok))
        );
        double sum_ex = 0.0;
        double sum_ap = 0.0;
        if (do_pmax && sound && ((um & (1u << c)) == 0u)) {
            u32 nb_cta = gridDim.x < 128u ? gridDim.x : 128u;
            for (u32 b = lane; b < nb_cta; b += 32u) {
                sum_ap += __ldcg(&vs->lse.rescore.ap_s[c][b]);
                float bm = __ldcg(&vs->lse.rescore.ex_m[c][b]);
                float bs = __ldcg(&vs->lse.rescore.ex_s[c][b]);
                if (bs > 0.0f && isfinite(bm)) {
                    sum_ex += (double)bs * exp((double)bm - (double)best_ex);
                }
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) {
                sum_ap += shfl_xor_f64_dev(sum_ap, o);
                sum_ex += shfl_xor_f64_dev(sum_ex, o);
            }
        }
        if (lane == 0u) {
            if (!sound) {
                atomicOr(&vs->uncertain_mask, 1u << c);
            } else if ((um & (1u << c)) == 0u) {
                if (out_token_ids) {
                    out_token_ids[c] = best_id;
                }
                if (do_pmax) {
                    float ref_m = vs->approx_ref[c];
                    double tot_ap = vs->approx_sum[c];
                    double tail_ref = (rc >= n_rows) ? 0.0 : fmax(0.0, tot_ap - sum_ap);
                    double tail_ex = (tail_ref > 0.0 && isfinite(ref_m))
                        ? (tail_ref * exp((double)ref_m - (double)best_ex))
                        : 0.0;
                    double denom = sum_ex + tail_ex;
                    out_pmax[c] = (denom > 0.0 && isfinite(denom)) ? (float)(1.0 / denom) : 1.0f;
                }
            }
        }
    }
    __threadfence_block();
    __syncthreads();
    {
        u64 vs_start = ((u64)vs + 127ull) & ~127ull;
        u64 vs_end = ((u64)vs + 32768ull) & ~127ull;
        for (u64 addr = vs_start + (u64)tid * 128ull; addr < vs_end; addr += 512ull * 128ull) {
            l2_discard_128((const void*)addr);
        }
        if (__ldcg(&vs->uncertain_mask) == 0u) {
            u64 q8_start = ((u64)x_u32 + 127ull) & ~127ull;
            u64 q8_end = ((u64)x_u32 + (u64)m * (u64)(k >> 5) * 36ull) & ~127ull;
            for (u64 addr = q8_start + (u64)tid * 128ull; addr < q8_end; addr += 512ull * 128ull) {
                l2_discard_128((const void*)addr);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_vhead_exact_fallback(
    const u8* __restrict__ w_mxfp8,
    const Q81Block* __restrict__ x_q8,
    float* __restrict__ y,
    const VHeadScratch* __restrict__ vs,
    u32 n_rows,
    u32 n_chunks,
    u32 m,
    u32 k,
    u64 ld_y,
    u32 pdl
) {
    (void)n_chunks;
    u64 pol = l2_evict_first_policy();
    pdl_wait(pdl);
    u32 mask = __ldcg(&vs->uncertain_mask);
    if (mask == 0u) {
        pdl_launch_dependents(pdl);
        return;
    }
    const u32* x_u32 = pdl_coherent((const u32*)x_q8);
    __shared__ float s_part[8 * 16 * 9];
    u32 tid = threadIdx.x;
    u32 wp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 nb = k >> 5;
    u32 xwords = nb * 9u;
    u64 rb = (u64)(k >> 7) * 132ull;
    const u32* xg = (g < m) ? (x_u32 + (u64)g * (u64)xwords) : 0;
    const u32* x0 = (2u * t < m) ? (x_u32 + (u64)(2u * t) * (u64)xwords) : 0;
    const u32* x1 = (2u * t + 1u < m) ? (x_u32 + (u64)(2u * t + 1u) * (u64)xwords) : 0;
    const float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 steps = (nb + 7u) >> 3;

    for (u32 row0 = blockIdx.x * 16u; row0 < n_rows; row0 += gridDim.x * 16u) {
        u32 ra = (row0 + g < n_rows) ? (row0 + g) : (n_rows - 1u);
        u32 rb_idx = (row0 + 8u + g < n_rows) ? (row0 + 8u + g) : (n_rows - 1u);
        const u8* wra = w_mxfp8 + (u64)ra * rb;
        const u8* wrb = w_mxfp8 + (u64)rb_idx * rb;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (u32 mi = 0u; mi < steps; ++mi) {
            u32 u = wp + 8u * mi;
            if (u >= nb) break;
            const u8* ba = wra + (u64)(u >> 2) * 132ull;
            const u8* qa = ba + 4u + 32u * (u & 3u) + 4u * t;
            u32 wa0 = ld_stream_ef_u32(qa, pol);
            u32 wa1 = ld_stream_ef_u32(qa + 16u, pol);
            const u8* bb = wrb + (u64)(u >> 2) * 132ull;
            const u8* qb = bb + 4u + 32u * (u & 3u) + 4u * t;
            u32 wb0 = ld_stream_ef_u32(qb, pol);
            u32 wb1 = ld_stream_ef_u32(qb + 16u, pol);
            u32 a0[4] = {
                mx_e4m3x2_half2(wa0),
                mx_e4m3x2_half2(wb0),
                mx_e4m3x2_half2(wa0 >> 16),
                mx_e4m3x2_half2(wb0 >> 16)
            };
            u32 a1[4] = {
                mx_e4m3x2_half2(wa1),
                mx_e4m3x2_half2(wb1),
                mx_e4m3x2_half2(wa1 >> 16),
                mx_e4m3x2_half2(wb1 >> 16)
            };
            float dwa = ue8m0_to_f32(__ldg(ba + (u & 3u)));
            float dwb = ue8m0_to_f32(__ldg(bb + (u & 3u)));
            u32 q0 = xg ? xg[9u * u + 1u + t] : 0u;
            u32 q1 = xg ? xg[9u * u + 5u + t] : 0u;
            float d0 = x0 ? f16_to_f32((u16)(x0[9u * u] & 0xffffu)) : 0.0f;
            float d1 = x1 ? f16_to_f32((u16)(x1[9u * u] & 0xffffu)) : 0.0f;
            u32 b00, b01, b10, b11;
            mx_s8x4_half2(q0, b00, b01);
            mx_s8x4_half2(q1, b10, b11);
            float c[4];
            mx_mma_f16_k16(c, a0, b00, b01, kZero);
            mx_mma_f16_k16(c, a1, b10, b11, c);
            if ((mi & 1u) == 0u) {
                acc0[0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc0[0]);
                acc0[1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc0[1]);
                acc0[2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc0[2]);
                acc0[3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc0[3]);
            } else {
                acc1[0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc1[0]);
                acc1[1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc1[1]);
                acc1[2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc1[2]);
                acc1[3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc1[3]);
            }
        }
#pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            u32 col = 2u * t + (q & 1u);
            u32 row = 8u * (q >> 1) + g;
            s_part[(col * 16u + row) * 9u + wp] = __fadd_rn(acc0[q], acc1[q]);
        }
        __syncthreads();
        if (tid < 128u) {
            u32 row_l = tid & 15u;
            u32 col = tid >> 4;
            if (col < m && (mask & (1u << col)) && row0 + row_l < n_rows) {
                const float* p = s_part + (col * 16u + row_l) * 9u;
                float r0 = __fadd_rn(__fadd_rn(p[0], p[4]), __fadd_rn(p[2], p[6]));
                float r1 = __fadd_rn(__fadd_rn(p[1], p[5]), __fadd_rn(p[3], p[7]));
                y[(u64)col * ld_y + (u64)(row0 + row_l)] = __fadd_rn(r0, r1);
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_vhead_argmax_cols(
    const float* __restrict__ y,
    const VHeadScratch* __restrict__ vs,
    u32* __restrict__ out_token_ids,
    float* __restrict__ out_pmax,
    u32 n_rows,
    u32 m,
    u64 ld_y,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 col = blockIdx.x;
    if (col >= m) {
        pdl_launch_dependents(pdl);
        return;
    }
    if (vs && ((__ldcg(&vs->uncertain_mask) & (1u << col)) == 0u)) {
        pdl_launch_dependents(pdl);
        return;
    }
    const float* row_y = y + (u64)col * ld_y;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    float bv = __int_as_float(0xff800000);
    u32 bi = 0xffffffffu;
    u32 n4 = n_rows >> 2;
    const float4* row_y4 = (const float4*)row_y;
    for (u32 i = tid; i < n4; i += blockDim.x) {
        float4 v = row_y4[i];
        u32 base = i << 2;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1u < bi)) { bv = v.y; bi = base + 1u; }
        if (v.z > bv || (v.z == bv && base + 2u < bi)) { bv = v.z; bi = base + 2u; }
        if (v.w > bv || (v.w == bv && base + 3u < bi)) { bv = v.w; bi = base + 3u; }
    }
    for (u32 i = (n4 << 2) + tid; i < n_rows; i += blockDim.x) {
        float v = row_y[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ u32 si[8];
    __shared__ float s_best_v;
    __shared__ double s_exp_sum[8];
    if (lane == 0u) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0u) {
        float rv = (lane < 8u) ? sv[lane] : __int_as_float(0xff800000);
        u32 ri = (lane < 8u) ? si[lane] : 0xffffffffu;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0u) {
            s_best_v = rv;
            if (out_token_ids) {
                out_token_ids[col] = (ri == 0xffffffffu) ? 0u : ri;
            }
        }
    }
    if (out_pmax) {
        __syncthreads();
        float row_max = s_best_v;
        if (!isfinite(row_max)) {
            if (tid == 0u) out_pmax[col] = 0.0f;
        } else {
            double lsum = 0.0;
            for (u32 i = tid; i < n4; i += blockDim.x) {
                float4 v = row_y4[i];
                if (isfinite(v.x)) lsum += exp((double)v.x - (double)row_max);
                if (isfinite(v.y)) lsum += exp((double)v.y - (double)row_max);
                if (isfinite(v.z)) lsum += exp((double)v.z - (double)row_max);
                if (isfinite(v.w)) lsum += exp((double)v.w - (double)row_max);
            }
            for (u32 i = (n4 << 2) + tid; i < n_rows; i += blockDim.x) {
                float v = row_y[i];
                if (isfinite(v)) lsum += exp((double)v - (double)row_max);
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) lsum += shfl_xor_f64_dev(lsum, o);
            if (lane == 0u) s_exp_sum[warp] = lsum;
            __syncthreads();
            if (warp == 0u) {
                double tot = (lane < 8u) ? s_exp_sum[lane] : 0.0;
#pragma unroll
                for (i32 o = 4; o > 0; o >>= 1) tot += shfl_xor_f64_dev(tot, o);
                if (lane == 0u) {
                    out_pmax[col] = (tot > 0.0 && isfinite(tot)) ? (float)(1.0 / tot) : 1.0f;
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ double splitmix64_f64_dev(u64 seed, u64 step) {
    u64 z = seed + step * 0x9e3779b97f4a7c15ull + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / (double)(1ull << 53));
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_sample_logits_top64_f32(
    const float* __restrict__ y,
    const VHeadScratch* __restrict__ vs,
    u32* __restrict__ out_token_ids,
    float* __restrict__ out_pmax,
    u32 n_rows,
    u32 m,
    u64 ld_y,
    float temperature,
    float top_p,
    u32 top_k,
    float min_p,
    u64 seed,
    u64 base_step,
    u32 pdl
) {
    constexpr u32 CAP = 1024u;
    pdl_wait(pdl);
    u32 col = blockIdx.x;
    if (col >= m) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    if (n_rows == 0u) {
        if (tid == 0u) {
            out_token_ids[col] = 0xffffffffu;
            if (out_pmax != nullptr) out_pmax[col] = 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    __shared__ double c_p[CAP];
    __shared__ float c_val[CAP];
    __shared__ u32 c_id[CAP];
    __shared__ float s_f[8];
    __shared__ u32 s_u[8];
    __shared__ double s_d0[8];
    __shared__ double s_d1[8];
    __shared__ double s_d2[8];
    __shared__ double s_d3[8];
    __shared__ float s_best_val;
    __shared__ u32 s_best_idx;
    __shared__ u32 s_n_finite;
    __shared__ u32 s_total_cand;
    __shared__ float s_tot_raw;
    __shared__ double s_prob_sum;
    __shared__ double s_fast_sum;
    __shared__ double s_exact_sum;
    __shared__ double s_tail_hi;

    const float* row_y = y + (u64)col * ld_y;
    bool aligned4 = (((u64)row_y & 15ull) == 0ull);
    u32 n4 = aligned4 ? (n_rows >> 2) : 0u;
    const float4* row_y4 = (const float4*)row_y;

    float bv = __int_as_float(0xff800000);
    u32 bi = 0xffffffffu;
    u32 local_nan = 0u;
    u32 local_fin = 0u;

    for (u32 i = tid; i < n4; i += 256u) {
        float4 v = row_y4[i];
        u32 base = i << 2;
        if (isnan(v.x) || isnan(v.y) || isnan(v.z) || isnan(v.w)) local_nan = 1u;
        if (isfinite(v.x)) local_fin += 1u;
        if (isfinite(v.y)) local_fin += 1u;
        if (isfinite(v.z)) local_fin += 1u;
        if (isfinite(v.w)) local_fin += 1u;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1u < bi)) { bv = v.y; bi = base + 1u; }
        if (v.z > bv || (v.z == bv && base + 2u < bi)) { bv = v.z; bi = base + 2u; }
        if (v.w > bv || (v.w == bv && base + 3u < bi)) { bv = v.w; bi = base + 3u; }
    }
    for (u32 i = (n4 << 2) + tid; i < n_rows; i += 256u) {
        float v = row_y[i];
        if (isnan(v)) local_nan = 1u;
        if (isfinite(v)) local_fin += 1u;
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }

#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
        local_fin += __shfl_xor_sync(0xffffffffu, local_fin, o);
    }
    if (lane == 0u) {
        s_f[warp] = bv;
        s_u[warp] = bi;
        s_d0[warp] = (double)local_fin;
    }
    bool any_nan = (__syncthreads_or(local_nan != 0u) != 0);
    if (warp == 0u) {
        float rv = (lane < 8u) ? s_f[lane] : __int_as_float(0xff800000);
        u32 ri = (lane < 8u) ? s_u[lane] : 0xffffffffu;
        u32 rf = (lane < 8u) ? (u32)s_d0[lane] : 0u;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
            rf += __shfl_xor_sync(0xffffffffu, rf, o);
        }
        if (lane == 0u) {
            s_best_val = rv;
            s_best_idx = ri;
            s_n_finite = rf;
            s_total_cand = 0u;
        }
    }
    __syncthreads();

    float best_val = s_best_val;
    u32 best_idx = s_best_idx;
    u32 n_finite = s_n_finite;
    if (any_nan || !isfinite(best_val) || best_idx == 0xffffffffu) {
        if (tid == 0u) {
            out_token_ids[col] = 0xffffffffu;
            if (out_pmax != nullptr) out_pmax[col] = 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    bool vh_active = (vs != nullptr) && ((__ldcg(&vs->uncertain_mask) & (1u << col)) == 0u);
    u32 vh_rc = vh_active ? __ldcg(&vs->rescored_cnt[col]) : n_rows;
    bool vh_partial = vh_active && (vh_rc < n_rows);
    float vh_thr = __int_as_float(0xff800000);
    float vh_err_bound = 0.0f;
    float vh_safe_thr = __int_as_float(0xff800000);
    if (vh_partial) {
        float th = __ldcg(&vs->thr[col]);
        float merr = __ldcg(&vs->max_abs_err[col]);
        float max_row_s_sq = __ldcg(&vs->max_row_s_sq);
        float xh_sq = __ldcg(&vs->col_x_hat_sq[col]);
        float dx_sq = __ldcg(&vs->col_dx_sq[col]);
        float xs_sq = __ldcg(&vs->col_xs_err_sq[col]);
        float sum_sq = __ldcg(&vs->sum_sq_err[col]);
        float cs_bound = sqrtf(fmaxf(0.0f, max_row_s_sq)) * (
            sqrtf(12.01f * fmaxf(0.0f, xh_sq))
            + sqrtf(96.01f * fmaxf(0.0f, dx_sq))
            + sqrtf(fmaxf(0.0f, xs_sq))
        );
        float sigma_sq = (vh_rc > 0u) ? (sum_sq / (float)vh_rc) : 0.0f;
        float sigma_err = sqrtf(fmaxf(0.0f, sigma_sq));
        float emp_bound = fmaxf(1.5f * merr, 5.5f * sigma_err);
        bool emp_valid = (vh_rc >= 64u) && (merr > 0.0f) && (sigma_err > 0.0f) && isfinite(emp_bound);
        float err_bound = emp_valid ? fminf(cs_bound, emp_bound) : cs_bound;
        bool bound_ok = isfinite(th) && isfinite(cs_bound) && isfinite(err_bound) && (err_bound >= 0.0f);
        vh_thr = bound_ok ? th : __int_as_float(0x7f800000);
        vh_err_bound = bound_ok ? err_bound : __int_as_float(0x7f800000);
        vh_safe_thr = bound_ok ? (th + err_bound) : __int_as_float(0x7f800000);
    }

    if (temperature <= 0.0f) {
        if (vh_partial && best_val <= vh_safe_thr) {
            if (tid == 0u) {
                out_token_ids[col] = 0xffffffffu;
                if (out_pmax != nullptr) out_pmax[col] = 0.0f;
            }
            pdl_launch_dependents(pdl);
            return;
        }
        float cut = best_val - 20.0f;
        float rsum = 0.0f;
        for (u32 i = tid; i < n4; i += 256u) {
            float4 v = row_y4[i];
            if (v.x > cut) rsum += expf(v.x - best_val);
            if (v.y > cut) rsum += expf(v.y - best_val);
            if (v.z > cut) rsum += expf(v.z - best_val);
            if (v.w > cut) rsum += expf(v.w - best_val);
        }
        for (u32 i = (n4 << 2) + tid; i < n_rows; i += 256u) {
            float v = row_y[i];
            if (v > cut) rsum += expf(v - best_val);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
        if (lane == 0u) s_f[warp] = rsum;
        __syncthreads();
        if (warp == 0u) {
            float tr = (lane < 8u) ? s_f[lane] : 0.0f;
#pragma unroll
            for (i32 o = 4; o > 0; o >>= 1) tr += __shfl_xor_sync(0xffffffffu, tr, o);
            if (lane == 0u) {
                float p_max = (tr > 0.0f) ? (1.0f / tr) : 1.0f;
                out_token_ids[col] = best_idx;
                if (out_pmax != nullptr) out_pmax[col] = p_max;
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    double inv_t = 1.0 / fmax((double)temperature, 1.0e-6);
    double scaled_max = (double)best_val * inv_t;
    double mp = fmin(fmax((double)min_p, 0.0), 1.0);
    double tp = fmin(fmax((double)top_p, 0.0), 1.0);
    double min_p_cut = (mp > 0.0) ? (log(mp) - 1.0e-9) : -1.0e300;
    double fast_cut = (mp > 0.0) ? fmax(min_p_cut, -30.0) : -14.0;
    double tail_shift = (vh_partial && isfinite(vh_err_bound)) ? (double)vh_err_bound : 0.0;
    double raw_cut_pmax = (double)best_val - 20.5;
    double raw_cut_prob = (double)best_val - 31.0 / inv_t - tail_shift;
    double raw_cut_any = fmin(raw_cut_pmax, raw_cut_prob);

    float rsum = 0.0f;
    double psum = 0.0;
    double fsum = 0.0;
    double esum = 0.0;
    double thi_sum = 0.0;

    auto visit_val = [&](u32 idx, float v) {
        if ((double)v > raw_cut_any && isfinite(v)) {
            float d_raw = v - best_val;
            if (d_raw > -20.0f) {
                rsum += expf(d_raw);
            }
            double d_t = (double)v * inv_t - scaled_max;
            if (d_t > -30.0) {
                double p = exp(d_t);
                psum += p;
                if (!vh_partial || v >= vh_thr) {
                    esum += p;
                }
                if (d_t >= fast_cut) {
                    fsum += p;
                    u32 slot = atomicAdd(&s_total_cand, 1u);
                    if (slot < CAP) {
                        c_id[slot] = idx;
                        c_val[slot] = v;
                        c_p[slot] = p;
                    }
                }
            }
            if (vh_partial && v < vh_thr && isfinite(vh_safe_thr)) {
                double v_hi = (double)v + tail_shift;
                double d_hi = v_hi * inv_t - scaled_max;
                if (d_hi > -30.0) {
                    thi_sum += exp(d_hi);
                }
            }
        }
    };

    for (u32 i = tid; i < n4; i += 256u) {
        float4 v = row_y4[i];
        u32 base = i << 2;
        visit_val(base + 0u, v.x);
        visit_val(base + 1u, v.y);
        visit_val(base + 2u, v.z);
        visit_val(base + 3u, v.w);
    }
    for (u32 i = (n4 << 2) + tid; i < n_rows; i += 256u) {
        visit_val(i, row_y[i]);
    }

#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
        psum += shfl_xor_f64_dev(psum, o);
        fsum += shfl_xor_f64_dev(fsum, o);
        esum += shfl_xor_f64_dev(esum, o);
        thi_sum += shfl_xor_f64_dev(thi_sum, o);
    }
    if (lane == 0u) {
        s_f[warp] = rsum;
        s_d0[warp] = psum;
        s_d1[warp] = fsum;
        s_d2[warp] = esum;
        s_d3[warp] = thi_sum;
    }
    __syncthreads();

    if (warp == 0u) {
        float tr = (lane < 8u) ? s_f[lane] : 0.0f;
        double tp_sum = (lane < 8u) ? s_d0[lane] : 0.0;
        double tf_sum = (lane < 8u) ? s_d1[lane] : 0.0;
        double te_sum = (lane < 8u) ? s_d2[lane] : 0.0;
        double tt_sum = (lane < 8u) ? s_d3[lane] : 0.0;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            tr += __shfl_xor_sync(0xffffffffu, tr, o);
            tp_sum += shfl_xor_f64_dev(tp_sum, o);
            tf_sum += shfl_xor_f64_dev(tf_sum, o);
            te_sum += shfl_xor_f64_dev(te_sum, o);
            tt_sum += shfl_xor_f64_dev(tt_sum, o);
        }
        if (lane == 0u) {
            s_tot_raw = tr;
            s_prob_sum = tp_sum;
            s_fast_sum = tf_sum;
            s_exact_sum = te_sum;
            s_tail_hi = tt_sum;
        }
    }
    __syncthreads();

    float p_max = (s_tot_raw > 0.0f) ? (1.0f / s_tot_raw) : 1.0f;
    u32 total_cand = s_total_cand;
    double prob_sum = s_prob_sum;
    double fast_sum = s_fast_sum;
    double u_unit = splitmix64_f64_dev(seed, base_step + (u64)col);

    u32 req_k = (top_k < n_finite) ? top_k : n_finite;
    bool top_k_ok = (top_k == 0u) || (total_cand >= req_k);
    bool fast_sufficient = false;
    if (mp > 0.0) {
        fast_sufficient = (fast_cut <= min_p_cut) && (total_cand > 0u);
    } else if (tp < 1.0) {
        fast_sufficient = (fast_sum >= (tp + 1.0e-12) * prob_sum) && (total_cand > 0u);
    } else if (top_k == 0u) {
        fast_sufficient = (fast_sum >= (u_unit + 1.0e-12) * prob_sum) && (total_cand > 0u);
    } else {
        fast_sufficient = top_k_ok && (total_cand > 0u);
    }

    if (total_cand == 0u || total_cand > CAP || !(prob_sum > 0.0) || !isfinite(prob_sum) || !fast_sufficient) {
        if (tid == 0u) {
            out_token_ids[col] = 0xffffffffu;
            if (out_pmax != nullptr) out_pmax[col] = p_max;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 pad_n = 2u;
    while (pad_n < total_cand) pad_n <<= 1;

    double inv_sum = 1.0 / prob_sum;
    for (u32 i = tid; i < total_cand; i += 256u) {
        c_p[i] *= inv_sum;
    }
    for (u32 i = total_cand + tid; i < pad_n; i += 256u) {
        c_p[i] = -1.0;
        c_val[i] = __int_as_float(0xff800000);
        c_id[i] = 0xffffffffu;
    }
    __syncthreads();

    for (u32 sz = 2u; sz <= pad_n; sz <<= 1) {
        for (u32 stride = sz >> 1; stride > 0u; stride >>= 1) {
            for (u32 pair_idx = tid; pair_idx < (pad_n >> 1); pair_idx += 256u) {
                u32 lo = ((pair_idx & ~(stride - 1u)) << 1) | (pair_idx & (stride - 1u));
                u32 hi = lo + stride;
                bool asc_dir = ((lo & sz) != 0u);
                double plo = c_p[lo];
                double phi = c_p[hi];
                u32 ilo = c_id[lo];
                u32 ihi = c_id[hi];
                bool hi_better = (phi > plo) || (phi == plo && ihi < ilo);
                if (hi_better != asc_dir) {
                    c_p[lo] = phi;
                    c_p[hi] = plo;
                    c_id[lo] = ihi;
                    c_id[hi] = ilo;
                    float vlo = c_val[lo];
                    c_val[lo] = c_val[hi];
                    c_val[hi] = vlo;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        u32 keep = total_cand;
        if (top_k > 0u && keep > top_k) {
            keep = top_k;
        }
        u32 keep_after_tk = keep;
        double top_prob = c_p[0];
        if (mp > 0.0) {
            double thresh = top_prob * mp;
            u32 k_mp = keep;
            for (u32 i = 0u; i < keep; ++i) {
                if (c_p[i] < thresh) {
                    k_mp = i;
                    break;
                }
            }
            keep = (k_mp > 1u) ? k_mp : 1u;
        }
        u32 keep_after_mp = keep;
        if (tp < 1.0) {
            double cum = 0.0;
            u32 k_tp = keep;
            for (u32 i = 0u; i < keep; ++i) {
                cum += c_p[i];
                if (cum >= tp) {
                    k_tp = i + 1u;
                    break;
                }
            }
            keep = (k_tp > 1u) ? k_tp : 1u;
        }
        bool vh_ok = true;
        bool pure_temp_done = false;
        u32 pure_temp_tok = 0xffffffffu;
        if (vh_partial) {
            double exact_sum = s_exact_sum;
            double tail_hi = s_tail_hi;
            double psum_lo = exact_sum;
            double psum_hi = exact_sum + tail_hi + (double)n_rows * 1.0e-13;
            if (!isfinite(vh_thr) || !isfinite(vh_safe_thr) || !(psum_lo > 0.0) || !isfinite(psum_hi)) {
                vh_ok = false;
            }
            if (vh_ok && !(top_k == 0u && mp <= 0.0 && tp >= 1.0)) {
                float min_kept_val = c_val[0];
                for (u32 i = 1u; i < keep; ++i) {
                    min_kept_val = fminf(min_kept_val, c_val[i]);
                }
                if (min_kept_val <= vh_safe_thr) {
                    vh_ok = false;
                }
            }
            if (vh_ok && mp > 0.0) {
                double mp_logit_thr = (double)best_val + log(mp) / inv_t;
                bool tk_capped = (top_k > 0u) && (keep_after_mp == keep_after_tk)
                    && (keep_after_tk == top_k) && (c_val[keep_after_mp - 1u] > vh_safe_thr);
                if (!tk_capped && mp_logit_thr <= (double)vh_safe_thr) {
                    vh_ok = false;
                }
            }
            if (vh_ok && tp < 1.0) {
                double target_lo = tp * psum_lo;
                double target_hi = tp * psum_hi;
                double w_cum = 0.0;
                u32 k_lo = keep_after_mp;
                u32 k_hi = keep_after_mp;
                bool hit_lo = false;
                bool hit_hi = false;
                for (u32 i = 0u; i < keep_after_mp; ++i) {
                    if (c_val[i] <= vh_safe_thr) {
                        vh_ok = false;
                        break;
                    }
                    w_cum += c_p[i] * prob_sum;
                    if (!hit_lo && w_cum >= target_lo) {
                        k_lo = (i + 1u > 1u) ? (i + 1u) : 1u;
                        hit_lo = true;
                    }
                    if (!hit_hi && w_cum >= target_hi) {
                        k_hi = (i + 1u > 1u) ? (i + 1u) : 1u;
                        hit_hi = true;
                        break;
                    }
                }
                if (vh_ok) {
                    if (k_lo != k_hi || k_lo != keep) {
                        vh_ok = false;
                    } else if (!hit_hi && mp <= 0.0 && (top_k == 0u || !top_k_ok)) {
                        vh_ok = false;
                    }
                }
            }
            if (vh_ok && top_k == 0u && mp <= 0.0 && tp >= 1.0) {
                double u_lo = u_unit * psum_lo;
                double u_hi = u_unit * psum_hi;
                double w_acc = 0.0;
                u32 pick_lo = 0xffffffffu;
                u32 pick_hi = 0xffffffffu;
                for (u32 i = 0u; i < keep; ++i) {
                    if (c_val[i] <= vh_safe_thr) {
                        break;
                    }
                    w_acc += c_p[i] * prob_sum;
                    if (pick_lo == 0xffffffffu && w_acc >= u_lo) {
                        pick_lo = c_id[i];
                    }
                    if (pick_hi == 0xffffffffu && w_acc >= u_hi) {
                        pick_hi = c_id[i];
                        break;
                    }
                }
                if (pick_lo == 0xffffffffu || pick_lo != pick_hi) {
                    vh_ok = false;
                } else {
                    pure_temp_done = true;
                    pure_temp_tok = pick_lo;
                }
            }
        }
        if (!vh_ok) {
            out_token_ids[col] = 0xffffffffu;
            if (out_pmax != nullptr) out_pmax[col] = p_max;
        } else if (pure_temp_done) {
            out_token_ids[col] = pure_temp_tok;
            if (out_pmax != nullptr) out_pmax[col] = p_max;
        } else {
            double kept_sum = 1.0;
            if (!(top_k == 0u && mp <= 0.0 && tp >= 1.0)) {
                kept_sum = 0.0;
                for (u32 i = 0u; i < keep; ++i) {
                    kept_sum += c_p[i];
                }
            }
            double u = u_unit * kept_sum;
            double acc = 0.0;
            u32 picked = (keep > 0u) ? c_id[keep - 1u] : best_idx;
            for (u32 i = 0u; i < keep; ++i) {
                acc += c_p[i];
                if (acc >= u) {
                    picked = c_id[i];
                    break;
                }
            }
            out_token_ids[col] = picked;
            if (out_pmax != nullptr) out_pmax[col] = p_max;
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ u32 f32x4_to_fp8x4(float a, float b, float c, float d) {
    u16 lo = m5_f32x2_to_fp8x2_e4m3(a, b);
    u16 hi = m5_f32x2_to_fp8x2_e4m3(c, d);
    return (u32)lo | ((u32)hi << 16u);
}

__device__ __forceinline__ void sdsa_mma_e4m3_f32(
    float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const u32 unit = 0x7fu;
    const u16 z = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(unit), "h"(z), "h"(z), "r"(unit), "h"(z), "h"(z)
    );
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void sdsa_idx_scores_qmma(
    const float* qf,
    const float* qw,
    const u8* kv_pages,
    const u32* block_tables,
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    float* scores_out,
    u32 num_queries,
    u32 max_kv_len,
    u32 scores_stride,
    u32 idx_heads,
    u32 idx_dim,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 idx_offset_in_page,
    u32 block_table_stride,
    u32 causal,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 k_base = blockIdx.x * 64u;
    u32 q_base = blockIdx.y * 64u;
    if (q_base >= num_queries || k_base >= max_kv_len) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 q_cnt = num_queries - q_base;
    if (q_cnt > 64u) q_cnt = 64u;
    u32 k_cnt = max_kv_len - k_base;
    if (k_cnt > 64u) k_cnt = 64u;
    u32 k_write = (scores_stride > k_base) ? (scores_stride - k_base) : 0u;
    if (k_write > k_cnt) k_write = k_cnt;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 group = lane >> 2;
    u32 t4 = lane & 3u;

    __shared__ u32 s_valid_end[64];
    __shared__ u32 s_seq[64];
    __shared__ float s_qw[64][4];
    __shared__ float s_sk[64];
    __shared__ u32 s_same_seq;
    __shared__ u32 s_max_valid;
    __shared__ union {
        struct {
            u32 k[64][33];
            u32 q[64][33];
        } tile;
        float out[64][64];
    } smem;

    if (tid == 0u) {
        s_same_seq = 1u;
        s_max_valid = 0u;
    }
    __syncthreads();

    u32 seq0 = seq_ids ? seq_ids[q_base] : 0u;
    if (tid < q_cnt) {
        u32 tq = q_base + tid;
        u32 seq = seq_ids ? seq_ids[tq] : 0u;
        s_seq[tid] = seq;
        u32 kv_len = kv_lens[seq];
        u32 q_pos = q_positions ? q_positions[tq] : (kv_len > 0u ? kv_len - 1u : 0u);
        u32 ve = kv_len;
        if (causal && q_pos + 1u < ve) ve = q_pos + 1u;
        s_valid_end[tid] = ve;
        atomicMax(&s_max_valid, ve);
        if (seq != seq0) atomicExch(&s_same_seq, 0u);
    } else if (tid < 64u) {
        s_seq[tid] = 0u;
        s_valid_end[tid] = 0u;
    }
    for (u32 i = tid; i < 256u; i += 128u) {
        u32 qi = i >> 2;
        u32 h = i & 3u;
        s_qw[qi][h] = (qi < q_cnt) ? qw[(u64)(q_base + qi) * 4ull + h] : 0.0f;
    }
    __syncthreads();

    if (k_base >= s_max_valid) {
        if (k_write == 64u && (scores_stride & 3u) == 0u && (((u64)(scores_out + k_base) & 15ull) == 0ull)) {
            float4 neg = make_float4(-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f);
            u32 total_f4 = q_cnt * 16u;
            for (u32 i = tid; i < total_f4; i += 128u) {
                u32 qi = i >> 4;
                u32 c4 = i & 15u;
                *(float4*)(scores_out + (u64)(q_base + qi) * scores_stride + k_base + c4 * 4u) = neg;
            }
        } else {
            u32 total = q_cnt * k_write;
            for (u32 i = tid; i < total; i += 128u) {
                u32 qi = i / k_write;
                u32 ki = i - qi * k_write;
                scores_out[(u64)(q_base + qi) * scores_stride + k_base + ki] = -3.402823466e+38f;
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    bool tpp_pow2 = (tokens_per_page & (tokens_per_page - 1u)) == 0u;
    u32 tpp_shift = __ffs(tokens_per_page) - 1u;
    u32 tpp_mask = tokens_per_page - 1u;
    bool tpp_384 = (tokens_per_page == 384u);

    if (s_same_seq == 0u) {
        u32 total_pairs = q_cnt * k_cnt;
        for (u32 idx = warp_id; idx < total_pairs; idx += 4u) {
            u32 qi = idx / k_cnt;
            u32 ki = idx - qi * k_cnt;
            u32 tq = q_base + qi;
            u32 t = k_base + ki;
            if (t >= s_valid_end[qi]) {
                if (lane == 0u && t < scores_stride) {
                    scores_out[(u64)tq * scores_stride + t] = -3.402823466e+38f;
                }
                continue;
            }
            u32 page_slot, tok_in_page;
            fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page);
            u32 seq = s_seq[qi];
            u32 page_id = block_tables[(u64)seq * block_table_stride + page_slot];
            const u8* row = kv_pages + (u64)page_id * page_bytes + idx_offset_in_page + (u64)tok_in_page * 132ull;
            float s_k = *((const float*)(row + 128u));
            u32 packed = (((u64)row & 3ull) == 0ull)
                ? ((const u32*)row)[lane]
                : ((u32)row[lane * 4u] | ((u32)row[lane * 4u + 1u] << 8u) | ((u32)row[lane * 4u + 2u] << 16u) | ((u32)row[lane * 4u + 3u] << 24u));
            float kv0, kv1, kv2, kv3;
            fp8x2_to_f32x2((u16)(packed & 0xffffu), kv0, kv1);
            fp8x2_to_f32x2((u16)(packed >> 16u), kv2, kv3);
            float tot = 0.0f;
            #pragma unroll
            for (u32 h = 0u; h < 4u; ++h) {
                const float* qh = qf + ((u64)tq * 4ull + h) * 128ull + lane * 4u;
                float dot = warp_reduce_sum(qh[0] * kv0 + qh[1] * kv1 + qh[2] * kv2 + qh[3] * kv3);
                if (lane == 0u) tot += s_qw[qi][h] * fmaxf(dot, 0.0f);
            }
            if (lane == 0u && t < scores_stride) {
                scores_out[(u64)tq * scores_stride + t] = s_k * tot;
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 kv_len0 = kv_lens[seq0];
    u32 k_load_cnt = (kv_len0 > k_base) ? (kv_len0 - k_base) : 0u;
    if (k_load_cnt > k_cnt) k_load_cnt = k_cnt;
    const u32* bt0 = block_tables + (u64)seq0 * block_table_stride;

    for (u32 ki = warp_id; ki < 64u; ki += 4u) {
        if (ki < k_load_cnt) {
            u32 t = k_base + ki;
            u32 page_slot, tok_in_page;
            fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page);
            u32 page_id = bt0[page_slot];
            const u8* row = kv_pages + (u64)page_id * page_bytes + idx_offset_in_page + (u64)tok_in_page * 132ull;
            u32 word = (((u64)row & 3ull) == 0ull)
                ? ((const u32*)row)[lane]
                : ((u32)row[lane * 4u] | ((u32)row[lane * 4u + 1u] << 8u) | ((u32)row[lane * 4u + 2u] << 16u) | ((u32)row[lane * 4u + 3u] << 24u));
            smem.tile.k[ki][lane] = word;
            if (lane == 0u) s_sk[ki] = *((const float*)(row + 128u));
        } else {
            smem.tile.k[ki][lane] = 0u;
            if (lane == 0u) s_sk[ki] = 0.0f;
        }
    }

    float total[2][4][4];
    #pragma unroll
    for (u32 mt = 0u; mt < 2u; ++mt) {
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            total[mt][nt][0] = 0.0f;
            total[mt][nt][1] = 0.0f;
            total[mt][nt][2] = 0.0f;
            total[mt][nt][3] = 0.0f;
        }
    }

    u32 q_w = (warp_id >> 1) * 32u;
    u32 k_w = (warp_id & 1u) * 32u;

    #pragma unroll
    for (u32 h = 0u; h < 4u; ++h) {
        for (u32 qi = warp_id; qi < 64u; qi += 4u) {
            if (qi < q_cnt) {
                const float* qh = qf + ((u64)(q_base + qi) * 4ull + h) * 128ull;
                float q0, q1, q2, q3;
                if ((((u64)qh) & 15ull) == 0ull) {
                    float4 fv = ((const float4*)qh)[lane];
                    q0 = fv.x; q1 = fv.y; q2 = fv.z; q3 = fv.w;
                } else {
                    const float* qp = qh + lane * 4u;
                    q0 = qp[0]; q1 = qp[1]; q2 = qp[2]; q3 = qp[3];
                }
                smem.tile.q[qi][lane] = f32x4_to_fp8x4(q0, q1, q2, q3);
            } else {
                smem.tile.q[qi][lane] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (u32 mt = 0u; mt < 2u; ++mt) {
            float d[4][4];
            #pragma unroll
            for (u32 nt = 0u; nt < 4u; ++nt) {
                d[nt][0] = 0.0f; d[nt][1] = 0.0f; d[nt][2] = 0.0f; d[nt][3] = 0.0f;
            }
            u32 qr0 = q_w + mt * 16u + group;
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                u32 c0 = ks * 8u + t4;
                u32 a0 = smem.tile.q[qr0][c0];
                u32 a1 = smem.tile.q[qr0 + 8u][c0];
                u32 a2 = smem.tile.q[qr0][c0 + 4u];
                u32 a3 = smem.tile.q[qr0 + 8u][c0 + 4u];
                #pragma unroll
                for (u32 nt = 0u; nt < 4u; ++nt) {
                    u32 kr = k_w + nt * 8u + group;
                    u32 b0 = smem.tile.k[kr][c0];
                    u32 b1 = smem.tile.k[kr][c0 + 4u];
                    sdsa_mma_e4m3_f32(d[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            float w0 = s_qw[qr0][h];
            float w1 = s_qw[qr0 + 8u][h];
            #pragma unroll
            for (u32 nt = 0u; nt < 4u; ++nt) {
                total[mt][nt][0] += w0 * fmaxf(d[nt][0], 0.0f);
                total[mt][nt][1] += w0 * fmaxf(d[nt][1], 0.0f);
                total[mt][nt][2] += w1 * fmaxf(d[nt][2], 0.0f);
                total[mt][nt][3] += w1 * fmaxf(d[nt][3], 0.0f);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (u32 mt = 0u; mt < 2u; ++mt) {
        u32 r0 = q_w + mt * 16u + group;
        u32 r1 = r0 + 8u;
        u32 ve0 = s_valid_end[r0];
        u32 ve1 = s_valid_end[r1];
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            u32 c0 = k_w + nt * 8u + t4 * 2u;
            u32 c1 = c0 + 1u;
            u32 t0 = k_base + c0;
            u32 t1 = k_base + c1;
            float sk0 = s_sk[c0];
            float sk1 = s_sk[c1];
            smem.out[r0][c0] = (t0 < ve0) ? (total[mt][nt][0] * sk0) : -3.402823466e+38f;
            smem.out[r0][c1] = (t1 < ve0) ? (total[mt][nt][1] * sk1) : -3.402823466e+38f;
            smem.out[r1][c0] = (t0 < ve1) ? (total[mt][nt][2] * sk0) : -3.402823466e+38f;
            smem.out[r1][c1] = (t1 < ve1) ? (total[mt][nt][3] * sk1) : -3.402823466e+38f;
        }
    }
    __syncthreads();

    if (k_write == 64u && (scores_stride & 3u) == 0u && (((u64)(scores_out + k_base) & 15ull) == 0ull)) {
        u32 total_f4 = q_cnt * 16u;
        for (u32 i = tid; i < total_f4; i += 128u) {
            u32 qi = i >> 4;
            u32 c4 = i & 15u;
            float4 v = make_float4(
                smem.out[qi][c4 * 4u + 0u],
                smem.out[qi][c4 * 4u + 1u],
                smem.out[qi][c4 * 4u + 2u],
                smem.out[qi][c4 * 4u + 3u]
            );
            *(float4*)(scores_out + (u64)(q_base + qi) * scores_stride + k_base + c4 * 4u) = v;
        }
    } else {
        u32 total_el = q_cnt * k_write;
        for (u32 i = tid; i < total_el; i += 128u) {
            u32 qi = i / k_write;
            u32 ki = i - qi * k_write;
            scores_out[(u64)(q_base + qi) * scores_stride + k_base + ki] = smem.out[qi][ki];
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 4) void sdsa_idx_scores_decode_qmma(
    const float* qf,
    const float* qw,
    const u8* kv_pages,
    const u32* block_tables,
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    float* scores_out,
    u32 num_queries,
    u32 max_kv_len,
    u32 scores_stride,
    u32 idx_heads,
    u32 idx_dim,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 idx_offset_in_page,
    u32 block_table_stride,
    u32 causal,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 k_base = blockIdx.x * 64u;
    u32 q_base = blockIdx.y * 4u;
    if (q_base >= num_queries || k_base >= max_kv_len) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 q_cnt = num_queries - q_base;
    if (q_cnt > 4u) q_cnt = 4u;
    u32 k_cnt = max_kv_len - k_base;
    if (k_cnt > 64u) k_cnt = 64u;
    u32 k_write = (scores_stride > k_base) ? (scores_stride - k_base) : 0u;
    if (k_write > k_cnt) k_write = k_cnt;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    __shared__ u32 s_row_seq[4];
    __shared__ u32 s_row_ve[4];
    if (tid < 4u) {
        if (tid < q_cnt) {
            u32 tq = q_base + tid;
            u32 s = seq_ids ? seq_ids[tq] : 0u;
            u32 klen = kv_lens[s];
            u32 qpos = q_positions ? q_positions[tq] : (klen > 0u ? klen - 1u : 0u);
            u32 ve = klen;
            if (causal && qpos + 1u < ve) ve = qpos + 1u;
            s_row_seq[tid] = s;
            s_row_ve[tid] = ve;
        } else {
            s_row_seq[tid] = 0xffffffffu;
            s_row_ve[tid] = 0u;
        }
    }
    __syncthreads();
    u32 max_ve = s_row_ve[0];
    if (s_row_ve[1] > max_ve) max_ve = s_row_ve[1];
    if (s_row_ve[2] > max_ve) max_ve = s_row_ve[2];
    if (s_row_ve[3] > max_ve) max_ve = s_row_ve[3];

    if (k_base >= max_ve) {
        pdl_launch_dependents(pdl);
        return;
    }

    __shared__ u32 sa[16][36];
    __shared__ u32 sb[64][36];
    __shared__ float sks[64];

    #pragma unroll
    for (u32 step = 0u; step < 4u; ++step) {
        u32 i = step * 128u + tid;
        u32 ar = i >> 5;
        u32 c = i & 31u;
        u32 qi = ar >> 2;
        u32 w = 0u;
        if (qi < q_cnt) {
            const float* qp = qf + ((u64)q_base * 4ull + ar) * 128ull + c * 4u;
            float q0, q1, q2, q3;
            if ((((u64)qp) & 15ull) == 0ull) {
                float4 fv = *(const float4*)qp;
                q0 = fv.x; q1 = fv.y; q2 = fv.z; q3 = fv.w;
            } else {
                q0 = qp[0]; q1 = qp[1]; q2 = qp[2]; q3 = qp[3];
            }
            w = f32x4_to_fp8x4(q0, q1, q2, q3);
        }
        sa[ar][c] = w;
    }

    bool tpp_pow2 = (tokens_per_page & (tokens_per_page - 1u)) == 0u;
    u32 tpp_shift = __ffs(tokens_per_page) - 1u;
    u32 tpp_mask = tokens_per_page - 1u;
    bool tpp_384 = (tokens_per_page == 384u);
    bool tile_single_page = (tokens_per_page >= 64u) && ((tokens_per_page & 63u) == 0u);
    u32 g = lane >> 2;
    u32 t4 = lane & 3u;
    u32 h = g & 3u;
    u32 wbase = warp_id * 16u;

    bool need_pre_sync = false;
    for (u32 pass = 0u; pass < q_cnt; ++pass) {
        u32 cur_seq = s_row_seq[pass];
        bool seen = false;
        for (u32 j = 0u; j < pass; ++j) {
            if (s_row_seq[j] == cur_seq) seen = true;
        }
        if (seen) continue;
        u32 seq_max_ve = 0u;
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            if (r < q_cnt && s_row_seq[r] == cur_seq && s_row_ve[r] > seq_max_ve) {
                seq_max_ve = s_row_ve[r];
            }
        }
        if (k_base >= seq_max_ve) {
            continue;
        }
        if (need_pre_sync) __syncthreads();
        need_pre_sync = true;

        u32 klen_s = kv_lens[cur_seq];
        u32 k_load_cnt = (klen_s > k_base) ? (klen_s - k_base) : 0u;
        if (k_load_cnt > k_cnt) k_load_cnt = k_cnt;
        u32 max_needed = seq_max_ve - k_base;
        if (k_load_cnt > max_needed) k_load_cnt = max_needed;
        const u32* bt = block_tables + (u64)cur_seq * block_table_stride;

        if (tile_single_page) {
            u32 page_slot, tok_in_page0;
            fast_divmod_tpp(k_base, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page0);
            u32 page_id = bt[page_slot];
            const u8* tile_base = kv_pages + (u64)page_id * page_bytes + idx_offset_in_page + (u64)tok_in_page0 * 132ull;
            u32 n_words = k_load_cnt * 33u;
            if ((((u64)tile_base) & 3ull) == 0ull) {
                const u32* src = (const u32*)tile_base;
                u32 kw[17];
                #pragma unroll
                for (u32 step = 0u; step < 17u; ++step) {
                    u32 idx = step * 128u + tid;
                    kw[step] = (idx < n_words) ? __ldg(src + idx) : 0u;
                }
                #pragma unroll
                for (u32 step = 0u; step < 17u; ++step) {
                    u32 idx = step * 128u + tid;
                    if (idx < 2112u) {
                        u32 kk = (idx * 1986u) >> 16;
                        u32 rem = idx - kk * 33u;
                        if (rem < 32u) {
                            sb[kk][rem] = kw[step];
                        } else {
                            sks[kk] = __uint_as_float(kw[step]);
                        }
                    }
                }
            } else {
                for (u32 ki = warp_id; ki < 64u; ki += 4u) {
                    if (ki < k_load_cnt) {
                        const u8* row = tile_base + (u64)ki * 132ull;
                        sb[ki][lane] = (u32)row[lane * 4u]
                            | ((u32)row[lane * 4u + 1u] << 8u)
                            | ((u32)row[lane * 4u + 2u] << 16u)
                            | ((u32)row[lane * 4u + 3u] << 24u);
                        if (lane == 0u) {
                            u32 sk_bits = (u32)row[128u]
                                | ((u32)row[129u] << 8u)
                                | ((u32)row[130u] << 16u)
                                | ((u32)row[131u] << 24u);
                            sks[ki] = __uint_as_float(sk_bits);
                        }
                    } else {
                        sb[ki][lane] = 0u;
                        if (lane == 0u) sks[ki] = 0.0f;
                    }
                }
            }
        } else {
            for (u32 ki = warp_id; ki < 64u; ki += 4u) {
                if (ki < k_load_cnt) {
                    u32 t = k_base + ki;
                    u32 page_slot, tok_in_page;
                    fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, page_slot, tok_in_page);
                    u32 page_id = bt[page_slot];
                    const u8* row = kv_pages + (u64)page_id * page_bytes + idx_offset_in_page + (u64)tok_in_page * 132ull;
                    sb[ki][lane] = (((u64)row & 3ull) == 0ull)
                        ? ((const u32*)row)[lane]
                        : ((u32)row[lane * 4u] | ((u32)row[lane * 4u + 1u] << 8u) | ((u32)row[lane * 4u + 2u] << 16u) | ((u32)row[lane * 4u + 3u] << 24u));
                    if (lane == 0u) {
                        u32 sk_bits = (((u64)row & 3ull) == 0ull)
                            ? *((const u32*)(row + 128u))
                            : ((u32)row[128u] | ((u32)row[129u] << 8u) | ((u32)row[130u] << 16u) | ((u32)row[131u] << 24u));
                        sks[ki] = __uint_as_float(sk_bits);
                    }
                } else {
                    sb[ki][lane] = 0u;
                    if (lane == 0u) sks[ki] = 0.0f;
                }
            }
        }
        __syncthreads();

        float acc[2][4];
        acc[0][0] = 0.0f; acc[0][1] = 0.0f; acc[0][2] = 0.0f; acc[0][3] = 0.0f;
        acc[1][0] = 0.0f; acc[1][1] = 0.0f; acc[1][2] = 0.0f; acc[1][3] = 0.0f;

        #pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            u32 c0 = ks * 8u + t4;
            u32 a0 = sa[g][c0];
            u32 a1 = sa[g + 8u][c0];
            u32 a2 = sa[g][c0 + 4u];
            u32 a3 = sa[g + 8u][c0 + 4u];
            #pragma unroll
            for (u32 j = 0u; j < 2u; ++j) {
                u32 kr = wbase + j * 8u + g;
                u32 b0 = sb[kr][c0];
                u32 b1 = sb[kr][c0 + 4u];
                sdsa_mma_e4m3_f32(acc[j], a0, a1, a2, a3, b0, b1);
            }
        }

        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            u32 r_local = (g >> 2) + 2u * half;
            bool active_row = (r_local < q_cnt) && (s_row_seq[r_local] == cur_seq);
            float w = active_row ? qw[(u64)(q_base + r_local) * 4ull + h] : 0.0f;
            u32 ve = active_row ? s_row_ve[r_local] : 0u;
            #pragma unroll
            for (u32 j = 0u; j < 2u; ++j) {
                #pragma unroll
                for (u32 e = 0u; e < 2u; ++e) {
                    float v = w * fmaxf(acc[j][2u * half + e], 0.0f);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    u32 kk = wbase + j * 8u + 2u * t4 + e;
                    if (h == 0u && active_row && kk < k_write) {
                        u32 t = k_base + kk;
                        scores_out[(u64)(q_base + r_local) * scores_stride + t] =
                            (t < ve) ? (v * sks[kk]) : -3.402823466e+38f;
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void sdsa_idx_key_panels_slice(
    const u8* kv_pages,
    const u32* block_tables,
    const u32* kv_lens,
    u32* panels_out,
    u32 seq_id,
    u32 k_start,
    u32 k_count,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 idx_offset_in_page,
    u32 block_table_stride,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tile = blockIdx.x;
    u32 tile_rel = tile * 128u;
    if (tile_rel >= k_count) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 kv_len = kv_lens[seq_id];
    u32 slice_end = k_start + k_count;
    u32 valid_end = (kv_len < slice_end) ? kv_len : slice_end;
    u32 base = k_start + tile_rel;
    const u32* bt = block_tables + (u64)seq_id * block_table_stride;
    u32* dst = panels_out + (u64)tile * 4224ull;

    bool tpp_pow2 = (tokens_per_page & (tokens_per_page - 1u)) == 0u;
    u32 tpp_shift = __ffs(tokens_per_page) - 1u;
    u32 tpp_mask = tokens_per_page - 1u;
    bool tpp_384 = (tokens_per_page == 384u);

    #pragma unroll 4
    for (u32 j = warp; j < 128u; j += 8u) {
        u32 row_t = base + j;
        u32 word = 0u;
        u32 sc_bits = 0u;
        if (row_t < valid_end) {
            u32 ps, tip;
            fast_divmod_tpp(row_t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, ps, tip);
            u32 page_id = __ldg(bt + ps);
            const u8* row = kv_pages + (u64)page_id * page_bytes + idx_offset_in_page + (u64)tip * 132ull;
            word = (((u64)row & 3ull) == 0ull)
                ? __ldg(((const u32*)row) + lane)
                : ((u32)row[lane * 4u] | ((u32)row[lane * 4u + 1u] << 8u)
                   | ((u32)row[lane * 4u + 2u] << 16u) | ((u32)row[lane * 4u + 3u] << 24u));
            if (lane == 0u) {
                sc_bits = (((u64)(row + 128u) & 3ull) == 0ull)
                    ? __ldg((const u32*)(row + 128u))
                    : ((u32)row[128u] | ((u32)row[129u] << 8u)
                       | ((u32)row[130u] << 16u) | ((u32)row[131u] << 24u));
            }
        }
        dst[((lane >> 2) * 128u + j) * 4u + (lane & 3u)] = word;
        if (lane == 0u) dst[4096u + j] = sc_bits;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void sdsa_idx_query_panels(
    const float* qf,
    uint4* q_panels_out,
    u32 num_queries,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 w = blockIdx.x * 8u + (threadIdx.x >> 5);
    u32 lane = threadIdx.x & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 rq = w * 4u + (g >> 1);
    bool in_bounds = (rq < num_queries);
    const float4* src = (const float4*)qf;
    #pragma unroll
    for (u32 step = 0u; step < 4u; ++step) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (in_bounds) {
            const float4* q = src + ((u64)w * 16ull + (u64)(2u * g)) * 32ull + (u64)(step * 8u + t);
            float4 q0 = q[0];
            float4 q1 = q[32];
            float4 q2 = q[4];
            float4 q3 = q[36];
            v = make_uint4(
                f32x4_to_fp8x4(q0.x, q0.y, q0.z, q0.w),
                f32x4_to_fp8x4(q1.x, q1.y, q1.z, q1.w),
                f32x4_to_fp8x4(q2.x, q2.y, q2.z, q2.w),
                f32x4_to_fp8x4(q3.x, q3.y, q3.z, q3.w)
            );
        }
        q_panels_out[((u64)w * 4ull + step) * 32ull + lane] = v;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void sdsa_idx_panel_scores(
    const uint4* q_panels,
    const float* qw,
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    const u32* k_panels,
    float* scores_out,
    u32 sub_q,
    u32 k_start,
    u32 k_count,
    u32 scores_stride,
    u32 top_k,
    u32 causal,
    u32 stream_stores,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 r0 = blockIdx.y * 32u;
    u32 k_rel0 = blockIdx.x * 128u;
    if (r0 >= sub_q || k_rel0 >= k_count) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;

    __shared__ __align__(16) u32 key[4096];
    __shared__ float scale[128];
    __shared__ u32 s_ve[32];
    __shared__ u32 s_max_ve;

    if (warp == 0u) {
        u32 rq = r0 + lane;
        u32 ve = 0u;
        if (rq < sub_q) {
            u32 seq = seq_ids ? seq_ids[rq] : 0u;
            u32 kv_len = kv_lens[seq];
            u32 q_pos = q_positions ? q_positions[rq] : (kv_len > 0u ? kv_len - 1u : 0u);
            ve = kv_len;
            if (causal && q_pos + 1u < ve) ve = q_pos + 1u;
        }
        s_ve[lane] = ve;
        u32 mve = __reduce_max_sync(0xffffffffu, ve);
        if (lane == 0u) s_max_ve = mve;
    }
    __syncthreads();

    u32 max_ve = s_max_ve;
    u32 k_abs0 = k_start + k_rel0;
    if (k_abs0 >= max_ve || max_ve <= top_k) {
        pdl_launch_dependents(pdl);
        return;
    }

    const u32* keys = k_panels + (u64)blockIdx.x * 4224ull;
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32 j = i * 256u + tid;
        ((uint4*)key)[j] = ((const uint4*)keys)[j];
    }
    if (tid < 128u) scale[tid] = __uint_as_float(keys[4096u + tid]);

    uint4 packed[4];
    #pragma unroll
    for (u32 step = 0u; step < 4u; ++step) {
        packed[step] = q_panels[(((u64)blockIdx.y * 8ull + warp) * 4ull + step) * 32ull + lane];
    }
    __syncthreads();

    u32 h = (g & 1u) * 2u;
    u32 r = r0 + warp * 4u + (g >> 1);
    u32 ve_r = (r < sub_q) ? s_ve[r - r0] : 0u;
    u32 lim_rel = (ve_r > k_start) ? ((ve_r - k_start < k_count) ? (ve_r - k_start) : k_count) : 0u;
    if (lim_rel > scores_stride) lim_rel = scores_stride;
    float w0 = (r < sub_q) ? qw[(u64)r * 4ull + h] : 0.0f;
    float w1 = (r < sub_q) ? qw[(u64)r * 4ull + h + 1u] : 0.0f;

    #pragma unroll 1
    for (u32 half = 0u; half < 2u; ++half) {
        float acc[8][4];
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            acc[j][0] = 0.0f;
            acc[j][1] = 0.0f;
            acc[j][2] = 0.0f;
            acc[j][3] = 0.0f;
        }
        #pragma unroll
        for (u32 step = 0u; step < 4u; ++step) {
            u32 a0 = packed[step].x;
            u32 a1 = packed[step].y;
            u32 a2 = packed[step].z;
            u32 a3 = packed[step].w;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 jg = half * 8u + j;
                u32 idx = step * 1024u + jg * 32u + lane;
                u32 b0 = key[idx];
                u32 b1 = key[idx + 512u];
                sdsa_mma_e4m3_f32(acc[j], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (u32 j = 0u; j < 8u; j += 2u) {
            u32 jg = half * 8u + j;
            u32 kk = jg * 8u + (g & 1u) * 8u + 2u * t;
            float v0;
            float v1;
            {
                float first = __fadd_rn(__fmul_rn(w0, fmaxf(acc[j][0], 0.0f)),
                                        __fmul_rn(w1, fmaxf(acc[j][2], 0.0f)));
                float next = __fadd_rn(__fmul_rn(w0, fmaxf(acc[j + 1u][0], 0.0f)),
                                       __fmul_rn(w1, fmaxf(acc[j + 1u][2], 0.0f)));
                float other = __shfl_xor_sync(0xffffffffu, h ? first : next, 4);
                v0 = __fmul_rn(__fadd_rn(h ? next : first, other), scale[kk]);
            }
            {
                float first = __fadd_rn(__fmul_rn(w0, fmaxf(acc[j][1], 0.0f)),
                                        __fmul_rn(w1, fmaxf(acc[j][3], 0.0f)));
                float next = __fadd_rn(__fmul_rn(w0, fmaxf(acc[j + 1u][1], 0.0f)),
                                       __fmul_rn(w1, fmaxf(acc[j + 1u][3], 0.0f)));
                float other = __shfl_xor_sync(0xffffffffu, h ? first : next, 4);
                v1 = __fmul_rn(__fadd_rn(h ? next : first, other), scale[kk + 1u]);
            }
            if (r < sub_q && ve_r > top_k && k_rel0 + kk < lim_rel) {
                float* dest = scores_out + (u64)r * scores_stride + (k_rel0 + kk);
                if (k_rel0 + kk + 1u < lim_rel) {
                    if ((((u64)dest) & 7ull) == 0ull) {
                        if (stream_stores) {
                            __stcs((float2*)dest, make_float2(v0, v1));
                        } else {
                            *(float2*)dest = make_float2(v0, v1);
                        }
                    } else if (stream_stores) {
                        __stcs(dest, v0);
                        __stcs(dest + 1u, v1);
                    } else {
                        dest[0] = v0;
                        dest[1] = v1;
                    }
                } else {
                    if (stream_stores) {
                        __stcs(dest, v0);
                    } else {
                        *dest = v0;
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

static constexpr u32 SAMP_THREADS = 512u;
static constexpr u32 SAMP_MAX_CAND = 5120u;
static constexpr u32 SAMP_MAX_TAKE = 2048u;
static constexpr u32 SAMP_MIN_KEYS = 8192u;

struct SampRunShared {
    u32 hist[2048];
    i32 wsum[32];
    u32 thr_bin;
    u32 need;
    u32 eq_total;
    u32 n_gt;
    u32 n_eq;
    u32 min_key;
    u32 pad0;
    u32 pad1;
    u32 cand_key[SAMP_MAX_CAND];
    u32 cand_idx[SAMP_MAX_CAND];
};

__device__ __forceinline__ u32 samp_order_key(float f) {
    u32 b = __float_as_uint(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float samp_inv_order_key(u32 k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ void samp_clear_hist(SampRunShared& sm, u32 bins) {
    u32 tid = threadIdx.x;
    if (bins == 2048u) {
        ((uint4*)sm.hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    } else {
        ((uint2*)sm.hist)[tid] = make_uint2(0u, 0u);
    }
    __syncthreads();
}

__device__ __forceinline__ void samp_find_thr_2048(SampRunShared& sm, u32 want) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 v0 = sm.hist[tid * 4u];
    u32 v1 = sm.hist[tid * 4u + 1u];
    u32 v2 = sm.hist[tid * 4u + 2u];
    u32 v3 = sm.hist[tid * 4u + 3u];
    u32 w_above = v0 + v1 + v2 + v3;
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1) {
        u32 y = __shfl_down_sync(0xffffffffu, w_above, o);
        if (lane + o < 32u) w_above += y;
    }
    if (lane == 0u) sm.wsum[warp] = (i32)w_above;
    __syncthreads();
    if (warp == 0u) {
        u32 wv = (lane < 16u) ? (u32)sm.wsum[lane] : 0u;
        #pragma unroll
        for (u32 o = 1u; o < 16u; o <<= 1) {
            u32 y = __shfl_down_sync(0xffffffffu, wv, o);
            if (lane + o < 16u) wv += y;
        }
        if (lane < 16u) sm.wsum[lane] = (i32)wv;
    }
    __syncthreads();
    u32 hi_warps = (warp < 15u) ? (u32)sm.wsum[warp + 1u] : 0u;
    u32 above = w_above + hi_warps;
    u32 s0 = above - v0;
    if (above >= want && s0 < want) {
        sm.thr_bin = tid * 4u;
        sm.need = want - s0;
        sm.eq_total = v0;
    }
    u32 s1 = s0 - v1;
    if (s0 >= want && s1 < want) {
        sm.thr_bin = tid * 4u + 1u;
        sm.need = want - s1;
        sm.eq_total = v1;
    }
    u32 s2 = s1 - v2;
    if (s1 >= want && s2 < want) {
        sm.thr_bin = tid * 4u + 2u;
        sm.need = want - s2;
        sm.eq_total = v2;
    }
    u32 s3 = s2 - v3;
    if (s2 >= want && s3 < want) {
        sm.thr_bin = tid * 4u + 3u;
        sm.need = want - s3;
        sm.eq_total = v3;
    }
    __syncthreads();
}

__device__ __forceinline__ void samp_find_thr_1024(SampRunShared& sm, u32 want) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 c0 = sm.hist[tid * 2u];
    u32 c1 = sm.hist[tid * 2u + 1u];
    u32 pair_above = c0 + c1;
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1) {
        u32 y = __shfl_down_sync(0xffffffffu, pair_above, o);
        if (lane + o < 32u) pair_above += y;
    }
    if (lane == 0u) sm.wsum[warp] = (i32)pair_above;
    __syncthreads();
    if (warp == 0u) {
        u32 wv = (lane < 16u) ? (u32)sm.wsum[lane] : 0u;
        #pragma unroll
        for (u32 o = 1u; o < 16u; o <<= 1) {
            u32 y = __shfl_down_sync(0xffffffffu, wv, o);
            if (lane + o < 16u) wv += y;
        }
        if (lane < 16u) sm.wsum[lane] = (i32)wv;
    }
    __syncthreads();
    u32 hi_warps = (warp < 15u) ? (u32)sm.wsum[warp + 1u] : 0u;
    u32 above_b0 = pair_above + hi_warps;
    u32 above_b1 = above_b0 - c0;
    u32 strict_b1 = above_b1 - c1;
    if (above_b1 >= want && strict_b1 < want) {
        sm.thr_bin = tid * 2u + 1u;
        sm.need = want - strict_b1;
        sm.eq_total = c1;
    } else if (above_b0 >= want && above_b1 < want) {
        sm.thr_bin = tid * 2u;
        sm.need = want - above_b1;
        sm.eq_total = c0;
    }
    __syncthreads();
}

__device__ __forceinline__ i32 samp_block_excl_scan(i32* scratch, i32 cnt, i32& total) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    i32 inc = cnt;
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1) {
        i32 y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31u) scratch[warp] = inc;
    __syncthreads();
    if (warp == 0u) {
        i32 wv = (lane < 16u) ? scratch[lane] : 0;
        #pragma unroll
        for (u32 o = 1u; o < 16u; o <<= 1) {
            i32 y = __shfl_up_sync(0xffffffffu, wv, o);
            if (lane >= o) wv += y;
        }
        if (lane < 16u) scratch[lane] = wv;
    }
    __syncthreads();
    total = scratch[15];
    i32 before = (warp > 0u) ? scratch[warp - 1u] : 0;
    __syncthreads();
    return before + (inc - cnt);
}

__device__ __forceinline__ void samp_bitonic_sort(u32* data, u32 n_pad) {
    u32 tid = threadIdx.x;
    u32 half = n_pad >> 1;
    for (u32 k = 2u; k <= n_pad; k <<= 1) {
        for (u32 j = k >> 1; j > 0u; j >>= 1) {
            for (u32 t = tid; t < half; t += SAMP_THREADS) {
                u32 lo_mask = j - 1u;
                u32 i = ((t & ~lo_mask) << 1) | (t & lo_mask);
                u32 ixj = i | j;
                u32 a = data[i];
                u32 b = data[ixj];
                bool asc = ((i & k) == 0u);
                if ((a > b) == asc) {
                    data[i] = b;
                    data[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void samp_sort_indices(
    SampRunShared& sm,
    u32* in,
    u32* tmp,
    u32 take,
    u32 max_n,
    u32* out
) {
    u32 tid = threadIdx.x;
    u32 shift = 0u;
    u32 hi_idx = (max_n > 0u) ? (max_n - 1u) : 0u;
    while ((hi_idx >> shift) >= 2048u) ++shift;
    samp_clear_hist(sm, 2048u);
    if (tid == 0u) sm.n_gt = 0u;
    __syncthreads();
    for (u32 i = tid; i < take; i += SAMP_THREADS) {
        atomicAdd(&sm.hist[in[i] >> shift], 1u);
    }
    __syncthreads();
    u32 c0 = sm.hist[tid * 4u];
    u32 c1 = sm.hist[tid * 4u + 1u];
    u32 c2 = sm.hist[tid * 4u + 2u];
    u32 c3 = sm.hist[tid * 4u + 3u];
    u32 sum = c0 + c1 + c2 + c3;
    i32 big = (c0 > 64u || c1 > 64u || c2 > 64u || c3 > 64u) ? 1 : 0;
    if (__any_sync(0xffffffffu, big != 0) && (tid & 31u) == 0u) atomicExch(&sm.n_gt, 1u);
    i32 total = 0;
    u32 base = (u32)samp_block_excl_scan(sm.wsum, (i32)sum, total);
    sm.hist[tid * 4u] = base;
    base += c0;
    sm.hist[tid * 4u + 1u] = base;
    base += c1;
    sm.hist[tid * 4u + 2u] = base;
    base += c2;
    sm.hist[tid * 4u + 3u] = base;
    __syncthreads();
    if (sm.n_gt != 0u) {
        u32 n_pad = 1u;
        while (n_pad < take) n_pad <<= 1;
        for (u32 i = take + tid; i < n_pad; i += SAMP_THREADS) in[i] = 0xffffffffu;
        __syncthreads();
        samp_bitonic_sort(in, n_pad);
        for (u32 i = tid; i < take; i += SAMP_THREADS) out[i] = in[i];
        return;
    }
    for (u32 i = tid; i < take; i += SAMP_THREADS) {
        u32 v = in[i];
        tmp[atomicAdd(&sm.hist[v >> shift], 1u)] = v;
    }
    __syncthreads();
    for (u32 b = tid; b < 2048u; b += SAMP_THREADS) {
        u32 hi = sm.hist[b];
        u32 lo = (b == 0u) ? 0u : sm.hist[b - 1u];
        if (hi - lo > 1u) {
            for (u32 i = lo + 1u; i < hi; ++i) {
                u32 x = tmp[i];
                u32 j = i;
                while (j > lo && tmp[j - 1u] > x) {
                    tmp[j] = tmp[j - 1u];
                    --j;
                }
                tmp[j] = x;
            }
        }
    }
    __syncthreads();
    for (u32 i = tid; i < take; i += SAMP_THREADS) out[i] = tmp[i];
}

__device__ __forceinline__ void samp_find_smem_radix_cutoff(
    SampRunShared& sm,
    u32 total,
    u32 take,
    u32& pre,
    u32& mask,
    bool& need_idx_tie,
    u32& idx_pre,
    u32& idx_mask
) {
    u32 tid = threadIdx.x;
    pre = 0u;
    mask = 0u;
    u32 want = take;
    samp_clear_hist(sm, 2048u);
    for (u32 i = tid; i < total; i += SAMP_THREADS) {
        atomicAdd(&sm.hist[sm.cand_key[i] >> 21], 1u);
    }
    __syncthreads();
    samp_find_thr_2048(sm, take);
    pre = sm.thr_bin << 21;
    mask = 0xffe00000u;
    want = sm.need;
    if (want < sm.eq_total) {
        samp_clear_hist(sm, 2048u);
        for (u32 i = tid; i < total; i += SAMP_THREADS) {
            u32 k = sm.cand_key[i];
            if ((k & mask) == pre) atomicAdd(&sm.hist[(k >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        samp_find_thr_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001ffc00u;
        want = sm.need;
    }
    if (want < sm.eq_total) {
        samp_clear_hist(sm, 1024u);
        for (u32 i = tid; i < total; i += SAMP_THREADS) {
            u32 k = sm.cand_key[i];
            if ((k & mask) == pre) atomicAdd(&sm.hist[k & 0x3ffu], 1u);
        }
        __syncthreads();
        samp_find_thr_1024(sm, want);
        pre |= sm.thr_bin;
        mask = 0xffffffffu;
        want = sm.need;
    }

    idx_pre = 0u;
    idx_mask = 0u;
    need_idx_tie = (want < sm.eq_total);
    if (need_idx_tie) {
        u32 idx_want = want;
        samp_clear_hist(sm, 2048u);
        for (u32 i = tid; i < total; i += SAMP_THREADS) {
            if ((sm.cand_key[i] & mask) == pre) {
                atomicAdd(&sm.hist[(~sm.cand_idx[i]) >> 21], 1u);
            }
        }
        __syncthreads();
        samp_find_thr_2048(sm, idx_want);
        idx_pre = sm.thr_bin << 21;
        idx_mask = 0xffe00000u;
        idx_want = sm.need;
        if (idx_want < sm.eq_total) {
            samp_clear_hist(sm, 2048u);
            for (u32 i = tid; i < total; i += SAMP_THREADS) {
                if ((sm.cand_key[i] & mask) == pre) {
                    u32 ik = ~sm.cand_idx[i];
                    if ((ik & idx_mask) == idx_pre) atomicAdd(&sm.hist[(ik >> 10) & 0x7ffu], 1u);
                }
            }
            __syncthreads();
            samp_find_thr_2048(sm, idx_want);
            idx_pre |= sm.thr_bin << 10;
            idx_mask |= 0x001ffc00u;
            idx_want = sm.need;
        }
        if (idx_want < sm.eq_total) {
            samp_clear_hist(sm, 1024u);
            for (u32 i = tid; i < total; i += SAMP_THREADS) {
                if ((sm.cand_key[i] & mask) == pre) {
                    u32 ik = ~sm.cand_idx[i];
                    if ((ik & idx_mask) == idx_pre) atomicAdd(&sm.hist[ik & 0x3ffu], 1u);
                }
            }
            __syncthreads();
            samp_find_thr_1024(sm, idx_want);
            idx_pre |= sm.thr_bin;
            idx_mask = 0xffffffffu;
        }
    }
}

__device__ __forceinline__ void samp_compact_smem_in_place(SampRunShared& sm, u32 total, u32 take) {
    if (total <= take) return;
    u32 tid = threadIdx.x;
    u32 pre = 0u, mask = 0u, idx_pre = 0u, idx_mask = 0u;
    bool need_idx_tie = false;
    samp_find_smem_radix_cutoff(sm, total, take, pre, mask, need_idx_tie, idx_pre, idx_mask);
    if (tid == 0u) sm.n_gt = 0u;
    __syncthreads();
    for (u32 i = tid; i < total; i += SAMP_THREADS) {
        u32 km = sm.cand_key[i] & mask;
        bool keep = (km > pre) || (km == pre && (!need_idx_tie || (((~sm.cand_idx[i]) & idx_mask) >= idx_pre)));
        if (keep) {
            u32 p = atomicAdd(&sm.n_gt, 1u);
            if (p < take) sm.hist[p] = i;
        }
    }
    __syncthreads();
    u32 ck0 = 0u, ck1 = 0u, ck2 = 0u, ck3 = 0u;
    u32 ci0 = 0u, ci1 = 0u, ci2 = 0u, ci3 = 0u;
    if (tid < take) {
        u32 s0 = sm.hist[tid];
        ck0 = sm.cand_key[s0];
        ci0 = sm.cand_idx[s0];
    }
    if (tid + 512u < take) {
        u32 s1 = sm.hist[tid + 512u];
        ck1 = sm.cand_key[s1];
        ci1 = sm.cand_idx[s1];
    }
    if (tid + 1024u < take) {
        u32 s2 = sm.hist[tid + 1024u];
        ck2 = sm.cand_key[s2];
        ci2 = sm.cand_idx[s2];
    }
    if (tid + 1536u < take) {
        u32 s3 = sm.hist[tid + 1536u];
        ck3 = sm.cand_key[s3];
        ci3 = sm.cand_idx[s3];
    }
    __syncthreads();
    if (tid < take) {
        sm.cand_key[tid] = ck0;
        sm.cand_idx[tid] = ci0;
    }
    if (tid + 512u < take) {
        sm.cand_key[tid + 512u] = ck1;
        sm.cand_idx[tid + 512u] = ci1;
    }
    if (tid + 1024u < take) {
        sm.cand_key[tid + 1024u] = ck2;
        sm.cand_idx[tid + 1024u] = ci2;
    }
    if (tid + 1536u < take) {
        sm.cand_key[tid + 1536u] = ck3;
        sm.cand_idx[tid + 1536u] = ci3;
    }
    __syncthreads();
}

__device__ __forceinline__ void samp_select_smem_to_dst(
    SampRunShared& sm,
    u32 total,
    u32 take,
    bool to_final,
    u32 valid_end,
    u64* run_dst,
    u32* run_min_out,
    u32* run_cnt_out,
    u32* out_indices_row,
    u32* out_counts,
    u32 tq
) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    if (total <= take) {
        u32 cnt = total;
        if (!to_final) {
            u32 my_min = 0xffffffffu;
            for (u32 i = tid; i < cnt; i += SAMP_THREADS) {
                u32 k = sm.cand_key[i];
                u32 idx = sm.cand_idx[i];
                run_dst[i] = ((u64)k << 32) | (u64)idx;
                if (k < my_min) my_min = k;
            }
            if (tid == 0u) sm.min_key = 0xffffffffu;
            __syncthreads();
            u32 wmin = __reduce_min_sync(0xffffffffu, my_min);
            if (lane == 0u) atomicMin(&sm.min_key, wmin);
            __syncthreads();
            if (tid == 0u) {
                run_cnt_out[tq] = cnt;
                run_min_out[tq] = (cnt > 0u) ? sm.min_key : 0u;
            }
        } else {
            for (u32 i = tid; i < cnt; i += SAMP_THREADS) sm.cand_key[i] = sm.cand_idx[i];
            __syncthreads();
            samp_sort_indices(sm, sm.cand_key, sm.cand_idx, cnt, valid_end, out_indices_row);
            if (tid == 0u) out_counts[tq] = cnt;
        }
        return;
    }

    u32 pre = 0u, mask = 0u, idx_pre = 0u, idx_mask = 0u;
    bool need_idx_tie = false;
    samp_find_smem_radix_cutoff(sm, total, take, pre, mask, need_idx_tie, idx_pre, idx_mask);
    if (tid == 0u) {
        sm.n_gt = 0u;
        sm.min_key = 0xffffffffu;
    }
    __syncthreads();

    if (!to_final) {
        u32 my_min = 0xffffffffu;
        for (u32 i = tid; i < total; i += SAMP_THREADS) {
            u32 k = sm.cand_key[i];
            u32 km = k & mask;
            bool keep = (km > pre) || (km == pre && (!need_idx_tie || (((~sm.cand_idx[i]) & idx_mask) >= idx_pre)));
            if (keep) {
                u32 p = atomicAdd(&sm.n_gt, 1u);
                if (p < take) {
                    run_dst[p] = ((u64)k << 32) | (u64)sm.cand_idx[i];
                    if (k < my_min) my_min = k;
                }
            }
        }
        u32 wmin = __reduce_min_sync(0xffffffffu, my_min);
        if (lane == 0u) atomicMin(&sm.min_key, wmin);
        __syncthreads();
        if (tid == 0u) {
            run_cnt_out[tq] = take;
            run_min_out[tq] = sm.min_key;
        }
    } else {
        for (u32 i = tid; i < total; i += SAMP_THREADS) {
            u32 km = sm.cand_key[i] & mask;
            bool keep = (km > pre) || (km == pre && (!need_idx_tie || (((~sm.cand_idx[i]) & idx_mask) >= idx_pre)));
            if (keep) {
                u32 p = atomicAdd(&sm.n_gt, 1u);
                if (p < take) sm.hist[p] = sm.cand_idx[i];
            }
        }
        __syncthreads();
        for (u32 i = tid; i < take; i += SAMP_THREADS) sm.cand_key[i] = sm.hist[i];
        __syncthreads();
        samp_sort_indices(sm, sm.cand_key, sm.cand_idx, take, valid_end, out_indices_row);
        if (tid == 0u) out_counts[tq] = take;
    }
}

__device__ __forceinline__ void samp_fallback_radix_to_smem(
    SampRunShared& sm,
    const float* s,
    u32 n,
    u32 k_start,
    u32 take
) {
    u32 tid = threadIdx.x;
    bool aligned16 = (((u64)s) & 15ull) == 0ull;
    const float4* s4 = (const float4*)s;
    u32 n4 = n >> 2;

    u32 pre = 0u;
    u32 mask = 0u;
    u32 want = take;
    const u32 shifts[3] = {21u, 10u, 0u};
    const u32 bmasks[3] = {0x7ffu, 0x7ffu, 0x3ffu};
    const u32 nbins[3] = {2048u, 2048u, 1024u};

    for (u32 pass = 0u; pass < 3u; ++pass) {
        u32 shift = shifts[pass];
        u32 bmask = bmasks[pass];
        samp_clear_hist(sm, nbins[pass]);
        for (u32 c0 = 0u; c0 < n; c0 += 4u * SAMP_THREADS) {
            u32 i4 = (c0 >> 2) + tid;
            u32 bidx = i4 << 2;
            u32 ks[4] = {0u, 0u, 0u, 0u};
            u8 vm = 0u;
            if (aligned16 && i4 < n4) {
                float4 fv = __ldg(s4 + i4);
                ks[0] = samp_order_key(fv.x);
                ks[1] = samp_order_key(fv.y);
                ks[2] = samp_order_key(fv.z);
                ks[3] = samp_order_key(fv.w);
                vm = 0xfu;
            } else {
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    if (bidx + q < n) {
                        ks[q] = samp_order_key(__ldg(s + bidx + q));
                        vm |= (u8)(1u << q);
                    }
                }
            }
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                if ((((vm >> q) & 1u) != 0u) && ((ks[q] & mask) == pre)) {
                    atomicAdd(&sm.hist[(ks[q] >> shift) & bmask], 1u);
                }
            }
        }
        __syncthreads();
        if (pass < 2u) {
            samp_find_thr_2048(sm, want);
        } else {
            samp_find_thr_1024(sm, want);
        }
        pre |= sm.thr_bin << shift;
        mask |= bmask << shift;
        want = sm.need;
        if (want >= sm.eq_total) break;
    }

    i32 ties_taken = 0;
    i32 out_base = 0;
    for (u32 c0 = 0u; c0 < n; c0 += 4u * SAMP_THREADS) {
        u32 i4 = (c0 >> 2) + tid;
        u32 bidx = i4 << 2;
        u32 ks[4] = {0u, 0u, 0u, 0u};
        u8 vm = 0u;
        if (aligned16 && i4 < n4) {
            float4 fv = __ldg(s4 + i4);
            ks[0] = samp_order_key(fv.x);
            ks[1] = samp_order_key(fv.y);
            ks[2] = samp_order_key(fv.z);
            ks[3] = samp_order_key(fv.w);
            vm = 0xfu;
        } else {
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                if (bidx + q < n) {
                    ks[q] = samp_order_key(__ldg(s + bidx + q));
                    vm |= (u8)(1u << q);
                }
            }
        }
        u8 am = 0u;
        u8 tm = 0u;
        i32 nt = 0;
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            if ((vm >> q) & 1u) {
                u32 km = ks[q] & mask;
                if (km > pre) {
                    am |= (u8)(1u << q);
                } else if (km == pre) {
                    tm |= (u8)(1u << q);
                    ++nt;
                }
            }
        }
        i32 all_t = 0;
        i32 toff = samp_block_excl_scan(sm.wsum, nt, all_t);
        u8 km = am;
        i32 tc = ties_taken + toff;
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            if ((tm >> q) & 1u) {
                if (tc < (i32)want) km |= (u8)(1u << q);
                ++tc;
            }
        }
        i32 total_k = 0;
        i32 ooff = samp_block_excl_scan(sm.wsum, __popc((u32)km), total_k);
        i32 rc = out_base + ooff;
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            if ((km >> q) & 1u) {
                if ((u32)rc < take) {
                    sm.cand_key[rc] = ks[q];
                    sm.cand_idx[rc] = k_start + bidx + q;
                }
                ++rc;
            }
        }
        ties_taken += all_t;
        out_base += total_k;
    }
    __syncthreads();
}

__device__ __forceinline__ u32 samp_pick_threshold(
    SampRunShared& sm,
    const float4* s4,
    u32 n4,
    u32 n,
    u32 take,
    u32 row_seed
) {
    constexpr u32 M = SAMP_THREADS * 4u;
    u32 stride = n4 / SAMP_THREADS;
    u32 off = (stride > 1u) ? ((row_seed * 2654435761u + 17u) % stride) : 0u;
    u32 tid = threadIdx.x;
    float4 fv = __ldg(s4 + tid * stride + off);
    u32 rk[4] = {
        samp_order_key(fv.x),
        samp_order_key(fv.y),
        samp_order_key(fv.z),
        samp_order_key(fv.w)
    };
    float p_take = (float)take / (float)n;
    float sig_r = sqrtf((float)M * p_take * (1.0f - p_take));
    float min_r = p_take * (float)M;
    float max_r = (float)SAMP_MAX_CAND * (float)M / (float)n;
    i32 r_t = (i32)(min_r + fminf(0.38f * (max_r - min_r), fmaxf(24.0f, 5.5f * sig_r)));
    if (r_t < 1) r_t = 1;
    if (r_t > (i32)M) r_t = (i32)M;

    samp_clear_hist(sm, 2048u);
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        atomicAdd(&sm.hist[rk[i] >> 21], 1u);
    }
    __syncthreads();
    samp_find_thr_2048(sm, (u32)r_t);
    u32 pre = sm.thr_bin << 21;
    u32 mask = 0xffe00000u;
    u32 want = sm.need;
    if (want < sm.eq_total) {
        samp_clear_hist(sm, 2048u);
        #pragma unroll
        for (u32 i = 0u; i < 4u; ++i) {
            if ((rk[i] & mask) == pre) atomicAdd(&sm.hist[(rk[i] >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        samp_find_thr_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001ffc00u;
        want = sm.need;
    }
    if (want < sm.eq_total) {
        samp_clear_hist(sm, 1024u);
        #pragma unroll
        for (u32 i = 0u; i < 4u; ++i) {
            if ((rk[i] & mask) == pre) atomicAdd(&sm.hist[rk[i] & 0x3ffu], 1u);
        }
        __syncthreads();
        samp_find_thr_1024(sm, want);
        pre |= sm.thr_bin;
    }
    return pre;
}

__device__ __forceinline__ u32 samp_select_slice_to_smem(
    SampRunShared& sm,
    const float* s,
    u32 n,
    u32 k_start,
    u32 take,
    u32 max_keep,
    u32 row_seed
) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    if (n <= SAMP_MAX_CAND) {
        for (u32 i = tid; i < n; i += SAMP_THREADS) {
            sm.cand_key[i] = samp_order_key(__ldg(s + i));
            sm.cand_idx[i] = k_start + i;
        }
        __syncthreads();
        if (n > max_keep) {
            samp_compact_smem_in_place(sm, n, take);
            return take;
        }
        return n;
    }
    if ((((u64)s) & 15ull) != 0ull || n < SAMP_MIN_KEYS) {
        samp_fallback_radix_to_smem(sm, s, n, k_start, take);
        return take;
    }

    const float4* s4 = (const float4*)s;
    u32 n4 = n >> 2;
    u32 thr_key = samp_pick_threshold(sm, s4, n4, n, take, row_seed);
    bool thr_is_nan = (thr_key < 0x007fffffu);
    float thr_f = thr_is_nan ? 0.0f : samp_inv_order_key(thr_key);
    bool thr_zero = (!thr_is_nan && thr_f == 0.0f);
    bool thr_neg_zero = (thr_key == 0x7fffffffu);

    if (tid == 0u) {
        sm.n_gt = 0u;
        sm.n_eq = 0u;
    }
    __syncthreads();

    u32 eq_cap_hit = 0u;
    auto classify = [&](float x, u32 bit, u32& gt_m, u32& eq_m) {
        if (thr_is_nan) {
            u32 ok = samp_order_key(x);
            if (ok > thr_key) gt_m |= bit;
            else if (ok == thr_key) eq_m |= bit;
        } else if (x >= thr_f) {
            if ((x > thr_f) || (thr_neg_zero && x == 0.0f && !signbit(x))) {
                gt_m |= bit;
            } else if (x == thr_f && (!thr_zero || (signbit(x) != 0) == thr_neg_zero)) {
                eq_m |= bit;
            }
        }
    };
    auto flush_eq = [&](u32 eq_m) {
        if (!eq_cap_hit && __any_sync(0xffffffffu, eq_m != 0u)) {
            u32 ws = (u32)__popc(eq_m);
            #pragma unroll
            for (u32 o = 1u; o < 32u; o <<= 1) {
                u32 y = __shfl_up_sync(0xffffffffu, ws, o);
                if (lane >= o) ws += y;
            }
            u32 tot = __shfl_sync(0xffffffffu, ws, 31);
            if (lane == 31u) {
                u32 prev = atomicAdd(&sm.n_eq, tot);
                if (prev >= SAMP_MAX_CAND) eq_cap_hit = 1u;
            }
            eq_cap_hit = __shfl_sync(0xffffffffu, eq_cap_hit, 31);
        }
    };
    auto push_gt8 = [&](const float4& f0, const float4& f1, u32 b0, u32 b1, u32 gt_m) {
        u32 ng = (u32)__popc(gt_m);
        if (__any_sync(0xffffffffu, ng > 0u)) {
            u32 ws = ng;
            #pragma unroll
            for (u32 o = 1u; o < 32u; o <<= 1) {
                u32 y = __shfl_up_sync(0xffffffffu, ws, o);
                if (lane >= o) ws += y;
            }
            u32 tot = __shfl_sync(0xffffffffu, ws, 31);
            u32 base = 0u;
            if (lane == 31u) base = atomicAdd(&sm.n_gt, tot);
            base = __shfl_sync(0xffffffffu, base, 31) + ws - ng;
            if (ng > 0u && base < SAMP_MAX_CAND) {
                if ((gt_m & 1u) && base < SAMP_MAX_CAND) { sm.cand_key[base] = samp_order_key(f0.x); sm.cand_idx[base] = k_start + b0; ++base; }
                if ((gt_m & 2u) && base < SAMP_MAX_CAND) { sm.cand_key[base] = samp_order_key(f0.y); sm.cand_idx[base] = k_start + b0 + 1u; ++base; }
                if ((gt_m & 4u) && base < SAMP_MAX_CAND) { sm.cand_key[base] = samp_order_key(f0.z); sm.cand_idx[base] = k_start + b0 + 2u; ++base; }
                if ((gt_m & 8u) && base < SAMP_MAX_CAND) { sm.cand_key[base] = samp_order_key(f0.w); sm.cand_idx[base] = k_start + b0 + 3u; ++base; }
                if ((gt_m & 16u) && base < SAMP_MAX_CAND) { sm.cand_key[base] = samp_order_key(f1.x); sm.cand_idx[base] = k_start + b1; ++base; }
                if ((gt_m & 32u) && base < SAMP_MAX_CAND) { sm.cand_key[base] = samp_order_key(f1.y); sm.cand_idx[base] = k_start + b1 + 1u; ++base; }
                if ((gt_m & 64u) && base < SAMP_MAX_CAND) { sm.cand_key[base] = samp_order_key(f1.z); sm.cand_idx[base] = k_start + b1 + 2u; ++base; }
                if ((gt_m & 128u) && base < SAMP_MAX_CAND) { sm.cand_key[base] = samp_order_key(f1.w); sm.cand_idx[base] = k_start + b1 + 3u; ++base; }
            }
        }
    };

    constexpr u32 STEP4 = SAMP_THREADS * 2u;
    u32 full4 = n4 & ~(STEP4 - 1u);
    for (u32 t4 = 0u; t4 < full4; t4 += STEP4) {
        float4 f0 = __ldg(s4 + t4 + tid);
        float4 f1 = __ldg(s4 + t4 + SAMP_THREADS + tid);
        u32 gt_m = 0u;
        u32 eq_m = 0u;
        classify(f0.x, 1u, gt_m, eq_m);
        classify(f0.y, 2u, gt_m, eq_m);
        classify(f0.z, 4u, gt_m, eq_m);
        classify(f0.w, 8u, gt_m, eq_m);
        classify(f1.x, 16u, gt_m, eq_m);
        classify(f1.y, 32u, gt_m, eq_m);
        classify(f1.z, 64u, gt_m, eq_m);
        classify(f1.w, 128u, gt_m, eq_m);
        push_gt8(f0, f1, (t4 + tid) << 2, (t4 + SAMP_THREADS + tid) << 2, gt_m);
        flush_eq(eq_m);
    }
    for (u32 t4 = full4; t4 < n4; t4 += SAMP_THREADS) {
        u32 i4 = t4 + tid;
        u32 gt_m = 0u;
        u32 eq_m = 0u;
        float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i4 < n4) {
            f0 = __ldg(s4 + i4);
            classify(f0.x, 1u, gt_m, eq_m);
            classify(f0.y, 2u, gt_m, eq_m);
            classify(f0.z, 4u, gt_m, eq_m);
            classify(f0.w, 8u, gt_m, eq_m);
        }
        push_gt8(f0, f1, i4 << 2, 0u, gt_m);
        flush_eq(eq_m);
    }
    __syncthreads();
    if ((n & 3u) != 0u && tid == 0u) {
        for (u32 i = n4 << 2; i < n; ++i) {
            u32 k = samp_order_key(__ldg(s + i));
            if (k > thr_key) {
                u32 p = sm.n_gt++;
                if (p < SAMP_MAX_CAND) {
                    sm.cand_key[p] = k;
                    sm.cand_idx[p] = k_start + i;
                }
            } else if (k == thr_key && sm.n_eq <= SAMP_MAX_CAND) {
                ++sm.n_eq;
            }
        }
    }
    __syncthreads();

    u32 n_gt = sm.n_gt;
    u32 n_eq = sm.n_eq;
    if (n_gt > SAMP_MAX_CAND || (n_gt + n_eq) < take) {
        samp_fallback_radix_to_smem(sm, s, n, k_start, take);
        return take;
    }

    if (n_gt < take) {
        u32 want_eq = take - n_gt;
        i32 eq_base = 0;
        for (u32 c0 = 0u; c0 < n && (u32)eq_base < want_eq; c0 += 4u * SAMP_THREADS) {
            u32 i4 = (c0 >> 2) + tid;
            u32 bidx = i4 << 2;
            u32 ks[4] = {0u, 0u, 0u, 0u};
            u8 vm = 0u;
            if (i4 < n4) {
                float4 fv = __ldg(s4 + i4);
                ks[0] = samp_order_key(fv.x);
                ks[1] = samp_order_key(fv.y);
                ks[2] = samp_order_key(fv.z);
                ks[3] = samp_order_key(fv.w);
                vm = 0xfu;
            } else {
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    if (bidx + q < n) {
                        ks[q] = samp_order_key(__ldg(s + bidx + q));
                        vm |= (u8)(1u << q);
                    }
                }
            }
            u8 em = 0u;
            i32 ne = 0;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                if (((vm >> q) & 1u) != 0u && ks[q] == thr_key) {
                    em |= (u8)(1u << q);
                    ++ne;
                }
            }
            i32 total_e = 0;
            i32 eoff = samp_block_excl_scan(sm.wsum, ne, total_e);
            i32 ec = eq_base + eoff;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                if ((em >> q) & 1u) {
                    if ((u32)ec < want_eq) {
                        sm.cand_key[n_gt + (u32)ec] = thr_key;
                        sm.cand_idx[n_gt + (u32)ec] = k_start + bidx + q;
                    }
                    ++ec;
                }
            }
            eq_base += total_e;
        }
        __syncthreads();
        return take;
    }

    if (n_gt > max_keep) {
        samp_compact_smem_in_place(sm, n_gt, take);
        return take;
    }
    return n_gt;
}

extern "C" __global__ __launch_bounds__(512, 2) void sdsa_idx_topk_running_sampled(
    const float* scores,
    const u32* kv_lens,
    const u32* q_positions,
    const u32* seq_ids,
    u64* running_cand,
    u32* running_min,
    u32* running_cnt,
    u32* out_indices,
    u32* out_counts,
    u32 sub_q,
    u32 k_start,
    u32 k_count,
    u32 scores_stride,
    u32 top_k,
    u32 causal,
    u32 is_first_slice,
    u32 is_last_slice,
    u32 reverse_slices,
    u32 pdl
) {
    extern __shared__ __align__(16) u8 dyn_smem[];
    pdl_wait(pdl);
    u32 tq = blockIdx.x;
    if (tq >= sub_q || top_k == 0u || top_k > SAMP_MAX_TAKE) {
        pdl_launch_dependents(pdl);
        return;
    }
    SampRunShared& sm = *reinterpret_cast<SampRunShared*>(dyn_smem);
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;

    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 kv_len = kv_lens[seq];
    u32 q_pos = q_positions ? q_positions[tq] : (kv_len > 0u ? kv_len - 1u : 0u);
    u32 valid_end = kv_len;
    if (causal && q_pos + 1u < valid_end) valid_end = q_pos + 1u;

    u32* out_row = out_indices + (u64)tq * top_k;
    if (valid_end <= top_k) {
        if (is_last_slice) {
            if (tid == 0u) out_counts[tq] = valid_end;
            for (u32 i = tid; i < valid_end; i += SAMP_THREADS) {
                out_row[i] = i;
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 slice_valid = (valid_end > k_start)
        ? ((valid_end - k_start < k_count) ? (valid_end - k_start) : k_count)
        : 0u;
    if (slice_valid > scores_stride) slice_valid = scores_stride;
    const float* scores_row = scores + (u64)tq * scores_stride;
    u64* run_row = running_cand + (u64)tq * top_k;

    if (is_first_slice && is_last_slice) {
        u32 take = (slice_valid < top_k) ? slice_valid : top_k;
        u32 cand_cnt = samp_select_slice_to_smem(sm, scores_row, slice_valid, k_start, take, SAMP_MAX_CAND, tq + 1u);
        samp_select_smem_to_dst(
            sm, cand_cnt, take, true, valid_end, run_row, running_min, running_cnt, out_row, out_counts, tq
        );
        pdl_launch_dependents(pdl);
        return;
    }

    if (is_first_slice) {
        if (slice_valid < top_k) {
            for (u32 i = tid; i < slice_valid; i += SAMP_THREADS) {
                u32 k = samp_order_key(__ldg(scores_row + i));
                run_row[i] = ((u64)k << 32) | (u64)(k_start + i);
            }
            if (tid == 0u) {
                running_cnt[tq] = slice_valid;
                running_min[tq] = 0u;
            }
            pdl_launch_dependents(pdl);
            return;
        }
        u32 cand_cnt = samp_select_slice_to_smem(sm, scores_row, slice_valid, k_start, top_k, SAMP_MAX_CAND, tq + 1u);
        samp_select_smem_to_dst(
            sm, cand_cnt, top_k, false, valid_end, run_row, running_min, running_cnt, out_row, out_counts, tq
        );
        pdl_launch_dependents(pdl);
        return;
    }

    u32 cur_cnt = running_cnt[tq];
    if (slice_valid == 0u) {
        if (is_last_slice) {
            for (u32 i = tid; i < cur_cnt; i += SAMP_THREADS) {
                sm.cand_key[i] = (u32)(__ldg(run_row + i) & 0xffffffffull);
            }
            __syncthreads();
            samp_sort_indices(sm, sm.cand_key, sm.cand_idx, cur_cnt, valid_end, out_row);
            if (tid == 0u) out_counts[tq] = cur_cnt;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    if (cur_cnt < top_k) {
        u32 take_s = (slice_valid < top_k) ? slice_valid : top_k;
        u32 max_keep = SAMP_MAX_CAND - cur_cnt;
        u32 cand_cnt = samp_select_slice_to_smem(sm, scores_row, slice_valid, k_start, take_s, max_keep, tq + 1u + k_start);
        for (u32 i = tid; i < cur_cnt; i += SAMP_THREADS) {
            u64 v = __ldg(run_row + i);
            sm.cand_key[cand_cnt + i] = (u32)(v >> 32);
            sm.cand_idx[cand_cnt + i] = (u32)(v & 0xffffffffull);
        }
        __syncthreads();
        u32 total = cand_cnt + cur_cnt;
        u32 take = (total < top_k) ? total : top_k;
        samp_select_smem_to_dst(
            sm, total, take, is_last_slice != 0u, valid_end, run_row, running_min, running_cnt, out_row, out_counts, tq
        );
        pdl_launch_dependents(pdl);
        return;
    }

    u32 rmin_key = running_min[tq];
    bool rmin_is_nan = (rmin_key < 0x007fffffu);
    float rmin_f = rmin_is_nan ? 0.0f : samp_inv_order_key(rmin_key);
    bool rmin_neg_zero = (rmin_key == 0x7fffffffu);
    bool rmin_pos_zero = (rmin_key == 0x80000000u);
    bool rev = (reverse_slices != 0u);
    u32 max_new = SAMP_MAX_CAND - top_k;

    if (tid == 0u) sm.n_gt = 0u;
    __syncthreads();

    auto beats_rmin = [&](float x) -> bool {
        if (rev) {
            if (rmin_is_nan) return samp_order_key(x) >= rmin_key;
            if (rmin_pos_zero) return (x > 0.0f) || (x == 0.0f && !signbit(x));
            return x >= rmin_f;
        }
        if (rmin_is_nan) return samp_order_key(x) > rmin_key;
        return (x > rmin_f) || (rmin_neg_zero && x == 0.0f && !signbit(x));
    };

    bool aligned16 = (((u64)scores_row) & 15ull) == 0ull;
    if (aligned16) {
        const float4* s4 = (const float4*)scores_row;
        u32 n4 = slice_valid >> 2;
        constexpr u32 STEP4 = SAMP_THREADS * 2u;
        u32 full4 = n4 & ~(STEP4 - 1u);
        u32 ovf_hit = 0u;
        auto push_new8 = [&](const float4& f0, const float4& f1, u32 b0, u32 b1, u32 gt_m) {
            u32 ng = (u32)__popc(gt_m);
            if (__any_sync(0xffffffffu, ng > 0u)) {
                u32 ws = ng;
                #pragma unroll
                for (u32 o = 1u; o < 32u; o <<= 1) {
                    u32 y = __shfl_up_sync(0xffffffffu, ws, o);
                    if (lane >= o) ws += y;
                }
                u32 tot = __shfl_sync(0xffffffffu, ws, 31);
                u32 base = 0u;
                if (lane == 31u) base = atomicAdd(&sm.n_gt, tot);
                base = __shfl_sync(0xffffffffu, base, 31);
                if (base + tot > max_new) ovf_hit = 1u;
                u32 dst = base + ws - ng;
                if (ng > 0u && dst < max_new) {
                    if ((gt_m & 1u) && dst < max_new) { sm.cand_key[dst] = samp_order_key(f0.x); sm.cand_idx[dst] = k_start + b0; ++dst; }
                    if ((gt_m & 2u) && dst < max_new) { sm.cand_key[dst] = samp_order_key(f0.y); sm.cand_idx[dst] = k_start + b0 + 1u; ++dst; }
                    if ((gt_m & 4u) && dst < max_new) { sm.cand_key[dst] = samp_order_key(f0.z); sm.cand_idx[dst] = k_start + b0 + 2u; ++dst; }
                    if ((gt_m & 8u) && dst < max_new) { sm.cand_key[dst] = samp_order_key(f0.w); sm.cand_idx[dst] = k_start + b0 + 3u; ++dst; }
                    if ((gt_m & 16u) && dst < max_new) { sm.cand_key[dst] = samp_order_key(f1.x); sm.cand_idx[dst] = k_start + b1; ++dst; }
                    if ((gt_m & 32u) && dst < max_new) { sm.cand_key[dst] = samp_order_key(f1.y); sm.cand_idx[dst] = k_start + b1 + 1u; ++dst; }
                    if ((gt_m & 64u) && dst < max_new) { sm.cand_key[dst] = samp_order_key(f1.z); sm.cand_idx[dst] = k_start + b1 + 2u; ++dst; }
                    if ((gt_m & 128u) && dst < max_new) { sm.cand_key[dst] = samp_order_key(f1.w); sm.cand_idx[dst] = k_start + b1 + 3u; ++dst; }
                }
            }
        };
        for (u32 t4 = 0u; t4 < full4; t4 += STEP4) {
            if (ovf_hit) break;
            float4 f0 = __ldg(s4 + t4 + tid);
            float4 f1 = __ldg(s4 + t4 + SAMP_THREADS + tid);
            u32 gt_m = 0u;
            if (beats_rmin(f0.x)) gt_m |= 1u;
            if (beats_rmin(f0.y)) gt_m |= 2u;
            if (beats_rmin(f0.z)) gt_m |= 4u;
            if (beats_rmin(f0.w)) gt_m |= 8u;
            if (beats_rmin(f1.x)) gt_m |= 16u;
            if (beats_rmin(f1.y)) gt_m |= 32u;
            if (beats_rmin(f1.z)) gt_m |= 64u;
            if (beats_rmin(f1.w)) gt_m |= 128u;
            push_new8(f0, f1, (t4 + tid) << 2, (t4 + SAMP_THREADS + tid) << 2, gt_m);
        }
        for (u32 t4 = full4; t4 < n4; t4 += SAMP_THREADS) {
            if (ovf_hit) break;
            u32 i4 = t4 + tid;
            u32 gt_m = 0u;
            float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i4 < n4) {
                f0 = __ldg(s4 + i4);
                if (beats_rmin(f0.x)) gt_m |= 1u;
                if (beats_rmin(f0.y)) gt_m |= 2u;
                if (beats_rmin(f0.z)) gt_m |= 4u;
                if (beats_rmin(f0.w)) gt_m |= 8u;
            }
            push_new8(f0, f1, i4 << 2, 0u, gt_m);
        }
        __syncthreads();
        if ((slice_valid & 3u) != 0u && tid == 0u && sm.n_gt <= max_new) {
            for (u32 i = n4 << 2; i < slice_valid; ++i) {
                float x = __ldg(scores_row + i);
                if (beats_rmin(x)) {
                    u32 p = sm.n_gt++;
                    if (p < max_new) {
                        sm.cand_key[p] = samp_order_key(x);
                        sm.cand_idx[p] = k_start + i;
                    }
                }
            }
        }
    } else {
        for (u32 i = tid; i < slice_valid; i += SAMP_THREADS) {
            float x = __ldg(scores_row + i);
            if (beats_rmin(x)) {
                u32 p = atomicAdd(&sm.n_gt, 1u);
                if (p < max_new) {
                    sm.cand_key[p] = samp_order_key(x);
                    sm.cand_idx[p] = k_start + i;
                }
            }
        }
    }
    __syncthreads();

    u32 n_new = sm.n_gt;
    if (n_new == 0u) {
        if (is_last_slice) {
            for (u32 i = tid; i < top_k; i += SAMP_THREADS) {
                sm.cand_key[i] = (u32)(__ldg(run_row + i) & 0xffffffffull);
            }
            __syncthreads();
            samp_sort_indices(sm, sm.cand_key, sm.cand_idx, top_k, valid_end, out_row);
            if (tid == 0u) out_counts[tq] = top_k;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    if (n_new <= max_new) {
        for (u32 i = tid; i < top_k; i += SAMP_THREADS) {
            u64 v = __ldg(run_row + i);
            sm.cand_key[n_new + i] = (u32)(v >> 32);
            sm.cand_idx[n_new + i] = (u32)(v & 0xffffffffull);
        }
        __syncthreads();
        samp_select_smem_to_dst(
            sm, n_new + top_k, top_k, is_last_slice != 0u, valid_end, run_row, running_min, running_cnt, out_row, out_counts, tq
        );
        pdl_launch_dependents(pdl);
        return;
    }

    u32 take_s = (slice_valid < top_k) ? slice_valid : top_k;
    u32 cand_cnt = samp_select_slice_to_smem(sm, scores_row, slice_valid, k_start, take_s, max_new, tq + 1u + k_start);
    for (u32 i = tid; i < top_k; i += SAMP_THREADS) {
        u64 v = __ldg(run_row + i);
        sm.cand_key[cand_cnt + i] = (u32)(v >> 32);
        sm.cand_idx[cand_cnt + i] = (u32)(v & 0xffffffffull);
    }
    __syncthreads();
    samp_select_smem_to_dst(
        sm, cand_cnt + top_k, top_k, is_last_slice != 0u, valid_end, run_row, running_min, running_cnt, out_row, out_counts, tq
    );
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ u32 sdsa_tc_smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void sdsa_tc_cp_async16(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(sdsa_tc_smem_u32(dst)), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void sdsa_tc_cp_async4(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sdsa_tc_smem_u32(dst)), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void sdsa_tc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void sdsa_tc_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ float sdsa_tc_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float sdsa_tc_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <int WIDTH>
__device__ __forceinline__ float sdsa_tc_red_max(float v) {
    #pragma unroll
    for (int o = WIDTH / 2; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

template <int WIDTH>
__device__ __forceinline__ float sdsa_tc_red_sum(float v) {
    #pragma unroll
    for (int o = WIDTH / 2; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ void sdsa_tc_mma_e4m3(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    sdsa_mma_e4m3_f32(c, a[0], a[1], a[2], a[3], b0, b1);
}

__device__ __forceinline__ int sdsa_tc_swz(int k, int col) {
    return col ^ ((k & 7) << 4);
}

__device__ __forceinline__ int sdsa_tc_swz_q(int h, int col) {
    return col ^ ((h & 7) << 4);
}

__device__ __forceinline__ u32 sdsa_tc_transpose_4x4_b8(u32 x, int r) {
    u32 p = __shfl_xor_sync(0xffffffffu, x, 4);
    u32 a = __byte_perm(x, p, (r & 1) ? 0x3715u : 0x6240u);
    u32 q = __shfl_xor_sync(0xffffffffu, a, 8);
    return __byte_perm(a, q, (r & 2) ? 0x3276u : 0x5410u);
}

__device__ __forceinline__ void sdsa_tc_quant_q4(float4 v, float inv, float qsc, u32& packed, float4& deq) {
    packed = f32x4_to_fp8x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    float d0, d1, d2, d3;
    fp8x2_to_f32x2((u16)(packed & 0xffffu), d0, d1);
    fp8x2_to_f32x2((u16)(packed >> 16u), d2, d3);
    deq = make_float4(d0 * qsc, d1 * qsc, d2 * qsc, d3 * qsc);
}

__device__ __forceinline__ void sdsa_tc_quant_p3(float w0, float w1, float inv, u16& hi16, u16& md16, u16& lo16) {
    float wf0 = w0 * inv;
    float wf1 = w1 * inv;
    hi16 = m5_f32x2_to_fp8x2_e4m3(wf0, wf1);
    float d0, d1;
    fp8x2_to_f32x2(hi16, d0, d1);
    float r0 = (wf0 - d0) * 16.0f;
    float r1 = (wf1 - d1) * 16.0f;
    md16 = m5_f32x2_to_fp8x2_e4m3(r0, r1);
    float m0, m1;
    fp8x2_to_f32x2(md16, m0, m1);
    lo16 = m5_f32x2_to_fp8x2_e4m3((r0 - m0) * 16.0f, (r1 - m1) * 16.0f);
}

struct SdsaAttnTcSmem {
    __align__(16) union {
        u8 k[32][256];
        struct {
            float s[2][16][32];
            __align__(16) u8 p_hi[2][16][32];
            __align__(16) u8 p_md[2][16][32];
            __align__(16) u8 p_lo[2][16][32];
        } sp;
    } ks;
    __align__(16) u8 v[32][256];
    __align__(16) float sc[32][4];
    __align__(16) u8 q_hi[2][16][128];
    __align__(16) u8 q_md[2][16][128];
    __align__(16) u8 q_lo[2][16][128];
    float qs_hi[2][16];
    float qs_md[2][16];
    float qs_lo[2][16];
    float p_scale[2][16];
    float m[16];
    float l[16];
    float alpha[16];
    const u8* ptrs[32];
};

static_assert(sizeof(SdsaAttnTcSmem) == 30144, "SdsaAttnTcSmem must be 30144 bytes");

__device__ __forceinline__ void sdsa_tc_prep_ptrs(
    const u8** dst_ptrs,
    const u8* kv_pages,
    const u32* bt,
    const u32* sel_row,
    u32 t_base,
    int nt,
    int tid,
    u32 page_bytes,
    u32 kv_offset_in_page,
    u32 tokens_per_page
) {
    if (tid < 32) {
        const u8* row = kv_pages;
        if (tid < nt) {
            bool tpp_pow2 = (tokens_per_page & (tokens_per_page - 1u)) == 0u;
            u32 tpp_shift = __ffs(tokens_per_page) - 1u;
            u32 tpp_mask = tokens_per_page - 1u;
            bool tpp_384 = (tokens_per_page == 384u);
            u32 t = __ldg(sel_row + t_base + (u32)tid);
            u32 ps, tip;
            fast_divmod_tpp(t, tokens_per_page, tpp_pow2, tpp_shift, tpp_mask, tpp_384, ps, tip);
            row = kv_pages + (u64)__ldg(bt + ps) * page_bytes + kv_offset_in_page + (u64)tip * 528ull;
        }
        dst_ptrs[tid] = row;
    }
}

template <int PART>
__device__ __forceinline__ void sdsa_tc_issue_part(
    u8 (*dst)[256],
    float (*sc)[4],
    const u8* const* row_ptrs,
    int nt,
    int tid,
    bool base_aligned16
) {
    int k0 = tid >> 4;
    int k1 = k0 + 16;
    int col = (tid & 15) * 16;
    bool v0 = k0 < nt;
    bool v1 = k1 < nt;
    const u8* row0 = row_ptrs[k0] + (PART * 256);
    const u8* row1 = row_ptrs[k1] + (PART * 256);
    int sc0 = sdsa_tc_swz(k0, col);
    int sc1 = sdsa_tc_swz(k1, col);
    if (base_aligned16) {
        sdsa_tc_cp_async16(&dst[k0][sc0], row0 + col, v0 ? 16 : 0);
        sdsa_tc_cp_async16(&dst[k1][sc1], row1 + col, v1 ? 16 : 0);
        if (PART == 0 && tid < 32) {
            bool vs = tid < nt;
            sdsa_tc_cp_async16(&sc[tid][0], row_ptrs[tid] + 512, vs ? 16 : 0);
        }
    } else {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            sdsa_tc_cp_async4(&dst[k0][sc0 + 4 * w], row0 + col + 4 * w, v0 ? 4 : 0);
            sdsa_tc_cp_async4(&dst[k1][sc1 + 4 * w], row1 + col + 4 * w, v1 ? 4 : 0);
        }
        if (PART == 0 && tid < 32) {
            bool vs = tid < nt;
            const u8* sp = row_ptrs[tid] + 512;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                sdsa_tc_cp_async4(&sc[tid][w], sp + 4 * w, vs ? 4 : 0);
            }
        }
    }
    sdsa_tc_cp_async_commit();
}

extern "C" __global__ __launch_bounds__(256, 3) void sdsa_attend_flash16(
    const float* q,
    const u8* kv_pages,
    const u32* block_tables,
    const u32* sel_indices,
    const u32* sel_counts,
    const u32* seq_ids,
    float* out,
    u32 num_queries,
    u32 q_stride,
    u32 top_k_stride,
    u32 num_q_heads,
    u32 head_dim,
    u32 page_bytes,
    u32 tokens_per_page,
    u32 kv_offset_in_page,
    u32 block_table_stride,
    float scale,
    u32 is_bf16_kv,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tq = blockIdx.x;
    if (tq >= num_queries) {
        pdl_launch_dependents(pdl);
        return;
    }
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int grp = warp >> 2;
    int wq = warp & 3;

    u32 seq = seq_ids ? seq_ids[tq] : 0u;
    u32 k_sel = sel_counts[tq];
    const u32* sel_row = sel_indices + (u64)tq * top_k_stride;
    const u32* bt = block_tables + (u64)seq * block_table_stride;

    if (k_sel == 0u) {
        float* out_q = out + (u64)tq * 16ull * 256ull;
        for (u32 i = (u32)tid; i < 16u * 256u; i += 256u) out_q[i] = 0.0f;
        pdl_launch_dependents(pdl);
        return;
    }

    bool base_aligned16 = (((u64)(kv_pages + kv_offset_in_page) & 15ull) == 0ull) && ((page_bytes & 15u) == 0u);

    __shared__ SdsaAttnTcSmem sm;

    int nk = (int)k_sel;
    sdsa_tc_prep_ptrs(
        sm.ptrs, kv_pages, bt, sel_row, 0u, (nk < 32) ? nk : 32, tid,
        page_bytes, kv_offset_in_page, tokens_per_page
    );
    __syncthreads();
    sdsa_tc_issue_part<0>(sm.ks.k, sm.sc, sm.ptrs, (nk < 32) ? nk : 32, tid, base_aligned16);

    const float* qr = q + (u64)tq * q_stride;
    float scale_log2 = scale * 1.44269504088896340736f;
    float neg_inf = __int_as_float(0xff800000);
    float min_amax = 1.50463277e-36f;

    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        int h = warp + hi * 8;
        #pragma unroll
        for (int gp = 0; gp < 2; ++gp) {
            u32 p_hi = 0u;
            u32 p_md = 0u;
            u32 p_lo = 0u;
            float4 v = *(const float4*)(qr + (u64)h * 256ull + gp * 128 + lane * 4);
            float a0 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            float amax0 = sdsa_tc_red_max<32>(a0);
            float qs0 = amax0 * (1.0f / 448.0f);
            float inv0 = 448.0f / fmaxf(amax0, min_amax);
            float4 dq0, dq1, dq2;
            sdsa_tc_quant_q4(v, inv0, qs0, p_hi, dq0);
            float4 rem1 = make_float4(v.x - dq0.x, v.y - dq0.y, v.z - dq0.z, v.w - dq0.w);
            float a1 = fmaxf(fmaxf(fabsf(rem1.x), fabsf(rem1.y)), fmaxf(fabsf(rem1.z), fabsf(rem1.w)));
            float amax1 = sdsa_tc_red_max<32>(a1);
            float qs1 = amax1 * (1.0f / 448.0f);
            float inv1 = 448.0f / fmaxf(amax1, min_amax);
            sdsa_tc_quant_q4(rem1, inv1, qs1, p_md, dq1);
            float4 rem2 = make_float4(rem1.x - dq1.x, rem1.y - dq1.y, rem1.z - dq1.z, rem1.w - dq1.w);
            float a2 = fmaxf(fmaxf(fabsf(rem2.x), fabsf(rem2.y)), fmaxf(fabsf(rem2.z), fabsf(rem2.w)));
            float amax2 = sdsa_tc_red_max<32>(a2);
            float qs2 = amax2 * (1.0f / 448.0f);
            float inv2 = 448.0f / fmaxf(amax2, min_amax);
            sdsa_tc_quant_q4(rem2, inv2, qs2, p_lo, dq2);
            if (lane == 0) {
                sm.qs_hi[gp][h] = qs0 * scale_log2;
                sm.qs_md[gp][h] = qs1 * scale_log2;
                sm.qs_lo[gp][h] = qs2 * scale_log2;
            }
            int qoff = sdsa_tc_swz_q(h, lane * 4);
            *(u32*)(&sm.q_hi[gp][h][qoff]) = p_hi;
            *(u32*)(&sm.q_md[gp][h][qoff]) = p_md;
            *(u32*)(&sm.q_lo[gp][h][qoff]) = p_lo;
        }
    }
    if (tid < 16) {
        sm.m[tid] = neg_inf;
        sm.l[tid] = 0.0f;
    }

    float o[4][4] = {};

    for (int t0 = 0; t0 < nk; t0 += 32) {
        sdsa_tc_cp_async_wait_all();
        __syncthreads();

        int nt_cur = ((nk - t0) < 32) ? (nk - t0) : 32;
        sdsa_tc_issue_part<1>(sm.v, sm.sc, sm.ptrs, nt_cur, tid, base_aligned16);

        {
            int kb = wq * 8 + g;
            int kk = wq * 8 + 2 * t;
            float ks_0 = sm.sc[kk][grp];
            float ks_1 = sm.sc[kk + 1][grp];
            float qs_hi0 = sm.qs_hi[grp][g];
            float qs_md0 = sm.qs_md[grp][g];
            float qs_lo0 = sm.qs_lo[grp][g];
            float qs_hi1 = sm.qs_hi[grp][g + 8];
            float qs_md1 = sm.qs_md[grp][g + 8];
            float qs_lo1 = sm.qs_lo[grp][g + 8];
            float acc_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_md[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c0 = ks * 32 + 4 * t;
                int d0 = grp * 128 + c0;
                int q0 = sdsa_tc_swz_q(g, c0);
                int q1 = sdsa_tc_swz_q(g, c0 + 16);
                u32 b0 = *(const u32*)(&sm.ks.k[kb][sdsa_tc_swz(kb, d0)]);
                u32 b1 = *(const u32*)(&sm.ks.k[kb][sdsa_tc_swz(kb, d0 + 16)]);
                u32 a[4] = {
                    *(const u32*)(&sm.q_hi[grp][g][q0]),
                    *(const u32*)(&sm.q_hi[grp][g + 8][q0]),
                    *(const u32*)(&sm.q_hi[grp][g][q1]),
                    *(const u32*)(&sm.q_hi[grp][g + 8][q1]),
                };
                sdsa_tc_mma_e4m3(acc_hi, a, b0, b1);
                a[0] = *(const u32*)(&sm.q_md[grp][g][q0]);
                a[1] = *(const u32*)(&sm.q_md[grp][g + 8][q0]);
                a[2] = *(const u32*)(&sm.q_md[grp][g][q1]);
                a[3] = *(const u32*)(&sm.q_md[grp][g + 8][q1]);
                sdsa_tc_mma_e4m3(acc_md, a, b0, b1);
                a[0] = *(const u32*)(&sm.q_lo[grp][g][q0]);
                a[1] = *(const u32*)(&sm.q_lo[grp][g + 8][q0]);
                a[2] = *(const u32*)(&sm.q_lo[grp][g][q1]);
                a[3] = *(const u32*)(&sm.q_lo[grp][g + 8][q1]);
                sdsa_tc_mma_e4m3(acc_lo, a, b0, b1);
            }
            float s00 = (acc_hi[0] * qs_hi0 + acc_md[0] * qs_md0 + acc_lo[0] * qs_lo0) * ks_0;
            float s01 = (acc_hi[1] * qs_hi0 + acc_md[1] * qs_md0 + acc_lo[1] * qs_lo0) * ks_1;
            float s10 = (acc_hi[2] * qs_hi1 + acc_md[2] * qs_md1 + acc_lo[2] * qs_lo1) * ks_0;
            float s11 = (acc_hi[3] * qs_hi1 + acc_md[3] * qs_md1 + acc_lo[3] * qs_lo1) * ks_1;
            __syncthreads();
            sm.ks.sp.s[grp][g][kk] = s00;
            sm.ks.sp.s[grp][g][kk + 1] = s01;
            sm.ks.sp.s[grp][g + 8][kk] = s10;
            sm.ks.sp.s[grp][g + 8][kk + 1] = s11;
        }
        __syncthreads();

        int t_next = t0 + 32;
        if (t_next < nk) {
            sdsa_tc_prep_ptrs(
                sm.ptrs, kv_pages, bt, sel_row, (u32)t_next, ((nk - t_next) < 32) ? (nk - t_next) : 32, tid,
                page_bytes, kv_offset_in_page, tokens_per_page
            );
        }

        {
            int sm_h = tid >> 4;
            int sm_kp = (tid & 15) * 2;
            float2 s0 = *(const float2*)(&sm.ks.sp.s[0][sm_h][sm_kp]);
            float2 s1 = *(const float2*)(&sm.ks.sp.s[1][sm_h][sm_kp]);
            float sv0 = (sm_kp < nt_cur) ? (s0.x + s1.x) : neg_inf;
            float sv1 = (sm_kp + 1 < nt_cur) ? (s0.y + s1.y) : neg_inf;
            float mx = sdsa_tc_red_max<16>(fmaxf(sv0, sv1));
            float mo = sm.m[sm_h];
            float mn = fmaxf(mo, mx);
            float pv0 = (sv0 == neg_inf) ? 0.0f : sdsa_tc_exp2(sv0 - mn);
            float pv1 = (sv1 == neg_inf) ? 0.0f : sdsa_tc_exp2(sv1 - mn);
            float ps = sdsa_tc_red_sum<16>(pv0 + pv1);
            float w00 = pv0 * sm.sc[sm_kp][2];
            float w01 = pv1 * sm.sc[sm_kp + 1][2];
            float w10 = pv0 * sm.sc[sm_kp][3];
            float w11 = pv1 * sm.sc[sm_kp + 1][3];
            float pm0 = sdsa_tc_red_max<16>(fmaxf(fabsf(w00), fabsf(w01)));
            float pm1 = sdsa_tc_red_max<16>(fmaxf(fabsf(w10), fabsf(w11)));
            float inv0 = 448.0f * sdsa_tc_rcp(fmaxf(pm0, min_amax));
            float inv1 = 448.0f * sdsa_tc_rcp(fmaxf(pm1, min_amax));
            u16 h0, m0, l0, h1, m1, l1;
            sdsa_tc_quant_p3(w00, w01, inv0, h0, m0, l0);
            sdsa_tc_quant_p3(w10, w11, inv1, h1, m1, l1);
            *(u16*)(&sm.ks.sp.p_hi[0][sm_h][sm_kp]) = h0;
            *(u16*)(&sm.ks.sp.p_md[0][sm_h][sm_kp]) = m0;
            *(u16*)(&sm.ks.sp.p_lo[0][sm_h][sm_kp]) = l0;
            *(u16*)(&sm.ks.sp.p_hi[1][sm_h][sm_kp]) = h1;
            *(u16*)(&sm.ks.sp.p_md[1][sm_h][sm_kp]) = m1;
            *(u16*)(&sm.ks.sp.p_lo[1][sm_h][sm_kp]) = l1;
            __syncwarp();
            if ((tid & 15) == 0) {
                float a = (mo == neg_inf) ? 0.0f : sdsa_tc_exp2(mo - mn);
                sm.alpha[sm_h] = a;
                sm.l[sm_h] = sm.l[sm_h] * a + ps;
                sm.m[sm_h] = mn;
                sm.p_scale[0][sm_h] = pm0 * (1.0f / 448.0f);
                sm.p_scale[1][sm_h] = pm1 * (1.0f / 448.0f);
            }
        }
        sdsa_tc_cp_async_wait_all();
        __syncthreads();

        u32 ph[4] = {
            *(const u32*)(&sm.ks.sp.p_hi[grp][g][4 * t]),
            *(const u32*)(&sm.ks.sp.p_hi[grp][g + 8][4 * t]),
            *(const u32*)(&sm.ks.sp.p_hi[grp][g][16 + 4 * t]),
            *(const u32*)(&sm.ks.sp.p_hi[grp][g + 8][16 + 4 * t]),
        };
        u32 pm[4] = {
            *(const u32*)(&sm.ks.sp.p_md[grp][g][4 * t]),
            *(const u32*)(&sm.ks.sp.p_md[grp][g + 8][4 * t]),
            *(const u32*)(&sm.ks.sp.p_md[grp][g][16 + 4 * t]),
            *(const u32*)(&sm.ks.sp.p_md[grp][g + 8][16 + 4 * t]),
        };
        u32 pl[4] = {
            *(const u32*)(&sm.ks.sp.p_lo[grp][g][4 * t]),
            *(const u32*)(&sm.ks.sp.p_lo[grp][g + 8][4 * t]),
            *(const u32*)(&sm.ks.sp.p_lo[grp][g][16 + 4 * t]),
            *(const u32*)(&sm.ks.sp.p_lo[grp][g + 8][16 + 4 * t]),
        };
        if (t_next < nk) {
            __syncthreads();
            sdsa_tc_issue_part<0>(
                sm.ks.k, sm.sc, sm.ptrs, ((nk - t_next) < 32) ? (nk - t_next) : 32, tid, base_aligned16
            );
        }

        {
            int r4 = g & 3;
            int g4 = g & 4;
            float a0 = sm.alpha[g];
            float ps0 = sm.p_scale[grp][g];
            float a1 = sm.alpha[g + 8];
            float ps1 = sm.p_scale[grp][g + 8];
            int kv0 = 4 * t + r4;
            int kv1 = 16 + kv0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0;
                o[j][1] *= a0;
                o[j][2] *= a1;
                o[j][3] *= a1;
                int dcol = grp * 128 + wq * 32 + j * 8 + g4;
                u32 b0 = sdsa_tc_transpose_4x4_b8(*(const u32*)(&sm.v[kv0][sdsa_tc_swz(kv0, dcol)]), r4);
                u32 b1 = sdsa_tc_transpose_4x4_b8(*(const u32*)(&sm.v[kv1][sdsa_tc_swz(kv1, dcol)]), r4);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                sdsa_tc_mma_e4m3(acc, ph, b0, b1);
                float t0 = acc[0];
                float t1 = acc[1];
                float t2 = acc[2];
                float t3 = acc[3];
                acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
                sdsa_tc_mma_e4m3(acc, pm, b0, b1);
                t0 = fmaf(acc[0], 1.0f / 16.0f, t0);
                t1 = fmaf(acc[1], 1.0f / 16.0f, t1);
                t2 = fmaf(acc[2], 1.0f / 16.0f, t2);
                t3 = fmaf(acc[3], 1.0f / 16.0f, t3);
                acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
                sdsa_tc_mma_e4m3(acc, pl, b0, b1);
                o[j][0] = fmaf(fmaf(acc[0], 1.0f / 256.0f, t0), ps0, o[j][0]);
                o[j][1] = fmaf(fmaf(acc[1], 1.0f / 256.0f, t1), ps0, o[j][1]);
                o[j][2] = fmaf(fmaf(acc[2], 1.0f / 256.0f, t2), ps1, o[j][2]);
                o[j][3] = fmaf(fmaf(acc[3], 1.0f / 256.0f, t3), ps1, o[j][3]);
            }
        }
    }

    float* out_q = out + (u64)tq * 16ull * 256ull;
    float inv_l0 = (sm.l[g] > 0.0f) ? (1.0f / sm.l[g]) : 0.0f;
    float inv_l1 = (sm.l[g + 8] > 0.0f) ? (1.0f / sm.l[g + 8]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        *(float2*)(out_q + (u64)g * 256ull + d) = make_float2(o[j][0] * inv_l0, o[j][1] * inv_l0);
        *(float2*)(out_q + (u64)(g + 8) * 256ull + d) = make_float2(o[j][2] * inv_l1, o[j][3] * inv_l1);
    }
    pdl_launch_dependents(pdl);
}


__device__ __forceinline__ float gdp_f16_dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float gdp_f16_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float gdp_f16_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ u16 gdp_f32_to_f16(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ u32 gdp_f32x2_to_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float gdp_f16_to_f32(u16 x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ void gdp_f16x2_to_f32x2(u32 p, float& lo, float& hi) {
    lo = gdp_f16_to_f32((u16)(p & 0xffffu));
    hi = gdp_f16_to_f32((u16)(p >> 16));
}

__device__ __forceinline__ void gdp_mma_f16_16816(
    float (&d)[4], const u32 (&a)[4], const u32 (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
}

__device__ __forceinline__ u32 gdp_su32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void gdp_ldsm_x4(u32 (&r)[4], const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(gdp_su32(p))
    );
}

__device__ __forceinline__ void gdp_ldsm_x2(u32 (&r)[2], const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(gdp_su32(p))
    );
}

__device__ __forceinline__ void gdp_ldsm_x2_trans(u32 (&r)[2], const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(gdp_su32(p))
    );
}

__device__ __forceinline__ void gdp_cp16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(gdp_su32(smem_ptr)), "l"(gmem_ptr));
#else
    (void)smem_ptr;
    (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void gdp_cp_commit() {
    asm volatile("cp.async.commit_group;\n" :::);
}

template <int N>
__device__ __forceinline__ void gdp_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ u32 gdp_swz_b16(u32 row, u32 col) {
    return col ^ ((row & 7u) << 3);
}

struct __align__(16) GdpChunkMetaF16 {
    u16 tinv[6][16][16];
    u16 qk[16][48];
    float v_scale[48];
    float pinit[16];
    float fs;
    float pad[3];
};

static_assert(sizeof(GdpChunkMetaF16) == 4880 && (sizeof(GdpChunkMetaF16) & 15) == 0, "GdpChunkMetaF16 size");

struct GdpGramF16Smem {
    __align__(16) u16 Q[16][128];
    __align__(16) u16 K[48][128];
    __align__(16) u16 T[48][48];
    __align__(16) u16 T2[3][16][16];
    __align__(16) u16 QK[16][48];
    __align__(16) float s_D[16][16];
    float s_vscale[48];
    float s_decay[16];
    float s_beta[48];
};

__device__ __forceinline__ void gdp_mm16x8_f16(
    const u16* A, u32 ldA, const u16* B, u32 ldB, u32 half, u32 lane, float (&d)[4]
) {
    u32 a[4], b[2];
    gdp_ldsm_x4(a, A + (lane & 15u) * ldA + ((lane >> 4) << 3));
    gdp_ldsm_x2_trans(b, B + (lane & 15u) * ldB + half);
    gdp_mma_f16_16816(d, a, b);
}

__device__ __forceinline__ void gdp_st16x8_f16(
    u16* dst, u32 ld, u32 half, u32 g, u32 t, const float (&d)[4]
) {
    *(u32*)(dst + g * ld + half + 2u * t) = gdp_f32x2_to_f16x2(d[0], d[1]);
    *(u32*)(dst + (g + 8u) * ld + half + 2u * t) = gdp_f32x2_to_f16x2(d[2], d[3]);
}

extern "C" __global__ __launch_bounds__(256, 3) void gdp_gram_tf32(
    const float* conv_y,
    const float* ab,
    const float* a_log,
    const float* dt_bias,
    float* q_normed,
    float* k_normed,
    float* v_out,
    float* decay_out,
    float* beta_out,
    float* gram_kk,
    float* gram_kq,
    u32 batch,
    u32 tokens_per_seq,
    u32 n_heads,
    u32 qk_dim,
    u32 v_dim,
    u32 conv_cols,
    u32 ab_stride,
    u32 pdl
) {
    pdl_wait(pdl);
    (void)decay_out;
    (void)beta_out;
    (void)gram_kq;
    (void)qk_dim;
    (void)v_dim;
    u32 c_idx = blockIdx.x;
    u32 h = blockIdx.y;
    u32 seq = blockIdx.z;
    u32 n_chunks = (tokens_per_seq + 15u) >> 4;
    if (c_idx >= n_chunks || h >= n_heads || seq >= batch) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 t_start = c_idx * 16u;
    u32 len = tokens_per_seq - t_start;
    if (len > 16u) len = 16u;
    u32 n_keys = len * 3u;

    u32 tid = threadIdx.x;
    u32 wl = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;

    __shared__ GdpGramF16Smem sm;

    u16* q_f16_out = (u16*)q_normed;
    u16* k_f16_out = (u16*)k_normed;
    u16* v_f16_out = (u16*)v_out;
    GdpChunkMetaF16* meta_out = (GdpChunkMetaF16*)gram_kk;

    u32 k_off = n_heads * 128u;
    u32 v_off = k_off + n_heads * 3u * 128u;
    u64 head_base_t = ((u64)seq * n_heads + h) * tokens_per_seq;
    float alog_exp = expf(a_log[h]);
    float dt_b = dt_bias[h];

    for (u32 ti = wl; ti < 16u; ti += 8u) {
        u32 c4 = lane * 4u;
        if (ti < len) {
            u32 gt = seq * tokens_per_seq + t_start + ti;
            const float* cy = conv_y + (u64)gt * conv_cols;
            const float* ab_row = ab + (u64)gt * ab_stride;

            float4 qv = ((const float4*)(cy + (u64)h * 128ull))[lane];
            float invq = rsqrtf(warp_reduce_sum(gdp_f16_dot4(qv, qv)) + 1e-6f);
            uint2 qb = make_uint2(
                gdp_f32x2_to_f16x2(qv.x * invq, qv.y * invq),
                gdp_f32x2_to_f16x2(qv.z * invq, qv.w * invq)
            );
            u32 q_swz = gdp_swz_b16(ti, c4);
            *(uint2*)(&sm.Q[ti][q_swz]) = qb;
            *(uint2*)(&q_f16_out[(head_base_t + t_start + ti) * 128ull + q_swz]) = qb;

            #pragma unroll
            for (u32 j = 0u; j < 3u; ++j) {
                float4 kv = ((const float4*)(cy + k_off + ((u64)h * 3u + j) * 128ull))[lane];
                float invk = rsqrtf(warp_reduce_sum(gdp_f16_dot4(kv, kv)) + 1e-6f);
                uint2 kb = make_uint2(
                    gdp_f32x2_to_f16x2(kv.x * invk, kv.y * invk),
                    gdp_f32x2_to_f16x2(kv.z * invk, kv.w * invk)
                );
                u32 p = ti * 3u + j;
                u32 k_swz = gdp_swz_b16(p, c4);
                *(uint2*)(&sm.K[p][k_swz]) = kb;
                *(uint2*)(&k_f16_out[(head_base_t * 3ull + (u64)(t_start + ti) * 3ull + j) * 128ull + k_swz]) = kb;

                float2 vv = ((const float2*)(cy + v_off + ((u64)h * 3u + j) * 64ull))[lane];
                float vmax = fmaxf(fabsf(vv.x), fabsf(vv.y));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
                }
                vmax = fmaxf(vmax, 1e-6f);
                float vinv = 1.0f / vmax;
                u64 v_dst = (head_base_t * 3ull + (u64)(t_start + ti) * 3ull + j) * 64ull;
                ((u32*)(v_f16_out + v_dst))[lane] = gdp_f32x2_to_f16x2(vv.x * vinv, vv.y * vinv);
                if (lane == 0u) {
                    sm.s_vscale[p] = vmax;
                    sm.s_beta[p] = gdp_f16_sigmoid(ab_row[n_heads + h * 3u + j]);
                }
            }
            if (lane == 0u) {
                float gv = alog_exp * gdp_f16_softplus(ab_row[h] + dt_b);
                sm.s_decay[ti] = expf(-gv);
            }
        } else {
            *(uint2*)(&sm.Q[ti][gdp_swz_b16(ti, c4)]) = make_uint2(0u, 0u);
            #pragma unroll
            for (u32 j = 0u; j < 3u; ++j) {
                u32 p = ti * 3u + j;
                *(uint2*)(&sm.K[p][gdp_swz_b16(p, c4)]) = make_uint2(0u, 0u);
                if (lane == 0u) {
                    sm.s_vscale[p] = 0.0f;
                    sm.s_beta[p] = 0.0f;
                }
            }
            if (lane == 0u) sm.s_decay[ti] = 1.0f;
        }
    }
    __syncthreads();

    if (tid < 16u) {
        for (u32 t2 = 0u; t2 < tid; ++t2) {
            sm.s_D[tid][t2] = 0.0f;
        }
        float prod = 1.0f;
        for (u32 t2 = tid; t2 < 16u; ++t2) {
            if (t2 > tid && t2 < len) prod *= sm.s_decay[t2];
            sm.s_D[tid][t2] = (t2 < len) ? prod : 0.0f;
        }
    }
    if (tid < 96u) {
        u32 blk = tid >> 5;
        u32 rem = tid & 31u;
        u32 rb = (blk == 2u) ? 16u : 0u;
        u32 cb = (blk == 0u) ? 16u : 32u;
        u32 rr = rb + (rem >> 1);
        u32 cc = cb + (rem & 1u) * 8u;
        *(uint4*)(&sm.T[rr][cc]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    if (wl < 6u) {
        static const u8 k_kp[6] = {0u, 1u, 1u, 2u, 2u, 2u};
        static const u8 k_kq[6] = {0u, 0u, 1u, 0u, 1u, 2u};
        u32 m0 = (u32)k_kp[wl] * 16u;
        u32 n0 = (u32)k_kq[wl] * 16u;
        float d0[4] = {}, d1[4] = {};
        u32 ar = m0 + (lane & 15u);
        u32 br = n0 + (lane & 7u);
        #pragma unroll
        for (u32 k0 = 0u; k0 < 128u; k0 += 16u) {
            u32 a[4], b0[2], b1[2];
            gdp_ldsm_x4(a, &sm.K[ar][gdp_swz_b16(ar, k0 + ((lane >> 4) << 3))]);
            u32 bc = k0 + (((lane >> 3) & 1u) << 3);
            gdp_ldsm_x2(b0, &sm.K[br][gdp_swz_b16(br, bc)]);
            gdp_ldsm_x2(b1, &sm.K[br + 8u][gdp_swz_b16(br + 8u, bc)]);
            gdp_mma_f16_16816(d0, a, b0);
            gdp_mma_f16_16816(d1, a, b1);
        }
        u32 r0 = m0 + g;
        u32 r1 = r0 + 8u;
        float b0_s = sm.s_beta[r0];
        float b1_s = sm.s_beta[r1];
        u32 c00 = n0 + 2u * t;
        u32 c10 = c00 + 8u;
        sm.T[r0][c00]      = gdp_f32_to_f16((c00 < r0 && r0 < n_keys) ? (-b0_s * sm.s_D[c00 / 3u][r0 / 3u] * d0[0]) : 0.0f);
        sm.T[r0][c00 + 1u] = gdp_f32_to_f16((c00 + 1u < r0 && r0 < n_keys) ? (-b0_s * sm.s_D[(c00 + 1u) / 3u][r0 / 3u] * d0[1]) : 0.0f);
        sm.T[r1][c00]      = gdp_f32_to_f16((c00 < r1 && r1 < n_keys) ? (-b1_s * sm.s_D[c00 / 3u][r1 / 3u] * d0[2]) : 0.0f);
        sm.T[r1][c00 + 1u] = gdp_f32_to_f16((c00 + 1u < r1 && r1 < n_keys) ? (-b1_s * sm.s_D[(c00 + 1u) / 3u][r1 / 3u] * d0[3]) : 0.0f);
        sm.T[r0][c10]      = gdp_f32_to_f16((c10 < r0 && r0 < n_keys) ? (-b0_s * sm.s_D[c10 / 3u][r0 / 3u] * d1[0]) : 0.0f);
        sm.T[r0][c10 + 1u] = gdp_f32_to_f16((c10 + 1u < r0 && r0 < n_keys) ? (-b0_s * sm.s_D[(c10 + 1u) / 3u][r0 / 3u] * d1[1]) : 0.0f);
        sm.T[r1][c10]      = gdp_f32_to_f16((c10 < r1 && r1 < n_keys) ? (-b1_s * sm.s_D[c10 / 3u][r1 / 3u] * d1[2]) : 0.0f);
        sm.T[r1][c10 + 1u] = gdp_f32_to_f16((c10 + 1u < r1 && r1 < n_keys) ? (-b1_s * sm.s_D[(c10 + 1u) / 3u][r1 / 3u] * d1[3]) : 0.0f);
    } else {
        u32 n_iters = (wl == 6u) ? 2u : 1u;
        for (u32 it = 0u; it < n_iters; ++it) {
            u32 n0 = ((wl == 6u) ? it : 2u) * 16u;
            float d0[4] = {}, d1[4] = {};
            u32 ar = lane & 15u;
            u32 br = n0 + (lane & 7u);
            #pragma unroll
            for (u32 k0 = 0u; k0 < 128u; k0 += 16u) {
                u32 a[4], b0[2], b1[2];
                gdp_ldsm_x4(a, &sm.Q[ar][gdp_swz_b16(ar, k0 + ((lane >> 4) << 3))]);
                u32 bc = k0 + (((lane >> 3) & 1u) << 3);
                gdp_ldsm_x2(b0, &sm.K[br][gdp_swz_b16(br, bc)]);
                gdp_ldsm_x2(b1, &sm.K[br + 8u][gdp_swz_b16(br + 8u, bc)]);
                gdp_mma_f16_16816(d0, a, b0);
                gdp_mma_f16_16816(d1, a, b1);
            }
            u32 c00 = n0 + 2u * t;
            u32 c10 = c00 + 8u;
            sm.QK[g][c00]           = gdp_f32_to_f16((g < len && c00 < (g + 1u) * 3u) ? (sm.s_D[c00 / 3u][g] * d0[0]) : 0.0f);
            sm.QK[g][c00 + 1u]      = gdp_f32_to_f16((g < len && c00 + 1u < (g + 1u) * 3u) ? (sm.s_D[(c00 + 1u) / 3u][g] * d0[1]) : 0.0f);
            sm.QK[g + 8u][c00]      = gdp_f32_to_f16((g + 8u < len && c00 < (g + 9u) * 3u) ? (sm.s_D[c00 / 3u][g + 8u] * d0[2]) : 0.0f);
            sm.QK[g + 8u][c00 + 1u] = gdp_f32_to_f16((g + 8u < len && c00 + 1u < (g + 9u) * 3u) ? (sm.s_D[(c00 + 1u) / 3u][g + 8u] * d0[3]) : 0.0f);
            sm.QK[g][c10]           = gdp_f32_to_f16((g < len && c10 < (g + 1u) * 3u) ? (sm.s_D[c10 / 3u][g] * d1[0]) : 0.0f);
            sm.QK[g][c10 + 1u]      = gdp_f32_to_f16((g < len && c10 + 1u < (g + 1u) * 3u) ? (sm.s_D[(c10 + 1u) / 3u][g] * d1[1]) : 0.0f);
            sm.QK[g + 8u][c10]      = gdp_f32_to_f16((g + 8u < len && c10 < (g + 9u) * 3u) ? (sm.s_D[c10 / 3u][g + 8u] * d1[2]) : 0.0f);
            sm.QK[g + 8u][c10 + 1u] = gdp_f32_to_f16((g + 8u < len && c10 + 1u < (g + 9u) * 3u) ? (sm.s_D[(c10 + 1u) / 3u][g + 8u] * d1[3]) : 0.0f);
        }
    }
    __syncthreads();

    if (wl < 3u) {
        u32 b0 = wl * 16u;
        if (lane < 16u) {
            u32 c = lane;
            u32 col = b0 + c;
            u16 diag_val = (col < n_keys) ? (u16)0x3c00u : (u16)0u;
            for (u32 r = 0u; r <= c; ++r) {
                sm.T2[wl][r][c] = (r == c) ? diag_val : (u16)0u;
            }
            for (u32 r = c + 1u; r < 16u; ++r) {
                float s = 0.0f;
                if (b0 + r < n_keys && col < n_keys) {
                    for (u32 m = c; m < r; ++m) {
                        s += gdp_f16_to_f32(sm.T[b0 + r][b0 + m]) * gdp_f16_to_f32(sm.T2[wl][m][c]);
                    }
                }
                sm.T2[wl][r][c] = gdp_f32_to_f16(s);
            }
        }
        __syncwarp();
        if (lane < 16u) {
            u32 c = lane;
            u32 col = b0 + c;
            for (u32 r = 0u; r < 16u; ++r) {
                sm.T[b0 + r][col] = sm.T2[wl][r][c];
            }
        }
    }
    __syncthreads();

    if (wl < 6u) {
        u32 blk = wl >> 1;
        u32 half = (wl & 1u) * 8u;
        u32 rb = (blk == 0u) ? 16u : 32u;
        u32 cb = (blk == 1u) ? 16u : 0u;
        float d[4] = {};
        gdp_mm16x8_f16(&sm.T[rb][cb], 48u, &sm.T[cb][cb], 48u, half, lane, d);
        gdp_st16x8_f16(&sm.T2[blk][0][0], 16u, half, g, t, d);
    }
    __syncthreads();
    if (wl < 4u) {
        u32 blk = wl >> 1;
        u32 half = (wl & 1u) * 8u;
        u32 rb = (blk == 0u) ? 16u : 32u;
        u32 cb = (blk == 0u) ? 0u : 16u;
        float d[4] = {};
        gdp_mm16x8_f16(&sm.T[rb][rb], 48u, &sm.T2[blk][0][0], 16u, half, lane, d);
        gdp_st16x8_f16(&sm.T[rb][cb], 48u, half, g, t, d);
    }
    __syncthreads();
    if (wl < 2u) {
        u32 half = (wl & 1u) * 8u;
        float d[4] = {};
        gdp_mm16x8_f16(&sm.T[32][32], 48u, &sm.T2[2][0][0], 16u, half, lane, d);
        gdp_mm16x8_f16(&sm.T[32][16], 48u, &sm.T2[0][0][0], 16u, half, lane, d);
        gdp_st16x8_f16(&sm.T[32][0], 48u, half, g, t, d);
    }
    __syncthreads();

    {
        u16* Qtmp = &sm.T2[0][0][0];
        if (wl < 6u) {
            u32 blk = wl >> 1;
            u32 half = (wl & 1u) * 8u;
            u32 cb = blk * 16u;
            float d[4] = {};
            for (u32 kb = cb; kb < 48u; kb += 16u) {
                gdp_mm16x8_f16(&sm.QK[0][kb], 48u, &sm.T[kb][cb], 48u, half, lane, d);
            }
            gdp_st16x8_f16(Qtmp + cb, 48u, half, g, t, d);
        }
        __syncthreads();

        GdpChunkMetaF16& dst = meta_out[((u64)seq * n_heads + h) * n_chunks + c_idx];
        for (u32 idx = tid; idx < 16u * 48u; idx += 256u) {
            u32 ti = idx / 48u;
            u32 q = idx - ti * 48u;
            u32 lim = (ti + 1u) * 3u;
            float v = (ti < len && q < lim) ? (gdp_f16_to_f32(Qtmp[idx]) * sm.s_beta[q]) : 0.0f;
            dst.qk[ti][q] = gdp_f32_to_f16(v);
        }
        static const u8 k_bkp[6] = {0u, 1u, 1u, 2u, 2u, 2u};
        static const u8 k_bkq[6] = {0u, 0u, 1u, 0u, 1u, 2u};
        for (u32 idx = tid; idx < 6u * 256u; idx += 256u) {
            u32 blk = idx >> 8;
            u32 off = idx & 255u;
            u32 rl = off >> 4;
            u32 cl = off & 15u;
            u32 p = (u32)k_bkp[blk] * 16u + rl;
            u32 q = (u32)k_bkq[blk] * 16u + cl;
            float v = (p < n_keys && q <= p)
                ? (gdp_f16_to_f32(sm.T[p][q]) * sm.s_D[p / 3u][len - 1u] * sm.s_beta[q]) : 0.0f;
            dst.tinv[blk][rl][cl] = gdp_f32_to_f16(v);
        }
        if (tid < 48u) {
            dst.v_scale[tid] = sm.s_vscale[tid];
        }
        if (tid < 3u) {
            dst.pad[tid] = 0.0f;
        }
        if (tid == 0u) {
            float p0 = 1.0f;
            for (u32 t2 = 0u; t2 < len; ++t2) {
                p0 *= sm.s_decay[t2];
                dst.pinit[t2] = p0;
            }
            for (u32 t2 = len; t2 < 16u; ++t2) dst.pinit[t2] = 0.0f;
            dst.fs = dst.pinit[len - 1u];
        }
    }
    pdl_launch_dependents(pdl);
}

struct GdpScanF16Stage24 {
    __align__(16) u16 K[48][128];
    __align__(16) u16 Q[16][128];
    __align__(16) u16 V[48][24];
    __align__(16) GdpChunkMetaF16 meta;
};

struct GdpScanF16Smem72 {
    __align__(16) GdpScanF16Stage24 stg[2];
    __align__(16) float r_amax[4];
    __align__(16) union {
        float w_all[4][64][24];
        struct {
            u16 Rb[48][24];
            u16 Ut[24][56];
            float sq[16][24];
        } post;
    } wk;
};

static_assert(sizeof(GdpScanF16Smem72) == 71728, "GdpScanF16Smem72 must be 71728 bytes");

__device__ __forceinline__ void gdp_scan_f16_72_issue(
    GdpScanF16Stage24& dst,
    u32 c_idx,
    u32 tokens_per_seq,
    u32 n_chunks,
    u32 seq,
    u32 n_heads,
    u32 h,
    u32 v_base,
    u32 v_cnt,
    u32 tid,
    u64 head_base_t,
    const u16* q_f16,
    const u16* k_f16,
    const u16* v_f16,
    const GdpChunkMetaF16* meta_in
) {
    u32 t_start = c_idx * 16u;
    u32 len = tokens_per_seq - t_start;
    if (len > 16u) len = 16u;
    u32 n_keys = len * 3u;
    u64 k_base = (head_base_t * 3ull + (u64)t_start * 3ull) * 128ull;
    u64 q_base = (head_base_t + t_start) * 128ull;
    u64 v_base_off = (head_base_t * 3ull + (u64)t_start * 3ull) * 64ull;

    for (u32 idx = tid; idx < 48u * 16u; idx += 128u) {
        u32 p = idx >> 4;
        u32 c8 = (idx & 15u) * 8u;
        u16* d = &dst.K[p][c8];
        if (p < n_keys) {
            gdp_cp16(d, k_f16 + k_base + (u64)p * 128ull + c8);
        } else {
            *(uint4*)d = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    for (u32 idx = tid; idx < 16u * 16u; idx += 128u) {
        u32 ti = idx >> 4;
        u32 c8 = (idx & 15u) * 8u;
        u16* d = &dst.Q[ti][c8];
        if (ti < len) {
            gdp_cp16(d, q_f16 + q_base + (u64)ti * 128ull + c8);
        } else {
            *(uint4*)d = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    for (u32 idx = tid; idx < 48u * 3u; idx += 128u) {
        u32 p = idx / 3u;
        u32 vh8 = (idx - p * 3u) * 8u;
        u16* vd = &dst.V[p][vh8];
        if (p < n_keys && vh8 < v_cnt) {
            gdp_cp16(vd, v_f16 + v_base_off + (u64)p * 64ull + v_base + vh8);
        } else {
            *(uint4*)vd = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const uint4* ms = (const uint4*)(&meta_in[((u64)seq * n_heads + h) * n_chunks + c_idx]);
    uint4* md = (uint4*)(&dst.meta);
    constexpr u32 kMetaVecs = sizeof(GdpChunkMetaF16) / 16u;
    for (u32 idx = tid; idx < kMetaVecs; idx += 128u) {
        gdp_cp16(md + idx, ms + idx);
    }
    gdp_cp_commit();
}

extern "C" __global__ __launch_bounds__(128, 1) void gdp_scan_prompt_tf32(
    const float* q_normed,
    const float* k_normed,
    const float* v_in,
    const float* decay_in,
    const float* beta_in,
    const float* gram_kk,
    const float* gram_kq,
    float* s_state,
    const u64* s_state_ptrs,
    float* out,
    u32 batch,
    u32 tokens_per_seq,
    u32 n_heads,
    u32 qk_dim,
    u32 v_dim,
    u32 pdl
) {
    extern __shared__ __align__(16) u8 smem_raw[];
    GdpScanF16Smem72& sm = *(GdpScanF16Smem72*)smem_raw;
    pdl_wait(pdl);
    (void)decay_in;
    (void)beta_in;
    (void)gram_kq;
    (void)qk_dim;
    (void)v_dim;

    u32 v_strip = blockIdx.x;
    u32 h = blockIdx.y;
    u32 seq = blockIdx.z;
    if (v_strip >= 3u || h >= n_heads || seq >= batch) {
        pdl_launch_dependents(pdl);
        return;
    }

    const u16* q_f16 = (const u16*)q_normed;
    const u16* k_f16 = (const u16*)k_normed;
    const u16* v_f16 = (const u16*)v_in;
    const GdpChunkMetaF16* meta_in = (const GdpChunkMetaF16*)gram_kk;

    u32 v_base = v_strip * 24u;
    u32 v_cnt = (v_strip < 2u) ? 24u : 16u;
    u32 n_vt = v_cnt >> 3;
    u32 tid = threadIdx.x;
    u32 wl = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 kw0 = wl * 32u;

    float* S_head = (s_state_ptrs
        ? (float*)(s_state_ptrs[seq])
        : (s_state + (u64)seq * n_heads * 64ull * 128ull))
        + (u64)h * 64ull * 128ull;

    float s_reg[3][4][2];
    #pragma unroll
    for (u32 vt = 0u; vt < 3u; ++vt) {
        #pragma unroll
        for (u32 m = 0u; m < 4u; ++m) {
            if (vt < n_vt) {
                float2 f = *(const float2*)(S_head + (u64)(v_base + vt * 8u + g) * 128ull + kw0 + m * 8u + 2u * t);
                s_reg[vt][m][0] = f.x;
                s_reg[vt][m][1] = f.y;
            } else {
                s_reg[vt][m][0] = 0.0f;
                s_reg[vt][m][1] = 0.0f;
            }
        }
    }

    u64 head_base_t = ((u64)seq * n_heads + h) * tokens_per_seq;
    u32 n_chunks = (tokens_per_seq + 15u) >> 4;
    float q_scale = rsqrtf(128.0f);

    if (n_chunks > 0u) {
        gdp_scan_f16_72_issue(sm.stg[0], 0u, tokens_per_seq, n_chunks, seq, n_heads, h, v_base, v_cnt, tid, head_base_t, q_f16, k_f16, v_f16, meta_in);
    }

    for (u32 c_idx = 0u; c_idx < n_chunks; ++c_idx) {
        u32 sl = c_idx & 1u;
        if (c_idx + 1u < n_chunks) {
            gdp_scan_f16_72_issue(sm.stg[sl ^ 1u], c_idx + 1u, tokens_per_seq, n_chunks, seq, n_heads, h, v_base, v_cnt, tid, head_base_t, q_f16, k_f16, v_f16, meta_in);
            gdp_cp_wait<1>();
        } else {
            gdp_cp_wait<0>();
        }
        __syncthreads();

        u32 t_start = c_idx * 16u;
        u32 len = tokens_per_seq - t_start;
        if (len > 16u) len = 16u;
        u32 n_keys = len * 3u;
        GdpScanF16Stage24& in = sm.stg[sl];

        float s_max_l = 1e-6f;
        #pragma unroll
        for (u32 vt = 0u; vt < 3u; ++vt) {
            #pragma unroll
            for (u32 m = 0u; m < 4u; ++m) {
                s_max_l = fmaxf(s_max_l, fmaxf(fabsf(s_reg[vt][m][0]), fabsf(s_reg[vt][m][1])));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s_max_l = fmaxf(s_max_l, __shfl_xor_sync(0xffffffffu, s_max_l, off));
        }
        float s_inv = 1.0f / s_max_l;

        u32 sh0_01[4] = {
            gdp_f32x2_to_f16x2(s_reg[0][0][0] * s_inv, s_reg[0][0][1] * s_inv),
            gdp_f32x2_to_f16x2(s_reg[1][0][0] * s_inv, s_reg[1][0][1] * s_inv),
            gdp_f32x2_to_f16x2(s_reg[0][1][0] * s_inv, s_reg[0][1][1] * s_inv),
            gdp_f32x2_to_f16x2(s_reg[1][1][0] * s_inv, s_reg[1][1][1] * s_inv)
        };
        u32 sh1_01[4] = {
            gdp_f32x2_to_f16x2(s_reg[0][2][0] * s_inv, s_reg[0][2][1] * s_inv),
            gdp_f32x2_to_f16x2(s_reg[1][2][0] * s_inv, s_reg[1][2][1] * s_inv),
            gdp_f32x2_to_f16x2(s_reg[0][3][0] * s_inv, s_reg[0][3][1] * s_inv),
            gdp_f32x2_to_f16x2(s_reg[1][3][0] * s_inv, s_reg[1][3][1] * s_inv)
        };
        u32 sh0_2[4] = {
            gdp_f32x2_to_f16x2(s_reg[2][0][0] * s_inv, s_reg[2][0][1] * s_inv),
            0u,
            gdp_f32x2_to_f16x2(s_reg[2][1][0] * s_inv, s_reg[2][1][1] * s_inv),
            0u
        };
        u32 sh1_2[4] = {
            gdp_f32x2_to_f16x2(s_reg[2][2][0] * s_inv, s_reg[2][2][1] * s_inv),
            0u,
            gdp_f32x2_to_f16x2(s_reg[2][3][0] * s_inv, s_reg[2][3][1] * s_inv),
            0u
        };

        u32 br = lane & 7u;
        u32 bc0 = kw0 + (((lane >> 3) & 1u) << 3);
        u32 bc1 = bc0 + 16u;
        auto run_sk = [&](u32 row_dst, const u16 (*mat)[128], u32 r_off) {
            u32 b00[2], b01[2], b10[2], b11[2];
            gdp_ldsm_x2(b00, &mat[r_off + br][gdp_swz_b16(r_off + br, bc0)]);
            gdp_ldsm_x2(b01, &mat[r_off + br + 8u][gdp_swz_b16(r_off + br + 8u, bc0)]);
            gdp_ldsm_x2(b10, &mat[r_off + br][gdp_swz_b16(r_off + br, bc1)]);
            gdp_ldsm_x2(b11, &mat[r_off + br + 8u][gdp_swz_b16(r_off + br + 8u, bc1)]);

            float d0[4] = {}, d1[4] = {};
            gdp_mma_f16_16816(d0, sh0_01, b00);
            gdp_mma_f16_16816(d1, sh0_01, b01);
            gdp_mma_f16_16816(d0, sh1_01, b10);
            gdp_mma_f16_16816(d1, sh1_01, b11);
            sm.wk.w_all[wl][row_dst + 2u * t][g]           = d0[0] * s_max_l;
            sm.wk.w_all[wl][row_dst + 2u * t + 1u][g]      = d0[1] * s_max_l;
            sm.wk.w_all[wl][row_dst + 2u * t][8u + g]      = d0[2] * s_max_l;
            sm.wk.w_all[wl][row_dst + 2u * t + 1u][8u + g] = d0[3] * s_max_l;
            sm.wk.w_all[wl][row_dst + 8u + 2u * t][g]           = d1[0] * s_max_l;
            sm.wk.w_all[wl][row_dst + 8u + 2u * t + 1u][g]      = d1[1] * s_max_l;
            sm.wk.w_all[wl][row_dst + 8u + 2u * t][8u + g]      = d1[2] * s_max_l;
            sm.wk.w_all[wl][row_dst + 8u + 2u * t + 1u][8u + g] = d1[3] * s_max_l;

            if (n_vt > 2u) {
                float e0[4] = {}, e1[4] = {};
                gdp_mma_f16_16816(e0, sh0_2, b00);
                gdp_mma_f16_16816(e1, sh0_2, b01);
                gdp_mma_f16_16816(e0, sh1_2, b10);
                gdp_mma_f16_16816(e1, sh1_2, b11);
                sm.wk.w_all[wl][row_dst + 2u * t][16u + g]      = e0[0] * s_max_l;
                sm.wk.w_all[wl][row_dst + 2u * t + 1u][16u + g] = e0[1] * s_max_l;
                sm.wk.w_all[wl][row_dst + 8u + 2u * t][16u + g]      = e1[0] * s_max_l;
                sm.wk.w_all[wl][row_dst + 8u + 2u * t + 1u][16u + g] = e1[1] * s_max_l;
            }
        };
        run_sk(0u, in.K, 0u);
        run_sk(16u, in.K, 16u);
        run_sk(32u, in.K, 32u);
        run_sk(48u, in.Q, 0u);
        __syncthreads();

        float r_sc;
        {
            float4 rv[3];
            float r_max_w = 1e-6f;
            #pragma unroll
            for (u32 step = 0u; step < 3u; ++step) {
                u32 idx = tid + step * 128u;
                u32 r_idx = idx / 6u;
                u32 c4 = (idx - r_idx * 6u) * 4u;
                if (c4 < v_cnt) {
                    float4 a0 = *(const float4*)(&sm.wk.w_all[0][r_idx][c4]);
                    float4 a1 = *(const float4*)(&sm.wk.w_all[1][r_idx][c4]);
                    float4 a2 = *(const float4*)(&sm.wk.w_all[2][r_idx][c4]);
                    float4 a3 = *(const float4*)(&sm.wk.w_all[3][r_idx][c4]);
                    float4 tot = make_float4(
                        a0.x + a1.x + a2.x + a3.x,
                        a0.y + a1.y + a2.y + a3.y,
                        a0.z + a1.z + a2.z + a3.z,
                        a0.w + a1.w + a2.w + a3.w
                    );
                    if (r_idx < 48u) {
                        if (r_idx < n_keys) {
                            float pi = in.meta.pinit[r_idx / 3u];
                            float vs = in.meta.v_scale[r_idx];
                            uint2 vp = *(const uint2*)(&in.V[r_idx][c4]);
                            float v0f, v1f, v2f, v3f;
                            gdp_f16x2_to_f32x2(vp.x, v0f, v1f);
                            gdp_f16x2_to_f32x2(vp.y, v2f, v3f);
                            rv[step] = make_float4(
                                v0f * vs - pi * tot.x,
                                v1f * vs - pi * tot.y,
                                v2f * vs - pi * tot.z,
                                v3f * vs - pi * tot.w
                            );
                            r_max_w = fmaxf(r_max_w, fmaxf(fmaxf(fabsf(rv[step].x), fabsf(rv[step].y)), fmaxf(fabsf(rv[step].z), fabsf(rv[step].w))));
                        } else {
                            rv[step] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    } else {
                        u32 qt = r_idx - 48u;
                        float pi = (qt < len) ? in.meta.pinit[qt] : 0.0f;
                        rv[step] = make_float4(pi * tot.x, pi * tot.y, pi * tot.z, pi * tot.w);
                    }
                } else {
                    rv[step] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                r_max_w = fmaxf(r_max_w, __shfl_xor_sync(0xffffffffu, r_max_w, off));
            }
            if (lane == 0u) sm.r_amax[wl] = r_max_w;
            __syncthreads();
            r_sc = fmaxf(fmaxf(sm.r_amax[0], sm.r_amax[1]), fmaxf(sm.r_amax[2], sm.r_amax[3]));
            float r_inv = 1.0f / r_sc;
            #pragma unroll
            for (u32 step = 0u; step < 3u; ++step) {
                u32 idx = tid + step * 128u;
                u32 r_idx = idx / 6u;
                u32 c4 = (idx - r_idx * 6u) * 4u;
                if (c4 < v_cnt) {
                    if (r_idx < 48u) {
                        *(uint2*)(&sm.wk.post.Rb[r_idx][c4]) = make_uint2(
                            gdp_f32x2_to_f16x2(rv[step].x * r_inv, rv[step].y * r_inv),
                            gdp_f32x2_to_f16x2(rv[step].z * r_inv, rv[step].w * r_inv)
                        );
                    } else {
                        *(float4*)(&sm.wk.post.sq[r_idx - 48u][c4]) = rv[step];
                    }
                }
            }
        }
        __syncthreads();

        if (wl < 3u) {
            u32 tb0 = (wl * (wl + 1u)) >> 1;
            for (u32 vt = 0u; vt < n_vt; ++vt) {
                float d[4] = {};
                for (u32 cbi = 0u; cbi <= wl; ++cbi) {
                    gdp_mm16x8_f16(&in.meta.tinv[tb0 + cbi][0][0], 16u, &sm.wk.post.Rb[cbi * 16u][0], 24u, vt * 8u, lane, d);
                }
                u32 c0 = vt * 8u + 2u * t;
                u32 p0 = wl * 16u + g;
                sm.wk.post.Ut[c0][p0]           = gdp_f32_to_f16(d[0]);
                sm.wk.post.Ut[c0 + 1u][p0]      = gdp_f32_to_f16(d[1]);
                sm.wk.post.Ut[c0][p0 + 8u]      = gdp_f32_to_f16(d[2]);
                sm.wk.post.Ut[c0 + 1u][p0 + 8u] = gdp_f32_to_f16(d[3]);
            }
        } else {
            for (u32 vt = 0u; vt < n_vt; ++vt) {
                float o[4] = {};
                #pragma unroll
                for (u32 p0 = 0u; p0 < 48u; p0 += 16u) {
                    gdp_mm16x8_f16(&in.meta.qk[0][p0], 48u, &sm.wk.post.Rb[p0][0], 24u, vt * 8u, lane, o);
                }
                u32 c0 = vt * 8u + 2u * t;
                if (g < len) {
                    u32 gt = seq * tokens_per_seq + t_start + g;
                    float2 sq0 = *(const float2*)(&sm.wk.post.sq[g][c0]);
                    *(float2*)(out + ((u64)gt * n_heads + h) * 64ull + v_base + c0) =
                        make_float2((sq0.x + o[0] * r_sc) * q_scale, (sq0.y + o[1] * r_sc) * q_scale);
                }
                if (g + 8u < len) {
                    u32 gt = seq * tokens_per_seq + t_start + g + 8u;
                    float2 sq1 = *(const float2*)(&sm.wk.post.sq[g + 8u][c0]);
                    *(float2*)(out + ((u64)gt * n_heads + h) * 64ull + v_base + c0) =
                        make_float2((sq1.x + o[2] * r_sc) * q_scale, (sq1.y + o[3] * r_sc) * q_scale);
                }
            }
        }
        __syncthreads();

        float fs = in.meta.fs;
        #pragma unroll
        for (u32 vt = 0u; vt < 3u; ++vt) {
            #pragma unroll
            for (u32 m = 0u; m < 4u; ++m) {
                s_reg[vt][m][0] *= fs;
                s_reg[vt][m][1] *= fs;
            }
        }
        #pragma unroll
        for (u32 s_ = 0u; s_ < 3u; ++s_) {
            u32 p0 = s_ * 16u;
            u32 a01[4];
            gdp_ldsm_x4(a01, &sm.wk.post.Ut[lane & 15u][p0 + ((lane >> 4) << 3)]);
            u32 u2_pair[2] = {0u, 0u};
            if (n_vt > 2u) {
                gdp_ldsm_x2(u2_pair, &sm.wk.post.Ut[16u + (lane & 7u)][p0 + (((lane >> 3) & 1u) << 3)]);
            }
            u32 a2[4] = {u2_pair[0], 0u, u2_pair[1], 0u};
            u32 pr = p0 + (lane & 15u);
            #pragma unroll
            for (u32 m = 0u; m < 4u; ++m) {
                u32 bm[2];
                gdp_ldsm_x2_trans(bm, &in.K[pr][gdp_swz_b16(pr, kw0 + m * 8u)]);
                float d01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                gdp_mma_f16_16816(d01, a01, bm);
                s_reg[0][m][0] = fmaf(d01[0], r_sc, s_reg[0][m][0]);
                s_reg[0][m][1] = fmaf(d01[1], r_sc, s_reg[0][m][1]);
                s_reg[1][m][0] = fmaf(d01[2], r_sc, s_reg[1][m][0]);
                s_reg[1][m][1] = fmaf(d01[3], r_sc, s_reg[1][m][1]);
                if (n_vt > 2u) {
                    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    gdp_mma_f16_16816(d2, a2, bm);
                    s_reg[2][m][0] = fmaf(d2[0], r_sc, s_reg[2][m][0]);
                    s_reg[2][m][1] = fmaf(d2[1], r_sc, s_reg[2][m][1]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (u32 vt = 0u; vt < 3u; ++vt) {
        if (vt < n_vt) {
            #pragma unroll
            for (u32 m = 0u; m < 4u; ++m) {
                *(float2*)(S_head + (u64)(v_base + vt * 8u + g) * 128ull + kw0 + m * 8u + 2u * t) =
                    make_float2(s_reg[vt][m][0], s_reg[vt][m][1]);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

struct Q81BlockMma {
    u32 ds;
    i8 qs[32];
};

static_assert(sizeof(Q81BlockMma) == 36, "Q81BlockMma must be 36 bytes");

__device__ __forceinline__ float f16_to_f32_mma(u16 x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ u32 f32x2_to_f16x2_mma(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float q8_1_finite_mma(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ float mx_ue8m0_f32(u32 u) {
    u32 bits = u << 23;
    bits = (u == 0u) ? 0x00400000u : bits;
    bits = (u == 0xffu) ? 0u : bits;
    return __uint_as_float(bits);
}

template <int WPB>
__device__ __forceinline__ u32 ld_mx_weight_u32(const void* p, u64 pol) {
    if constexpr (WPB >= 16) {
        (void)pol;
        return ld_nc_l2_256b_u32(p);
    } else {
        return ld_stream_ef_u32(p, pol);
    }
}

template <int WPB, int RPB, bool PAIRS, bool TRIGGER_PDL = true>
__device__ __forceinline__ void mx_mmvq_q8_1_stage(
    const u8* __restrict__ w_base,
    const u32* __restrict__ x_raw,
    float* __restrict__ y_base,
    u32 n_in,
    u32 ncols,
    u64 y_col_stride,
    u32 row0,
    u32 col0,
    u32 tid,
    u32 pdl,
    float* __restrict__ s_part
) {
    static_assert(WPB == 8 || WPB == 16 || WPB == 32, "WPB");
    static_assert(RPB == 8 || RPB == 16, "RPB");
    static_assert(!PAIRS || RPB == 16, "PAIRS requires RPB=16");
    constexpr u32 kThreads = 32u * (u32)WPB;
    constexpr u32 kChains = 32u / (u32)WPB;
    constexpr u32 kQ = (RPB == 16) ? 4u : 2u;

    u32 wp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 wp_lo = wp & 7u;
    u32 wp_hi = wp >> 3;
    u32 nb = n_in >> 5;
    u64 rb = (u64)(n_in >> 7) * 132ull;
    u64 x_col_words = (u64)nb * 9ull;
    u64 pol = l2_evict_first_policy();

    const u8* wra = w_base + (u64)(row0 + g) * rb;
    const u8* wrb = wra + 8ull * rb;
    const u8* pair_tile = w_base + (u64)row0 * rb;

    u32 st_wa0 = 0u, st_wa1 = 0u, st_sa = 0u;
    u32 st_wb0 = 0u, st_wb1 = 0u, st_sb = 0u;
    if (wp < nb) {
        if constexpr (PAIRS) {
            const u32* p = (const u32*)(pair_tile + (u64)wp * 512ull) + t * 8u + g;
            u32 sc_pair = (u32)__ldg((const u16*)(pair_tile + 512ull * (u64)nb) + wp * 8u + g);
            st_sa = sc_pair & 255u;
            st_sb = sc_pair >> 8;
            st_wa0 = ld_stream_ef_u32(p + 0u, pol);
            st_wb0 = ld_stream_ef_u32(p + 32u, pol);
            st_wa1 = ld_stream_ef_u32(p + 64u, pol);
            st_wb1 = ld_stream_ef_u32(p + 96u, pol);
        } else {
            const u8* ba = wra + (u64)(wp >> 2) * 132ull;
            const u8* qa = ba + 4u + 32u * (wp & 3u) + 4u * t;
            st_wa0 = ld_stream_ef_u32(qa, pol);
            st_wa1 = ld_stream_ef_u32(qa + 16u, pol);
            st_sa = (u32)__ldg(ba + (wp & 3u));
            if constexpr (RPB == 16) {
                const u8* bb = wrb + (u64)(wp >> 2) * 132ull;
                const u8* qb = bb + 4u + 32u * (wp & 3u) + 4u * t;
                st_wb0 = ld_stream_ef_u32(qb, pol);
                st_wb1 = ld_stream_ef_u32(qb + 16u, pol);
                st_sb = (u32)__ldg(bb + (wp & 3u));
            }
        }
        asm volatile("" : "+r"(st_wa0), "+r"(st_wa1), "+r"(st_sa),
                          "+r"(st_wb0), "+r"(st_wb1), "+r"(st_sb) :: "memory");
    }

    pdl_wait(pdl & 1u);
    if constexpr (TRIGGER_PDL) {
        if ((pdl & 2u) != 0u) {
            pdl_launch_dependents(1u);
        }
    }
    const u32* x_base = pdl_coherent(x_raw);

    u32 cg = col0 + g;
    u32 c0 = col0 + 2u * t;
    const u32* xg = (cg < ncols) ? (x_base + (u64)cg * x_col_words) : 0;
    const u32* x0 = (c0 < ncols) ? (x_base + (u64)c0 * x_col_words) : 0;
    const u32* x1 = (c0 + 1u < ncols) ? (x_base + (u64)(c0 + 1u) * x_col_words) : 0;

    float acc[kChains][kQ];
    #pragma unroll
    for (u32 s = 0u; s < kChains; ++s)
        #pragma unroll
        for (u32 q = 0u; q < kQ; ++q) acc[s][q] = 0.0f;
    const float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (wp < nb) {
        u32 a0[4];
        u32 a1[4];
        float dwa = mx_ue8m0_f32(st_sa);
        float dwb = 1.0f;
        if constexpr (PAIRS) {
            dwb = mx_ue8m0_f32(st_sb);
            a0[0] = mx_e4m3x2_half2(st_wa0);
            a0[1] = mx_e4m3x2_half2(st_wa0 >> 16);
            a0[2] = mx_e4m3x2_half2(st_wb0);
            a0[3] = mx_e4m3x2_half2(st_wb0 >> 16);
            a1[0] = mx_e4m3x2_half2(st_wa1);
            a1[1] = mx_e4m3x2_half2(st_wa1 >> 16);
            a1[2] = mx_e4m3x2_half2(st_wb1);
            a1[3] = mx_e4m3x2_half2(st_wb1 >> 16);
        } else {
            a0[0] = mx_e4m3x2_half2(st_wa0);
            a0[2] = mx_e4m3x2_half2(st_wa0 >> 16);
            a1[0] = mx_e4m3x2_half2(st_wa1);
            a1[2] = mx_e4m3x2_half2(st_wa1 >> 16);
            if constexpr (RPB == 16) {
                a0[1] = mx_e4m3x2_half2(st_wb0);
                a0[3] = mx_e4m3x2_half2(st_wb0 >> 16);
                a1[1] = mx_e4m3x2_half2(st_wb1);
                a1[3] = mx_e4m3x2_half2(st_wb1 >> 16);
                dwb = mx_ue8m0_f32(st_sb);
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        }
        u32 q0 = xg ? xg[9u * wp + 1u + t] : 0u;
        u32 q1 = xg ? xg[9u * wp + 5u + t] : 0u;
        float d0 = x0 ? f16_to_f32_mma(((const u16*)(x0 + 9u * wp))[0]) : 0.0f;
        float d1 = x1 ? f16_to_f32_mma(((const u16*)(x1 + 9u * wp))[0]) : 0.0f;
        u32 b00, b01, b10, b11;
        mx_s8x4_half2(q0, b00, b01);
        mx_s8x4_half2(q1, b10, b11);
        float c[4];
        mx_mma_f16_k16(c, a0, b00, b01, kZero);
        mx_mma_f16_k16(c, a1, b10, b11, c);
        acc[0][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[0][0]);
        acc[0][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[0][1]);
        if constexpr (RPB == 16) {
            acc[0][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[0][2]);
            acc[0][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[0][3]);
        }
    }

    u32 steps = (nb + (u32)WPB - 1u) / (u32)WPB;
    #pragma unroll 4
    for (u32 mi = 1u; mi < steps; ++mi) {
        u32 u = wp + (u32)WPB * mi;
        if (u >= nb) break;
        u32 s = (kChains == 1u) ? 0u : (mi & (kChains - 1u));
        u32 a0[4];
        u32 a1[4];
        float dwa = 1.0f;
        float dwb = 1.0f;
        if constexpr (PAIRS) {
            const u32* p = (const u32*)(pair_tile + (u64)u * 512ull) + t * 8u + g;
            u32 scales = (u32)__ldg((const u16*)(pair_tile + 512ull * (u64)nb) + u * 8u + g);
            dwa = mx_ue8m0_f32(scales & 255u);
            dwb = mx_ue8m0_f32(scales >> 8);
            #pragma unroll
            for (u32 j = 0u; j < 2u; ++j) {
                u32 qw0 = ld_stream_ef_u32(p + j * 32u, pol);
                u32 qw1 = ld_stream_ef_u32(p + j * 32u + 64u, pol);
                a0[2u * j] = mx_e4m3x2_half2(qw0);
                a0[2u * j + 1u] = mx_e4m3x2_half2(qw0 >> 16);
                a1[2u * j] = mx_e4m3x2_half2(qw1);
                a1[2u * j + 1u] = mx_e4m3x2_half2(qw1 >> 16);
            }
        } else {
            const u8* ba = wra + (u64)(u >> 2) * 132ull;
            const u8* qa = ba + 4u + 32u * (u & 3u) + 4u * t;
            u32 wa0 = ld_mx_weight_u32<WPB>(qa, pol);
            u32 wa1 = ld_mx_weight_u32<WPB>(qa + 16u, pol);
            a0[0] = mx_e4m3x2_half2(wa0);
            a0[2] = mx_e4m3x2_half2(wa0 >> 16);
            a1[0] = mx_e4m3x2_half2(wa1);
            a1[2] = mx_e4m3x2_half2(wa1 >> 16);
            dwa = mx_ue8m0_f32((u32)__ldg(ba + (u & 3u)));
            if constexpr (RPB == 16) {
                const u8* bb = wrb + (u64)(u >> 2) * 132ull;
                const u8* qb = bb + 4u + 32u * (u & 3u) + 4u * t;
                u32 wb0 = ld_mx_weight_u32<WPB>(qb, pol);
                u32 wb1 = ld_mx_weight_u32<WPB>(qb + 16u, pol);
                a0[1] = mx_e4m3x2_half2(wb0);
                a0[3] = mx_e4m3x2_half2(wb0 >> 16);
                a1[1] = mx_e4m3x2_half2(wb1);
                a1[3] = mx_e4m3x2_half2(wb1 >> 16);
                dwb = mx_ue8m0_f32((u32)__ldg(bb + (u & 3u)));
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        }
        u32 q0 = xg ? xg[9u * u + 1u + t] : 0u;
        u32 q1 = xg ? xg[9u * u + 5u + t] : 0u;
        float d0 = x0 ? f16_to_f32_mma(((const u16*)(x0 + 9u * u))[0]) : 0.0f;
        float d1 = x1 ? f16_to_f32_mma(((const u16*)(x1 + 9u * u))[0]) : 0.0f;
        u32 b00, b01, b10, b11;
        mx_s8x4_half2(q0, b00, b01);
        mx_s8x4_half2(q1, b10, b11);
        float c[4];
        mx_mma_f16_k16(c, a0, b00, b01, kZero);
        mx_mma_f16_k16(c, a1, b10, b11, c);
        acc[s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[s][0]);
        acc[s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[s][1]);
        if constexpr (RPB == 16) {
            acc[s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[s][2]);
            acc[s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[s][3]);
        }
    }

    #pragma unroll
    for (u32 q = 0u; q < kQ; ++q) {
        u32 col = 2u * t + (q & 1u);
        u32 row = 8u * (q >> 1) + g;
        float val;
        if constexpr (WPB == 8) {
            float u0 = __fadd_rn(acc[0][q], acc[2][q]);
            float u1 = __fadd_rn(acc[1][q], acc[3][q]);
            val = __fadd_rn(u0, u1);
        } else if constexpr (WPB == 16) {
            val = __fadd_rn(acc[0][q], acc[1][q]);
        } else {
            val = acc[0][q];
        }
        s_part[(col * (u32)RPB + row) * ((u32)WPB + 1u) + wp_hi * 8u + wp_lo] = val;
    }
    __syncthreads();
    for (u32 idx = tid; idx < 8u * (u32)RPB; idx += kThreads) {
        u32 row = idx & ((u32)RPB - 1u);
        u32 col = idx / (u32)RPB;
        if (col0 + col >= ncols) continue;
        const float* p = s_part + (col * (u32)RPB + row) * ((u32)WPB + 1u);
        float wv[8];
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            if constexpr (WPB == 8) {
                wv[w] = p[w];
            } else if constexpr (WPB == 16) {
                wv[w] = __fadd_rn(p[w], p[8u + w]);
            } else {
                float u0 = __fadd_rn(p[w], p[16u + w]);
                float u1 = __fadd_rn(p[8u + w], p[24u + w]);
                wv[w] = __fadd_rn(u0, u1);
            }
        }
        float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
        float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
        y_base[(u64)(col0 + col) * y_col_stride + (u64)(row0 + row)] = __fadd_rn(r0, r1);
    }
    if constexpr (TRIGGER_PDL) {
        if ((pdl & 2u) == 0u) {
            pdl_launch_dependents(pdl & 1u);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_decode_gemv_q8_1_w8_r16(
    const u8* __restrict__ w, const u32* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 16 * 9];
    mx_mmvq_q8_1_stage<8, 16, false>(w, x, y, k, m, ld_y, blockIdx.x * 16u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(512) void mxfp8_decode_gemv_q8_1_w16_r16(
    const u8* __restrict__ w, const u32* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 16 * 17];
    mx_mmvq_q8_1_stage<16, 16, false>(w, x, y, k, m, ld_y, blockIdx.x * 16u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(512) void mxfp8_decode_gemv_q8_1_w16_r8(
    const u8* __restrict__ w, const u32* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 8 * 17];
    mx_mmvq_q8_1_stage<16, 8, false>(w, x, y, k, m, ld_y, blockIdx.x * 8u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(1024, 1) void mxfp8_decode_gemv_q8_1_w32_r16(
    const u8* __restrict__ w, const u32* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 16 * 33];
    mx_mmvq_q8_1_stage<32, 16, false>(w, x, y, k, m, ld_y, blockIdx.x * 16u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(1024, 1) void mxfp8_decode_gemv_q8_1_w32_r8(
    const u8* __restrict__ w, const u32* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 8 * 33];
    mx_mmvq_q8_1_stage<32, 8, false>(w, x, y, k, m, ld_y, blockIdx.x * 8u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_decode_gemv_q8_1_paired_w8_r16(
    const u8* __restrict__ w, const u32* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 16 * 9];
    mx_mmvq_q8_1_stage<8, 16, true>(w, x, y, k, m, ld_y, blockIdx.x * 16u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(512) void mxfp8_decode_gemv_q8_1_paired_w16_r16(
    const u8* __restrict__ w, const u32* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 16 * 17];
    mx_mmvq_q8_1_stage<16, 16, true>(w, x, y, k, m, ld_y, blockIdx.x * 16u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(1024, 1) void mxfp8_decode_gemv_q8_1_paired_w32_r16(
    const u8* __restrict__ w, const u32* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 16 * 33];
    mx_mmvq_q8_1_stage<32, 16, true>(w, x, y, k, m, ld_y, blockIdx.x * 16u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

template <int WPB, int RPB>
__device__ __forceinline__ void mx_mmvq_f16_stage(
    const u8* __restrict__ w_base,
    const float* __restrict__ x_raw,
    float* __restrict__ y_base,
    u32 n_in,
    u32 ncols,
    u64 y_col_stride,
    u32 row0,
    u32 col0,
    u32 tid,
    u32 pdl,
    float* __restrict__ s_part
) {
    static_assert(WPB == 8 || WPB == 16 || WPB == 32, "WPB");
    static_assert(RPB == 8 || RPB == 16, "RPB");
    constexpr u32 kThreads = 32u * (u32)WPB;
    constexpr u32 kChains = 32u / (u32)WPB;
    constexpr u32 kQ = (RPB == 16) ? 4u : 2u;

    u32 wp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 wp_lo = wp & 7u;
    u32 wp_hi = wp >> 3;
    u32 nb = n_in >> 5;
    u64 rb = (u64)(n_in >> 7) * 132ull;
    u64 pol = l2_evict_first_policy();

    const u8* wra = w_base + (u64)(row0 + g) * rb;
    const u8* wrb = wra + 8ull * rb;

    u32 st_wa0 = 0u, st_wa1 = 0u, st_sa = 0u;
    u32 st_wb0 = 0u, st_wb1 = 0u, st_sb = 0u;
    if (wp < nb) {
        const u8* ba = wra + (u64)(wp >> 2) * 132ull;
        const u8* qa = ba + 4u + 32u * (wp & 3u) + 4u * t;
        st_wa0 = ld_stream_ef_u32(qa, pol);
        st_wa1 = ld_stream_ef_u32(qa + 16u, pol);
        st_sa = (u32)__ldg(ba + (wp & 3u));
        if constexpr (RPB == 16) {
            const u8* bb = wrb + (u64)(wp >> 2) * 132ull;
            const u8* qb = bb + 4u + 32u * (wp & 3u) + 4u * t;
            st_wb0 = ld_stream_ef_u32(qb, pol);
            st_wb1 = ld_stream_ef_u32(qb + 16u, pol);
            st_sb = (u32)__ldg(bb + (wp & 3u));
        }
        asm volatile("" : "+r"(st_wa0), "+r"(st_wa1), "+r"(st_sa),
                          "+r"(st_wb0), "+r"(st_wb1), "+r"(st_sb) :: "memory");
    }

    pdl_wait(pdl & 1u);
    const float* x_base = pdl_coherent(x_raw);
    bool x_al = ((((u64)x_base) & 15ull) == 0ull);
    u32 cg = col0 + g;
    const float* xg = (cg < ncols) ? (x_base + (u64)cg * (u64)n_in) : 0;

    float acc[kChains][kQ];
    #pragma unroll
    for (u32 s = 0u; s < kChains; ++s)
        #pragma unroll
        for (u32 q = 0u; q < kQ; ++q) acc[s][q] = 0.0f;
    const float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto load_x_h2 = [&](u32 blk_u, u32& b00, u32& b01, u32& b10, u32& b11) {
        if (!xg) {
            b00 = 0u; b01 = 0u; b10 = 0u; b11 = 0u;
            return;
        }
        u64 off0 = (u64)blk_u * 32ull + (u64)t * 4ull;
        float4 f0, f1;
        if (x_al) {
            f0 = __ldg((const float4*)(xg + off0));
            f1 = __ldg((const float4*)(xg + off0 + 16ull));
        } else {
            const float* p0 = xg + off0;
            const float* p1 = p0 + 16;
            f0 = make_float4(__ldg(p0), __ldg(p0 + 1), __ldg(p0 + 2), __ldg(p0 + 3));
            f1 = make_float4(__ldg(p1), __ldg(p1 + 1), __ldg(p1 + 2), __ldg(p1 + 3));
        }
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(b00) : "f"(f0.y), "f"(f0.x));
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(b01) : "f"(f0.w), "f"(f0.z));
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(b10) : "f"(f1.y), "f"(f1.x));
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(b11) : "f"(f1.w), "f"(f1.z));
    };

    if (wp < nb) {
        u32 a0[4];
        u32 a1[4];
        float dwa = mx_ue8m0_f32(st_sa);
        float dwb = 1.0f;
        a0[0] = mx_e4m3x2_half2(st_wa0);
        a0[2] = mx_e4m3x2_half2(st_wa0 >> 16);
        a1[0] = mx_e4m3x2_half2(st_wa1);
        a1[2] = mx_e4m3x2_half2(st_wa1 >> 16);
        if constexpr (RPB == 16) {
            a0[1] = mx_e4m3x2_half2(st_wb0);
            a0[3] = mx_e4m3x2_half2(st_wb0 >> 16);
            a1[1] = mx_e4m3x2_half2(st_wb1);
            a1[3] = mx_e4m3x2_half2(st_wb1 >> 16);
            dwb = mx_ue8m0_f32(st_sb);
        } else {
            a0[1] = 0u; a0[3] = 0u;
            a1[1] = 0u; a1[3] = 0u;
        }
        u32 b00, b01, b10, b11;
        load_x_h2(wp, b00, b01, b10, b11);
        float c[4];
        mx_mma_f16_k16(c, a0, b00, b01, kZero);
        mx_mma_f16_k16(c, a1, b10, b11, c);
        acc[0][0] = __fmaf_rn(dwa, c[0], acc[0][0]);
        acc[0][1] = __fmaf_rn(dwa, c[1], acc[0][1]);
        if constexpr (RPB == 16) {
            acc[0][2] = __fmaf_rn(dwb, c[2], acc[0][2]);
            acc[0][3] = __fmaf_rn(dwb, c[3], acc[0][3]);
        }
    }

    u32 steps = (nb + (u32)WPB - 1u) / (u32)WPB;
    #pragma unroll 4
    for (u32 mi = 1u; mi < steps; ++mi) {
        u32 u = wp + (u32)WPB * mi;
        if (u >= nb) break;
        u32 s = (kChains == 1u) ? 0u : (mi & (kChains - 1u));
        u32 a0[4];
        u32 a1[4];
        const u8* ba = wra + (u64)(u >> 2) * 132ull;
        const u8* qa = ba + 4u + 32u * (u & 3u) + 4u * t;
        u32 wa0 = ld_mx_weight_u32<WPB>(qa, pol);
        u32 wa1 = ld_mx_weight_u32<WPB>(qa + 16u, pol);
        a0[0] = mx_e4m3x2_half2(wa0);
        a0[2] = mx_e4m3x2_half2(wa0 >> 16);
        a1[0] = mx_e4m3x2_half2(wa1);
        a1[2] = mx_e4m3x2_half2(wa1 >> 16);
        float dwa = mx_ue8m0_f32((u32)__ldg(ba + (u & 3u)));
        float dwb = 1.0f;
        if constexpr (RPB == 16) {
            const u8* bb = wrb + (u64)(u >> 2) * 132ull;
            const u8* qb = bb + 4u + 32u * (u & 3u) + 4u * t;
            u32 wb0 = ld_mx_weight_u32<WPB>(qb, pol);
            u32 wb1 = ld_mx_weight_u32<WPB>(qb + 16u, pol);
            a0[1] = mx_e4m3x2_half2(wb0);
            a0[3] = mx_e4m3x2_half2(wb0 >> 16);
            a1[1] = mx_e4m3x2_half2(wb1);
            a1[3] = mx_e4m3x2_half2(wb1 >> 16);
            dwb = mx_ue8m0_f32((u32)__ldg(bb + (u & 3u)));
        } else {
            a0[1] = 0u; a0[3] = 0u;
            a1[1] = 0u; a1[3] = 0u;
        }
        u32 b00, b01, b10, b11;
        load_x_h2(u, b00, b01, b10, b11);
        float c[4];
        mx_mma_f16_k16(c, a0, b00, b01, kZero);
        mx_mma_f16_k16(c, a1, b10, b11, c);
        acc[s][0] = __fmaf_rn(dwa, c[0], acc[s][0]);
        acc[s][1] = __fmaf_rn(dwa, c[1], acc[s][1]);
        if constexpr (RPB == 16) {
            acc[s][2] = __fmaf_rn(dwb, c[2], acc[s][2]);
            acc[s][3] = __fmaf_rn(dwb, c[3], acc[s][3]);
        }
    }

    #pragma unroll
    for (u32 q = 0u; q < kQ; ++q) {
        u32 col = 2u * t + (q & 1u);
        u32 row = 8u * (q >> 1) + g;
        float val;
        if constexpr (WPB == 8) {
            float u0 = __fadd_rn(acc[0][q], acc[2][q]);
            float u1 = __fadd_rn(acc[1][q], acc[3][q]);
            val = __fadd_rn(u0, u1);
        } else if constexpr (WPB == 16) {
            val = __fadd_rn(acc[0][q], acc[1][q]);
        } else {
            val = acc[0][q];
        }
        s_part[(col * (u32)RPB + row) * ((u32)WPB + 1u) + wp_hi * 8u + wp_lo] = val;
    }
    __syncthreads();
    for (u32 idx = tid; idx < 8u * (u32)RPB; idx += kThreads) {
        u32 row = idx & ((u32)RPB - 1u);
        u32 col = idx / (u32)RPB;
        if (col0 + col >= ncols) continue;
        const float* p = s_part + (col * (u32)RPB + row) * ((u32)WPB + 1u);
        float wv[8];
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            if constexpr (WPB == 8) {
                wv[w] = p[w];
            } else if constexpr (WPB == 16) {
                wv[w] = __fadd_rn(p[w], p[8u + w]);
            } else {
                float u0 = __fadd_rn(p[w], p[16u + w]);
                float u1 = __fadd_rn(p[8u + w], p[24u + w]);
                wv[w] = __fadd_rn(u0, u1);
            }
        }
        float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
        float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
        y_base[(u64)(col0 + col) * y_col_stride + (u64)(row0 + row)] = __fadd_rn(r0, r1);
    }
    pdl_launch_dependents(pdl & 1u);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_decode_gemv_f16tc_w8_r16(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 16 * 9];
    mx_mmvq_f16_stage<8, 16>(w, x, y, k, m, ld_y, blockIdx.x * 16u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(512) void mxfp8_decode_gemv_f16tc_w16_r16(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 16 * 17];
    mx_mmvq_f16_stage<16, 16>(w, x, y, k, m, ld_y, blockIdx.x * 16u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(512) void mxfp8_decode_gemv_f16tc_w16_r8(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 8 * 17];
    mx_mmvq_f16_stage<16, 8>(w, x, y, k, m, ld_y, blockIdx.x * 8u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(1024, 1) void mxfp8_decode_gemv_f16tc_w32_r16(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 16 * 33];
    mx_mmvq_f16_stage<32, 16>(w, x, y, k, m, ld_y, blockIdx.x * 16u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

extern "C" __global__ __launch_bounds__(1024, 1) void mxfp8_decode_gemv_f16tc_w32_r8(
    const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    u64 ld_y, u32 m, u32 n, u32 k, u32 pdl
) {
    (void)n;
    __shared__ float s_part[8 * 8 * 33];
    mx_mmvq_f16_stage<32, 8>(w, x, y, k, m, ld_y, blockIdx.x * 8u, blockIdx.y * 8u, threadIdx.x, pdl, s_part);
}

template <int WPB>
__device__ __forceinline__ void mx_mmvq_relu2_q8_1_impl(
    const u8* __restrict__ w,
    const u32* __restrict__ x,
    Q81BlockMma* __restrict__ q_out,
    float* __restrict__ out_f32,
    u32 m,
    u32 n_out,
    u32 k_in,
    float cap,
    u32 pdl
) {
    constexpr u32 kG = 32u * (u32)WPB;
    __shared__ float s_part[2][8 * 16 * (WPB + 1)];
    __shared__ __align__(16) float s_y[8 * 32];

    u32 tid = threadIdx.x;
    u32 h = tid / kG;
    u32 row0 = blockIdx.x * 32u;
    u64 rb = (u64)(k_in >> 7) * 132ull;

    mx_mmvq_q8_1_stage<WPB, 16, false, false>(
        w + (u64)(row0 + 16u * h) * rb,
        x,
        s_y + 16u * h,
        k_in,
        m,
        32ull,
        0u,
        0u,
        tid - h * kG,
        pdl,
        s_part[h]
    );
    __syncthreads();

    u32 c = tid >> 5;
    u32 lane = tid & 31u;
    if (c < m) {
        float xi = s_y[c * 32u + lane];
        float r = relu2_clamped_f(xi, cap);
        if (out_f32) {
            out_f32[(u64)c * (u64)n_out + (u64)row0 + (u64)lane] = r;
        }
        float amax = warp_reduce_max(fabsf(r));
        float d = q8_1_finite_mma(amax * (1.0f / 127.0f));
        i32 qi = 0;
        if (amax > 0.0f && d > 0.0f) {
            qi = __float2int_rn(__fdiv_rn(r, d));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
        }
        i32 qsum = qi;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        Q81BlockMma* dst = q_out + (u64)c * (u64)(n_out >> 5) + (u64)blockIdx.x;
        dst->qs[lane] = (i8)qi;
        if (lane == 0u) {
            dst->ds = f32x2_to_f16x2_mma(d, q8_1_finite_mma(d * (float)qsum));
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(512) void mxfp8_decode_gemv_q8_1_relu2_q8_1_w8(
    const u8* __restrict__ w, const u32* __restrict__ x,
    Q81BlockMma* __restrict__ q_out, float* __restrict__ out_f32,
    u32 m, u32 n_out, u32 k_in, float cap, u32 pdl
) {
    mx_mmvq_relu2_q8_1_impl<8>(w, x, q_out, out_f32, m, n_out, k_in, cap, pdl);
}

extern "C" __global__ __launch_bounds__(1024, 1) void mxfp8_decode_gemv_q8_1_relu2_q8_1_w16(
    const u8* __restrict__ w, const u32* __restrict__ x,
    Q81BlockMma* __restrict__ q_out, float* __restrict__ out_f32,
    u32 m, u32 n_out, u32 k_in, float cap, u32 pdl
) {
    mx_mmvq_relu2_q8_1_impl<16>(w, x, q_out, out_f32, m, n_out, k_in, cap, pdl);
}

__device__ __forceinline__ u32 mx_conditional_word(const u32* p, u32 mask) {
    u32 value = 0u;
    asm volatile("{ .reg .pred active; setp.ne.b32 active,%1,0; @active ld.global.cg.b32 %0,[%2]; }"
                 : "+r"(value) : "r"(mask), "l"(p));
    return value;
}

__device__ __forceinline__ u32 mx_all_columns(u32 word) {
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    return word | __shfl_xor_sync(0xffffffffu, word, 8);
}

extern "C" __global__ __launch_bounds__(512, 2) void mxfp8_pair_down_q8_1_kernel(
    const u8* __restrict__ w_paired,
    const u32* __restrict__ x_raw,
    float* __restrict__ y,
    u64 ld_y,
    u32 m,
    u32 n_out,
    u32 k_in,
    u32 pdl
) {
    __shared__ float partial[16 * 128];
    pdl_wait(pdl);
    const u32* x_q8 = pdl_coherent(x_raw);

    u32 nb = k_in >> 5;
    u32 r = blockIdx.x;
    if (r * 16u >= n_out) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 wp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    const u8* base = w_paired + (u64)r * (u64)nb * 528ull;
    const u32* tile = (const u32*)base + 8u * t + g;
    const u16* sc = (const u16*)(base + (u64)nb * 512ull) + g;
    const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 steps = nb >> 4;

    for (u32 c_base = 0u; c_base < m; c_base += 4u) {
        if (c_base > 0u) __syncthreads();
        u32 t_count = (m - c_base < 4u) ? (m - c_base) : 4u;
        u32 cg = ((g & 3u) < t_count) ? (g & 3u) : 0u;
        const u32* xg = x_q8 + (u64)(c_base + cg) * (u64)(9u * nb);
        const u32* x0 = x_q8 + (u64)(c_base + ((t * 2u < t_count) ? (t * 2u) : 0u)) * (u64)(9u * nb);
        const u32* x1 = x_q8 + (u64)(c_base + ((t * 2u + 1u < t_count) ? (t * 2u + 1u) : 0u)) * (u64)(9u * nb);
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 2
        for (u32 i = 0u; i < steps; ++i) {
            u32 u = wp + 16u * i;
            u32 lo = xg[u * 9u + 1u + t];
            u32 hi = xg[u * 9u + 5u + t];
            u32 ml = mx_all_columns(lo);
            u32 mh = mx_all_columns(hi);
            u32 s = (u32)__ldg(sc + 8u * u);
            const u32* p = tile + 128u * u;
            u32 a = mx_conditional_word(p, ml & 0xffffu);
            u32 b = mx_conditional_word(p + 32u, ml >> 16);
            u32 d = mx_conditional_word(p + 64u, mh & 0xffffu);
            u32 e = mx_conditional_word(p + 96u, mh >> 16);
            float dx0 = f16_to_f32_mma(((const u16*)(x0 + u * 9u))[0]);
            float dx1 = f16_to_f32_mma(((const u16*)(x1 + u * 9u))[0]);
            float dw0 = mx_ue8m0_f32(s & 255u);
            float dw1 = mx_ue8m0_f32(s >> 8);
            u32 a0[4] = {
                mx_e4m3x2_half2(a), mx_e4m3x2_half2(a >> 16),
                mx_e4m3x2_half2(b), mx_e4m3x2_half2(b >> 16)
            };
            u32 a1[4] = {
                mx_e4m3x2_half2(d), mx_e4m3x2_half2(d >> 16),
                mx_e4m3x2_half2(e), mx_e4m3x2_half2(e >> 16)
            };
            u32 b00, b01, b10, b11;
            mx_s8x4_half2(lo, b00, b01);
            mx_s8x4_half2(hi, b10, b11);
            float dot[4];
            mx_mma_f16_k16(dot, a0, b00, b01, zero);
            mx_mma_f16_k16(dot, a1, b10, b11, dot);
            if ((i & 1u) == 0u) {
                acc0[0] = __fmaf_rn(__fmul_rn(dx0, dw0), dot[0], acc0[0]);
                acc0[1] = __fmaf_rn(__fmul_rn(dx1, dw0), dot[1], acc0[1]);
                acc0[2] = __fmaf_rn(__fmul_rn(dx0, dw1), dot[2], acc0[2]);
                acc0[3] = __fmaf_rn(__fmul_rn(dx1, dw1), dot[3], acc0[3]);
            } else {
                acc1[0] = __fmaf_rn(__fmul_rn(dx0, dw0), dot[0], acc1[0]);
                acc1[1] = __fmaf_rn(__fmul_rn(dx1, dw0), dot[1], acc1[1]);
                acc1[2] = __fmaf_rn(__fmul_rn(dx0, dw1), dot[2], acc1[2]);
                acc1[3] = __fmaf_rn(__fmul_rn(dx1, dw1), dot[3], acc1[3]);
            }
        }
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            u32 idx = (t * 2u + (q & 1u)) * 16u + (q >> 1) * 8u + g;
            partial[wp * 128u + (idx ^ ((idx >> 2) & 24u))] = __fadd_rn(acc0[q], acc1[q]);
        }
        __syncthreads();
        if (tid < t_count * 16u) {
            const float* p = partial + (tid ^ ((tid >> 2) & 24u));
            float z0 = __fadd_rn(p[0u * 128u], p[8u * 128u]);
            float z1 = __fadd_rn(p[1u * 128u], p[9u * 128u]);
            float z2 = __fadd_rn(p[2u * 128u], p[10u * 128u]);
            float z3 = __fadd_rn(p[3u * 128u], p[11u * 128u]);
            float z4 = __fadd_rn(p[4u * 128u], p[12u * 128u]);
            float z5 = __fadd_rn(p[5u * 128u], p[13u * 128u]);
            float z6 = __fadd_rn(p[6u * 128u], p[14u * 128u]);
            float z7 = __fadd_rn(p[7u * 128u], p[15u * 128u]);
            float l = __fadd_rn(__fadd_rn(z0, z4), __fadd_rn(z2, z6));
            float h = __fadd_rn(__fadd_rn(z1, z5), __fadd_rn(z3, z7));
            y[(u64)(c_base + (tid >> 4)) * ld_y + 16ull * (u64)r + (u64)(tid & 15u)] = __fadd_rn(l, h);
        }
    }
    pdl_launch_dependents(pdl);
}
"#;

pub const MISTRAL5_MMA_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

__device__ __forceinline__ void pdl_wait(u32 enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void pdl_launch_dependents(u32 enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl) {
        asm volatile("griddepcontrol.launch_dependents;" :::);
    }
#else
    (void)enable_pdl;
#endif
}

template <class T>
__device__ __forceinline__ T* pdl_coherent(T* ptr) {
    asm("" : "+l"(ptr));
    return ptr;
}

__device__ __forceinline__ u64 l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_stream_ef_u4(const void* p, u64 pol) {
    uint4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
#else
    (void)pol;
    r = __ldg((const uint4*)p);
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_stream_ef_u2(const void* p, u64 pol) {
    uint2 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p), "l"(pol));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p));
#else
    (void)pol;
    r = __ldg((const uint2*)p);
#endif
    return r;
}

__device__ __forceinline__ u32 ld_stream_ef_u32(const void* p, u64 pol) {
    u32 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(r)
                 : "l"(p), "l"(pol));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(r)
                 : "l"(p));
#else
    (void)pol;
    r = __ldg((const u32*)p);
#endif
    return r;
}

__device__ __forceinline__ u32 ld_nc_l2_256b_u32(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 v;
    asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg((const u32*)p);
#endif
}

__device__ __forceinline__ void l2_discard_128(const void* line) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(line) : "memory");
#else
    (void)line;
#endif
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float bf16_to_f32_dev(u16 x) {
    return __uint_as_float(((u32)x) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16_dev(float x) {
    u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(u8 b) {
    u16 h = (u16)b;
    u32 f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h));
    u16 f16_lo = (u16)(f16x2 & 0xffffu);
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(f16_lo));
    return out;
}

__device__ __forceinline__ u8 f32_to_fp8_e4m3(float x) {
    u16 fp8x2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(fp8x2) : "f"(x));
    return (u8)(fp8x2 & 0xffu);
}

__device__ __forceinline__ float e8m0_to_f32_dev(u8 e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(((u32)e) << 23);
}

__device__ __forceinline__ u8 amax_to_e8m0_e4m3(float amax) {
    if (amax <= 0.0f) return 0u;
    float q = amax * (1.0f / 448.0f);
    u32 bits = __float_as_uint(q);
    u32 exp = (bits >> 23) & 0xffu;
    u32 mant = bits & 0x007fffffu;
    if (mant != 0u) exp += 1u;
    if (exp == 0u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return (u8)exp;
}

__device__ __forceinline__ u8 amax_to_e8m0(float amax) {
    if (amax <= 0.0f) return 0u;
    float q = amax * (1.0f / 6.0f);
    u32 bits = __float_as_uint(q);
    u32 exp = (bits >> 23) & 0xffu;
    u32 mant = bits & 0x007fffffu;
    if (mant != 0u) exp += 1u;
    if (exp == 0u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return (u8)exp;
}

__device__ __forceinline__ u32 quantize_e2m1(float v, float inv_scale, float& dequant_unit) {
    float s = v * inv_scale;
    u32 fp4_byte;
    u32 f16x2;
    asm(
        "{ .reg .b8 t; "
        "cvt.rn.satfinite.e2m1x2.f32 t, 0f00000000, %2; "
        "cvt.rn.f16x2.e2m1x2 %1, t; "
        "mov.b32 %0, {t, 0, 0, 0}; }"
        : "=r"(fp4_byte), "=r"(f16x2)
        : "f"(s)
    );
    u16 h0 = (u16)(f16x2 & 0xffffu);
    float dq;
    asm("cvt.f32.f16 %0, %1;" : "=f"(dq) : "h"(h0));
    dequant_unit = dq;
    return fp4_byte & 0x0fu;
}

__device__ __forceinline__ u32 pack_lo_nibbles_8(u32 w0, u32 w1) {
    u32 a = w0 & 0x0f0f0f0fu;
    u32 b = w1 & 0x0f0f0f0fu;
    a = (a | (a >> 4)) & 0x00ff00ffu;
    b = (b | (b >> 4)) & 0x00ff00ffu;
    return __byte_perm(a, b, 0x6420u);
}

__device__ __forceinline__ u32 load_mxfp4_smem_u32(
    const u32* smem_row,
    u32 blk_local,
    u32 tid
) {
    u32 byte_off = blk_local * 17u + 1u + ((tid & 1u) * 8u);
    u32 word_idx = byte_off >> 2;
    u32 bit_sh = (byte_off & 3u) * 8u;
    u32 w0;
    u32 w1;
    if (bit_sh == 0u) {
        w0 = smem_row[word_idx];
        w1 = smem_row[word_idx + 1u];
    } else {
        u32 r0 = smem_row[word_idx];
        u32 r1 = smem_row[word_idx + 1u];
        u32 r2 = smem_row[word_idx + 2u];
        w0 = __funnelshift_r(r0, r1, bit_sh);
        w1 = __funnelshift_r(r1, r2, bit_sh);
    }
    if (tid >= 2u) {
        w0 >>= 4;
        w1 >>= 4;
    }
    return pack_lo_nibbles_8(w0, w1);
}

__device__ __forceinline__ u8 load_mxfp4_smem_scale(
    const u32* smem_row,
    u32 blk_local
) {
    u32 byte_off = blk_local * 17u;
    return (u8)((smem_row[byte_off >> 2] >> ((byte_off & 3u) * 8u)) & 0xffu);
}

struct __align__(16) MxFp4QuantBlock3 {
    u32 q[3][4];
    u8 s[4];
    u32 _pad[3];
};

static_assert(sizeof(MxFp4QuantBlock3) == 64, "MxFp4QuantBlock3 must be 64 bytes");

extern "C" __global__ void mxfp4_quantize_x_3term(
    const float* x,
    MxFp4QuantBlock3* out_q,
    u32 rows,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y;
    u32 n_blocks = k >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 blk = blockIdx.x * 8u + warp_id;
    if (row >= rows || blk >= n_blocks) return;

    float r = x[(u64)row * k + (u64)blk * 32ull + lane];
    MxFp4QuantBlock3* dst = out_q + (u64)row * n_blocks + blk;

    u32 q0_val = 0u;
    u32 q1_val = 0u;
    u32 q2_val = 0u;
    u32 s_pack = 0x7f7f7f7fu;
    #pragma unroll
    for (u32 term = 0u; term < 3u; ++term) {
        float amax = warp_reduce_max(fabsf(r));
        u8 e = amax_to_e8m0(amax);
        float sc = (e > 0u) ? e8m0_to_f32_dev(e) : 1.0f;
        float inv = (e > 0u) ? __uint_as_float((254u - (u32)e) << 23u) : 0.0f;
        float dq = 0.0f;
        u32 nib = (e > 0u) ? quantize_e2m1(r, inv, dq) : 0u;
        r -= dq * sc;

        u32 p = nib << ((lane & 7u) * 4u);
        p |= __shfl_xor_sync(0xffffffffu, p, 1);
        p |= __shfl_xor_sync(0xffffffffu, p, 2);
        p |= __shfl_xor_sync(0xffffffffu, p, 4);
        u32 gathered = __shfl_sync(0xffffffffu, p, (lane & 3u) * 8u);
        if (term == 0u) {
            q0_val = gathered;
        } else if (term == 1u) {
            q1_val = gathered;
        } else {
            q2_val = gathered;
        }
        if (lane == 0u) {
            u32 eb = (e > 0u) ? (u32)e : 0x7fu;
            s_pack = (s_pack & ~(0xffu << (term * 8u))) | (eb << (term * 8u));
        }
    }
    u32 s_all = __shfl_sync(0xffffffffu, s_pack, 0);
    u32* dst_u32 = (u32*)dst;
    if (lane < 4u) {
        dst_u32[lane] = q0_val;
    } else if (lane < 8u) {
        dst_u32[lane] = q1_val;
    } else if (lane < 12u) {
        dst_u32[lane] = q2_val;
    } else if (lane == 12u) {
        dst_u32[12u] = s_all;
    } else if (lane < 16u) {
        dst_u32[lane] = 0u;
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float relu2_clamped_f(float z, float clamp) {
    if (z <= 0.0f || clamp <= 0.0f) return 0.0f;
    float v = fmaxf(clamp * tanhf(z / clamp), 0.0f);
    return v * v;
}

struct __align__(16) MxFp8QuantBlock2 {
    u32 q[2][8];
    u8 s[4];
    u32 _pad[3];
};

static_assert(sizeof(MxFp8QuantBlock2) == 80, "MxFp8QuantBlock2 must be 80 bytes");

extern "C" __global__ void mxfp8_quantize_x_2term(
    const void* x_raw,
    MxFp8QuantBlock2* out_q,
    u32 rows,
    u32 k,
    u32 x_is_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y;
    u32 n_sgs = k >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 sg = blockIdx.x * 8u + warp_id;
    if (row >= rows || sg >= n_sgs) return;

    u64 idx = (u64)row * k + (u64)sg * 32ull + lane;
    float r = x_is_bf16
        ? bf16_to_f32_dev(((const u16*)x_raw)[idx])
        : ((const float*)x_raw)[idx];
    MxFp8QuantBlock2* dst = out_q + (u64)row * n_sgs + sg;

    u32 q0_val = 0u;
    u32 q1_val = 0u;
    u32 s_pack = 0x7f7f7f7fu;
    #pragma unroll
    for (u32 term = 0u; term < 2u; ++term) {
        float amax = warp_reduce_max(fabsf(r));
        u8 e = amax_to_e8m0_e4m3(amax);
        float sc = (e > 0u) ? e8m0_to_f32_dev(e) : 1.0f;
        float inv = (e > 0u) ? (1.0f / sc) : 0.0f;
        u8 q = (e > 0u) ? f32_to_fp8_e4m3(r * inv) : 0u;
        float dq = (e > 0u) ? fp8_e4m3_to_f32(q) : 0.0f;
        r -= dq * sc;

        u32 p = ((u32)q) << ((lane & 3u) * 8u);
        p |= __shfl_xor_sync(0xffffffffu, p, 1);
        p |= __shfl_xor_sync(0xffffffffu, p, 2);
        u32 gathered = __shfl_sync(0xffffffffu, p, (lane & 7u) * 4u);
        if (term == 0u) {
            q0_val = gathered;
            if (lane == 0u) {
                u32 eb = (e > 0u) ? (u32)e : 0x7fu;
                s_pack = (s_pack & 0xffffff00u) | eb;
            }
        } else {
            q1_val = gathered;
            if (lane == 0u) {
                u32 eb = (e > 0u) ? (u32)e : 0x7fu;
                s_pack = (s_pack & 0xffff00ffu) | (eb << 8);
            }
        }
    }
    u32 s_all = __shfl_sync(0xffffffffu, s_pack, 0);
    u32* dst_u32 = (u32*)dst;
    if (lane < 8u) {
        dst_u32[lane] = q0_val;
    } else if (lane < 16u) {
        dst_u32[lane] = q1_val;
    } else if (lane == 16u) {
        dst_u32[16u] = s_all;
    } else if (lane < 20u) {
        dst_u32[lane] = 0u;
    }
    pdl_launch_dependents(pdl);
}

struct MmaDf2 {
    float hi;
    float lo;
};

__device__ __forceinline__ MmaDf2 mma_df2_add(MmaDf2 a, MmaDf2 b) {
    float s = __fadd_rn(a.hi, b.hi);
    float v = __fsub_rn(s, a.hi);
    float e = __fadd_rn(__fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, v)), __fsub_rn(b.hi, v)), __fadd_rn(a.lo, b.lo));
    float hi = __fadd_rn(s, e);
    MmaDf2 out;
    out.hi = hi;
    out.lo = __fsub_rn(e, __fsub_rn(hi, s));
    return out;
}

__device__ __forceinline__ MmaDf2 mma_df2_sqr_add(MmaDf2 acc, float x) {
    float p = __fmul_rn(x, x);
    float e = fmaf(x, x, -p);
    MmaDf2 sq;
    sq.hi = p;
    sq.lo = e;
    return mma_df2_add(acc, sq);
}

__device__ __forceinline__ MmaDf2 mma_warp_reduce_sum_df2(MmaDf2 v) {
    for (int off = 16; off > 0; off >>= 1) {
        MmaDf2 o;
        o.hi = __shfl_xor_sync(0xffffffffu, v.hi, off);
        o.lo = __shfl_xor_sync(0xffffffffu, v.lo, off);
        v = mma_df2_add(v, o);
    }
    return v;
}

__device__ __forceinline__ float mma_warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float mma_silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float mma_sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

struct MmaAbl4HeaderDev {
    u32 hidden_size;
    u32 num_layers;
    u32 max_rank;
    float scale;
};

__device__ __forceinline__ void mma_store_q2term_warp(float r, MxFp8QuantBlock2* dst, u32 lane) {
    u32 q0_val = 0u;
    u32 q1_val = 0u;
    u32 s_pack = 0x7f7f7f7fu;
    #pragma unroll
    for (u32 term = 0u; term < 2u; ++term) {
        float amax = warp_reduce_max(fabsf(r));
        u8 e = amax_to_e8m0_e4m3(amax);
        float sc = (e > 0u) ? e8m0_to_f32_dev(e) : 1.0f;
        float inv = (e > 0u) ? (1.0f / sc) : 0.0f;
        u8 q = (e > 0u) ? f32_to_fp8_e4m3(r * inv) : 0u;
        float dq = (e > 0u) ? fp8_e4m3_to_f32(q) : 0.0f;
        r -= dq * sc;

        u32 p = ((u32)q) << ((lane & 3u) * 8u);
        p |= __shfl_xor_sync(0xffffffffu, p, 1);
        p |= __shfl_xor_sync(0xffffffffu, p, 2);
        u32 gathered = __shfl_sync(0xffffffffu, p, (lane & 7u) * 4u);
        if (term == 0u) {
            q0_val = gathered;
            if (lane == 0u) {
                u32 eb = (e > 0u) ? (u32)e : 0x7fu;
                s_pack = (s_pack & 0xffffff00u) | eb;
            }
        } else {
            q1_val = gathered;
            if (lane == 0u) {
                u32 eb = (e > 0u) ? (u32)e : 0x7fu;
                s_pack = (s_pack & 0xffff00ffu) | (eb << 8);
            }
        }
    }
    u32 s_all = __shfl_sync(0xffffffffu, s_pack, 0);
    u32* dst_u32 = (u32*)dst;
    if (lane < 8u) {
        dst_u32[lane] = q0_val;
    } else if (lane < 16u) {
        dst_u32[lane] = q1_val;
    } else if (lane == 16u) {
        dst_u32[16u] = s_all;
    } else if (lane < 20u) {
        dst_u32[lane] = 0u;
    }
}

extern "C" __global__ void gdp_gate_norm_q2term(
    const float* o,
    const float* z,
    const float* norm_weight,
    MxFp8QuantBlock2* out_q,
    float* out_f32,
    u32 num_tokens,
    u32 n_heads,
    u32 head_dim,
    u32 z_stride,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    u32 h = blockIdx.y;
    if (tok >= num_tokens || h >= n_heads || head_dim != 64u) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 lane = threadIdx.x;
    if (lane >= 32u) return;

    u64 o_base = ((u64)tok * n_heads + h) * 64ull;
    u64 z_base = (u64)tok * z_stride + (u64)h * 64ull;
    u64 w_base = (u64)h * 64ull;

    float t0 = o[o_base + lane] * mma_silu_f(z[z_base + lane]);
    float t1 = o[o_base + lane + 32u] * mma_silu_f(z[z_base + lane + 32u]);
    float sq = t0 * t0 + t1 * t1;
    float inv = rsqrtf(mma_warp_reduce_sum(sq) * (1.0f / 64.0f) + eps);
    float v0 = (t0 * inv) * __ldg(norm_weight + w_base + lane);
    float v1 = (t1 * inv) * __ldg(norm_weight + w_base + lane + 32u);
    if (out_f32) {
        out_f32[o_base + lane] = v0;
        out_f32[o_base + lane + 32u] = v1;
    }

    u64 sg_base = (u64)tok * ((u64)n_heads * 2ull) + (u64)h * 2ull;
    mma_store_q2term_warp(v0, out_q + sg_base, lane);
    mma_store_q2term_warp(v1, out_q + sg_base + 1ull, lane);
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void wide_residual_step_abl4_q2term(
    float* streams,
    const float* update,
    const float* update2,
    const float* write_logits,
    const float* retain_logits,
    const float* read1_logits,
    const float* norm1,
    float* out1,
    const float* read2_logits,
    const float* norm2,
    float* out2,
    MxFp8QuantBlock2* out1_q,
    const u8* abl_slot,
    u32 abl_layer,
    u32 abl_site,
    float abl_scale_override,
    u32 rows,
    u32 hidden_size,
    float max_forget,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows || hidden_size > 4096u || (hidden_size & 31u) != 0u) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    __shared__ float s_warp1[8];
    __shared__ float s_warp1_lo[8];
    __shared__ float s_warp2[8];
    __shared__ float s_warp2_lo[8];
    __shared__ float s_c_part[8][8];
    __shared__ float s_c[64];
    __shared__ float s_t[64];
    __shared__ float s_o1[4096];

    bool do_write = (update != 0 && write_logits != 0 && retain_logits != 0);
    bool do_read1 = (out1 != 0 && read1_logits != 0 && norm1 != 0);
    bool do_read2 = (out2 != 0 && read2_logits != 0 && norm2 != 0);

    bool do_abl4 = false;
    u32 kl = 0u;
    u32 kmax = 0u;
    float abl_scale = 0.0f;
    const float* abl_mat = 0;
    const float* abl_basis = 0;
    if (do_write && abl_slot != 0) {
        const MmaAbl4HeaderDev* hdr = (const MmaAbl4HeaderDev*)abl_slot;
        float sc = hdr->scale * abl_scale_override;
        if (abl_layer < hdr->num_layers && sc != 0.0f && hdr->hidden_size == hidden_size) {
            u32 km = hdr->max_rank;
            u64 lstride = 4ull + (2ull * km * km + (u64)hidden_size * km) * 4ull;
            const u8* lptr = abl_slot + 16ull + (u64)abl_layer * lstride;
            u32 k_l = *((const u32*)lptr);
            if (k_l > 0u && k_l <= km && km <= 64u) {
                do_abl4 = true;
                kl = k_l;
                kmax = km;
                abl_scale = sc;
                const float* attn_mat = (const float*)(lptr + 4ull);
                const float* mlp_mat = attn_mat + (u64)km * km;
                abl_mat = (abl_site == 0u) ? attn_mat : mlp_mat;
                abl_basis = mlp_mat + (u64)km * km;
            }
        }
    }

    float wr0 = 0.0f, wr1 = 0.0f, wr2 = 0.0f;
    float rt0 = 1.0f, rt1 = 1.0f, rt2 = 1.0f;
    float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f;
    float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f;
    if (do_write) {
        wr0 = 2.0f * mma_sigmoid_f(__ldg(write_logits + 0u));
        wr1 = 2.0f * mma_sigmoid_f(__ldg(write_logits + 1u));
        wr2 = 2.0f * mma_sigmoid_f(__ldg(write_logits + 2u));
        rt0 = 1.0f - max_forget * mma_sigmoid_f(-__ldg(retain_logits + 0u));
        rt1 = 1.0f - max_forget * mma_sigmoid_f(-__ldg(retain_logits + 1u));
        rt2 = 1.0f - max_forget * mma_sigmoid_f(-__ldg(retain_logits + 2u));
    }
    if (do_read1) {
        r10 = mma_sigmoid_f(__ldg(read1_logits + 0u));
        r11 = mma_sigmoid_f(__ldg(read1_logits + 1u));
        r12 = mma_sigmoid_f(__ldg(read1_logits + 2u));
    }
    if (do_read2) {
        r20 = mma_sigmoid_f(__ldg(read2_logits + 0u));
        r21 = mma_sigmoid_f(__ldg(read2_logits + 1u));
        r22 = mma_sigmoid_f(__ldg(read2_logits + 2u));
    }

    float* st_base = streams + (u64)row * 3ull * hidden_size;
    float* st0 = st_base;
    float* st1 = st_base + hidden_size;
    float* st2 = st_base + 2ull * hidden_size;
    const float* u1_row = update ? (update + (u64)row * hidden_size) : 0;
    const float* u2_row = update2 ? (update2 + (u64)row * hidden_size) : 0;
    float* o1_row = out1 ? (out1 + (u64)row * hidden_size) : 0;
    float* o2_row = out2 ? (out2 + (u64)row * hidden_size) : 0;

    bool fast4 = ((hidden_size & 3u) == 0u)
        && (hidden_size <= 4096u)
        && ((((u64)st0 | (u64)st1 | (u64)st2) & 15ull) == 0ull)
        && (!do_write || ((((u64)u1_row | (u64)u2_row) & 15ull) == 0ull))
        && (!do_read1 || ((((u64)o1_row | (u64)norm1) & 15ull) == 0ull))
        && (!do_read2 || ((((u64)o2_row | (u64)norm2) & 15ull) == 0ull));

    MmaDf2 sq1 = {0.0f, 0.0f};
    MmaDf2 sq2 = {0.0f, 0.0f};

    if (fast4 && (!do_abl4 || kl <= 8u)) {
        u32 n4 = hidden_size >> 2;
        float4* st0_4 = (float4*)st0;
        float4* st1_4 = (float4*)st1;
        float4* st2_4 = (float4*)st2;
        const float4* u1_4 = (const float4*)u1_row;
        const float4* u2_4 = (const float4*)u2_row;

        float4 u_reg[4];
        if (do_write) {
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                u32 idx = tid + k * 256u;
                if (idx < n4) {
                    float4 u = u1_4[idx];
                    if (u2_4) {
                        float4 u2 = u2_4[idx];
                        u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
                    }
                    u_reg[k] = u;
                } else {
                    u_reg[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            if (do_abl4) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
                #pragma unroll
                for (u32 k = 0u; k < 4u; ++k) {
                    u32 idx = tid + k * 256u;
                    if (idx < n4) {
                        u32 i0 = idx << 2;
                        float4 u = u_reg[k];
                        const float* b0 = abl_basis + (u64)i0 * kmax;
                        const float* b1 = b0 + kmax;
                        const float* b2 = b1 + kmax;
                        const float* b3 = b2 + kmax;
                        if (kl > 0u) c0 = fmaf(u.x, __ldg(b0 + 0u), fmaf(u.y, __ldg(b1 + 0u), fmaf(u.z, __ldg(b2 + 0u), fmaf(u.w, __ldg(b3 + 0u), c0))));
                        if (kl > 1u) c1 = fmaf(u.x, __ldg(b0 + 1u), fmaf(u.y, __ldg(b1 + 1u), fmaf(u.z, __ldg(b2 + 1u), fmaf(u.w, __ldg(b3 + 1u), c1))));
                        if (kl > 2u) c2 = fmaf(u.x, __ldg(b0 + 2u), fmaf(u.y, __ldg(b1 + 2u), fmaf(u.z, __ldg(b2 + 2u), fmaf(u.w, __ldg(b3 + 2u), c2))));
                        if (kl > 3u) c3 = fmaf(u.x, __ldg(b0 + 3u), fmaf(u.y, __ldg(b1 + 3u), fmaf(u.z, __ldg(b2 + 3u), fmaf(u.w, __ldg(b3 + 3u), c3))));
                        if (kl > 4u) c4 = fmaf(u.x, __ldg(b0 + 4u), fmaf(u.y, __ldg(b1 + 4u), fmaf(u.z, __ldg(b2 + 4u), fmaf(u.w, __ldg(b3 + 4u), c4))));
                        if (kl > 5u) c5 = fmaf(u.x, __ldg(b0 + 5u), fmaf(u.y, __ldg(b1 + 5u), fmaf(u.z, __ldg(b2 + 5u), fmaf(u.w, __ldg(b3 + 5u), c5))));
                        if (kl > 6u) c6 = fmaf(u.x, __ldg(b0 + 6u), fmaf(u.y, __ldg(b1 + 6u), fmaf(u.z, __ldg(b2 + 6u), fmaf(u.w, __ldg(b3 + 6u), c6))));
                        if (kl > 7u) c7 = fmaf(u.x, __ldg(b0 + 7u), fmaf(u.y, __ldg(b1 + 7u), fmaf(u.z, __ldg(b2 + 7u), fmaf(u.w, __ldg(b3 + 7u), c7))));
                    }
                }
                if (kl > 0u) { float w = mma_warp_reduce_sum(c0); if (lane == 0u) s_c_part[warp_id][0] = w; }
                if (kl > 1u) { float w = mma_warp_reduce_sum(c1); if (lane == 0u) s_c_part[warp_id][1] = w; }
                if (kl > 2u) { float w = mma_warp_reduce_sum(c2); if (lane == 0u) s_c_part[warp_id][2] = w; }
                if (kl > 3u) { float w = mma_warp_reduce_sum(c3); if (lane == 0u) s_c_part[warp_id][3] = w; }
                if (kl > 4u) { float w = mma_warp_reduce_sum(c4); if (lane == 0u) s_c_part[warp_id][4] = w; }
                if (kl > 5u) { float w = mma_warp_reduce_sum(c5); if (lane == 0u) s_c_part[warp_id][5] = w; }
                if (kl > 6u) { float w = mma_warp_reduce_sum(c6); if (lane == 0u) s_c_part[warp_id][6] = w; }
                if (kl > 7u) { float w = mma_warp_reduce_sum(c7); if (lane == 0u) s_c_part[warp_id][7] = w; }
                __syncthreads();
                if (warp_id == 0u) {
                    if (lane < kl) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (u32 w = 0u; w < 8u; ++w) sum += s_c_part[w][lane];
                        s_c[lane] = sum;
                    }
                    __syncwarp();
                    if (lane < kl) {
                        float t = 0.0f;
                        for (u32 q = 0u; q < kl; ++q) {
                            t = fmaf(abl_mat[(u64)lane * kmax + q] * abl_scale, s_c[q], t);
                        }
                        s_t[lane] = t;
                    }
                }
                __syncthreads();
                float t0 = (kl > 0u) ? s_t[0] : 0.0f;
                float t1 = (kl > 1u) ? s_t[1] : 0.0f;
                float t2 = (kl > 2u) ? s_t[2] : 0.0f;
                float t3 = (kl > 3u) ? s_t[3] : 0.0f;
                float t4 = (kl > 4u) ? s_t[4] : 0.0f;
                float t5 = (kl > 5u) ? s_t[5] : 0.0f;
                float t6 = (kl > 6u) ? s_t[6] : 0.0f;
                float t7 = (kl > 7u) ? s_t[7] : 0.0f;
                #pragma unroll
                for (u32 k = 0u; k < 4u; ++k) {
                    u32 idx = tid + k * 256u;
                    if (idx < n4) {
                        u32 i0 = idx << 2;
                        const float* b0 = abl_basis + (u64)i0 * kmax;
                        const float* b1 = b0 + kmax;
                        const float* b2 = b1 + kmax;
                        const float* b3 = b2 + kmax;
                        float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
                        if (kl > 0u) { ax = fmaf(t0, __ldg(b0 + 0u), ax); ay = fmaf(t0, __ldg(b1 + 0u), ay); az = fmaf(t0, __ldg(b2 + 0u), az); aw = fmaf(t0, __ldg(b3 + 0u), aw); }
                        if (kl > 1u) { ax = fmaf(t1, __ldg(b0 + 1u), ax); ay = fmaf(t1, __ldg(b1 + 1u), ay); az = fmaf(t1, __ldg(b2 + 1u), az); aw = fmaf(t1, __ldg(b3 + 1u), aw); }
                        if (kl > 2u) { ax = fmaf(t2, __ldg(b0 + 2u), ax); ay = fmaf(t2, __ldg(b1 + 2u), ay); az = fmaf(t2, __ldg(b2 + 2u), az); aw = fmaf(t2, __ldg(b3 + 2u), aw); }
                        if (kl > 3u) { ax = fmaf(t3, __ldg(b0 + 3u), ax); ay = fmaf(t3, __ldg(b1 + 3u), ay); az = fmaf(t3, __ldg(b2 + 3u), az); aw = fmaf(t3, __ldg(b3 + 3u), aw); }
                        if (kl > 4u) { ax = fmaf(t4, __ldg(b0 + 4u), ax); ay = fmaf(t4, __ldg(b1 + 4u), ay); az = fmaf(t4, __ldg(b2 + 4u), az); aw = fmaf(t4, __ldg(b3 + 4u), aw); }
                        if (kl > 5u) { ax = fmaf(t5, __ldg(b0 + 5u), ax); ay = fmaf(t5, __ldg(b1 + 5u), ay); az = fmaf(t5, __ldg(b2 + 5u), az); aw = fmaf(t5, __ldg(b3 + 5u), aw); }
                        if (kl > 6u) { ax = fmaf(t6, __ldg(b0 + 6u), ax); ay = fmaf(t6, __ldg(b1 + 6u), ay); az = fmaf(t6, __ldg(b2 + 6u), az); aw = fmaf(t6, __ldg(b3 + 6u), aw); }
                        if (kl > 7u) { ax = fmaf(t7, __ldg(b0 + 7u), ax); ay = fmaf(t7, __ldg(b1 + 7u), ay); az = fmaf(t7, __ldg(b2 + 7u), az); aw = fmaf(t7, __ldg(b3 + 7u), aw); }
                        u_reg[k].x -= ax;
                        u_reg[k].y -= ay;
                        u_reg[k].z -= az;
                        u_reg[k].w -= aw;
                    }
                }
            }
        }

        float4 o1_reg[4];
        float4 o2_reg[4];

        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            u32 idx = tid + k * 256u;
            if (idx < n4) {
                float4 v0 = st0_4[idx];
                float4 v1 = st1_4[idx];
                float4 v2 = st2_4[idx];
                if (do_write) {
                    float4 u = u_reg[k];
                    v0.x = v0.x * rt0 + u.x * wr0;
                    v0.y = v0.y * rt0 + u.y * wr0;
                    v0.z = v0.z * rt0 + u.z * wr0;
                    v0.w = v0.w * rt0 + u.w * wr0;
                    v1.x = v1.x * rt1 + u.x * wr1;
                    v1.y = v1.y * rt1 + u.y * wr1;
                    v1.z = v1.z * rt1 + u.z * wr1;
                    v1.w = v1.w * rt1 + u.w * wr1;
                    v2.x = v2.x * rt2 + u.x * wr2;
                    v2.y = v2.y * rt2 + u.y * wr2;
                    v2.z = v2.z * rt2 + u.z * wr2;
                    v2.w = v2.w * rt2 + u.w * wr2;
                    st0_4[idx] = v0;
                    st1_4[idx] = v1;
                    st2_4[idx] = v2;
                }
                if (do_read1) {
                    float4 o1;
                    o1.x = r10 * v0.x + r11 * v1.x + r12 * v2.x;
                    o1.y = r10 * v0.y + r11 * v1.y + r12 * v2.y;
                    o1.z = r10 * v0.z + r11 * v1.z + r12 * v2.z;
                    o1.w = r10 * v0.w + r11 * v1.w + r12 * v2.w;
                    o1_reg[k] = o1;
                    sq1 = mma_df2_sqr_add(sq1, o1.x);
                    sq1 = mma_df2_sqr_add(sq1, o1.y);
                    sq1 = mma_df2_sqr_add(sq1, o1.z);
                    sq1 = mma_df2_sqr_add(sq1, o1.w);
                }
                if (do_read2) {
                    float4 o2;
                    o2.x = r20 * v0.x + r21 * v1.x + r22 * v2.x;
                    o2.y = r20 * v0.y + r21 * v1.y + r22 * v2.y;
                    o2.z = r20 * v0.z + r21 * v1.z + r22 * v2.z;
                    o2.w = r20 * v0.w + r21 * v1.w + r22 * v2.w;
                    o2_reg[k] = o2;
                    sq2 = mma_df2_sqr_add(sq2, o2.x);
                    sq2 = mma_df2_sqr_add(sq2, o2.y);
                    sq2 = mma_df2_sqr_add(sq2, o2.z);
                    sq2 = mma_df2_sqr_add(sq2, o2.w);
                }
            }
        }

        if (do_read1 || do_read2) {
            MmaDf2 w1 = do_read1 ? mma_warp_reduce_sum_df2(sq1) : MmaDf2{0.0f, 0.0f};
            MmaDf2 w2 = do_read2 ? mma_warp_reduce_sum_df2(sq2) : MmaDf2{0.0f, 0.0f};
            if (lane == 0u) {
                s_warp1[warp_id] = w1.hi;
                s_warp1_lo[warp_id] = w1.lo;
                s_warp2[warp_id] = w2.hi;
                s_warp2_lo[warp_id] = w2.lo;
            }
            __syncthreads();
            if (tid == 0u) {
                double a1 = 0.0;
                double a2 = 0.0;
                #pragma unroll
                for (u32 w = 0u; w < 8u; ++w) {
                    a1 += (double)s_warp1[w] + (double)s_warp1_lo[w];
                    a2 += (double)s_warp2[w] + (double)s_warp2_lo[w];
                }
                s_warp1[0] = (float)(1.0 / sqrt(a1 / (double)hidden_size + (double)eps));
                s_warp2[0] = (float)(1.0 / sqrt(a2 / (double)hidden_size + (double)eps));
            }
            __syncthreads();
            float inv1 = s_warp1[0];
            float inv2 = s_warp2[0];
            const float4* n1_4 = (const float4*)norm1;
            const float4* n2_4 = (const float4*)norm2;
            float4* o1_4 = (float4*)o1_row;
            float4* o2_4 = (float4*)o2_row;
            float4* s_o1_4 = (float4*)s_o1;

            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                u32 idx = tid + k * 256u;
                if (idx < n4) {
                    if (do_read1) {
                        float4 nw = n1_4[idx];
                        float4 o1 = o1_reg[k];
                        o1.x = (o1.x * inv1) * nw.x;
                        o1.y = (o1.y * inv1) * nw.y;
                        o1.z = (o1.z * inv1) * nw.z;
                        o1.w = (o1.w * inv1) * nw.w;
                        o1_4[idx] = o1;
                        if (out1_q) s_o1_4[idx] = o1;
                    }
                    if (do_read2) {
                        float4 nw = n2_4[idx];
                        float4 o2 = o2_reg[k];
                        o2.x = (o2.x * inv2) * nw.x;
                        o2.y = (o2.y * inv2) * nw.y;
                        o2.z = (o2.z * inv2) * nw.z;
                        o2.w = (o2.w * inv2) * nw.w;
                        o2_4[idx] = o2;
                    }
                }
            }
            if (do_read1 && out1_q) {
                __syncthreads();
                u32 n_sgs = hidden_size >> 5;
                for (u32 sg = warp_id; sg < n_sgs; sg += 8u) {
                    float r = s_o1[sg * 32u + lane];
                    mma_store_q2term_warp(r, out1_q + (u64)row * n_sgs + sg, lane);
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    if (do_abl4) {
        for (u32 q = 0u; q < kl; ++q) {
            float dot = 0.0f;
            for (u32 i = tid; i < hidden_size; i += 256u) {
                float u = u1_row[i] + (u2_row ? u2_row[i] : 0.0f);
                dot += u * abl_basis[(u64)i * kmax + q];
            }
            float w = mma_warp_reduce_sum(dot);
            if (lane == 0u) s_warp1[warp_id] = w;
            __syncthreads();
            if (tid < 32u) {
                float tot = (tid < 8u) ? s_warp1[tid] : 0.0f;
                tot = mma_warp_reduce_sum(tot);
                if (tid == 0u) s_c[q] = tot;
            }
            __syncthreads();
        }
        if (tid < kl) {
            float t = 0.0f;
            for (u32 q = 0u; q < kl; ++q) {
                t = fmaf(abl_mat[(u64)tid * kmax + q] * abl_scale, s_c[q], t);
            }
            s_t[tid] = t;
        }
        __syncthreads();
    }

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float v0 = st0[i];
        float v1 = st1[i];
        float v2 = st2[i];
        if (do_write) {
            float u = u1_row[i] + (u2_row ? u2_row[i] : 0.0f);
            if (do_abl4) {
                float acc = 0.0f;
                for (u32 j = 0u; j < kl; ++j) {
                    acc = fmaf(s_t[j], abl_basis[(u64)i * kmax + j], acc);
                }
                u -= acc;
            }
            v0 = v0 * rt0 + u * wr0;
            v1 = v1 * rt1 + u * wr1;
            v2 = v2 * rt2 + u * wr2;
            st0[i] = v0;
            st1[i] = v1;
            st2[i] = v2;
        }
        if (do_read1) {
            float o1 = r10 * v0 + r11 * v1 + r12 * v2;
            sq1 = mma_df2_sqr_add(sq1, o1);
        }
        if (do_read2) {
            float o2 = r20 * v0 + r21 * v1 + r22 * v2;
            sq2 = mma_df2_sqr_add(sq2, o2);
        }
    }

    float inv1 = 0.0f;
    float inv2 = 0.0f;
    if (do_read1) {
        MmaDf2 w = mma_warp_reduce_sum_df2(sq1);
        if (lane == 0u) {
            s_warp1[warp_id] = w.hi;
            s_warp1_lo[warp_id] = w.lo;
        }
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) tot += (double)s_warp1[i] + (double)s_warp1_lo[i];
            s_warp1[0] = (float)(1.0 / sqrt(tot / (double)hidden_size + (double)eps));
        }
        __syncthreads();
        inv1 = s_warp1[0];
    }
    if (do_read2) {
        MmaDf2 w = mma_warp_reduce_sum_df2(sq2);
        if (lane == 0u) {
            s_warp2[warp_id] = w.hi;
            s_warp2_lo[warp_id] = w.lo;
        }
        __syncthreads();
        if (tid == 0u) {
            double tot = 0.0;
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) tot += (double)s_warp2[i] + (double)s_warp2_lo[i];
            s_warp2[0] = (float)(1.0 / sqrt(tot / (double)hidden_size + (double)eps));
        }
        __syncthreads();
        inv2 = s_warp2[0];
    }

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float v0 = st0[i];
        float v1 = st1[i];
        float v2 = st2[i];
        if (do_read1) {
            float val = ((r10 * v0 + r11 * v1 + r12 * v2) * inv1) * norm1[i];
            o1_row[i] = val;
            if (out1_q) s_o1[i] = val;
        }
        if (do_read2) {
            o2_row[i] = ((r20 * v0 + r21 * v1 + r22 * v2) * inv2) * norm2[i];
        }
    }
    if (do_read1 && out1_q) {
        __syncthreads();
        u32 n_sgs = hidden_size >> 5;
        for (u32 sg = warp_id; sg < n_sgs; sg += 8u) {
            float r = s_o1[sg * 32u + lane];
            mma_store_q2term_warp(r, out1_q + (u64)row * n_sgs + sg, lane);
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp8_quantize_x_2term_relu2(
    float* x_inout,
    MxFp8QuantBlock2* out_q,
    u32 rows,
    u32 k,
    float clamp,
    u32 write_back,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y;
    u32 n_sgs = k >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 sg = blockIdx.x * 8u + warp_id;
    if (row >= rows || sg >= n_sgs) return;

    u64 idx = (u64)row * k + (u64)sg * 32ull + lane;
    float r = relu2_clamped_f(x_inout[idx], clamp);
    if (write_back != 0u) {
        x_inout[idx] = r;
    }
    MxFp8QuantBlock2* dst = out_q + (u64)row * n_sgs + sg;

    u32 q0_val = 0u;
    u32 q1_val = 0u;
    u32 s_pack = 0x7f7f7f7fu;
    #pragma unroll
    for (u32 term = 0u; term < 2u; ++term) {
        float amax = warp_reduce_max(fabsf(r));
        u8 e = amax_to_e8m0_e4m3(amax);
        float sc = (e > 0u) ? e8m0_to_f32_dev(e) : 1.0f;
        float inv = (e > 0u) ? (1.0f / sc) : 0.0f;
        u8 q = (e > 0u) ? f32_to_fp8_e4m3(r * inv) : 0u;
        float dq = (e > 0u) ? fp8_e4m3_to_f32(q) : 0.0f;
        r -= dq * sc;

        u32 p = ((u32)q) << ((lane & 3u) * 8u);
        p |= __shfl_xor_sync(0xffffffffu, p, 1);
        p |= __shfl_xor_sync(0xffffffffu, p, 2);
        u32 gathered = __shfl_sync(0xffffffffu, p, (lane & 7u) * 4u);
        if (term == 0u) {
            q0_val = gathered;
            if (lane == 0u) {
                u32 eb = (e > 0u) ? (u32)e : 0x7fu;
                s_pack = (s_pack & 0xffffff00u) | eb;
            }
        } else {
            q1_val = gathered;
            if (lane == 0u) {
                u32 eb = (e > 0u) ? (u32)e : 0x7fu;
                s_pack = (s_pack & 0xffff00ffu) | (eb << 8);
            }
        }
    }
    u32 s_all = __shfl_sync(0xffffffffu, s_pack, 0);
    u32* dst_u32 = (u32*)dst;
    if (lane < 8u) {
        dst_u32[lane] = q0_val;
    } else if (lane < 16u) {
        dst_u32[lane] = q1_val;
    } else if (lane == 16u) {
        dst_u32[16u] = s_all;
    } else if (lane < 20u) {
        dst_u32[lane] = 0u;
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ u64 mxfp8_sf_atom_off4(u32 row, u32 c, u32 n_chunks) {
    u32 tile_m = row >> 7u;
    u32 r32 = row & 31u;
    u32 r4 = (row >> 5u) & 3u;
    return ((u64)(tile_m * n_chunks + c) << 9u) + (u64)((r32 << 4u) | (r4 << 2u));
}

extern "C" __global__ void mxfp8_unpack_w_sfatom(
    const u8* __restrict__ w_132,
    u8* __restrict__ w_fp8,
    u8* __restrict__ w_sf,
    u32 n_offset,
    u32 n_cur,
    u32 n_tile_pad,
    u32 n_chunks,
    u32 n_total,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y * 4u + (threadIdx.x >> 5u);
    u32 c = blockIdx.x;
    if (row >= n_tile_pad || c >= n_chunks) return;
    u32 lane = threadIdx.x & 31u;
    u32 g_row = n_offset + row;
    u32 sf4 = 0x7f7f7f7fu;
    if (row < n_cur) {
        u32* dst = (u32*)(w_fp8 + ((u64)row * n_chunks + c) * 128ull);
        if (g_row < n_total) {
            const u8* src_b = w_132 + ((u64)g_row * n_chunks + c) * 132ull;
            if ((((u64)src_b) & 3ull) == 0ull) {
                const u32* src = (const u32*)src_b;
                if (lane == 0u) sf4 = src[0];
                dst[lane] = src[1u + lane];
            } else {
                if (lane == 0u) {
                    sf4 = (u32)src_b[0] | ((u32)src_b[1] << 8u) | ((u32)src_b[2] << 16u) | ((u32)src_b[3] << 24u);
                }
                const u8* p = src_b + 4u + lane * 4u;
                dst[lane] = (u32)p[0] | ((u32)p[1] << 8u) | ((u32)p[2] << 16u) | ((u32)p[3] << 24u);
            }
        } else {
            dst[lane] = 0u;
        }
    }
    if (lane == 0u) {
        *(u32*)(w_sf + mxfp8_sf_atom_off4(row, c, n_chunks)) = sf4;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp8_quantize_x_2term_sfatom(
    const void* __restrict__ x_raw,
    u8* __restrict__ x0_fp8,
    u8* __restrict__ x1_fp8,
    u8* __restrict__ s0_sf,
    u8* __restrict__ s1_sf,
    u32 rows,
    u32 m_pad,
    u32 n_chunks,
    u32 x_is_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    x_raw = pdl_coherent(x_raw);
    u32 row = blockIdx.y * 4u + (threadIdx.x >> 5u);
    u32 c = blockIdx.x;
    if (row >= m_pad || c >= n_chunks) return;
    u32 lane = threadIdx.x & 31u;
    u32 k = n_chunks * 128u;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (row < rows) {
        u64 elem = (u64)row * k + (u64)c * 128ull + (u64)(lane * 4u);
        if (x_is_bf16 == 0u) {
            const float* xp = ((const float*)x_raw) + elem;
            if ((((u64)xp) & 15ull) == 0ull) {
                float4 fv = *((const float4*)xp);
                v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
            } else {
                v0 = xp[0]; v1 = xp[1]; v2 = xp[2]; v3 = xp[3];
            }
        } else {
            const u16* xp = ((const u16*)x_raw) + elem;
            v0 = bf16_to_f32_dev(xp[0]);
            v1 = bf16_to_f32_dev(xp[1]);
            v2 = bf16_to_f32_dev(xp[2]);
            v3 = bf16_to_f32_dev(xp[3]);
        }
    }

    float a0 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 4));
    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 2));
    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 1));
    u8 e0 = amax_to_e8m0_e4m3(a0);
    float sc0 = (e0 > 0u) ? e8m0_to_f32_dev(e0) : 1.0f;
    float inv0 = (e0 > 0u) ? __uint_as_float((254u - (u32)e0) << 23u) : 0.0f;
    u16 p0_lo = 0u, p0_hi = 0u;
    float r0 = v0, r1 = v1, r2 = v2, r3 = v3;
    if (e0 > 0u) {
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0_lo) : "f"(v1 * inv0), "f"(v0 * inv0));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0_hi) : "f"(v3 * inv0), "f"(v2 * inv0));
        u32 f16_lo, f16_hi;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16_lo) : "h"(p0_lo));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16_hi) : "h"(p0_hi));
        float d0, d1, d2, d3;
        asm("cvt.f32.f16 %0, %1;" : "=f"(d0) : "h"((u16)(f16_lo & 0xffffu)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(d1) : "h"((u16)(f16_lo >> 16u)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(d2) : "h"((u16)(f16_hi & 0xffffu)));
        asm("cvt.f32.f16 %0, %1;" : "=f"(d3) : "h"((u16)(f16_hi >> 16u)));
        r0 -= d0 * sc0;
        r1 -= d1 * sc0;
        r2 -= d2 * sc0;
        r3 -= d3 * sc0;
    }

    float a1 = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 4));
    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 2));
    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 1));
    u8 e1 = amax_to_e8m0_e4m3(a1);
    float inv1 = (e1 > 0u) ? __uint_as_float((254u - (u32)e1) << 23u) : 0.0f;
    u16 p1_lo = 0u, p1_hi = 0u;
    if (e1 > 0u) {
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1_lo) : "f"(r1 * inv1), "f"(r0 * inv1));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1_hi) : "f"(r3 * inv1), "f"(r2 * inv1));
    }

    if (row < rows) {
        u64 dst_off = (u64)row * k + (u64)c * 128ull;
        ((u32*)(x0_fp8 + dst_off))[lane] = (u32)p0_lo | ((u32)p0_hi << 16u);
        ((u32*)(x1_fp8 + dst_off))[lane] = (u32)p1_lo | ((u32)p1_hi << 16u);
    }

    u32 eb0 = (e0 > 0u) ? (u32)e0 : 0x7fu;
    u32 eb1 = (e1 > 0u) ? (u32)e1 : 0x7fu;
    u32 p0 = __shfl_sync(0xffffffffu, eb0, 0)
        | (__shfl_sync(0xffffffffu, eb0, 8) << 8u)
        | (__shfl_sync(0xffffffffu, eb0, 16) << 16u)
        | (__shfl_sync(0xffffffffu, eb0, 24) << 24u);
    u32 p1 = __shfl_sync(0xffffffffu, eb1, 0)
        | (__shfl_sync(0xffffffffu, eb1, 8) << 8u)
        | (__shfl_sync(0xffffffffu, eb1, 16) << 16u)
        | (__shfl_sync(0xffffffffu, eb1, 24) << 24u);
    if (lane == 0u) {
        u64 s_off = mxfp8_sf_atom_off4(row, c, n_chunks);
        *(u32*)(s0_sf + s_off) = p0;
        *(u32*)(s1_sf + s_off) = p1;
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ u32 load_mxfp8_u32(
    const u8* mat,
    u32 row,
    u32 max_rows,
    u32 chunk_idx,
    u32 n_chunks,
    u32 sub_g,
    u32 byte_off
) {
    if (row >= max_rows || chunk_idx >= n_chunks) return 0u;
    const u8* p = mat + ((u64)row * n_chunks + chunk_idx) * 132ull + 4ull + (u64)sub_g * 32ull + byte_off;
    if (((u64)p & 3ull) == 0ull) {
        return *((const u32*)p);
    }
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

__device__ __forceinline__ u8 load_mxfp8_scale(
    const u8* mat,
    u32 row,
    u32 max_rows,
    u32 chunk_idx,
    u32 n_chunks,
    u32 sub_g
) {
    if (row >= max_rows || chunk_idx >= n_chunks) return 0x7fu;
    const u8* blk = mat + ((u64)row * n_chunks + chunk_idx) * 132ull;
    return blk[sub_g];
}

__device__ __forceinline__ void cp_async_4(void* smem_ptr, const void* glob_ptr) {
    u32 smem_addr = (u32)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 smem_addr = (u32)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    (void)smem_ptr;
    (void)glob_ptr;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" :::);
}

__device__ __forceinline__ void cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_2() {
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    u32& r0,
    u32& r1,
    u32& r2,
    u32& r3,
    const void* smem_ptr
) {
    u32 smem_addr = (u32)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

extern "C" __global__ void mxfp8_decode_gemv(
    const float* x,
    const u8* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 num_warps = blockDim.x >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32 n_base = blockIdx.x * 16u;
    if (n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 n_chunks = k >> 7;
    u64 row_stride = (u64)n_chunks * 132ull;
    bool full_tile = (n_base + 16u <= n);
    bool w_aligned = (((u64)w & 3ull) == 0ull);

    extern __shared__ u32 smem_raw[];
    u32* my_w = smem_raw + warp_id * (16u * 36u);

    u32 sfa_loc = (tid == 1u) ? (group + 8u) : group;
    u32 sfa_row = n_base + sfa_loc;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (u32 ch = warp_id; ch < n_chunks; ch += num_warps) {
        if (full_tile && w_aligned) {
            const u8* row_ptr = w + ((u64)n_base * n_chunks + ch) * 132ull;
            #pragma unroll
            for (u32 r = 0u; r < 16u; ++r) {
                const u32* src = (const u32*)(row_ptr + (u64)r * row_stride);
                my_w[r * 36u + lane] = src[lane];
                if (lane == 0u) my_w[r * 36u + 32u] = src[32u];
            }
        } else {
            for (u32 r = 0u; r < 16u; ++r) {
                u32 rg = n_base + r;
                if (rg < n) {
                    const u8* src_b = w + ((u64)rg * n_chunks + ch) * 132ull;
                    if (w_aligned) {
                        const u32* src = (const u32*)src_b;
                        my_w[r * 36u + lane] = src[lane];
                        if (lane == 0u) my_w[r * 36u + 32u] = src[32u];
                    } else {
                        u8* dst_b = (u8*)(my_w + r * 36u);
                        for (u32 b = lane; b < 132u; b += 32u) {
                            dst_b[b] = src_b[b];
                        }
                    }
                } else {
                    my_w[r * 36u + lane] = 0u;
                    if (lane == 0u) my_w[r * 36u + 32u] = 0u;
                }
            }
        }
        __syncwarp();

        u32 sfa_word = (sfa_row < n) ? my_w[sfa_loc * 36u] : 0x7f7f7f7fu;
        #pragma unroll
        for (u32 sg = 0u; sg < 4u; ++sg) {
            u32 off = 1u + sg * 8u;
            u32 a0 = my_w[group * 36u + off + tid];
            u32 a1 = my_w[(group + 8u) * 36u + off + tid];
            u32 a2 = my_w[group * 36u + off + 4u + tid];
            u32 a3 = my_w[(group + 8u) * 36u + off + 4u + tid];
            u32 sfa = (sfa_word >> (sg * 8u)) & 0xffu;

            u32 b0 = 0u, b1 = 0u;
            u8 sb = 0x7fu;
            u32 k_off = ch * 128u + sg * 32u + lane;
            for (u32 mi = 0u; mi < m; ++mi) {
                float r = (k_off < k) ? x[(u64)mi * k + k_off] : 0.0f;
                #pragma unroll
                for (u32 term = 0u; term < 2u; ++term) {
                    u32 col = mi * 2u + term;
                    float amax = warp_reduce_max(fabsf(r));
                    u8 e = amax_to_e8m0_e4m3(amax);
                    float sc = (e > 0u) ? e8m0_to_f32_dev(e) : 1.0f;
                    float inv = (e > 0u) ? (1.0f / sc) : 0.0f;
                    u8 q = (e > 0u) ? f32_to_fp8_e4m3(r * inv) : 0u;
                    float dq = (e > 0u) ? fp8_e4m3_to_f32(q) : 0.0f;
                    r -= dq * sc;

                    u32 p = ((u32)q) << ((lane & 3u) * 8u);
                    p |= __shfl_xor_sync(0xffffffffu, p, 1);
                    p |= __shfl_xor_sync(0xffffffffu, p, 2);
                    u32 p_lo = __shfl_sync(0xffffffffu, p, tid * 4u);
                    u32 p_hi = __shfl_sync(0xffffffffu, p, 16u + tid * 4u);
                    if (group == col) {
                        b0 = p_lo;
                        b1 = p_hi;
                        sb = (e > 0u) ? e : 0x7fu;
                    }
                }
            }
            u32 sfb = (u32)sb;

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );
        }
        __syncwarp();
    }

    __syncthreads();
    float* smem_c = (float*)smem_raw;
    smem_c[(warp_id * 16u + group) * 4u + tid] = c0 + c1;
    smem_c[(warp_id * 16u + group + 8u) * 4u + tid] = c2 + c3;
    __syncthreads();

    u32 total = 16u * m;
    if (threadIdx.x < total) {
        u32 r = threadIdx.x & 15u;
        u32 mi = threadIdx.x >> 4;
        if (n_base + r < n) {
            float sum = 0.0f;
            for (u32 w_idx = 0u; w_idx < num_warps; ++w_idx) {
                sum += smem_c[(w_idx * 16u + r) * 4u + mi];
            }
            y[(u64)mi * n + n_base + r] = sum;
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 smem_addr = (u32)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    (void)smem_ptr;
    (void)glob_ptr;
#endif
}

__device__ __forceinline__ u32 ld_global_nc_u32(const u32* p) {
    u32 v;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

extern "C" __global__ void mxfp8_decode_gemv_prequant(
    const MxFp8QuantBlock2* qx,
    const u8* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 num_warps = blockDim.x >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32 n_base = blockIdx.x * 16u;
    u32 split_k = gridDim.y;
    u32 split_id = blockIdx.y;
    if (n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 n_chunks = k >> 7;
    u32 n_sgs = k >> 5;
    u64 row_stride = (u64)n_chunks * 132ull;
    bool full_tile = (n_base + 16u <= n);
    bool w_aligned = (((u64)w & 3ull) == 0ull);

    extern __shared__ u32 smem_raw[];
    u32* my_w = smem_raw + warp_id * (16u * 36u);

    u32 sfa_loc = (tid == 1u) ? (group + 8u) : group;
    u32 sfa_row = n_base + sfa_loc;
    u32 mi_g = group >> 1;
    u32 term_g = group & 1u;
    bool valid_g = (mi_g < m);
    bool has_hi = (m > 4u);
    u32 mi_hi = 4u + mi_g;
    bool valid_hi = (mi_hi < m);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c0b = 0.0f, c1b = 0.0f, c2b = 0.0f, c3b = 0.0f;

    u32 ch_stride = split_k * num_warps;
    for (u32 ch = split_id * num_warps + warp_id; ch < n_chunks; ch += ch_stride) {
        if (full_tile && w_aligned) {
            const u8* row_ptr = w + ((u64)n_base * n_chunks + ch) * 132ull;
            #pragma unroll
            for (u32 r = 0u; r < 16u; ++r) {
                const u32* src = (const u32*)(row_ptr + (u64)r * row_stride);
                my_w[r * 36u + lane] = ld_global_nc_u32(src + lane);
                if (lane == 0u) my_w[r * 36u + 32u] = ld_global_nc_u32(src + 32u);
            }
        } else {
            for (u32 r = 0u; r < 16u; ++r) {
                u32 rg = n_base + r;
                if (rg < n) {
                    const u8* src_b = w + ((u64)rg * n_chunks + ch) * 132ull;
                    if (w_aligned) {
                        const u32* src = (const u32*)src_b;
                        my_w[r * 36u + lane] = ld_global_nc_u32(src + lane);
                        if (lane == 0u) my_w[r * 36u + 32u] = ld_global_nc_u32(src + 32u);
                    } else {
                        u8* dst_b = (u8*)(my_w + r * 36u);
                        for (u32 b = lane; b < 132u; b += 32u) {
                            dst_b[b] = src_b[b];
                        }
                    }
                } else {
                    my_w[r * 36u + lane] = 0u;
                    if (lane == 0u) my_w[r * 36u + 32u] = 0u;
                }
            }
        }
        __syncwarp();

        u32 sfa_word = (sfa_row < n) ? my_w[sfa_loc * 36u] : 0x7f7f7f7fu;
        #pragma unroll
        for (u32 sg = 0u; sg < 4u; ++sg) {
            u32 off = 1u + sg * 8u;
            u32 a0 = my_w[group * 36u + off + tid];
            u32 a1 = my_w[(group + 8u) * 36u + off + tid];
            u32 a2 = my_w[group * 36u + off + 4u + tid];
            u32 a3 = my_w[(group + 8u) * 36u + off + 4u + tid];
            u32 sfa = (sfa_word >> (sg * 8u)) & 0xffu;

            u32 b0 = 0u, b1 = 0u;
            u32 sfb = 0x7fu;
            if (valid_g) {
                const MxFp8QuantBlock2* qb = qx + (u64)mi_g * n_sgs + ch * 4u + sg;
                b0 = qb->q[term_g][tid];
                b1 = qb->q[term_g][4u + tid];
                sfb = (u32)qb->s[term_g];
            }

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );

            if (has_hi) {
                u32 b0b = 0u, b1b = 0u;
                u32 sfbb = 0x7fu;
                if (valid_hi) {
                    const MxFp8QuantBlock2* qbh = qx + (u64)mi_hi * n_sgs + ch * 4u + sg;
                    b0b = qbh->q[term_g][tid];
                    b1b = qbh->q[term_g][4u + tid];
                    sfbb = (u32)qbh->s[term_g];
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                    : "+f"(c0b), "+f"(c1b), "+f"(c2b), "+f"(c3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0b), "r"(b1b), "r"(sfa), "r"(sfbb)
                );
            }
        }
        __syncwarp();
    }

    __syncthreads();
    float* smem_c = (float*)smem_raw;
    smem_c[(warp_id * 16u + group) * 4u + tid] = c0 + c1;
    smem_c[(warp_id * 16u + group + 8u) * 4u + tid] = c2 + c3;
    __syncthreads();

    u32 m_lo = (m < 4u) ? m : 4u;
    u32 total_lo = 16u * m_lo;
    if (threadIdx.x < total_lo) {
        u32 r = threadIdx.x & 15u;
        u32 mi = threadIdx.x >> 4;
        if (n_base + r < n) {
            float sum = 0.0f;
            for (u32 w_idx = 0u; w_idx < num_warps; ++w_idx) {
                sum += smem_c[(w_idx * 16u + r) * 4u + mi];
            }
            if (split_k == 1u) {
                y[(u64)mi * n + n_base + r] = sum;
            } else {
                atomicAdd(&y[(u64)mi * n + n_base + r], sum);
            }
        }
    }
    if (has_hi) {
        __syncthreads();
        smem_c[(warp_id * 16u + group) * 4u + tid] = c0b + c1b;
        smem_c[(warp_id * 16u + group + 8u) * 4u + tid] = c2b + c3b;
        __syncthreads();

        u32 total_hi = 16u * (m - 4u);
        if (threadIdx.x < total_hi) {
            u32 r = threadIdx.x & 15u;
            u32 mi = threadIdx.x >> 4;
            if (n_base + r < n) {
                float sum = 0.0f;
                for (u32 w_idx = 0u; w_idx < num_warps; ++w_idx) {
                    sum += smem_c[(w_idx * 16u + r) * 4u + mi];
                }
                if (split_k == 1u) {
                    y[(u64)(4u + mi) * n + n_base + r] = sum;
                } else {
                    atomicAdd(&y[(u64)(4u + mi) * n + n_base + r], sum);
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

template <u32 RPB>
__device__ __forceinline__ void mxfp8_decode_gemv_prequant_cpasync_impl(
    const MxFp8QuantBlock2* qx,
    const u8* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32 n_base = blockIdx.x * RPB;
    if (m == 0u || m > 8u || n_base + RPB > n) {
        pdl_launch_dependents(pdl);
        return;
    }

    constexpr u32 STRIDE = 136u;
    u32 n_chunks = k >> 7;
    u32 n_super = n_chunks >> 2;
    u32 n_sgs = k >> 5;
    u64 row_stride = (u64)n_chunks * 132ull;

    __shared__ __align__(16) u32 smem_w[2u * RPB * STRIDE];

    u32 ch_in_sup = warp_id >> 1;
    u32 sg_base = (warp_id & 1u) << 1;
    u32 sfa_loc = (RPB == 16u && tid == 1u) ? (group + 8u) : group;
    u32 mi_g = group >> 1;
    u32 term_g = group & 1u;
    bool valid_g = (mi_g < m);
    bool has_hi = (m > 4u);
    u32 mi_hi = 4u + mi_g;
    bool valid_hi = (mi_hi < m);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c0b = 0.0f, c1b = 0.0f, c2b = 0.0f, c3b = 0.0f;

    const u8* tile_base = w + (u64)n_base * row_stride;

    auto issue_super = [&](u32 sup, u32 stage) {
        const u8* sup_base = tile_base + (u64)sup * 528ull;
        u32* stage_dst = smem_w + stage * (RPB * STRIDE);
        #pragma unroll
        for (u32 r = warp_id; r < RPB; r += 8u) {
            const u8* src = sup_base + (u64)r * row_stride;
            u8* dst = (u8*)(stage_dst + r * STRIDE);
            cp_async_cg_16(dst + (u64)lane * 16ull, src + (u64)lane * 16ull);
            if (lane == 0u) {
                cp_async_cg_16(dst + 512u, src + 512u);
            }
        }
    };

    if (n_super > 0u) {
        issue_super(0u, 0u);
        cp_async_commit();
    }

    for (u32 sup = 0u; sup < n_super; ++sup) {
        if (sup + 1u < n_super) {
            issue_super(sup + 1u, (sup + 1u) & 1u);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        const u32* s_stage = smem_w + (sup & 1u) * (RPB * STRIDE);
        u32 ch_off = ch_in_sup * 33u;
        u32 sfa_word = s_stage[sfa_loc * STRIDE + ch_off];
        u32 sg_glob_base = (sup * 4u + ch_in_sup) * 4u;

        #pragma unroll
        for (u32 sg_i = 0u; sg_i < 2u; ++sg_i) {
            u32 sg = sg_base + sg_i;
            u32 off = ch_off + 1u + sg * 8u;
            u32 a0 = s_stage[group * STRIDE + off + tid];
            u32 a1 = (RPB == 16u) ? s_stage[(group + 8u) * STRIDE + off + tid] : 0u;
            u32 a2 = s_stage[group * STRIDE + off + 4u + tid];
            u32 a3 = (RPB == 16u) ? s_stage[(group + 8u) * STRIDE + off + 4u + tid] : 0u;
            u32 sfa = (sfa_word >> (sg * 8u)) & 0xffu;

            u32 b0 = 0u, b1 = 0u;
            u32 sfb = 0x7fu;
            if (valid_g) {
                const MxFp8QuantBlock2* qb = qx + (u64)mi_g * n_sgs + sg_glob_base + sg;
                b0 = __ldg(&qb->q[term_g][tid]);
                b1 = __ldg(&qb->q[term_g][4u + tid]);
                sfb = (u32)__ldg(&qb->s[term_g]);
            }

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );

            if (has_hi) {
                u32 b0b = 0u, b1b = 0u;
                u32 sfbb = 0x7fu;
                if (valid_hi) {
                    const MxFp8QuantBlock2* qbh = qx + (u64)mi_hi * n_sgs + sg_glob_base + sg;
                    b0b = __ldg(&qbh->q[term_g][tid]);
                    b1b = __ldg(&qbh->q[term_g][4u + tid]);
                    sfbb = (u32)__ldg(&qbh->s[term_g]);
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                    : "+f"(c0b), "+f"(c1b), "+f"(c2b), "+f"(c3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0b), "r"(b1b), "r"(sfa), "r"(sfbb)
                );
            }
        }
        if (sup + 1u < n_super) {
            __syncthreads();
        }
    }

    __syncthreads();
    float* smem_c = (float*)smem_w;
    smem_c[(warp_id * RPB + group) * 4u + tid] = c0 + c1;
    if constexpr (RPB == 16u) {
        smem_c[(warp_id * RPB + group + 8u) * 4u + tid] = c2 + c3;
    }
    __syncthreads();

    u32 m_lo = (m < 4u) ? m : 4u;
    u32 total_lo = RPB * m_lo;
    if (threadIdx.x < total_lo) {
        u32 r = threadIdx.x & (RPB - 1u);
        u32 mi = (RPB == 16u) ? (threadIdx.x >> 4) : (threadIdx.x >> 3);
        float sum = 0.0f;
        #pragma unroll
        for (u32 w_idx = 0u; w_idx < 8u; ++w_idx) {
            sum += smem_c[(w_idx * RPB + r) * 4u + mi];
        }
        y[(u64)mi * n + n_base + r] = sum;
    }
    if (has_hi) {
        __syncthreads();
        smem_c[(warp_id * RPB + group) * 4u + tid] = c0b + c1b;
        if constexpr (RPB == 16u) {
            smem_c[(warp_id * RPB + group + 8u) * 4u + tid] = c2b + c3b;
        }
        __syncthreads();

        u32 total_hi = RPB * (m - 4u);
        if (threadIdx.x < total_hi) {
            u32 r = threadIdx.x & (RPB - 1u);
            u32 mi = (RPB == 16u) ? (threadIdx.x >> 4) : (threadIdx.x >> 3);
            float sum = 0.0f;
            #pragma unroll
            for (u32 w_idx = 0u; w_idx < 8u; ++w_idx) {
                sum += smem_c[(w_idx * RPB + r) * 4u + mi];
            }
            y[(u64)(4u + mi) * n + n_base + r] = sum;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 4) void mxfp8_decode_gemv_prequant_cpasync_r16(
    const MxFp8QuantBlock2* qx,
    const u8* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    mxfp8_decode_gemv_prequant_cpasync_impl<16u>(qx, w, y, m, n, k, pdl);
}

extern "C" __global__ __launch_bounds__(256, 5) void mxfp8_decode_gemv_prequant_cpasync_r16_occ5(
    const MxFp8QuantBlock2* qx,
    const u8* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    mxfp8_decode_gemv_prequant_cpasync_impl<16u>(qx, w, y, m, n, k, pdl);
}

extern "C" __global__ __launch_bounds__(256, 4) void mxfp8_decode_gemv_prequant_cpasync_r8(
    const MxFp8QuantBlock2* qx,
    const u8* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    mxfp8_decode_gemv_prequant_cpasync_impl<8u>(qx, w, y, m, n, k, pdl);
}

extern "C" __global__ void mxfp8_prefill_gemm_qmma_64x32(
    const MxFp8QuantBlock2* qx,
    const u8* w,
    void* y_raw,
    u32 m,
    u32 n,
    u32 k,
    u32 y_is_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 n_base = blockIdx.x * 64u;
    u32 m_base = blockIdx.y * 32u;
    if (n_base >= n || m_base >= m) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m_cnt = m - m_base;
    if (m_cnt > 32u) m_cnt = 32u;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32 hw4 = threadIdx.x >> 2;
    u32 hl4 = threadIdx.x & 3u;

    u32 n_warp = warp_id & 1u;
    u32 m_warp = warp_id >> 1;
    u32 n_chunks = k >> 7;
    u32 n_sgs = k >> 5;
    bool w_aligned = (((u64)w & 3ull) == 0ull);
    bool qx_aligned16 = (((u64)qx & 15ull) == 0ull);

    __shared__ u32 smem_w[2][64][36];
    __shared__ u32 smem_xq[2][32][68];
    __shared__ u32 smem_xs[2][32][4];

    float acc0[2][4];
    float acc1[2][4];
    #pragma unroll
    for (u32 mt = 0u; mt < 2u; ++mt) {
        acc0[mt][0] = 0.0f; acc0[mt][1] = 0.0f; acc0[mt][2] = 0.0f; acc0[mt][3] = 0.0f;
        acc1[mt][0] = 0.0f; acc1[mt][1] = 0.0f; acc1[mt][2] = 0.0f; acc1[mt][3] = 0.0f;
    }

    u32 w_row0a_loc = n_warp * 32u + group;
    u32 w_row1a_loc = w_row0a_loc + 8u;
    u32 w_row0b_loc = w_row0a_loc + 16u;
    u32 w_row1b_loc = w_row0a_loc + 24u;
    u32 row0a = n_base + w_row0a_loc;
    u32 row1a = n_base + w_row1a_loc;
    u32 row0b = n_base + w_row0b_loc;
    u32 row1b = n_base + w_row1b_loc;
    bool do_b = (n_base + n_warp * 32u + 16u < n);
    u32 sfa_loc_a = (tid == 1u) ? w_row1a_loc : w_row0a_loc;
    u32 sfa_loc_b = (tid == 1u) ? w_row1b_loc : w_row0b_loc;
    u32 sfa_glob_a = n_base + sfa_loc_a;
    u32 sfa_glob_b = n_base + sfa_loc_b;

    u32 m_sub_base = m_warp * 16u;
    u32 m_sub_cnt = (m_cnt > m_sub_base) ? (m_cnt - m_sub_base) : 0u;
    if (m_sub_cnt > 16u) m_sub_cnt = 16u;
    u32 m_tiles = (m_sub_cnt + 7u) >> 3;
    u32 total_tb = m_cnt * 4u;

    if (w_aligned) {
        u32 cur_s = 0u;
        {
            #pragma unroll
            for (u32 ri = 0u; ri < 16u; ++ri) {
                u32 r_loc = warp_id + ri * 4u;
                u32 r_glob = n_base + r_loc;
                if (r_glob < n) {
                    const u32* src = (const u32*)(w + ((u64)r_glob * n_chunks) * 132ull);
                    cp_async_4(&smem_w[0][r_loc][lane], &src[lane]);
                    if (lane == 0u) cp_async_4(&smem_w[0][r_loc][32u], &src[32u]);
                }
            }
            for (u32 tb = hw4; tb < total_tb; tb += 32u) {
                u32 m_loc = tb >> 2;
                u32 sg = tb & 3u;
                const u32* src_q = (const u32*)(qx + (u64)(m_base + m_loc) * n_sgs + sg);
                if (qx_aligned16) {
                    cp_async_16(&smem_xq[0][m_loc][sg * 16u + hl4 * 4u], &src_q[hl4 * 4u]);
                } else {
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {
                        cp_async_4(&smem_xq[0][m_loc][sg * 16u + hl4 * 4u + j], &src_q[hl4 * 4u + j]);
                    }
                }
                if (hl4 == 0u) cp_async_4(&smem_xs[0][m_loc][sg], &src_q[16u]);
            }
            cp_async_commit();
        }

        for (u32 ch = 0u; ch < n_chunks; ++ch) {
            u32 next_s = cur_s ^ 1u;
            bool has_next = (ch + 1u < n_chunks);
            if (has_next) {
                u32 next_ch = ch + 1u;
                #pragma unroll
                for (u32 ri = 0u; ri < 16u; ++ri) {
                    u32 r_loc = warp_id + ri * 4u;
                    u32 r_glob = n_base + r_loc;
                    if (r_glob < n) {
                        const u32* src = (const u32*)(w + ((u64)r_glob * n_chunks + next_ch) * 132ull);
                        cp_async_4(&smem_w[next_s][r_loc][lane], &src[lane]);
                        if (lane == 0u) cp_async_4(&smem_w[next_s][r_loc][32u], &src[32u]);
                    }
                }
                for (u32 tb = hw4; tb < total_tb; tb += 32u) {
                    u32 m_loc = tb >> 2;
                    u32 sg = tb & 3u;
                    const u32* src_q = (const u32*)(qx + (u64)(m_base + m_loc) * n_sgs + next_ch * 4u + sg);
                    if (qx_aligned16) {
                        cp_async_16(&smem_xq[next_s][m_loc][sg * 16u + hl4 * 4u], &src_q[hl4 * 4u]);
                    } else {
                        #pragma unroll
                        for (u32 j = 0u; j < 4u; ++j) {
                            cp_async_4(&smem_xq[next_s][m_loc][sg * 16u + hl4 * 4u + j], &src_q[hl4 * 4u + j]);
                        }
                    }
                    if (hl4 == 0u) cp_async_4(&smem_xs[next_s][m_loc][sg], &src_q[16u]);
                }
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
            __syncthreads();

            if (m_tiles > 0u) {
                u32 sfa_word_a = (sfa_glob_a < n) ? smem_w[cur_s][sfa_loc_a][0] : 0x7f7f7f7fu;
                u32 sfa_word_b = (do_b && sfa_glob_b < n) ? smem_w[cur_s][sfa_loc_b][0] : 0x7f7f7f7fu;
                #pragma unroll
                for (u32 sg = 0u; sg < 4u; ++sg) {
                    u32 w_off = 1u + sg * 8u;
                    u32 a0 = (row0a < n) ? smem_w[cur_s][w_row0a_loc][w_off + tid] : 0u;
                    u32 a1 = (row1a < n) ? smem_w[cur_s][w_row1a_loc][w_off + tid] : 0u;
                    u32 a2 = (row0a < n) ? smem_w[cur_s][w_row0a_loc][w_off + 4u + tid] : 0u;
                    u32 a3 = (row1a < n) ? smem_w[cur_s][w_row1a_loc][w_off + 4u + tid] : 0u;
                    u32 sfa_a = (sfa_word_a >> (sg * 8u)) & 0xffu;

                    u32 a0b = 0u, a1b = 0u, a2b = 0u, a3b = 0u;
                    u32 sfa_b = 0x7fu;
                    if (do_b) {
                        a0b = (row0b < n) ? smem_w[cur_s][w_row0b_loc][w_off + tid] : 0u;
                        a1b = (row1b < n) ? smem_w[cur_s][w_row1b_loc][w_off + tid] : 0u;
                        a2b = (row0b < n) ? smem_w[cur_s][w_row0b_loc][w_off + 4u + tid] : 0u;
                        a3b = (row1b < n) ? smem_w[cur_s][w_row1b_loc][w_off + 4u + tid] : 0u;
                        sfa_b = (sfa_word_b >> (sg * 8u)) & 0xffu;
                    }

                    #pragma unroll
                    for (u32 mt = 0u; mt < 2u; ++mt) {
                        if (mt < m_tiles) {
                            u32 m_loc = m_sub_base + mt * 8u + group;
                            bool valid_m = (m_loc < m_cnt);
                            u32 xs = valid_m ? smem_xs[cur_s][m_loc][sg] : 0x7f7f7f7fu;
                            #pragma unroll
                            for (u32 term = 0u; term < 2u; ++term) {
                                u32 b0 = valid_m ? smem_xq[cur_s][m_loc][sg * 16u + term * 8u + tid] : 0u;
                                u32 b1 = valid_m ? smem_xq[cur_s][m_loc][sg * 16u + term * 8u + 4u + tid] : 0u;
                                u32 sfb = (xs >> (term * 8u)) & 0xffu;

                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                                    : "+f"(acc0[mt][0]), "+f"(acc0[mt][1]), "+f"(acc0[mt][2]), "+f"(acc0[mt][3])
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa_a), "r"(sfb)
                                );
                                if (do_b) {
                                    asm volatile(
                                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                                        : "+f"(acc1[mt][0]), "+f"(acc1[mt][1]), "+f"(acc1[mt][2]), "+f"(acc1[mt][3])
                                        : "r"(a0b), "r"(a1b), "r"(a2b), "r"(a3b), "r"(b0), "r"(b1), "r"(sfa_b), "r"(sfb)
                                    );
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
            cur_s = next_s;
        }
    } else {
        for (u32 ch = 0u; ch < n_chunks; ++ch) {
            for (u32 ri = 0u; ri < 16u; ++ri) {
                u32 r_loc = warp_id + ri * 4u;
                u32 r_glob = n_base + r_loc;
                if (r_glob < n) {
                    const u8* src_b = w + ((u64)r_glob * n_chunks + ch) * 132ull;
                    u8* dst_b = (u8*)smem_w[0][r_loc];
                    for (u32 b = lane; b < 132u; b += 32u) dst_b[b] = src_b[b];
                }
            }
            for (u32 tb = hw4; tb < total_tb; tb += 32u) {
                u32 m_loc = tb >> 2;
                u32 sg = tb & 3u;
                const u32* src_q = (const u32*)(qx + (u64)(m_base + m_loc) * n_sgs + ch * 4u + sg);
                for (u32 j = 0u; j < 4u; ++j) {
                    smem_xq[0][m_loc][sg * 16u + hl4 * 4u + j] = src_q[hl4 * 4u + j];
                }
                if (hl4 == 0u) smem_xs[0][m_loc][sg] = src_q[16u];
            }
            __syncthreads();

            if (m_tiles > 0u) {
                u32 sfa_word_a = (sfa_glob_a < n) ? smem_w[0][sfa_loc_a][0] : 0x7f7f7f7fu;
                u32 sfa_word_b = (do_b && sfa_glob_b < n) ? smem_w[0][sfa_loc_b][0] : 0x7f7f7f7fu;
                #pragma unroll
                for (u32 sg = 0u; sg < 4u; ++sg) {
                    u32 w_off = 1u + sg * 8u;
                    u32 a0 = (row0a < n) ? smem_w[0][w_row0a_loc][w_off + tid] : 0u;
                    u32 a1 = (row1a < n) ? smem_w[0][w_row1a_loc][w_off + tid] : 0u;
                    u32 a2 = (row0a < n) ? smem_w[0][w_row0a_loc][w_off + 4u + tid] : 0u;
                    u32 a3 = (row1a < n) ? smem_w[0][w_row1a_loc][w_off + 4u + tid] : 0u;
                    u32 sfa_a = (sfa_word_a >> (sg * 8u)) & 0xffu;

                    u32 a0b = 0u, a1b = 0u, a2b = 0u, a3b = 0u;
                    u32 sfa_b = 0x7fu;
                    if (do_b) {
                        a0b = (row0b < n) ? smem_w[0][w_row0b_loc][w_off + tid] : 0u;
                        a1b = (row1b < n) ? smem_w[0][w_row1b_loc][w_off + tid] : 0u;
                        a2b = (row0b < n) ? smem_w[0][w_row0b_loc][w_off + 4u + tid] : 0u;
                        a3b = (row1b < n) ? smem_w[0][w_row1b_loc][w_off + 4u + tid] : 0u;
                        sfa_b = (sfa_word_b >> (sg * 8u)) & 0xffu;
                    }

                    #pragma unroll
                    for (u32 mt = 0u; mt < 2u; ++mt) {
                        if (mt < m_tiles) {
                            u32 m_loc = m_sub_base + mt * 8u + group;
                            bool valid_m = (m_loc < m_cnt);
                            u32 xs = valid_m ? smem_xs[0][m_loc][sg] : 0x7f7f7f7fu;
                            #pragma unroll
                            for (u32 term = 0u; term < 2u; ++term) {
                                u32 b0 = valid_m ? smem_xq[0][m_loc][sg * 16u + term * 8u + tid] : 0u;
                                u32 b1 = valid_m ? smem_xq[0][m_loc][sg * 16u + term * 8u + 4u + tid] : 0u;
                                u32 sfb = (xs >> (term * 8u)) & 0xffu;

                                asm volatile(
                                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                                    : "+f"(acc0[mt][0]), "+f"(acc0[mt][1]), "+f"(acc0[mt][2]), "+f"(acc0[mt][3])
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa_a), "r"(sfb)
                                );
                                if (do_b) {
                                    asm volatile(
                                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                                        : "+f"(acc1[mt][0]), "+f"(acc1[mt][1]), "+f"(acc1[mt][2]), "+f"(acc1[mt][3])
                                        : "r"(a0b), "r"(a1b), "r"(a2b), "r"(a3b), "r"(b0), "r"(b1), "r"(sfa_b), "r"(sfb)
                                    );
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (u32 mt = 0u; mt < 2u; ++mt) {
        if (mt < m_tiles) {
            u32 m0 = m_sub_base + mt * 8u + tid * 2u;
            u32 m1 = m0 + 1u;
            if (m0 < m_cnt) {
                u64 g_m0 = (u64)(m_base + m0) * n;
                if (y_is_bf16) {
                    u16* yb = (u16*)y_raw;
                    if (row0a < n) yb[g_m0 + row0a] = f32_to_bf16_dev(acc0[mt][0]);
                    if (row1a < n) yb[g_m0 + row1a] = f32_to_bf16_dev(acc0[mt][2]);
                    if (do_b && row0b < n) yb[g_m0 + row0b] = f32_to_bf16_dev(acc1[mt][0]);
                    if (do_b && row1b < n) yb[g_m0 + row1b] = f32_to_bf16_dev(acc1[mt][2]);
                } else {
                    float* yf = (float*)y_raw;
                    if (row0a < n) yf[g_m0 + row0a] = acc0[mt][0];
                    if (row1a < n) yf[g_m0 + row1a] = acc0[mt][2];
                    if (do_b && row0b < n) yf[g_m0 + row0b] = acc1[mt][0];
                    if (do_b && row1b < n) yf[g_m0 + row1b] = acc1[mt][2];
                }
            }
            if (m1 < m_cnt) {
                u64 g_m1 = (u64)(m_base + m1) * n;
                if (y_is_bf16) {
                    u16* yb = (u16*)y_raw;
                    if (row0a < n) yb[g_m1 + row0a] = f32_to_bf16_dev(acc0[mt][1]);
                    if (row1a < n) yb[g_m1 + row1a] = f32_to_bf16_dev(acc0[mt][3]);
                    if (do_b && row0b < n) yb[g_m1 + row0b] = f32_to_bf16_dev(acc1[mt][1]);
                    if (do_b && row1b < n) yb[g_m1 + row1b] = f32_to_bf16_dev(acc1[mt][3]);
                } else {
                    float* yf = (float*)y_raw;
                    if (row0a < n) yf[g_m1 + row0a] = acc0[mt][1];
                    if (row1a < n) yf[g_m1 + row1a] = acc0[mt][3];
                    if (do_b && row0b < n) yf[g_m1 + row0b] = acc1[mt][1];
                    if (do_b && row1b < n) yf[g_m1 + row1b] = acc1[mt][3];
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 3) void mxfp8_prefill_gemm_qmma_128x64(
    const MxFp8QuantBlock2* qx,
    const u8* w,
    void* y_raw,
    u32 m,
    u32 n,
    u32 k,
    u32 y_is_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 n_base = blockIdx.x * 128u;
    u32 m_base = blockIdx.y * 64u;
    if (n_base >= n || m_base >= m) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m_cnt = m - m_base;
    if (m_cnt > 64u) m_cnt = 64u;

    u32 tid_blk = threadIdx.x;
    u32 warp_id = tid_blk >> 5;
    u32 lane = tid_blk & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u32 n_warp = warp_id & 1u;
    u32 m_warp = warp_id >> 1;
    u32 n_chunks = k >> 7;
    u32 n_sgs = k >> 5;
    bool w_aligned = (((u64)w & 3ull) == 0ull);
    bool qx_aligned16 = (((u64)qx & 15ull) == 0ull);

    extern __shared__ u32 smem_dyn[];
    u32* smem_w_all = smem_dyn;
    u32* smem_xq_all = smem_w_all + (3u * 128u * 8u);
    u32* smem_ws_all = smem_xq_all + (3u * 2u * 64u * 8u);
    u32* smem_xs_all = smem_ws_all + (3u * 128u);

    float acc[4][4][4];
    #pragma unroll
    for (u32 nt = 0u; nt < 4u; ++nt) {
        #pragma unroll
        for (u32 mt = 0u; mt < 4u; ++mt) {
            acc[nt][mt][0] = 0.0f;
            acc[nt][mt][1] = 0.0f;
            acc[nt][mt][2] = 0.0f;
            acc[nt][mt][3] = 0.0f;
        }
    }

    u32 n_warp_base = n_warp * 64u;
    u32 m_warp_base = m_warp * 32u;
    u32 a_row = lane & 15u;
    u32 a_half4 = (lane >> 4) * 4u;
    u32 a_swiz = a_half4 ^ (a_row & 4u);
    u32 b_row = ((lane >> 4) * 8u) + (lane & 7u);
    u32 b_half4 = ((lane >> 3) & 1u) * 4u;
    u32 b_swiz = b_half4 ^ (b_row & 4u);
    u32 sfa_off = group + ((tid == 1u) ? 8u : 0u);

    u32 w_row0 = tid_blk >> 3;
    u32 w_u32 = tid_blk & 7u;
    u32 x_row0 = tid_blk >> 2;
    u32 x_q4 = tid_blk & 3u;
    u32 x_term = x_q4 >> 1;
    u32 x_half4 = (x_q4 & 1u) * 4u;

    auto issue_stage = [&](u32 stage, u32 sg_idx) {
        u32* sw = smem_w_all + stage * (128u * 8u);
        u32* sxq = smem_xq_all + stage * (2u * 64u * 8u);
        u32* sws = smem_ws_all + stage * 128u;
        u32* sxs = smem_xs_all + stage * 64u;
        u32 ch = sg_idx >> 2;
        u32 sg_in_ch = sg_idx & 3u;

        #pragma unroll
        for (u32 ri = 0u; ri < 8u; ++ri) {
            u32 r_loc = w_row0 + ri * 16u;
            u32 r_glob = n_base + r_loc;
            u32 swiz_u = ((w_u32 & 4u) ^ (r_loc & 4u)) | (w_u32 & 3u);
            if (r_glob < n) {
                const u8* blk_b = w + ((u64)r_glob * n_chunks + ch) * 132ull;
                if (w_aligned) {
                    const u32* src = (const u32*)blk_b;
                    cp_async_4(&sw[r_loc * 8u + swiz_u], &src[1u + sg_in_ch * 8u + w_u32]);
                    if (w_u32 == 0u) cp_async_4(&sws[r_loc], &src[0]);
                } else {
                    const u8* p = blk_b + 4u + sg_in_ch * 32u + w_u32 * 4u;
                    sw[r_loc * 8u + swiz_u] = (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
                    if (w_u32 == 0u) {
                        sws[r_loc] = (u32)blk_b[0] | ((u32)blk_b[1] << 8) | ((u32)blk_b[2] << 16) | ((u32)blk_b[3] << 24);
                    }
                }
            } else {
                sw[r_loc * 8u + swiz_u] = 0u;
                if (w_u32 == 0u) sws[r_loc] = 0x7f7f7f7fu;
            }
        }

        #pragma unroll
        for (u32 mi = 0u; mi < 2u; ++mi) {
            u32 m_loc = x_row0 + mi * 32u;
            u32 swiz_h = x_half4 ^ (m_loc & 4u);
            u32* dst_q = &sxq[x_term * (64u * 8u) + m_loc * 8u + swiz_h];
            if (m_loc < m_cnt) {
                const u32* src_q = (const u32*)(qx + (u64)(m_base + m_loc) * n_sgs + sg_idx);
                if (qx_aligned16) {
                    cp_async_16(dst_q, &src_q[x_q4 * 4u]);
                } else {
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {
                        cp_async_4(dst_q + j, &src_q[x_q4 * 4u + j]);
                    }
                }
                if (x_q4 == 0u) cp_async_4(&sxs[m_loc], &src_q[16u]);
            } else {
                *((uint4*)dst_q) = make_uint4(0u, 0u, 0u, 0u);
                if (x_q4 == 0u) sxs[m_loc] = 0x7f7f7f7fu;
            }
        }
        cp_async_commit();
    };

    issue_stage(0u, 0u);
    if (n_sgs > 1u) {
        issue_stage(1u, 1u);
    }

    u32 cur_s = 0u;
    u32 load_s = 2u;
    for (u32 sg = 0u; sg < n_sgs; ++sg) {
        if (sg + 2u < n_sgs) {
            issue_stage(load_s, sg + 2u);
            cp_async_wait_2();
        } else if (sg + 1u < n_sgs) {
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        u32* sw_c = smem_w_all + cur_s * (128u * 8u);
        u32* sxq_c = smem_xq_all + cur_s * (2u * 64u * 8u);
        u32* sws_c = smem_ws_all + cur_s * 128u;
        u32* sxs_c = smem_xs_all + cur_s * 64u;
        u32 sg_shift = (sg & 3u) * 8u;

        u32 a0[4], a1[4], a2[4], a3[4], sfa[4];
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            u32 r_tile = n_warp_base + nt * 16u;
            ldmatrix_x4(a0[nt], a1[nt], a2[nt], a3[nt], &sw_c[(r_tile + a_row) * 8u + a_swiz]);
            sfa[nt] = (sws_c[r_tile + sfa_off] >> sg_shift) & 0xffu;
        }

        u32 xs[4];
        #pragma unroll
        for (u32 mt = 0u; mt < 4u; ++mt) {
            xs[mt] = sxs_c[m_warp_base + mt * 8u + group];
        }

        #pragma unroll
        for (u32 term = 0u; term < 2u; ++term) {
            u32 b0[4], b1[4], sfb[4];
            u32* sxq_t = sxq_c + term * (64u * 8u);
            ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &sxq_t[(m_warp_base + b_row) * 8u + b_swiz]);
            ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &sxq_t[(m_warp_base + 16u + b_row) * 8u + b_swiz]);
            u32 t_shift = term * 8u;
            #pragma unroll
            for (u32 mt = 0u; mt < 4u; ++mt) {
                sfb[mt] = (xs[mt] >> t_shift) & 0xffu;
            }
            #pragma unroll
            for (u32 nt = 0u; nt < 4u; ++nt) {
                #pragma unroll
                for (u32 mt = 0u; mt < 4u; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                        : "+f"(acc[nt][mt][0]), "+f"(acc[nt][mt][1]), "+f"(acc[nt][mt][2]), "+f"(acc[nt][mt][3])
                        : "r"(a0[nt]), "r"(a1[nt]), "r"(a2[nt]), "r"(a3[nt]), "r"(b0[mt]), "r"(b1[mt]), "r"(sfa[nt]), "r"(sfb[mt])
                    );
                }
            }
        }

        __syncthreads();
        cur_s = (cur_s == 2u) ? 0u : (cur_s + 1u);
        load_s = (load_s == 2u) ? 0u : (load_s + 1u);
    }

    float* smem_out = (float*)smem_dyn;
    bool full_n = (n_base + 128u <= n);
    bool y_aligned16 = y_is_bf16
        ? ((((u64)y_raw & 7ull) == 0ull) && ((n & 3u) == 0u))
        : ((((u64)y_raw & 15ull) == 0ull) && ((n & 3u) == 0u));

    #pragma unroll
    for (u32 mt = 0u; mt < 4u; ++mt) {
        u32 sm_r0 = m_warp * 8u + tid * 2u;
        u32 sm_r1 = sm_r0 + 1u;
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            u32 c0 = n_warp_base + nt * 16u + group;
            u32 c1 = c0 + 8u;
            smem_out[sm_r0 * 132u + c0] = acc[nt][mt][0];
            smem_out[sm_r0 * 132u + c1] = acc[nt][mt][2];
            smem_out[sm_r1 * 132u + c0] = acc[nt][mt][1];
            smem_out[sm_r1 * 132u + c1] = acc[nt][mt][3];
        }
        __syncthreads();

        for (u32 e_idx = tid_blk; e_idx < 16u * 32u; e_idx += 128u) {
            u32 sr = e_idx >> 5;
            u32 col4 = (e_idx & 31u) * 4u;
            u32 mw_idx = sr >> 3;
            u32 mr_in_w = sr & 7u;
            u32 m_loc = mw_idx * 32u + mt * 8u + mr_in_w;
            if (m_loc < m_cnt) {
                u64 g_row = (u64)(m_base + m_loc) * n + n_base + col4;
                float v0 = smem_out[sr * 132u + col4];
                float v1 = smem_out[sr * 132u + col4 + 1u];
                float v2 = smem_out[sr * 132u + col4 + 2u];
                float v3 = smem_out[sr * 132u + col4 + 3u];
                if (full_n && y_aligned16) {
                    if (y_is_bf16) {
                        u32 b01 = ((u32)f32_to_bf16_dev(v0)) | (((u32)f32_to_bf16_dev(v1)) << 16);
                        u32 b23 = ((u32)f32_to_bf16_dev(v2)) | (((u32)f32_to_bf16_dev(v3)) << 16);
                        *((uint2*)(((u16*)y_raw) + g_row)) = make_uint2(b01, b23);
                    } else {
                        *((float4*)(((float*)y_raw) + g_row)) = make_float4(v0, v1, v2, v3);
                    }
                } else {
                    if (y_is_bf16) {
                        u16* yb = (u16*)y_raw;
                        if (n_base + col4 < n) yb[g_row] = f32_to_bf16_dev(v0);
                        if (n_base + col4 + 1u < n) yb[g_row + 1u] = f32_to_bf16_dev(v1);
                        if (n_base + col4 + 2u < n) yb[g_row + 2u] = f32_to_bf16_dev(v2);
                        if (n_base + col4 + 3u < n) yb[g_row + 3u] = f32_to_bf16_dev(v3);
                    } else {
                        float* yf = (float*)y_raw;
                        if (n_base + col4 < n) yf[g_row] = v0;
                        if (n_base + col4 + 1u < n) yf[g_row + 1u] = v1;
                        if (n_base + col4 + 2u < n) yf[g_row + 2u] = v2;
                        if (n_base + col4 + 3u < n) yf[g_row + 3u] = v3;
                    }
                }
            }
        }
        if (mt < 3u) __syncthreads();
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp8_prefill_gemm_qmma_128x128(
    const MxFp8QuantBlock2* qx,
    const u8* w,
    void* y_raw,
    u32 m,
    u32 n,
    u32 k,
    u32 y_is_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 n_base = blockIdx.x * 128u;
    u32 m_base = blockIdx.y * 128u;
    if (n_base >= n || m_base >= m) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m_cnt = m - m_base;
    if (m_cnt > 128u) m_cnt = 128u;

    u32 tid_blk = threadIdx.x;
    u32 warp_id = tid_blk >> 5;
    u32 lane = tid_blk & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u32 n_warp = warp_id & 1u;
    u32 m_warp = warp_id >> 1;
    u32 n_chunks = k >> 7;
    u32 n_sgs = k >> 5;
    bool w_aligned = (((u64)w & 3ull) == 0ull);
    bool qx_aligned16 = (((u64)qx & 15ull) == 0ull);

    extern __shared__ u32 smem_dyn[];
    u32* smem_w_all = smem_dyn;
    u32* smem_xq_all = smem_w_all + (3u * 128u * 8u);
    u32* smem_ws_all = smem_xq_all + (3u * 2u * 128u * 8u);
    u32* smem_xs_all = smem_ws_all + (3u * 128u);

    float acc[4][4][4];
    #pragma unroll
    for (u32 nt = 0u; nt < 4u; ++nt) {
        #pragma unroll
        for (u32 mt = 0u; mt < 4u; ++mt) {
            acc[nt][mt][0] = 0.0f;
            acc[nt][mt][1] = 0.0f;
            acc[nt][mt][2] = 0.0f;
            acc[nt][mt][3] = 0.0f;
        }
    }

    u32 n_warp_base = n_warp * 64u;
    u32 m_warp_base = m_warp * 32u;
    u32 a_row = lane & 15u;
    u32 a_half4 = (lane >> 4) * 4u;
    u32 a_swiz = a_half4 ^ (a_row & 4u);
    u32 b_row = ((lane >> 4) * 8u) + (lane & 7u);
    u32 b_half4 = ((lane >> 3) & 1u) * 4u;
    u32 b_swiz = b_half4 ^ (b_row & 4u);
    u32 sfa_off = group + ((tid == 1u) ? 8u : 0u);

    u32 w_row0 = tid_blk >> 3;
    u32 w_u32 = tid_blk & 7u;
    u32 x_row0 = tid_blk >> 2;
    u32 x_q4 = tid_blk & 3u;
    u32 x_term = x_q4 >> 1;
    u32 x_half4 = (x_q4 & 1u) * 4u;

    auto issue_stage = [&](u32 stage, u32 sg_idx) {
        u32* sw = smem_w_all + stage * (128u * 8u);
        u32* sxq = smem_xq_all + stage * (2u * 128u * 8u);
        u32* sws = smem_ws_all + stage * 128u;
        u32* sxs = smem_xs_all + stage * 128u;
        u32 ch = sg_idx >> 2;
        u32 sg_in_ch = sg_idx & 3u;

        #pragma unroll
        for (u32 ri = 0u; ri < 4u; ++ri) {
            u32 r_loc = w_row0 + ri * 32u;
            u32 r_glob = n_base + r_loc;
            u32 swiz_u = ((w_u32 & 4u) ^ (r_loc & 4u)) | (w_u32 & 3u);
            if (r_glob < n) {
                const u8* blk_b = w + ((u64)r_glob * n_chunks + ch) * 132ull;
                if (w_aligned) {
                    const u32* src = (const u32*)blk_b;
                    cp_async_4(&sw[r_loc * 8u + swiz_u], &src[1u + sg_in_ch * 8u + w_u32]);
                    if (w_u32 == 0u) cp_async_4(&sws[r_loc], &src[0]);
                } else {
                    const u8* p = blk_b + 4u + sg_in_ch * 32u + w_u32 * 4u;
                    sw[r_loc * 8u + swiz_u] = (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
                    if (w_u32 == 0u) {
                        sws[r_loc] = (u32)blk_b[0] | ((u32)blk_b[1] << 8) | ((u32)blk_b[2] << 16) | ((u32)blk_b[3] << 24);
                    }
                }
            } else {
                sw[r_loc * 8u + swiz_u] = 0u;
                if (w_u32 == 0u) sws[r_loc] = 0x7f7f7f7fu;
            }
        }

        #pragma unroll
        for (u32 mi = 0u; mi < 2u; ++mi) {
            u32 m_loc = x_row0 + mi * 64u;
            u32 swiz_h = x_half4 ^ (m_loc & 4u);
            u32* dst_q = &sxq[x_term * (128u * 8u) + m_loc * 8u + swiz_h];
            if (m_loc < m_cnt) {
                const u32* src_q = (const u32*)(qx + (u64)(m_base + m_loc) * n_sgs + sg_idx);
                if (qx_aligned16) {
                    cp_async_16(dst_q, &src_q[x_q4 * 4u]);
                } else {
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {
                        cp_async_4(dst_q + j, &src_q[x_q4 * 4u + j]);
                    }
                }
                if (x_q4 == 0u) cp_async_4(&sxs[m_loc], &src_q[16u]);
            } else {
                *((uint4*)dst_q) = make_uint4(0u, 0u, 0u, 0u);
                if (x_q4 == 0u) sxs[m_loc] = 0x7f7f7f7fu;
            }
        }
        cp_async_commit();
    };

    issue_stage(0u, 0u);
    if (n_sgs > 1u) {
        issue_stage(1u, 1u);
    }

    u32 cur_s = 0u;
    u32 load_s = 2u;
    for (u32 sg = 0u; sg < n_sgs; ++sg) {
        if (sg + 2u < n_sgs) {
            issue_stage(load_s, sg + 2u);
            cp_async_wait_2();
        } else if (sg + 1u < n_sgs) {
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        u32* sw_c = smem_w_all + cur_s * (128u * 8u);
        u32* sxq_c = smem_xq_all + cur_s * (2u * 128u * 8u);
        u32* sws_c = smem_ws_all + cur_s * 128u;
        u32* sxs_c = smem_xs_all + cur_s * 128u;
        u32 sg_shift = (sg & 3u) * 8u;

        u32 a0[4], a1[4], a2[4], a3[4], sfa[4];
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            u32 r_tile = n_warp_base + nt * 16u;
            ldmatrix_x4(a0[nt], a1[nt], a2[nt], a3[nt], &sw_c[(r_tile + a_row) * 8u + a_swiz]);
            sfa[nt] = (sws_c[r_tile + sfa_off] >> sg_shift) & 0xffu;
        }

        u32 xs[4];
        #pragma unroll
        for (u32 mt = 0u; mt < 4u; ++mt) {
            xs[mt] = sxs_c[m_warp_base + mt * 8u + group];
        }

        #pragma unroll
        for (u32 term = 0u; term < 2u; ++term) {
            u32 b0[4], b1[4], sfb[4];
            u32* sxq_t = sxq_c + term * (128u * 8u);
            ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &sxq_t[(m_warp_base + b_row) * 8u + b_swiz]);
            ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &sxq_t[(m_warp_base + 16u + b_row) * 8u + b_swiz]);
            u32 t_shift = term * 8u;
            #pragma unroll
            for (u32 mt = 0u; mt < 4u; ++mt) {
                sfb[mt] = (xs[mt] >> t_shift) & 0xffu;
            }
            #pragma unroll
            for (u32 nt = 0u; nt < 4u; ++nt) {
                #pragma unroll
                for (u32 mt = 0u; mt < 4u; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                        : "+f"(acc[nt][mt][0]), "+f"(acc[nt][mt][1]), "+f"(acc[nt][mt][2]), "+f"(acc[nt][mt][3])
                        : "r"(a0[nt]), "r"(a1[nt]), "r"(a2[nt]), "r"(a3[nt]), "r"(b0[mt]), "r"(b1[mt]), "r"(sfa[nt]), "r"(sfb[mt])
                    );
                }
            }
        }

        __syncthreads();
        cur_s = (cur_s == 2u) ? 0u : (cur_s + 1u);
        load_s = (load_s == 2u) ? 0u : (load_s + 1u);
    }

    float* smem_out = (float*)smem_dyn;
    bool full_n = (n_base + 128u <= n);
    bool y_aligned16 = y_is_bf16
        ? ((((u64)y_raw & 7ull) == 0ull) && ((n & 3u) == 0u))
        : ((((u64)y_raw & 15ull) == 0ull) && ((n & 3u) == 0u));

    #pragma unroll
    for (u32 mt = 0u; mt < 4u; ++mt) {
        u32 sm_r0 = m_warp * 8u + tid * 2u;
        u32 sm_r1 = sm_r0 + 1u;
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            u32 c0 = n_warp_base + nt * 16u + group;
            u32 c1 = c0 + 8u;
            smem_out[sm_r0 * 132u + c0] = acc[nt][mt][0];
            smem_out[sm_r0 * 132u + c1] = acc[nt][mt][2];
            smem_out[sm_r1 * 132u + c0] = acc[nt][mt][1];
            smem_out[sm_r1 * 132u + c1] = acc[nt][mt][3];
        }
        __syncthreads();

        for (u32 e_idx = tid_blk; e_idx < 32u * 32u; e_idx += 256u) {
            u32 sr = e_idx >> 5;
            u32 col4 = (e_idx & 31u) * 4u;
            u32 mw_idx = sr >> 3;
            u32 mr_in_w = sr & 7u;
            u32 m_loc = mw_idx * 32u + mt * 8u + mr_in_w;
            if (m_loc < m_cnt) {
                u64 g_row = (u64)(m_base + m_loc) * n + n_base + col4;
                float v0 = smem_out[sr * 132u + col4];
                float v1 = smem_out[sr * 132u + col4 + 1u];
                float v2 = smem_out[sr * 132u + col4 + 2u];
                float v3 = smem_out[sr * 132u + col4 + 3u];
                if (full_n && y_aligned16) {
                    if (y_is_bf16) {
                        u32 b01 = ((u32)f32_to_bf16_dev(v0)) | (((u32)f32_to_bf16_dev(v1)) << 16);
                        u32 b23 = ((u32)f32_to_bf16_dev(v2)) | (((u32)f32_to_bf16_dev(v3)) << 16);
                        *((uint2*)(((u16*)y_raw) + g_row)) = make_uint2(b01, b23);
                    } else {
                        *((float4*)(((float*)y_raw) + g_row)) = make_float4(v0, v1, v2, v3);
                    }
                } else {
                    if (y_is_bf16) {
                        u16* yb = (u16*)y_raw;
                        if (n_base + col4 < n) yb[g_row] = f32_to_bf16_dev(v0);
                        if (n_base + col4 + 1u < n) yb[g_row + 1u] = f32_to_bf16_dev(v1);
                        if (n_base + col4 + 2u < n) yb[g_row + 2u] = f32_to_bf16_dev(v2);
                        if (n_base + col4 + 3u < n) yb[g_row + 3u] = f32_to_bf16_dev(v3);
                    } else {
                        float* yf = (float*)y_raw;
                        if (n_base + col4 < n) yf[g_row] = v0;
                        if (n_base + col4 + 1u < n) yf[g_row + 1u] = v1;
                        if (n_base + col4 + 2u < n) yf[g_row + 2u] = v2;
                        if (n_base + col4 + 3u < n) yf[g_row + 3u] = v3;
                    }
                }
            }
        }
        if (mt < 3u) __syncthreads();
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ void load_mxfp4_pair_aligned(
    const u8* w,
    u32 row,
    u32 max_rows,
    u32 blk0,
    u32 n_blocks,
    u32 group,
    u32 tid,
    u32& a_k0,
    u32& a_k1,
    u8& sa0,
    u8& sa1
) {
    u32 base_lane = group * 4u;
    bool valid = (row < max_rows) && (blk0 < n_blocks);
    bool aligned4 = (((u64)w & 3ull) == 0ull) && ((n_blocks & 3u) == 0u) && ((blk0 & 1u) == 0u) && (blk0 + 1u < n_blocks);
    if (aligned4) {
        u32 u0 = 0u;
        u32 u1 = 0u;
        u32 u2 = 0u;
        u32 off = 0u;
        if (valid) {
            u64 byte_pos = ((u64)row * n_blocks + blk0) * 17ull;
            off = (u32)(byte_pos & 3ull);
            const u32* wp = (const u32*)(w + (byte_pos & ~3ull));
            u0 = wp[tid];
            u1 = wp[4u + tid];
            u2 = (tid == 0u) ? wp[8u] : 0u;
        }

        u32 w0 = __shfl_sync(0xffffffffu, u0, base_lane);
        u32 w1 = __shfl_sync(0xffffffffu, u0, base_lane + 1u);
        u32 w2 = __shfl_sync(0xffffffffu, u0, base_lane + 2u);
        u32 w3 = __shfl_sync(0xffffffffu, u0, base_lane + 3u);
        u32 w4 = __shfl_sync(0xffffffffu, u1, base_lane);
        u32 w5 = __shfl_sync(0xffffffffu, u1, base_lane + 1u);
        u32 w6 = __shfl_sync(0xffffffffu, u1, base_lane + 2u);
        u32 w7 = __shfl_sync(0xffffffffu, u1, base_lane + 3u);
        u32 w8 = __shfl_sync(0xffffffffu, u2, base_lane);

        if (!valid) {
            a_k0 = 0u;
            a_k1 = 0u;
            sa0 = 0x7fu;
            sa1 = 0x7fu;
            return;
        }

        sa0 = (u8)((w0 >> (off * 8u)) & 0xffu);
        sa1 = (u8)((w4 >> ((off + 1u) * 8u)) & 0xffu);

        u32 sh0 = (off + 1u) * 8u;
        u32 r0_k0 = (tid & 1u) ? w2 : w0;
        u32 r1_k0 = (tid & 1u) ? w3 : w1;
        u32 r2_k0 = (tid & 1u) ? w4 : w2;
        u32 lo0 = __funnelshift_r(r0_k0, r1_k0, sh0);
        u32 hi0 = __funnelshift_r(r1_k0, r2_k0, sh0);
        if (tid >= 2u) {
            lo0 >>= 4;
            hi0 >>= 4;
        }
        a_k0 = pack_lo_nibbles_8(lo0, hi0);

        u32 lo1;
        u32 hi1;
        if (off == 0u) {
            u32 r0_k1 = (tid & 1u) ? w6 : w4;
            u32 r1_k1 = (tid & 1u) ? w7 : w5;
            u32 r2_k1 = (tid & 1u) ? w8 : w6;
            lo1 = __funnelshift_r(r0_k1, r1_k1, 16u);
            hi1 = __funnelshift_r(r1_k1, r2_k1, 16u);
        } else {
            lo1 = (tid & 1u) ? w7 : w5;
            hi1 = (tid & 1u) ? w8 : w6;
        }
        if (tid >= 2u) {
            lo1 >>= 4;
            hi1 >>= 4;
        }
        a_k1 = pack_lo_nibbles_8(lo1, hi1);
        return;
    }

    if (!valid) {
        a_k0 = 0u;
        a_k1 = 0u;
        sa0 = 0x7fu;
        sa1 = 0x7fu;
        return;
    }

    const u8* blk_a = w + ((u64)row * n_blocks + blk0) * 17ull;
    sa0 = blk_a[0];
    u32 shift = (tid >> 1) * 4u;
    u32 boff = 1u + ((tid & 1u) * 8u);
    u32 p0 = 0u;
    for (u32 i = 0u; i < 8u; ++i) {
        p0 |= (((u32)blk_a[boff + i] >> shift) & 0x0fu) << (i * 4u);
    }
    a_k0 = p0;

    if (blk0 + 1u < n_blocks) {
        const u8* blk_b = blk_a + 17ull;
        sa1 = blk_b[0];
        u32 p1 = 0u;
        for (u32 i = 0u; i < 8u; ++i) {
            p1 |= (((u32)blk_b[boff + i] >> shift) & 0x0fu) << (i * 4u);
        }
        a_k1 = p1;
    } else {
        sa1 = 0x7fu;
        a_k1 = 0u;
    }
}

extern "C" __global__ void mxfp4_moe_grouped_gemv(
    const float* x,
    const u64* expert_table,
    const u32* task_expert_ids,
    const u32* task_token_ids,
    const float* task_weights,
    float* y,
    u64 blob_offset_bytes,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 task_idx = blockIdx.y;
    u32 n_base = blockIdx.x * 32u;
    if (task_idx >= num_tasks || n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 eid = task_expert_ids[task_idx];
    u64 base_ptr = (eid < num_experts) ? expert_table[eid] : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing && threadIdx.x < 32u && n_base + threadIdx.x < n) {
            y[(u64)task_idx * n + n_base + threadIdx.x] = 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const u8* w = (const u8*)(base_ptr + blob_offset_bytes);
    u32 tok_id = task_token_ids ? task_token_ids[task_idx] : task_idx;
    float weight = task_weights ? task_weights[task_idx] : 1.0f;
    const float* x_row = x + (u64)tok_id * k;

    u32 num_warps = blockDim.x >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32 n_blocks = k >> 5;

    float c0a = 0.0f, c1a = 0.0f, c2a = 0.0f, c3a = 0.0f;
    float c0b = 0.0f, c1b = 0.0f, c2b = 0.0f, c3b = 0.0f;

    u32 row0a = n_base + group;
    u32 row1a = n_base + group + 8u;
    u32 row0b = n_base + 16u + group;
    u32 row1b = n_base + 24u + group;
    bool do_b = (n_base + 16u < n);

    for (u32 blk0 = warp_id * 2u; blk0 < n_blocks; blk0 += num_warps * 2u) {
        u32 blk1 = blk0 + 1u;
        bool has1 = (blk1 < n_blocks);

        u32 a0, a1, a2, a3;
        u8 sa0_0, sa1_0, sa0_1, sa1_1;
        load_mxfp4_pair_aligned(w, row0a, n, blk0, n_blocks, group, tid, a0, a2, sa0_0, sa1_0);
        load_mxfp4_pair_aligned(w, row1a, n, blk0, n_blocks, group, tid, a1, a3, sa0_1, sa1_1);
        u32 sfa_a = (tid == 1u)
            ? ((u32)sa0_1 | ((u32)sa1_1 << 8))
            : ((u32)sa0_0 | ((u32)sa1_0 << 8));

        u32 a0b = 0u, a1b = 0u, a2b = 0u, a3b = 0u;
        u32 sfa_b = 0x7f7fu;
        if (do_b) {
            u8 sb0_0, sb1_0, sb0_1, sb1_1;
            load_mxfp4_pair_aligned(w, row0b, n, blk0, n_blocks, group, tid, a0b, a2b, sb0_0, sb1_0);
            load_mxfp4_pair_aligned(w, row1b, n, blk0, n_blocks, group, tid, a1b, a3b, sb0_1, sb1_1);
            sfa_b = (tid == 1u)
                ? ((u32)sb0_1 | ((u32)sb1_1 << 8))
                : ((u32)sb0_0 | ((u32)sb1_0 << 8));
        }

        u32 b0 = 0u, b1 = 0u;
        u8 sb0 = 0x7fu, sb1 = 0x7fu;
        float r0 = x_row[blk0 * 32u + lane];
        float r1 = has1 ? x_row[blk1 * 32u + lane] : 0.0f;
        #pragma unroll
        for (u32 term = 0u; term < 3u; ++term) {
            float amax0 = warp_reduce_max(fabsf(r0));
            u8 e0 = amax_to_e8m0(amax0);
            float sc0 = (e0 > 0u) ? e8m0_to_f32_dev(e0) : 1.0f;
            float inv0 = (e0 > 0u) ? (1.0f / sc0) : 0.0f;
            float dq0 = 0.0f;
            u32 nib0 = (e0 > 0u) ? quantize_e2m1(r0, inv0, dq0) : 0u;
            r0 -= dq0 * sc0;

            u32 p0 = nib0 << ((lane & 7u) * 4u);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 1);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 2);
            p0 |= __shfl_xor_sync(0xffffffffu, p0, 4);
            u32 p0_t = __shfl_sync(0xffffffffu, p0, tid * 8u);

            float amax1 = warp_reduce_max(fabsf(r1));
            u8 e1 = amax_to_e8m0(amax1);
            float sc1 = (e1 > 0u) ? e8m0_to_f32_dev(e1) : 1.0f;
            float inv1 = (e1 > 0u) ? (1.0f / sc1) : 0.0f;
            float dq1 = 0.0f;
            u32 nib1 = (e1 > 0u) ? quantize_e2m1(r1, inv1, dq1) : 0u;
            r1 -= dq1 * sc1;

            u32 p1 = nib1 << ((lane & 7u) * 4u);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 1);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 2);
            p1 |= __shfl_xor_sync(0xffffffffu, p1, 4);
            u32 p1_t = __shfl_sync(0xffffffffu, p1, tid * 8u);

            if (group == term) {
                b0 = p0_t;
                b1 = p1_t;
                sb0 = (e0 > 0u) ? e0 : 0x7fu;
                sb1 = (e1 > 0u) ? e1 : 0x7fu;
            }
        }
        u32 sfb = (u32)sb0 | ((u32)sb1 << 8);

        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
            : "+f"(c0a), "+f"(c1a), "+f"(c2a), "+f"(c3a)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa_a), "r"(sfb)
        );
        if (do_b) {
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                : "+f"(c0b), "+f"(c1b), "+f"(c2b), "+f"(c3b)
                : "r"(a0b), "r"(a1b), "r"(a2b), "r"(a3b), "r"(b0), "r"(b1), "r"(sfa_b), "r"(sfb)
            );
        }
    }

    __shared__ float smem_c[8][32][4];
    u32 col0 = tid * 2u;
    u32 col1 = tid * 2u + 1u;
    if (col0 < 3u) {
        smem_c[warp_id][group][col0] = c0a;
        smem_c[warp_id][group + 8u][col0] = c2a;
        smem_c[warp_id][16u + group][col0] = c0b;
        smem_c[warp_id][24u + group][col0] = c2b;
    }
    if (col1 < 3u) {
        smem_c[warp_id][group][col1] = c1a;
        smem_c[warp_id][group + 8u][col1] = c3a;
        smem_c[warp_id][16u + group][col1] = c1b;
        smem_c[warp_id][24u + group][col1] = c3b;
    }
    __syncthreads();

    if (threadIdx.x < 32u) {
        u32 r = threadIdx.x;
        if (n_base + r < n) {
            float sum = 0.0f;
            for (u32 w_idx = 0u; w_idx < num_warps; ++w_idx) {
                sum += smem_c[w_idx][r][0] + smem_c[w_idx][r][1] + smem_c[w_idx][r][2];
            }
            if (relu2_clamp > 0.0f) sum = relu2_clamped_f(sum, relu2_clamp);
            y[(u64)task_idx * n + n_base + r] = sum * weight;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp4_moe_grouped_gemv_prequant(
    const MxFp4QuantBlock3* qx,
    const u64* expert_table,
    const u32* task_expert_ids,
    const u32* task_token_ids,
    const float* task_weights,
    float* y,
    u64 blob_offset_bytes,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 task_idx = blockIdx.y;
    u32 n_base = blockIdx.x * 16u;
    if (task_idx >= num_tasks || n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 eid = task_expert_ids[task_idx];
    u64 base_ptr = (eid < num_experts) ? expert_table[eid] : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing && threadIdx.x < 16u && n_base + threadIdx.x < n) {
            y[(u64)task_idx * n + n_base + threadIdx.x] = 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const u8* w = (const u8*)(base_ptr + blob_offset_bytes);
    u32 tok_id = task_token_ids ? task_token_ids[task_idx] : task_idx;
    float weight = task_weights ? task_weights[task_idx] : 1.0f;
    u32 n_blocks = k >> 5;
    const MxFp4QuantBlock3* qx_row = qx + (u64)tok_id * n_blocks;

    u32 num_warps = blockDim.x >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32 row0 = n_base + group;
    u32 row1 = n_base + group + 8u;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (u32 blk0 = warp_id * 2u; blk0 < n_blocks; blk0 += num_warps * 2u) {
        u32 blk1 = blk0 + 1u;
        bool has1 = (blk1 < n_blocks);

        u32 a0, a1, a2, a3;
        u8 sa0_0, sa1_0, sa0_1, sa1_1;
        load_mxfp4_pair_aligned(w, row0, n, blk0, n_blocks, group, tid, a0, a2, sa0_0, sa1_0);
        load_mxfp4_pair_aligned(w, row1, n, blk0, n_blocks, group, tid, a1, a3, sa0_1, sa1_1);
        u32 sfa = (tid == 1u)
            ? ((u32)sa0_1 | ((u32)sa1_1 << 8))
            : ((u32)sa0_0 | ((u32)sa1_0 << 8));

        u32 b0 = 0u, b1 = 0u;
        u8 sb0 = 0x7fu, sb1 = 0x7fu;
        if (group < 3u) {
            b0 = qx_row[blk0].q[group][tid];
            sb0 = qx_row[blk0].s[group];
            if (has1) {
                b1 = qx_row[blk1].q[group][tid];
                sb1 = qx_row[blk1].s[group];
            }
        }
        u32 sfb = (u32)sb0 | ((u32)sb1 << 8);

        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );
    }

    __shared__ float smem_c[8][16][4];
    u32 col0 = tid * 2u;
    u32 col1 = tid * 2u + 1u;
    if (col0 < 3u) {
        smem_c[warp_id][group][col0] = c0;
        smem_c[warp_id][group + 8u][col0] = c2;
    }
    if (col1 < 3u) {
        smem_c[warp_id][group][col1] = c1;
        smem_c[warp_id][group + 8u][col1] = c3;
    }
    __syncthreads();

    if (threadIdx.x < 16u) {
        u32 r = threadIdx.x;
        if (n_base + r < n) {
            float sum = 0.0f;
            for (u32 w_idx = 0u; w_idx < num_warps; ++w_idx) {
                sum += smem_c[w_idx][r][0] + smem_c[w_idx][r][1] + smem_c[w_idx][r][2];
            }
            if (relu2_clamp > 0.0f) sum = relu2_clamped_f(sum, relu2_clamp);
            y[(u64)task_idx * n + n_base + r] = sum * weight;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp4_moe_small_grouped_gemv_prequant(
    const MxFp4QuantBlock3* qx,
    const u64* expert_table,
    const u32* task_expert_ids,
    const u32* task_token_ids,
    const float* task_weights,
    const u32* group_expert_ids,
    const u32* group_offsets,
    const u32* sorted_task_ids,
    float* y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 g = blockIdx.y;
    u32 n_base = blockIdx.x * 16u;
    if (g >= num_groups || n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 start = group_offsets ? group_offsets[g] : g;
    u32 end = group_offsets ? group_offsets[g + 1u] : (g + 1u);
    u32 m_cnt = end - start;
    if (m_cnt == 0u) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 eid = group_expert_ids ? group_expert_ids[g] : task_expert_ids[g];
    u64 base_ptr = (eid < num_experts) ? expert_table[eid] : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing && threadIdx.x < 16u && n_base + threadIdx.x < n) {
            for (u32 mi = 0u; mi < m_cnt; ++mi) {
                u32 t_idx = sorted_task_ids ? sorted_task_ids[start + mi] : (start + mi);
                if (t_idx < num_tasks) {
                    y[(u64)t_idx * n + n_base + threadIdx.x] = 0.0f;
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const u8* w = (const u8*)(base_ptr + blob_offset_bytes);
    u32 n_blocks = k >> 5;
    u32 num_warps = blockDim.x >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32 row0 = n_base + group;
    u32 row1 = n_base + group + 8u;

    __shared__ float smem_c[8][16][8];

    for (u32 mi_base = 0u; mi_base < m_cnt; mi_base += 4u) {
        u32 cur_m = m_cnt - mi_base;
        if (cur_m > 4u) cur_m = 4u;
        u32 t_idx[4];
        u32 tok_id[4];
        float w_tok[4];
        #pragma unroll
        for (u32 j = 0u; j < 4u; ++j) {
            if (j < cur_m) {
                u32 ti = sorted_task_ids ? sorted_task_ids[start + mi_base + j] : (start + mi_base + j);
                t_idx[j] = ti;
                tok_id[j] = task_token_ids ? task_token_ids[ti] : ti;
                w_tok[j] = task_weights ? task_weights[ti] : 1.0f;
            } else {
                t_idx[j] = 0u;
                tok_id[j] = 0u;
                w_tok[j] = 0.0f;
            }
        }

        float c0a = 0.0f, c1a = 0.0f, c2a = 0.0f, c3a = 0.0f;
        float c0b = 0.0f, c1b = 0.0f, c2b = 0.0f, c3b = 0.0f;
        bool has_b = (cur_m > 2u);

        for (u32 blk0 = warp_id * 2u; blk0 < n_blocks; blk0 += num_warps * 2u) {
            u32 blk1 = blk0 + 1u;
            bool has1 = (blk1 < n_blocks);

            u32 a0, a1, a2, a3;
            u8 sa0_0, sa1_0, sa0_1, sa1_1;
            load_mxfp4_pair_aligned(w, row0, n, blk0, n_blocks, group, tid, a0, a2, sa0_0, sa1_0);
            load_mxfp4_pair_aligned(w, row1, n, blk0, n_blocks, group, tid, a1, a3, sa0_1, sa1_1);
            u32 sfa = (tid == 1u)
                ? ((u32)sa0_1 | ((u32)sa1_1 << 8))
                : ((u32)sa0_0 | ((u32)sa1_0 << 8));

            u32 b0 = 0u, b1 = 0u;
            u8 sb0 = 0x7fu, sb1 = 0x7fu;
            if (group < 3u) {
                const MxFp4QuantBlock3* qr = qx + (u64)tok_id[0] * n_blocks;
                b0 = qr[blk0].q[group][tid];
                sb0 = qr[blk0].s[group];
                if (has1) {
                    b1 = qr[blk1].q[group][tid];
                    sb1 = qr[blk1].s[group];
                }
            } else if (group < 6u && cur_m >= 2u) {
                u32 term = group - 3u;
                const MxFp4QuantBlock3* qr = qx + (u64)tok_id[1] * n_blocks;
                b0 = qr[blk0].q[term][tid];
                sb0 = qr[blk0].s[term];
                if (has1) {
                    b1 = qr[blk1].q[term][tid];
                    sb1 = qr[blk1].s[term];
                }
            }
            u32 sfb = (u32)sb0 | ((u32)sb1 << 8);
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                : "+f"(c0a), "+f"(c1a), "+f"(c2a), "+f"(c3a)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );

            if (has_b) {
                u32 b0b = 0u, b1b = 0u;
                u8 sb0b = 0x7fu, sb1b = 0x7fu;
                if (group < 3u) {
                    const MxFp4QuantBlock3* qr = qx + (u64)tok_id[2] * n_blocks;
                    b0b = qr[blk0].q[group][tid];
                    sb0b = qr[blk0].s[group];
                    if (has1) {
                        b1b = qr[blk1].q[group][tid];
                        sb1b = qr[blk1].s[group];
                    }
                } else if (group < 6u && cur_m >= 4u) {
                    u32 term = group - 3u;
                    const MxFp4QuantBlock3* qr = qx + (u64)tok_id[3] * n_blocks;
                    b0b = qr[blk0].q[term][tid];
                    sb0b = qr[blk0].s[term];
                    if (has1) {
                        b1b = qr[blk1].q[term][tid];
                        sb1b = qr[blk1].s[term];
                    }
                }
                u32 sfbb = (u32)sb0b | ((u32)sb1b << 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                    : "+f"(c0b), "+f"(c1b), "+f"(c2b), "+f"(c3b)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0b), "r"(b1b), "r"(sfa), "r"(sfbb)
                );
            }
        }

        u32 col0 = tid * 2u;
        u32 col1 = tid * 2u + 1u;
        smem_c[warp_id][group][col0] = c0a;
        smem_c[warp_id][group][col1] = c1a;
        smem_c[warp_id][group + 8u][col0] = c2a;
        smem_c[warp_id][group + 8u][col1] = c3a;
        __syncthreads();

        if (threadIdx.x < 32u) {
            u32 r = threadIdx.x & 15u;
            u32 j = threadIdx.x >> 4;
            if (j < cur_m && n_base + r < n) {
                u32 cb = j * 3u;
                float sum = 0.0f;
                for (u32 w_idx = 0u; w_idx < num_warps; ++w_idx) {
                    sum += smem_c[w_idx][r][cb] + smem_c[w_idx][r][cb + 1u] + smem_c[w_idx][r][cb + 2u];
                }
                if (relu2_clamp > 0.0f) sum = relu2_clamped_f(sum, relu2_clamp);
                y[(u64)t_idx[j] * n + n_base + r] = sum * w_tok[j];
            }
        }

        if (has_b) {
            __syncthreads();
            smem_c[warp_id][group][col0] = c0b;
            smem_c[warp_id][group][col1] = c1b;
            smem_c[warp_id][group + 8u][col0] = c2b;
            smem_c[warp_id][group + 8u][col1] = c3b;
            __syncthreads();

            if (threadIdx.x < 32u) {
                u32 r = threadIdx.x & 15u;
                u32 j = 2u + (threadIdx.x >> 4);
                if (j < cur_m && n_base + r < n) {
                    u32 cb = (j - 2u) * 3u;
                    float sum = 0.0f;
                    for (u32 w_idx = 0u; w_idx < num_warps; ++w_idx) {
                        sum += smem_c[w_idx][r][cb] + smem_c[w_idx][r][cb + 1u] + smem_c[w_idx][r][cb + 2u];
                    }
                    if (relu2_clamp > 0.0f) sum = relu2_clamped_f(sum, relu2_clamp);
                    y[(u64)t_idx[j] * n + n_base + r] = sum * w_tok[j];
                }
            }
        }
        if (mi_base + 4u < m_cnt) {
            __syncthreads();
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ u32 load_u32_smem_mxf4(const u8* base, u32 byte_off) {
    u32 widx = byte_off >> 2;
    u32 sh = (byte_off & 3u) << 3;
    const u32* wp = (const u32*)base;
    u32 lo = wp[widx];
    if (sh == 0u) return lo;
    u32 hi = wp[widx + 1u];
    return __funnelshift_r(lo, hi, sh);
}

__device__ __forceinline__ void load_mxfp4_pair_smem(
    const u8* my_w,
    u32 local_row,
    u32 row_bytes,
    u32 blk0,
    u32 tid,
    u32& a_k0,
    u32& a_k1,
    u8& sa0,
    u8& sa1
) {
    u32 off0 = local_row * row_bytes + blk0 * 17u;
    u32 off1 = off0 + 17u;
    sa0 = my_w[off0];
    sa1 = my_w[off1];
    u32 boff = 1u + ((tid & 1u) * 8u);
    u32 lo0 = load_u32_smem_mxf4(my_w, off0 + boff);
    u32 hi0 = load_u32_smem_mxf4(my_w, off0 + boff + 4u);
    u32 lo1 = load_u32_smem_mxf4(my_w, off1 + boff);
    u32 hi1 = load_u32_smem_mxf4(my_w, off1 + boff + 4u);
    if (tid >= 2u) {
        lo0 >>= 4;
        hi0 >>= 4;
        lo1 >>= 4;
        hi1 >>= 4;
    }
    a_k0 = pack_lo_nibbles_8(lo0, hi0);
    a_k1 = pack_lo_nibbles_8(lo1, hi1);
}

extern "C" __global__ void mxfp4_moe_small_grouped_gemv_warp_prequant(
    const MxFp4QuantBlock3* qx,
    const u64* expert_table,
    const u32* task_expert_ids,
    const u32* task_token_ids,
    const float* task_weights,
    const u32* group_expert_ids,
    const u32* group_offsets,
    const u32* sorted_task_ids,
    float* y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 g = blockIdx.y;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 warp_n_base = blockIdx.x * 64u + warp_id * 16u;
    if (g >= num_groups || blockIdx.x * 64u >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 start = group_offsets ? group_offsets[g] : g;
    u32 end = group_offsets ? group_offsets[g + 1u] : (g + 1u);
    u32 m_cnt = end - start;
    if (m_cnt == 0u) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 eid = group_expert_ids ? group_expert_ids[g] : task_expert_ids[g];
    u64 base_ptr = (eid < num_experts) ? expert_table[eid] : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing && lane < 16u && warp_n_base + lane < n) {
            for (u32 mi = 0u; mi < m_cnt; ++mi) {
                u32 t_idx = sorted_task_ids ? sorted_task_ids[start + mi] : (start + mi);
                if (t_idx < num_tasks) {
                    y[(u64)t_idx * n + warp_n_base + lane] = 0.0f;
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    if (warp_n_base < n) {
        const u8* w = (const u8*)(base_ptr + blob_offset_bytes);
        u32 n_blocks = k >> 5;
        u32 row_bytes = n_blocks * 17u;
        u32 group = lane >> 2;
        u32 tid = lane & 3u;
        u32 bl = group * 4u;
        u32 row0 = warp_n_base + group;
        u32 row1 = warp_n_base + group + 8u;
        bool use_smem = ((n_blocks & 7u) == 0u)
            && (warp_n_base + 16u <= n)
            && ((((u64)w) & 7ull) == 0ull);
        extern __shared__ __align__(16) u8 smem_mxf4[];
        u8* my_w = smem_mxf4 + warp_id * (16u * 136u + 16u);

        for (u32 mi_base = 0u; mi_base < m_cnt; mi_base += 4u) {
            u32 cur_m = m_cnt - mi_base;
            if (cur_m > 4u) cur_m = 4u;
            u32 t_idx[4];
            u32 tok_id[4];
            float w_tok[4];
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                if (j < cur_m) {
                    u32 ti = sorted_task_ids ? sorted_task_ids[start + mi_base + j] : (start + mi_base + j);
                    t_idx[j] = ti;
                    tok_id[j] = task_token_ids ? task_token_ids[ti] : ti;
                    w_tok[j] = task_weights ? task_weights[ti] : 1.0f;
                } else {
                    t_idx[j] = 0u;
                    tok_id[j] = 0u;
                    w_tok[j] = 0.0f;
                }
            }

            float c0a = 0.0f, c1a = 0.0f, c2a = 0.0f, c3a = 0.0f;
            float c0b = 0.0f, c1b = 0.0f, c2b = 0.0f, c3b = 0.0f;
            bool has_b = (cur_m > 2u);

            for (u32 blk0 = 0u; blk0 < n_blocks; blk0 += 2u) {
                u32 blk1 = blk0 + 1u;
                bool has1 = (blk1 < n_blocks);

                if (use_smem && ((blk0 & 7u) == 0u)) {
                    const u8* w_base = w + (u64)warp_n_base * row_bytes + (u64)blk0 * 17ull;
                    #pragma unroll
                    for (u32 iter = 0u; iter < 4u; ++iter) {
                        u32 r = iter * 4u + (lane >> 3);
                        u32 c = lane & 7u;
                        const u8* rp = w_base + (u64)r * row_bytes;
                        u32 lead = (u32)((u64)rp & 15ull);
                        uint4 v;
                        asm volatile(
                            "ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                            : "l"(rp + lead + (u64)c * 16ull)
                        );
                        u32 dst_off = r * 136u + lead + c * 16u;
                        *(uint2*)(my_w + dst_off) = make_uint2(v.x, v.y);
                        *(uint2*)(my_w + dst_off + 8u) = make_uint2(v.z, v.w);
                    }
                    if (lane < 16u) {
                        u32 r = lane;
                        const u8* rp = w_base + (u64)r * row_bytes;
                        u32 lead = (u32)((u64)rp & 15ull);
                        u32 tail_off = (lead == 0u) ? 128u : 0u;
                        uint2 v;
                        asm volatile(
                            "ld.global.nc.v2.u32 {%0,%1}, [%2];\n"
                            : "=r"(v.x), "=r"(v.y)
                            : "l"(rp + tail_off)
                        );
                        *(uint2*)(my_w + r * 136u + tail_off) = v;
                    }
                    if (lane == 0u) {
                        ((uint4*)my_w)[136u] = make_uint4(0u, 0u, 0u, 0u);
                    }
                    __syncwarp();
                }

                u32 a0, a1, a2, a3;
                u8 sa0_0, sa1_0, sa0_1, sa1_1;
                if (use_smem) {
                    u32 b_loc = blk0 & 7u;
                    load_mxfp4_pair_smem(my_w, group, 136u, b_loc, tid, a0, a2, sa0_0, sa1_0);
                    load_mxfp4_pair_smem(my_w, group + 8u, 136u, b_loc, tid, a1, a3, sa0_1, sa1_1);
                } else {
                    load_mxfp4_pair_aligned(w, row0, n, blk0, n_blocks, group, tid, a0, a2, sa0_0, sa1_0);
                    load_mxfp4_pair_aligned(w, row1, n, blk0, n_blocks, group, tid, a1, a3, sa0_1, sa1_1);
                }
                u32 sfa = (tid == 1u)
                    ? ((u32)sa0_1 | ((u32)sa1_1 << 8))
                    : ((u32)sa0_0 | ((u32)sa1_0 << 8));

                u32 b0 = 0u, b1 = 0u;
                u8 sb0 = 0x7fu, sb1 = 0x7fu;
                if (group < 3u) {
                    const MxFp4QuantBlock3* qr = qx + (u64)tok_id[0] * n_blocks;
                    b0 = qr[blk0].q[group][tid];
                    sb0 = qr[blk0].s[group];
                    if (has1) {
                        b1 = qr[blk1].q[group][tid];
                        sb1 = qr[blk1].s[group];
                    }
                } else if (group < 6u && cur_m >= 2u) {
                    u32 term = group - 3u;
                    const MxFp4QuantBlock3* qr = qx + (u64)tok_id[1] * n_blocks;
                    b0 = qr[blk0].q[term][tid];
                    sb0 = qr[blk0].s[term];
                    if (has1) {
                        b1 = qr[blk1].q[term][tid];
                        sb1 = qr[blk1].s[term];
                    }
                }
                u32 sfb = (u32)sb0 | ((u32)sb1 << 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                    : "+f"(c0a), "+f"(c1a), "+f"(c2a), "+f"(c3a)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
                );

                if (has_b) {
                    u32 b0b = 0u, b1b = 0u;
                    u8 sb0b = 0x7fu, sb1b = 0x7fu;
                    if (group < 3u) {
                        const MxFp4QuantBlock3* qr = qx + (u64)tok_id[2] * n_blocks;
                        b0b = qr[blk0].q[group][tid];
                        sb0b = qr[blk0].s[group];
                        if (has1) {
                            b1b = qr[blk1].q[group][tid];
                            sb1b = qr[blk1].s[group];
                        }
                    } else if (group < 6u && cur_m >= 4u) {
                        u32 term = group - 3u;
                        const MxFp4QuantBlock3* qr = qx + (u64)tok_id[3] * n_blocks;
                        b0b = qr[blk0].q[term][tid];
                        sb0b = qr[blk0].s[term];
                        if (has1) {
                            b1b = qr[blk1].q[term][tid];
                            sb1b = qr[blk1].s[term];
                        }
                    }
                    u32 sfbb = (u32)sb0b | ((u32)sb1b << 8);
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                        : "+f"(c0b), "+f"(c1b), "+f"(c2b), "+f"(c3b)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0b), "r"(b1b), "r"(sfa), "r"(sfbb)
                    );
                }
            }

            float s01a = c0a + c1a;
            float s23a = c2a + c3a;
            float r0_t0 = __shfl_sync(0xffffffffu, s01a, bl) + __shfl_sync(0xffffffffu, c0a, bl + 1u);
            float r1_t0 = __shfl_sync(0xffffffffu, s23a, bl) + __shfl_sync(0xffffffffu, c2a, bl + 1u);
            float r0_t1 = __shfl_sync(0xffffffffu, c1a, bl + 1u) + __shfl_sync(0xffffffffu, s01a, bl + 2u);
            float r1_t1 = __shfl_sync(0xffffffffu, c3a, bl + 1u) + __shfl_sync(0xffffffffu, s23a, bl + 2u);

            if (tid == 0u) {
                if (row0 < n) {
                    float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(r0_t0, relu2_clamp) : r0_t0;
                    y[(u64)t_idx[0] * n + row0] = v * w_tok[0];
                }
                if (row1 < n) {
                    float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(r1_t0, relu2_clamp) : r1_t0;
                    y[(u64)t_idx[0] * n + row1] = v * w_tok[0];
                }
            } else if (tid == 1u && cur_m >= 2u) {
                if (row0 < n) {
                    float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(r0_t1, relu2_clamp) : r0_t1;
                    y[(u64)t_idx[1] * n + row0] = v * w_tok[1];
                }
                if (row1 < n) {
                    float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(r1_t1, relu2_clamp) : r1_t1;
                    y[(u64)t_idx[1] * n + row1] = v * w_tok[1];
                }
            }

            if (has_b) {
                float s01b = c0b + c1b;
                float s23b = c2b + c3b;
                float r0_t2 = __shfl_sync(0xffffffffu, s01b, bl) + __shfl_sync(0xffffffffu, c0b, bl + 1u);
                float r1_t2 = __shfl_sync(0xffffffffu, s23b, bl) + __shfl_sync(0xffffffffu, c2b, bl + 1u);
                float r0_t3 = __shfl_sync(0xffffffffu, c1b, bl + 1u) + __shfl_sync(0xffffffffu, s01b, bl + 2u);
                float r1_t3 = __shfl_sync(0xffffffffu, c3b, bl + 1u) + __shfl_sync(0xffffffffu, s23b, bl + 2u);
                if (tid == 2u) {
                    if (row0 < n) {
                        float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(r0_t2, relu2_clamp) : r0_t2;
                        y[(u64)t_idx[2] * n + row0] = v * w_tok[2];
                    }
                    if (row1 < n) {
                        float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(r1_t2, relu2_clamp) : r1_t2;
                        y[(u64)t_idx[2] * n + row1] = v * w_tok[2];
                    }
                } else if (tid == 3u && cur_m >= 4u) {
                    if (row0 < n) {
                        float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(r0_t3, relu2_clamp) : r0_t3;
                        y[(u64)t_idx[3] * n + row0] = v * w_tok[3];
                    }
                    if (row1 < n) {
                        float v = (relu2_clamp > 0.0f) ? relu2_clamped_f(r1_t3, relu2_clamp) : r1_t3;
                        y[(u64)t_idx[3] * n + row1] = v * w_tok[3];
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp4_moe_prefill_grouped_gemm(
    const float* x,
    const u64* expert_table,
    const u32* task_expert_ids,
    const u32* task_token_ids,
    const float* task_weights,
    const u32* group_expert_ids,
    const u32* group_offsets,
    const u32* sorted_task_ids,
    float* y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 n_base = blockIdx.x * 128u;
    u32 g = blockIdx.y;
    u32 m_tile = blockIdx.z;
    if (n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 start;
    u32 end;
    u32 eid;
    if (group_offsets && group_expert_ids) {
        if (g >= num_groups) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = group_offsets[g];
        end = group_offsets[g + 1u];
        eid = group_expert_ids[g];
    } else {
        if (g >= num_tasks || m_tile > 0u) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = g;
        end = g + 1u;
        eid = task_expert_ids[g];
    }

    u32 tile_start = start + m_tile * 32u;
    if (tile_start >= end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m_cnt = end - tile_start;
    if (m_cnt > 32u) m_cnt = 32u;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u64 base_ptr = (eid < num_experts) ? expert_table[eid] : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing) {
            for (u32 mi = warp_id; mi < m_cnt; mi += 4u) {
                u32 t_idx = sorted_task_ids ? sorted_task_ids[tile_start + mi] : (tile_start + mi);
                for (u32 r = lane; r < 128u; r += 32u) {
                    if (n_base + r < n) {
                        y[(u64)t_idx * n + n_base + r] = 0.0f;
                    }
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const u8* w = (const u8*)(base_ptr + blob_offset_bytes);
    u32 n_blocks = k >> 5;

    __shared__ u32 smem_tids[32];
    __shared__ u32 smem_toks[32];
    __shared__ u32 smem_xq[32][100];
    __shared__ u32 smem_xs[32][8];

    if (threadIdx.x < m_cnt) {
        u32 t_idx = sorted_task_ids ? sorted_task_ids[tile_start + threadIdx.x] : (tile_start + threadIdx.x);
        smem_tids[threadIdx.x] = t_idx;
        smem_toks[threadIdx.x] = task_token_ids ? task_token_ids[t_idx] : t_idx;
    }
    __syncthreads();

    float acc0[4][4];
    float acc1[4][4];
    #pragma unroll
    for (u32 mt = 0u; mt < 4u; ++mt) {
        acc0[mt][0] = 0.0f; acc0[mt][1] = 0.0f; acc0[mt][2] = 0.0f; acc0[mt][3] = 0.0f;
        acc1[mt][0] = 0.0f; acc1[mt][1] = 0.0f; acc1[mt][2] = 0.0f; acc1[mt][3] = 0.0f;
    }

    u32 m_tiles = (m_cnt + 7u) >> 3;
    u32 row0a = n_base + warp_id * 32u + group;
    u32 row1a = row0a + 8u;
    u32 row0b = row0a + 16u;
    u32 row1b = row0a + 24u;
    bool do_b = (n_base + warp_id * 32u + 16u < n);

    for (u32 blk_base = 0u; blk_base < n_blocks; blk_base += 8u) {
        u32 tile_blks = n_blocks - blk_base;
        if (tile_blks > 8u) tile_blks = 8u;

        u32 total_tb = m_cnt * tile_blks;
        for (u32 tb = warp_id; tb < total_tb; tb += 4u) {
            u32 m_loc = tb / tile_blks;
            u32 bk = tb % tile_blks;
            u32 tok = smem_toks[m_loc];
            float r = x[(u64)tok * k + (u64)(blk_base + bk) * 32ull + lane];
            u32 s_pack = 0x7f7f7f7fu;
            #pragma unroll
            for (u32 term = 0u; term < 3u; ++term) {
                float amax = warp_reduce_max(fabsf(r));
                u8 e = amax_to_e8m0(amax);
                float sc = (e > 0u) ? e8m0_to_f32_dev(e) : 1.0f;
                float inv = (e > 0u) ? (1.0f / sc) : 0.0f;
                float dq = 0.0f;
                u32 nib = (e > 0u) ? quantize_e2m1(r, inv, dq) : 0u;
                r -= dq * sc;

                u32 p = nib << ((lane & 7u) * 4u);
                p |= __shfl_xor_sync(0xffffffffu, p, 1);
                p |= __shfl_xor_sync(0xffffffffu, p, 2);
                p |= __shfl_xor_sync(0xffffffffu, p, 4);
                if ((lane & 7u) == 0u) {
                    smem_xq[m_loc][bk * 12u + term * 4u + (lane >> 3)] = p;
                }
                if (lane == 0u) {
                    u32 eb = (e > 0u) ? (u32)e : 0x7fu;
                    s_pack = (s_pack & ~(0xffu << (term * 8u))) | (eb << (term * 8u));
                }
            }
            if (lane == 0u) {
                smem_xs[m_loc][bk] = s_pack;
            }
        }
        __syncthreads();

        for (u32 bk = 0u; bk < tile_blks; bk += 2u) {
            bool has1 = (bk + 1u < tile_blks);
            u32 blk0 = blk_base + bk;
            u32 a0, a1, a2, a3;
            u8 sa0_0, sa1_0, sa0_1, sa1_1;
            load_mxfp4_pair_aligned(w, row0a, n, blk0, n_blocks, group, tid, a0, a2, sa0_0, sa1_0);
            load_mxfp4_pair_aligned(w, row1a, n, blk0, n_blocks, group, tid, a1, a3, sa0_1, sa1_1);
            u32 sfa_a = (tid == 1u)
                ? ((u32)sa0_1 | ((u32)sa1_1 << 8))
                : ((u32)sa0_0 | ((u32)sa1_0 << 8));

            u32 a0b = 0u, a1b = 0u, a2b = 0u, a3b = 0u;
            u32 sfa_b = 0x7f7fu;
            if (do_b) {
                u8 sb0_0, sb1_0, sb0_1, sb1_1;
                load_mxfp4_pair_aligned(w, row0b, n, blk0, n_blocks, group, tid, a0b, a2b, sb0_0, sb1_0);
                load_mxfp4_pair_aligned(w, row1b, n, blk0, n_blocks, group, tid, a1b, a3b, sb0_1, sb1_1);
                sfa_b = (tid == 1u)
                    ? ((u32)sb0_1 | ((u32)sb1_1 << 8))
                    : ((u32)sb0_0 | ((u32)sb1_0 << 8));
            }

            #pragma unroll
            for (u32 term = 0u; term < 3u; ++term) {
                #pragma unroll
                for (u32 mt = 0u; mt < 4u; ++mt) {
                    if (mt < m_tiles) {
                        u32 m_loc = mt * 8u + group;
                        bool valid_m = (m_loc < m_cnt);
                        u32 xs0 = valid_m ? smem_xs[m_loc][bk] : 0x7f7f7f7fu;
                        u32 xs1 = (valid_m && has1) ? smem_xs[m_loc][bk + 1u] : 0x7f7f7f7fu;
                        u32 b0 = valid_m ? smem_xq[m_loc][bk * 12u + term * 4u + tid] : 0u;
                        u32 b1 = (valid_m && has1) ? smem_xq[m_loc][(bk + 1u) * 12u + term * 4u + tid] : 0u;
                        u32 sb0 = (xs0 >> (term * 8u)) & 0xffu;
                        u32 sb1 = (xs1 >> (term * 8u)) & 0xffu;
                        u32 sfb = sb0 | (sb1 << 8);

                        asm volatile(
                            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                            : "+f"(acc0[mt][0]), "+f"(acc0[mt][1]), "+f"(acc0[mt][2]), "+f"(acc0[mt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa_a), "r"(sfb)
                        );
                        if (do_b) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                                : "+f"(acc1[mt][0]), "+f"(acc1[mt][1]), "+f"(acc1[mt][2]), "+f"(acc1[mt][3])
                                : "r"(a0b), "r"(a1b), "r"(a2b), "r"(a3b), "r"(b0), "r"(b1), "r"(sfa_b), "r"(sfb)
                            );
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (u32 mt = 0u; mt < 4u; ++mt) {
        if (mt < m_tiles) {
            u32 m0 = mt * 8u + tid * 2u;
            u32 m1 = m0 + 1u;
            if (m0 < m_cnt) {
                u32 t0 = smem_tids[m0];
                float w0 = task_weights ? task_weights[t0] : 1.0f;
                if (row0a < n) {
                    float v = acc0[mt][0];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t0 * n + row0a] = v * w0;
                }
                if (row1a < n) {
                    float v = acc0[mt][2];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t0 * n + row1a] = v * w0;
                }
                if (do_b && row0b < n) {
                    float v = acc1[mt][0];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t0 * n + row0b] = v * w0;
                }
                if (do_b && row1b < n) {
                    float v = acc1[mt][2];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t0 * n + row1b] = v * w0;
                }
            }
            if (m1 < m_cnt) {
                u32 t1 = smem_tids[m1];
                float w1 = task_weights ? task_weights[t1] : 1.0f;
                if (row0a < n) {
                    float v = acc0[mt][1];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t1 * n + row0a] = v * w1;
                }
                if (row1a < n) {
                    float v = acc0[mt][3];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t1 * n + row1a] = v * w1;
                }
                if (do_b && row0b < n) {
                    float v = acc1[mt][1];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t1 * n + row0b] = v * w1;
                }
                if (do_b && row1b < n) {
                    float v = acc1[mt][3];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t1 * n + row1b] = v * w1;
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp4_moe_prefill_grouped_gemm_prequant(
    const MxFp4QuantBlock3* qx,
    const u64* expert_table,
    const u32* task_expert_ids,
    const u32* task_token_ids,
    const float* task_weights,
    const u32* group_expert_ids,
    const u32* group_offsets,
    const u32* sorted_task_ids,
    float* y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 n_base = blockIdx.x * 128u;
    u32 g = blockIdx.y;
    u32 m_tile = blockIdx.z;
    if (n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 start;
    u32 end;
    u32 eid;
    if (group_offsets && group_expert_ids) {
        if (g >= num_groups) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = group_offsets[g];
        end = group_offsets[g + 1u];
        eid = group_expert_ids[g];
    } else {
        if (g >= num_tasks || m_tile > 0u) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = g;
        end = g + 1u;
        eid = task_expert_ids[g];
    }

    u32 tile_start = start + m_tile * 32u;
    if (tile_start >= end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m_cnt = end - tile_start;
    if (m_cnt > 32u) m_cnt = 32u;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u64 base_ptr = (eid < num_experts) ? expert_table[eid] : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing) {
            for (u32 mi = warp_id; mi < m_cnt; mi += 4u) {
                u32 t_idx = sorted_task_ids ? sorted_task_ids[tile_start + mi] : (tile_start + mi);
                for (u32 r = lane; r < 128u; r += 32u) {
                    if (n_base + r < n) {
                        y[(u64)t_idx * n + n_base + r] = 0.0f;
                    }
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const u8* w = (const u8*)(base_ptr + blob_offset_bytes);
    u32 n_blocks = k >> 5;

    __shared__ u32 smem_tids[32];
    __shared__ u32 smem_toks[32];
    __shared__ u32 smem_xq[32][100];
    __shared__ u32 smem_xs[32][8];

    if (threadIdx.x < m_cnt) {
        u32 t_idx = sorted_task_ids ? sorted_task_ids[tile_start + threadIdx.x] : (tile_start + threadIdx.x);
        smem_tids[threadIdx.x] = t_idx;
        smem_toks[threadIdx.x] = task_token_ids ? task_token_ids[t_idx] : t_idx;
    }
    __syncthreads();

    float acc0[4][4];
    float acc1[4][4];
    #pragma unroll
    for (u32 mt = 0u; mt < 4u; ++mt) {
        acc0[mt][0] = 0.0f; acc0[mt][1] = 0.0f; acc0[mt][2] = 0.0f; acc0[mt][3] = 0.0f;
        acc1[mt][0] = 0.0f; acc1[mt][1] = 0.0f; acc1[mt][2] = 0.0f; acc1[mt][3] = 0.0f;
    }

    u32 m_tiles = (m_cnt + 7u) >> 3;
    u32 row0a = n_base + warp_id * 32u + group;
    u32 row1a = row0a + 8u;
    u32 row0b = row0a + 16u;
    u32 row1b = row0a + 24u;
    bool do_b = (n_base + warp_id * 32u + 16u < n);
    u32 hw = threadIdx.x >> 4;
    u32 hl = threadIdx.x & 15u;

    for (u32 blk_base = 0u; blk_base < n_blocks; blk_base += 8u) {
        u32 tile_blks = n_blocks - blk_base;
        if (tile_blks > 8u) tile_blks = 8u;

        u32 total_tb = m_cnt * tile_blks;
        for (u32 tb = hw; tb < total_tb; tb += 8u) {
            u32 m_loc = tb / tile_blks;
            u32 bk = tb % tile_blks;
            u32 tok = smem_toks[m_loc];
            const u32* src_q = (const u32*)(qx + (u64)tok * n_blocks + (blk_base + bk));
            if (hl < 12u) {
                smem_xq[m_loc][bk * 12u + hl] = src_q[hl];
            } else if (hl == 12u) {
                smem_xs[m_loc][bk] = src_q[12u];
            }
        }
        __syncthreads();

        for (u32 bk = 0u; bk < tile_blks; bk += 2u) {
            bool has1 = (bk + 1u < tile_blks);
            u32 blk0 = blk_base + bk;
            u32 a0, a1, a2, a3;
            u8 sa0_0, sa1_0, sa0_1, sa1_1;
            load_mxfp4_pair_aligned(w, row0a, n, blk0, n_blocks, group, tid, a0, a2, sa0_0, sa1_0);
            load_mxfp4_pair_aligned(w, row1a, n, blk0, n_blocks, group, tid, a1, a3, sa0_1, sa1_1);
            u32 sfa_a = (tid == 1u)
                ? ((u32)sa0_1 | ((u32)sa1_1 << 8))
                : ((u32)sa0_0 | ((u32)sa1_0 << 8));

            u32 a0b = 0u, a1b = 0u, a2b = 0u, a3b = 0u;
            u32 sfa_b = 0x7f7fu;
            if (do_b) {
                u8 sb0_0, sb1_0, sb0_1, sb1_1;
                load_mxfp4_pair_aligned(w, row0b, n, blk0, n_blocks, group, tid, a0b, a2b, sb0_0, sb1_0);
                load_mxfp4_pair_aligned(w, row1b, n, blk0, n_blocks, group, tid, a1b, a3b, sb0_1, sb1_1);
                sfa_b = (tid == 1u)
                    ? ((u32)sb0_1 | ((u32)sb1_1 << 8))
                    : ((u32)sb0_0 | ((u32)sb1_0 << 8));
            }

            #pragma unroll
            for (u32 term = 0u; term < 3u; ++term) {
                #pragma unroll
                for (u32 mt = 0u; mt < 4u; ++mt) {
                    if (mt < m_tiles) {
                        u32 m_loc = mt * 8u + group;
                        bool valid_m = (m_loc < m_cnt);
                        u32 xs0 = valid_m ? smem_xs[m_loc][bk] : 0x7f7f7f7fu;
                        u32 xs1 = (valid_m && has1) ? smem_xs[m_loc][bk + 1u] : 0x7f7f7f7fu;
                        u32 b0 = valid_m ? smem_xq[m_loc][bk * 12u + term * 4u + tid] : 0u;
                        u32 b1 = (valid_m && has1) ? smem_xq[m_loc][(bk + 1u) * 12u + term * 4u + tid] : 0u;
                        u32 sb0 = (xs0 >> (term * 8u)) & 0xffu;
                        u32 sb1 = (xs1 >> (term * 8u)) & 0xffu;
                        u32 sfb = sb0 | (sb1 << 8);

                        asm volatile(
                            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                            : "+f"(acc0[mt][0]), "+f"(acc0[mt][1]), "+f"(acc0[mt][2]), "+f"(acc0[mt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa_a), "r"(sfb)
                        );
                        if (do_b) {
                            asm volatile(
                                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                                : "+f"(acc1[mt][0]), "+f"(acc1[mt][1]), "+f"(acc1[mt][2]), "+f"(acc1[mt][3])
                                : "r"(a0b), "r"(a1b), "r"(a2b), "r"(a3b), "r"(b0), "r"(b1), "r"(sfa_b), "r"(sfb)
                            );
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (u32 mt = 0u; mt < 4u; ++mt) {
        if (mt < m_tiles) {
            u32 m0 = mt * 8u + tid * 2u;
            u32 m1 = m0 + 1u;
            if (m0 < m_cnt) {
                u32 t0 = smem_tids[m0];
                float w0 = task_weights ? task_weights[t0] : 1.0f;
                if (row0a < n) {
                    float v = acc0[mt][0];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t0 * n + row0a] = v * w0;
                }
                if (row1a < n) {
                    float v = acc0[mt][2];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t0 * n + row1a] = v * w0;
                }
                if (do_b && row0b < n) {
                    float v = acc1[mt][0];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t0 * n + row0b] = v * w0;
                }
                if (do_b && row1b < n) {
                    float v = acc1[mt][2];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t0 * n + row1b] = v * w0;
                }
            }
            if (m1 < m_cnt) {
                u32 t1 = smem_tids[m1];
                float w1 = task_weights ? task_weights[t1] : 1.0f;
                if (row0a < n) {
                    float v = acc0[mt][1];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t1 * n + row0a] = v * w1;
                }
                if (row1a < n) {
                    float v = acc0[mt][3];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t1 * n + row1a] = v * w1;
                }
                if (do_b && row0b < n) {
                    float v = acc1[mt][1];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t1 * n + row0b] = v * w1;
                }
                if (do_b && row1b < n) {
                    float v = acc1[mt][3];
                    if (relu2_clamp > 0.0f) v = relu2_clamped_f(v, relu2_clamp);
                    y[(u64)t1 * n + row1b] = v * w1;
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

template <u32 N_TILE, u32 M_TILE, u32 THREADS, u32 N_WARPS, u32 M_WARPS>
__device__ __forceinline__ void mxfp4_moe_prefill_gemm_pq_tiled(
    const MxFp4QuantBlock3* __restrict__ qx,
    const u64* __restrict__ expert_table,
    const u32* __restrict__ task_expert_ids,
    const u32* __restrict__ task_token_ids,
    const float* __restrict__ task_weights,
    const u32* __restrict__ group_expert_ids,
    const u32* __restrict__ group_offsets,
    const u32* __restrict__ sorted_task_ids,
    float* __restrict__ y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 n_base = blockIdx.x * N_TILE;
    u32 g = blockIdx.y;
    u32 m_tile = blockIdx.z;
    if (n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 start;
    u32 end;
    u32 eid;
    if (group_offsets && group_expert_ids) {
        if (g >= num_groups) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = group_offsets[g];
        end = group_offsets[g + 1u];
        eid = group_expert_ids[g];
    } else {
        if (g >= num_tasks || m_tile > 0u) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = g;
        end = g + 1u;
        eid = task_expert_ids[g];
    }

    u32 tile_start = start + m_tile * M_TILE;
    if (tile_start >= end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m_cnt = end - tile_start;
    if (m_cnt > M_TILE) m_cnt = M_TILE;

    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u64 base_ptr = (eid < num_experts) ? expert_table[eid] : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing) {
            u32 n_warps_tot = THREADS >> 5;
            for (u32 mi = warp_id; mi < m_cnt; mi += n_warps_tot) {
                u32 t_idx = sorted_task_ids ? sorted_task_ids[tile_start + mi] : (tile_start + mi);
                for (u32 r = lane; r < N_TILE; r += 32u) {
                    if (n_base + r < n) {
                        y[(u64)t_idx * n + n_base + r] = 0.0f;
                    }
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const u8* w = (const u8*)(base_ptr + blob_offset_bytes);
    u32 n_blocks = k >> 5;

    constexpr u32 NUM_HW = THREADS >> 4;
    constexpr u32 ROWS_PER_HW = N_TILE / NUM_HW;
    constexpr u32 M_PER_WARP = M_TILE / M_WARPS;
    constexpr u32 MT_COUNT = M_PER_WARP / 8u;
    constexpr u32 N_PER_WARP = N_TILE / N_WARPS;
    constexpr u32 NT_COUNT = N_PER_WARP / 16u;
    constexpr u32 QX_ITERS = (M_TILE * 4u + (THREADS >> 2) - 1u) / (THREADS >> 2);

    __shared__ u32 smem_tids[M_TILE];
    __shared__ u32 smem_toks[M_TILE];
    __shared__ float smem_tw[M_TILE];
    union SmemUnion {
        struct {
            u32 w[2][N_TILE][20];
            u32 xq[2][M_TILE][52];
        } pipe;
        float epi[M_TILE][N_TILE + 4u];
    };
    __shared__ __align__(16) SmemUnion smem;

    if (threadIdx.x < M_TILE) {
        if (threadIdx.x < m_cnt) {
            u32 t_idx = sorted_task_ids ? sorted_task_ids[tile_start + threadIdx.x] : (tile_start + threadIdx.x);
            smem_tids[threadIdx.x] = t_idx;
            smem_toks[threadIdx.x] = task_token_ids ? task_token_ids[t_idx] : t_idx;
            smem_tw[threadIdx.x] = task_weights ? task_weights[t_idx] : 1.0f;
        } else {
            smem_tids[threadIdx.x] = 0u;
            smem_toks[threadIdx.x] = 0u;
            smem_tw[threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

    u32 n_warp = warp_id % N_WARPS;
    u32 m_warp = warp_id / N_WARPS;
    u32 hw_id = threadIdx.x >> 4;
    u32 hw_lane0 = lane & 16u;
    u32 hl = lane & 15u;

    u32 b = hl >> 2;
    u32 t = hl & 3u;
    u32 bi = b * 17u + 1u + ((t & 1u) * 8u);
    u32 wi = bi >> 2;
    u32 bsh = (bi & 3u) * 8u;
    u32 l0 = hw_lane0 + wi;
    u32 l1 = hw_lane0 + ((wi + 1u) & 15u);
    u32 l2 = hw_lane0 + ((wi + 2u) & 15u);
    u32 sb_byte = b * 17u;
    u32 sl = hw_lane0 + (sb_byte >> 2);
    u32 ssh = (sb_byte & 3u) * 8u;

    auto load_w = [&](u32 blk_base, u32 raw_lo[ROWS_PER_HW], u32 raw_hi[ROWS_PER_HW]) {
        #pragma unroll
        for (u32 ri = 0u; ri < ROWS_PER_HW; ++ri) {
            u32 g_row = n_base + hw_id + ri * NUM_HW;
            if (g_row < n) {
                const u32* wp = (const u32*)(w + ((u64)g_row * n_blocks + blk_base) * 17ull);
                raw_lo[ri] = wp[hl];
                raw_hi[ri] = (hl == 0u) ? wp[16u] : 0u;
            } else {
                raw_lo[ri] = 0u;
                raw_hi[ri] = 0u;
            }
        }
    };
    auto unpack_w = [&](u32 stage, const u32 raw_lo[ROWS_PER_HW], const u32 raw_hi[ROWS_PER_HW]) {
        #pragma unroll
        for (u32 ri = 0u; ri < ROWS_PER_HW; ++ri) {
            u32 r_loc = hw_id + ri * NUM_HW;
            bool ok = (n_base + r_loc < n);
            u32 hi0 = __shfl_sync(0xffffffffu, raw_hi[ri], hw_lane0);
            u32 r0 = __shfl_sync(0xffffffffu, raw_lo[ri], l0);
            u32 sh1 = __shfl_sync(0xffffffffu, raw_lo[ri], l1);
            u32 sh2 = __shfl_sync(0xffffffffu, raw_lo[ri], l2);
            u32 r1 = (wi == 15u) ? hi0 : sh1;
            u32 r2 = (wi == 14u) ? hi0 : sh2;
            u32 w0 = (bsh == 0u) ? r0 : __funnelshift_r(r0, r1, bsh);
            u32 w1 = (bsh == 0u) ? r1 : __funnelshift_r(r1, r2, bsh);
            if (t >= 2u) {
                w0 >>= 4;
                w1 >>= 4;
            }
            smem.pipe.w[stage][r_loc][hl] = ok ? pack_lo_nibbles_8(w0, w1) : 0u;

            u32 sw = __shfl_sync(0xffffffffu, raw_lo[ri], sl);
            u32 sb = ok ? ((sw >> ssh) & 0xffu) : 0x7fu;
            u32 s0 = __shfl_sync(0xffffffffu, sb, hw_lane0 + 0u);
            u32 s1 = __shfl_sync(0xffffffffu, sb, hw_lane0 + 4u);
            u32 s2 = __shfl_sync(0xffffffffu, sb, hw_lane0 + 8u);
            u32 s3 = __shfl_sync(0xffffffffu, sb, hw_lane0 + 12u);
            if (hl == 0u) {
                smem.pipe.w[stage][r_loc][16u] = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
            }
        }
    };
    auto issue_qx = [&](u32 stage, u32 blk_base, u32 xs_reg[QX_ITERS]) {
        u32 total_blks = M_TILE * 4u;
        u32 blk_step = THREADS >> 2;
        u32 my_b = threadIdx.x >> 2;
        u32 sub = threadIdx.x & 3u;
        #pragma unroll
        for (u32 it = 0u; it < QX_ITERS; ++it) {
            u32 bi_q = my_b + it * blk_step;
            if (bi_q < total_blks) {
                u32 ml = bi_q >> 2;
                u32 bk = bi_q & 3u;
                if (ml < m_cnt) {
                    u32 tok = smem_toks[ml];
                    const MxFp4QuantBlock3* src = qx + (u64)tok * n_blocks + (blk_base + bk);
                    if (sub < 3u) {
                        cp_async_16(&smem.pipe.xq[stage][ml][bk * 12u + sub * 4u], &src->q[sub][0]);
                    } else {
                        xs_reg[it] = *((const u32*)src->s);
                    }
                } else {
                    if (sub < 3u) {
                        *(uint4*)(&smem.pipe.xq[stage][ml][bk * 12u + sub * 4u]) = make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        xs_reg[it] = 0x7f7f7f7fu;
                    }
                }
            }
        }
    };
    auto commit_xs = [&](u32 stage, const u32 xs_reg[QX_ITERS]) {
        u32 total_blks = M_TILE * 4u;
        u32 blk_step = THREADS >> 2;
        u32 my_b = threadIdx.x >> 2;
        u32 sub = threadIdx.x & 3u;
        if (sub == 3u) {
            #pragma unroll
            for (u32 it = 0u; it < QX_ITERS; ++it) {
                u32 bi_q = my_b + it * blk_step;
                if (bi_q < total_blks) {
                    smem.pipe.xq[stage][bi_q >> 2][48u + (bi_q & 3u)] = xs_reg[it];
                }
            }
        }
    };

    u32 raw_lo[ROWS_PER_HW];
    u32 raw_hi[ROWS_PER_HW];
    u32 xs_reg[QX_ITERS];

    load_w(0u, raw_lo, raw_hi);
    issue_qx(0u, 0u, xs_reg);
    cp_async_commit();
    unpack_w(0u, raw_lo, raw_hi);
    commit_xs(0u, xs_reg);
    cp_async_wait_0();
    __syncthreads();

    float acc[NT_COUNT][MT_COUNT][4];
    #pragma unroll
    for (u32 nt = 0u; nt < NT_COUNT; ++nt) {
        #pragma unroll
        for (u32 mt = 0u; mt < MT_COUNT; ++mt) {
            acc[nt][mt][0] = 0.0f;
            acc[nt][mt][1] = 0.0f;
            acc[nt][mt][2] = 0.0f;
            acc[nt][mt][3] = 0.0f;
        }
    }

    u32 n_warp_off = n_warp * N_PER_WARP;
    u32 m_warp_off = m_warp * M_PER_WARP;

    for (u32 blk_base = 0u; blk_base < n_blocks; blk_base += 4u) {
        u32 cur = (blk_base >> 2) & 1u;
        u32 nxt = cur ^ 1u;
        bool has_nxt = (blk_base + 4u < n_blocks);
        if (has_nxt) {
            load_w(blk_base + 4u, raw_lo, raw_hi);
            issue_qx(nxt, blk_base + 4u, xs_reg);
            cp_async_commit();
        }

        u32 sfa_full[NT_COUNT];
        #pragma unroll
        for (u32 nt = 0u; nt < NT_COUNT; ++nt) {
            u32 r0 = n_warp_off + nt * 16u + group;
            u32 ws0 = smem.pipe.w[cur][r0][16u];
            u32 ws1 = smem.pipe.w[cur][r0 + 8u][16u];
            sfa_full[nt] = (tid == 1u) ? ws1 : ws0;
        }

        #pragma unroll
        for (u32 ks = 0u; ks < 2u; ++ks) {
            u32 bk = ks * 2u;
            u32 a0[NT_COUNT], a1[NT_COUNT], a2[NT_COUNT], a3[NT_COUNT], sfa[NT_COUNT];
            #pragma unroll
            for (u32 nt = 0u; nt < NT_COUNT; ++nt) {
                u32 r0 = n_warp_off + nt * 16u + group;
                a0[nt] = smem.pipe.w[cur][r0][bk * 4u + tid];
                a1[nt] = smem.pipe.w[cur][r0 + 8u][bk * 4u + tid];
                a2[nt] = smem.pipe.w[cur][r0][(bk + 1u) * 4u + tid];
                a3[nt] = smem.pipe.w[cur][r0 + 8u][(bk + 1u) * 4u + tid];
                sfa[nt] = (sfa_full[nt] >> (ks * 16u)) & 0xffffu;
            }

            u32 xs0[MT_COUNT], xs1[MT_COUNT];
            #pragma unroll
            for (u32 mt = 0u; mt < MT_COUNT; ++mt) {
                u32 ml = m_warp_off + mt * 8u + group;
                xs0[mt] = smem.pipe.xq[cur][ml][48u + bk];
                xs1[mt] = smem.pipe.xq[cur][ml][48u + bk + 1u];
            }

            #pragma unroll
            for (u32 term = 0u; term < 3u; ++term) {
                #pragma unroll
                for (u32 mt = 0u; mt < MT_COUNT; ++mt) {
                    u32 ml = m_warp_off + mt * 8u + group;
                    u32 b0 = smem.pipe.xq[cur][ml][bk * 12u + term * 4u + tid];
                    u32 b1 = smem.pipe.xq[cur][ml][(bk + 1u) * 12u + term * 4u + tid];
                    u32 sfb = ((xs0[mt] >> (term * 8u)) & 0xffu) | (((xs1[mt] >> (term * 8u)) & 0xffu) << 8u);
                    #pragma unroll
                    for (u32 nt = 0u; nt < NT_COUNT; ++nt) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                            : "+f"(acc[nt][mt][0]), "+f"(acc[nt][mt][1]), "+f"(acc[nt][mt][2]), "+f"(acc[nt][mt][3])
                            : "r"(a0[nt]), "r"(a1[nt]), "r"(a2[nt]), "r"(a3[nt]), "r"(b0), "r"(b1), "r"(sfa[nt]), "r"(sfb)
                        );
                    }
                }
            }
        }

        if (has_nxt) {
            unpack_w(nxt, raw_lo, raw_hi);
            commit_xs(nxt, xs_reg);
            cp_async_wait_0();
            __syncthreads();
        }
    }

    __syncthreads();
    #pragma unroll
    for (u32 mt = 0u; mt < MT_COUNT; ++mt) {
        u32 m0 = m_warp_off + mt * 8u + tid * 2u;
        u32 m1 = m0 + 1u;
        float w0 = smem_tw[m0];
        float w1 = smem_tw[m1];
        #pragma unroll
        for (u32 nt = 0u; nt < NT_COUNT; ++nt) {
            u32 r0 = n_warp_off + nt * 16u + group;
            u32 r1 = r0 + 8u;
            float v00 = acc[nt][mt][0];
            float v01 = acc[nt][mt][2];
            float v10 = acc[nt][mt][1];
            float v11 = acc[nt][mt][3];
            if (relu2_clamp > 0.0f) {
                v00 = relu2_clamped_f(v00, relu2_clamp);
                v01 = relu2_clamped_f(v01, relu2_clamp);
                v10 = relu2_clamped_f(v10, relu2_clamp);
                v11 = relu2_clamped_f(v11, relu2_clamp);
            }
            smem.epi[m0][r0] = v00 * w0;
            smem.epi[m0][r1] = v01 * w0;
            smem.epi[m1][r0] = v10 * w1;
            smem.epi[m1][r1] = v11 * w1;
        }
    }
    __syncthreads();

    constexpr u32 N_F4 = N_TILE / 4u;
    bool aligned_f4 = (n_base + N_TILE <= n) && ((n & 3u) == 0u) && (((u64)y & 15ull) == 0ull);
    if (aligned_f4) {
        u32 total_f4 = m_cnt * N_F4;
        for (u32 i = threadIdx.x; i < total_f4; i += THREADS) {
            u32 ml = i / N_F4;
            u32 c4 = i - ml * N_F4;
            u32 t_idx = smem_tids[ml];
            float4 v = make_float4(
                smem.epi[ml][c4 * 4u + 0u],
                smem.epi[ml][c4 * 4u + 1u],
                smem.epi[ml][c4 * 4u + 2u],
                smem.epi[ml][c4 * 4u + 3u]
            );
            *(float4*)(y + (u64)t_idx * n + n_base + c4 * 4u) = v;
        }
    } else {
        u32 rem_n = (n_base + N_TILE <= n) ? N_TILE : (n - n_base);
        u32 total = m_cnt * rem_n;
        for (u32 i = threadIdx.x; i < total; i += THREADS) {
            u32 ml = i / rem_n;
            u32 c = i - ml * rem_n;
            u32 t_idx = smem_tids[ml];
            y[(u64)t_idx * n + n_base + c] = smem.epi[ml][c];
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_moe_prefill_gemm_pq_128x64(
    const MxFp4QuantBlock3* qx,
    const u64* expert_table,
    const u32* task_expert_ids,
    const u32* task_token_ids,
    const float* task_weights,
    const u32* group_expert_ids,
    const u32* group_offsets,
    const u32* sorted_task_ids,
    float* y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    mxfp4_moe_prefill_gemm_pq_tiled<128u, 64u, 256u, 4u, 2u>(
        qx, expert_table, task_expert_ids, task_token_ids, task_weights,
        group_expert_ids, group_offsets, sorted_task_ids, y, blob_offset_bytes,
        num_groups, num_tasks, num_experts, n, k, relu2_clamp, zero_missing, pdl
    );
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_moe_prefill_gemm_pq_64x64(
    const MxFp4QuantBlock3* qx,
    const u64* expert_table,
    const u32* task_expert_ids,
    const u32* task_token_ids,
    const float* task_weights,
    const u32* group_expert_ids,
    const u32* group_offsets,
    const u32* sorted_task_ids,
    float* y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    mxfp4_moe_prefill_gemm_pq_tiled<64u, 64u, 256u, 2u, 4u>(
        qx, expert_table, task_expert_ids, task_token_ids, task_weights,
        group_expert_ids, group_offsets, sorted_task_ids, y, blob_offset_bytes,
        num_groups, num_tasks, num_experts, n, k, relu2_clamp, zero_missing, pdl
    );
}

extern "C" __global__ __launch_bounds__(128, 3) void mxfp4_moe_prefill_gemm_pq_64x32(
    const MxFp4QuantBlock3* qx,
    const u64* expert_table,
    const u32* task_expert_ids,
    const u32* task_token_ids,
    const float* task_weights,
    const u32* group_expert_ids,
    const u32* group_offsets,
    const u32* sorted_task_ids,
    float* y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n,
    u32 k,
    float relu2_clamp,
    u32 zero_missing,
    u32 pdl
) {
    mxfp4_moe_prefill_gemm_pq_tiled<64u, 32u, 128u, 2u, 2u>(
        qx, expert_table, task_expert_ids, task_token_ids, task_weights,
        group_expert_ids, group_offsets, sorted_task_ids, y, blob_offset_bytes,
        num_groups, num_tasks, num_experts, n, k, relu2_clamp, zero_missing, pdl
    );
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ u32 fp8x2_to_f16x2(u16 x) {
    u32 out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ u32 f32x2_to_f16x2(float a, float b) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(b), "f"(a));
    return out;
}

__device__ __forceinline__ void f16x2_to_f32x2(u32 h2, float& a, float& b) {
    u16 h0 = (u16)(h2 & 0xffffu);
    u16 h1 = (u16)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"(h1));
}

__device__ __forceinline__ void fp8x2_to_f32x2(u16 x, float& a, float& b) {
    f16x2_to_f32x2(fp8x2_to_f16x2(x), a, b);
}

__device__ __forceinline__ u32 f32x4_to_fp8x4(float a, float b, float c, float d) {
    u16 lo;
    u16 hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return (u32)lo | ((u32)hi << 16u);
}

__device__ __forceinline__ void hmma_m16n8k16_f32_f16(
    float& c0, float& c1, float& c2, float& c3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void fast_divmod_tpp(
    u32 t,
    u32 tokens_per_page,
    bool tpp_pow2,
    u32 tpp_shift,
    u32 tpp_mask,
    bool tpp_384,
    u32& page_slot,
    u32& tok_in_page
) {
    if (tpp_pow2) {
        page_slot = t >> tpp_shift;
        tok_in_page = t & tpp_mask;
    } else if (tpp_384) {
        page_slot = __umulhi(t, 0xaaaaaaabu) >> 8u;
        tok_in_page = t - page_slot * 384u;
    } else {
        page_slot = t / tokens_per_page;
        tok_in_page = t - page_slot * tokens_per_page;
    }
}

struct __align__(16) SubsetArgmaxPartial {
    float val;
    u32 sub_idx;
    u32 tok_id;
    u32 _pad;
};

extern "C" __global__ __launch_bounds__(128, 4) void mxfp8_subset_lm_head_block_argmax(
    const MxFp8QuantBlock2* qx,
    const u8* w,
    const u32* vocab_ids,
    SubsetArgmaxPartial* partials,
    u32 m,
    u32 v_sub,
    u32 full_vocab,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32 n_chunks = k >> 7;
    u32 n_sgs = k >> 5;
    bool w_aligned = (((u64)w & 3ull) == 0ull);

    extern __shared__ u32 smem_raw[];
    u32* my_w = smem_raw + warp_id * (16u * 36u);
    __shared__ u32 s_row_ids[4][16];
    __shared__ float s_val[4][8];
    __shared__ u32 s_sub[4][8];
    __shared__ u32 s_tok[4][8];

    u32 sfa_loc = (tid == 1u) ? (group + 8u) : group;
    u32 mi_g = group >> 1;
    u32 term_g = group & 1u;
    bool valid_g = (mi_g < m);
    bool has_hi = (m > 4u);
    u32 mi_hi = 4u + mi_g;
    bool valid_hi = (mi_hi < m);
    u32 m_lo = (m < 4u) ? m : 4u;

    float neg_inf = -__int_as_float(0x7f800000u);
    float best_v_lo = neg_inf;
    u32 best_sub_lo = 0xffffffffu;
    u32 best_tok_lo = 0u;
    float best_v_hi = neg_inf;
    u32 best_sub_hi = 0xffffffffu;
    u32 best_tok_hi = 0u;

    u32 n_tiles = (v_sub + 15u) >> 4;
    u32 warp_tile = blockIdx.x * 4u + warp_id;
    u32 total_warps = gridDim.x * 4u;

    for (u32 tile = warp_tile; tile < n_tiles; tile += total_warps) {
        u32 sub_base = tile * 16u;
        u32 raw_row = 0xffffffffu;
        if (lane < 16u) {
            u32 s_idx = sub_base + lane;
            if (s_idx < v_sub) {
                u32 id = __ldg(&vocab_ids[s_idx]);
                if (id < full_vocab) {
                    raw_row = id;
                }
            }
            s_row_ids[warp_id][lane] = raw_row;
        }
        __syncwarp();
        u32 valid_mask = __ballot_sync(0xffffffffu, lane < 16u && raw_row < full_vocab);
        if (valid_mask == 0u) {
            __syncwarp();
            continue;
        }

        u32 sfa_row = s_row_ids[warp_id][sfa_loc];
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        float c0b = 0.0f, c1b = 0.0f, c2b = 0.0f, c3b = 0.0f;

        for (u32 ch = 0u; ch < n_chunks; ++ch) {
            if (w_aligned) {
                #pragma unroll
                for (u32 r = 0u; r < 16u; ++r) {
                    u32 full_row = s_row_ids[warp_id][r];
                    if (full_row < full_vocab) {
                        const u32* src = (const u32*)(w + ((u64)full_row * n_chunks + ch) * 132ull);
                        my_w[r * 36u + lane] = __ldg(&src[lane]);
                        if (lane == 0u) my_w[r * 36u + 32u] = __ldg(&src[32u]);
                    } else {
                        my_w[r * 36u + lane] = 0u;
                        if (lane == 0u) my_w[r * 36u + 32u] = 0u;
                    }
                }
            } else {
                for (u32 r = 0u; r < 16u; ++r) {
                    u32 full_row = s_row_ids[warp_id][r];
                    if (full_row < full_vocab) {
                        const u8* src_b = w + ((u64)full_row * n_chunks + ch) * 132ull;
                        u8* dst_b = (u8*)(my_w + r * 36u);
                        for (u32 b = lane; b < 132u; b += 32u) {
                            dst_b[b] = src_b[b];
                        }
                    } else {
                        my_w[r * 36u + lane] = 0u;
                        if (lane == 0u) my_w[r * 36u + 32u] = 0u;
                    }
                }
            }
            __syncwarp();

            u32 sfa_word = (sfa_row < full_vocab) ? my_w[sfa_loc * 36u] : 0x7f7f7f7fu;
            #pragma unroll
            for (u32 sg = 0u; sg < 4u; ++sg) {
                u32 off = 1u + sg * 8u;
                u32 a0 = my_w[group * 36u + off + tid];
                u32 a1 = my_w[(group + 8u) * 36u + off + tid];
                u32 a2 = my_w[group * 36u + off + 4u + tid];
                u32 a3 = my_w[(group + 8u) * 36u + off + 4u + tid];
                u32 sfa = (sfa_word >> (sg * 8u)) & 0xffu;

                u32 b0 = 0u, b1 = 0u;
                u32 sfb = 0x7fu;
                if (valid_g) {
                    const MxFp8QuantBlock2* qb = qx + (u64)mi_g * n_sgs + ch * 4u + sg;
                    b0 = qb->q[term_g][tid];
                    b1 = qb->q[term_g][4u + tid];
                    sfb = (u32)qb->s[term_g];
                }

                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
                );

                if (has_hi) {
                    u32 b0b = 0u, b1b = 0u;
                    u32 sfbb = 0x7fu;
                    if (valid_hi) {
                        const MxFp8QuantBlock2* qbh = qx + (u64)mi_hi * n_sgs + ch * 4u + sg;
                        b0b = qbh->q[term_g][tid];
                        b1b = qbh->q[term_g][4u + tid];
                        sfbb = (u32)qbh->s[term_g];
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                        : "+f"(c0b), "+f"(c1b), "+f"(c2b), "+f"(c3b)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0b), "r"(b1b), "r"(sfa), "r"(sfbb)
                    );
                }
            }
            __syncwarp();
        }

        u32 row_lo = s_row_ids[warp_id][group];
        u32 row_hi = s_row_ids[warp_id][group + 8u];
        if (tid < m_lo) {
            if (row_lo < full_vocab) {
                float v = c0 + c1;
                u32 si = sub_base + group;
                if (v > best_v_lo || (v == best_v_lo && si < best_sub_lo)) {
                    best_v_lo = v;
                    best_sub_lo = si;
                    best_tok_lo = row_lo;
                }
            }
            if (row_hi < full_vocab) {
                float v = c2 + c3;
                u32 si = sub_base + group + 8u;
                if (v > best_v_lo || (v == best_v_lo && si < best_sub_lo)) {
                    best_v_lo = v;
                    best_sub_lo = si;
                    best_tok_lo = row_hi;
                }
            }
        }
        if (has_hi && (4u + tid) < m) {
            if (row_lo < full_vocab) {
                float v = c0b + c1b;
                u32 si = sub_base + group;
                if (v > best_v_hi || (v == best_v_hi && si < best_sub_hi)) {
                    best_v_hi = v;
                    best_sub_hi = si;
                    best_tok_hi = row_lo;
                }
            }
            if (row_hi < full_vocab) {
                float v = c2b + c3b;
                u32 si = sub_base + group + 8u;
                if (v > best_v_hi || (v == best_v_hi && si < best_sub_hi)) {
                    best_v_hi = v;
                    best_sub_hi = si;
                    best_tok_hi = row_hi;
                }
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v_lo, off);
        u32 os = __shfl_xor_sync(0xffffffffu, best_sub_lo, off);
        u32 ot = __shfl_xor_sync(0xffffffffu, best_tok_lo, off);
        if (ov > best_v_lo || (ov == best_v_lo && os < best_sub_lo)) {
            best_v_lo = ov;
            best_sub_lo = os;
            best_tok_lo = ot;
        }
    }
    if (group == 0u && tid < m_lo) {
        s_val[warp_id][tid] = best_v_lo;
        s_sub[warp_id][tid] = best_sub_lo;
        s_tok[warp_id][tid] = best_tok_lo;
    }
    if (has_hi) {
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v_hi, off);
            u32 os = __shfl_xor_sync(0xffffffffu, best_sub_hi, off);
            u32 ot = __shfl_xor_sync(0xffffffffu, best_tok_hi, off);
            if (ov > best_v_hi || (ov == best_v_hi && os < best_sub_hi)) {
                best_v_hi = ov;
                best_sub_hi = os;
                best_tok_hi = ot;
            }
        }
        if (group == 0u && (4u + tid) < m) {
            s_val[warp_id][4u + tid] = best_v_hi;
            s_sub[warp_id][4u + tid] = best_sub_hi;
            s_tok[warp_id][4u + tid] = best_tok_hi;
        }
    }
    __syncthreads();

    if (threadIdx.x < m) {
        u32 mi = threadIdx.x;
        float gv = s_val[0][mi];
        u32 gs = s_sub[0][mi];
        u32 gt = s_tok[0][mi];
        #pragma unroll
        for (u32 w_idx = 1u; w_idx < 4u; ++w_idx) {
            float wv = s_val[w_idx][mi];
            u32 ws = s_sub[w_idx][mi];
            u32 wt = s_tok[w_idx][mi];
            if (wv > gv || (wv == gv && ws < gs)) {
                gv = wv;
                gs = ws;
                gt = wt;
            }
        }
        SubsetArgmaxPartial out_p;
        out_p.val = gv;
        out_p.sub_idx = gs;
        out_p.tok_id = gt;
        out_p._pad = 0u;
        partials[(u64)mi * gridDim.x + blockIdx.x] = out_p;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp8_subset_argmax_reduce(
    const SubsetArgmaxPartial* partials,
    u32* out_token_ids,
    float* out_values,
    u32 num_partials,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 mi = blockIdx.x;
    u32 tid = threadIdx.x;
    const SubsetArgmaxPartial* row = partials + (u64)mi * num_partials;

    float best_v = -__int_as_float(0x7f800000u);
    u32 best_s = 0xffffffffu;
    u32 best_t = 0u;

    for (u32 i = tid; i < num_partials; i += 256u) {
        SubsetArgmaxPartial p = row[i];
        if (p.val > best_v || (p.val == best_v && p.sub_idx < best_s)) {
            best_v = p.val;
            best_s = p.sub_idx;
            best_t = p.tok_id;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        u32 os = __shfl_xor_sync(0xffffffffu, best_s, off);
        u32 ot = __shfl_xor_sync(0xffffffffu, best_t, off);
        if (ov > best_v || (ov == best_v && os < best_s)) {
            best_v = ov;
            best_s = os;
            best_t = ot;
        }
    }

    __shared__ float s_v[8];
    __shared__ u32 s_s[8];
    __shared__ u32 s_t[8];
    if ((tid & 31u) == 0u) {
        u32 w = tid >> 5;
        s_v[w] = best_v;
        s_s[w] = best_s;
        s_t[w] = best_t;
    }
    __syncthreads();

    if (tid == 0u) {
        float gv = s_v[0];
        u32 gs = s_s[0];
        u32 gt = s_t[0];
        for (u32 w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_s[w] < gs)) {
                gv = s_v[w];
                gs = s_s[w];
                gt = s_t[w];
            }
        }
        out_token_ids[mi] = gt;
        if (out_values) {
            out_values[mi] = gv;
        }
    }
    pdl_launch_dependents(pdl);
}

"#;
