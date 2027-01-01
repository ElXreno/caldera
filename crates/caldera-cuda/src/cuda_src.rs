pub const SM120_GENERAL_KERNELS_SRC: &str = r#"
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

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 smem_addr = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src));
#else
    (void)dst;
    (void)src;
#endif
}

extern "C" __global__ void stamp_globaltimer_u64(u64* __restrict__ dst, u32 idx, u32 pdl) {
    pdl_wait(pdl);
    u64 t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    dst[idx] = t;
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    return __uint_as_float(((u32)x) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16(float x) {
    u32 bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (u16)((bits >> 16) | 0x0040u);
    }
    u32 lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (u16)(bits >> 16);
}

__device__ __forceinline__ float f16_to_f32(u16 h) {
    u32 sign = ((u32)(h & 0x8000u)) << 16;
    u32 exp = (h >> 10) & 0x1fu;
    u32 mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = ((float)mant) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return __uint_as_float(sign | 0x7f800000u | (mant << 13));
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(u8 b) {
    u32 sign = ((u32)(b & 0x80u)) << 24;
    u32 exp = (b >> 3) & 0x0fu;
    u32 mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = ((float)mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7fc00000u);
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ u8 f32_to_fp8_e4m3(float x) {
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
    if ((mant23 & 0x000fffffu) == 0x00080000u && ((mant23 >> 20) & 1u) == 0u) {
        rounded = mant23;
    }
    if (rounded >= 0x00800000u) {
        rounded = 0u;
        exp += 1;
    }
    i32 e4 = exp + 7;
    u32 m3 = (rounded >> 20) & 0x7u;
    if (e4 > 15 || (e4 == 15 && m3 == 7u)) {
        return (u8)(sign | 0x7eu);
    }
    return (u8)(sign | (u8)((e4 << 3) | m3));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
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
        if (tid == 0u) {
            s_warp[0] = acc;
        }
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
        if (tid == 0u) {
            s_warp[0] = acc;
        }
    }
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

extern "C" __global__ void rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    const float* residual_in,
    float* residual_out,
    const float* abl_u,
    const float* abl_scales,
    u32 rows,
    u32 hidden_size,
    u32 abl_rank,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    __shared__ float s_coeff[64];
    extern __shared__ float s_h[];
    bool use_smem = (hidden_size <= 8192u);

    const float* x_row = x + (u64)row * hidden_size;
    float* out_row = out + (u64)row * hidden_size;
    const float* res_in_row = residual_in ? (residual_in + (u64)row * hidden_size) : 0;
    float* res_out_row = residual_out ? (residual_out + (u64)row * hidden_size) : 0;

    if (abl_u && abl_rank > 0u) {
        for (u32 k = 0u; k < abl_rank; ++k) {
            const float* uk = abl_u + (u64)k * hidden_size;
            float dot = 0.0f;
            for (u32 i = tid; i < hidden_size; i += 256u) {
                float h = x_row[i] + (res_in_row ? res_in_row[i] : 0.0f);
                dot += h * uk[i];
            }
            dot = block_reduce_sum_256(dot, s_warp);
            if (tid == 0u) {
                float sc = abl_scales ? abl_scales[k] : 1.0f;
                s_coeff[k] = dot * sc;
            }
            __syncthreads();
        }
    }

    float sq = 0.0f;
    for (u32 i = tid; i < hidden_size; i += 256u) {
        float h = x_row[i] + (res_in_row ? res_in_row[i] : 0.0f);
        if (abl_u && abl_rank > 0u) {
            for (u32 k = 0u; k < abl_rank; ++k) {
                h -= s_coeff[k] * abl_u[(u64)k * hidden_size + i];
            }
        }
        if (use_smem) s_h[i] = h;
        sq += h * h;
    }
    sq = block_reduce_sum_256(sq, s_warp);
    float inv_rms = rsqrtf(sq / (float)hidden_size + eps);

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float h;
        if (use_smem) {
            h = s_h[i];
        } else {
            h = x_row[i] + (res_in_row ? res_in_row[i] : 0.0f);
            if (abl_u && abl_rank > 0u) {
                for (u32 k = 0u; k < abl_rank; ++k) {
                    h -= s_coeff[k] * abl_u[(u64)k * hidden_size + i];
                }
            }
        }
        if (res_out_row) res_out_row[i] = h;
        out_row[i] = (h * inv_rms) * weight[i];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void rmsnorm_bf16(
    const u16* x,
    const u16* weight,
    u16* out,
    const u16* residual_in,
    u16* residual_out,
    const float* abl_u,
    const float* abl_scales,
    u32 rows,
    u32 hidden_size,
    u32 abl_rank,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    __shared__ float s_coeff[64];
    extern __shared__ float s_h[];
    bool use_smem = (hidden_size <= 8192u);

    const u16* x_row = x + (u64)row * hidden_size;
    u16* out_row = out + (u64)row * hidden_size;
    const u16* res_in_row = residual_in ? (residual_in + (u64)row * hidden_size) : 0;
    u16* res_out_row = residual_out ? (residual_out + (u64)row * hidden_size) : 0;

    if (abl_u && abl_rank > 0u) {
        for (u32 k = 0u; k < abl_rank; ++k) {
            const float* uk = abl_u + (u64)k * hidden_size;
            float dot = 0.0f;
            for (u32 i = tid; i < hidden_size; i += 256u) {
                float h = bf16_to_f32(x_row[i]) + (res_in_row ? bf16_to_f32(res_in_row[i]) : 0.0f);
                dot += h * uk[i];
            }
            dot = block_reduce_sum_256(dot, s_warp);
            if (tid == 0u) {
                float sc = abl_scales ? abl_scales[k] : 1.0f;
                s_coeff[k] = dot * sc;
            }
            __syncthreads();
        }
    }

    float sq = 0.0f;
    for (u32 i = tid; i < hidden_size; i += 256u) {
        float h = bf16_to_f32(x_row[i]) + (res_in_row ? bf16_to_f32(res_in_row[i]) : 0.0f);
        if (abl_u && abl_rank > 0u) {
            for (u32 k = 0u; k < abl_rank; ++k) {
                h -= s_coeff[k] * abl_u[(u64)k * hidden_size + i];
            }
        }
        if (use_smem) s_h[i] = h;
        sq += h * h;
    }
    sq = block_reduce_sum_256(sq, s_warp);
    float inv_rms = rsqrtf(sq / (float)hidden_size + eps);

    for (u32 i = tid; i < hidden_size; i += 256u) {
        float h;
        if (use_smem) {
            h = s_h[i];
        } else {
            h = bf16_to_f32(x_row[i]) + (res_in_row ? bf16_to_f32(res_in_row[i]) : 0.0f);
            if (abl_u && abl_rank > 0u) {
                for (u32 k = 0u; k < abl_rank; ++k) {
                    h -= s_coeff[k] * abl_u[(u64)k * hidden_size + i];
                }
            }
        }
        if (res_out_row) res_out_row[i] = f32_to_bf16(h);
        out_row[i] = f32_to_bf16((h * inv_rms) * bf16_to_f32(weight[i]));
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void rope_inplace_f32(
    float* q,
    float* k,
    const i32* positions,
    u32 num_tokens,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 rotary_dim,
    i32 pos_offset,
    float rope_theta,
    u32 interleaved,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    u32 h = blockIdx.y;
    if (tok >= num_tokens) return;
    float* vec = 0;
    if (h < num_q_heads) {
        vec = q + ((u64)tok * num_q_heads + h) * head_dim;
    } else if (k && (h - num_q_heads) < num_kv_heads) {
        u32 kh = h - num_q_heads;
        vec = k + ((u64)tok * num_kv_heads + kh) * head_dim;
    } else {
        return;
    }
    i32 pos = positions ? positions[tok] : (pos_offset + (i32)tok);
    u32 half = rotary_dim >> 1;
    for (u32 i = threadIdx.x; i < half; i += blockDim.x) {
        double freq = pow((double)rope_theta, -2.0 * (double)i / (double)rotary_dim);
        double angle = (double)pos * freq;
        float c = (float)cos(angle);
        float s = (float)sin(angle);
        u32 idx0 = interleaved ? (2u * i) : i;
        u32 idx1 = interleaved ? (2u * i + 1u) : (i + half);
        float x0 = vec[idx0];
        float x1 = vec[idx1];
        vec[idx0] = x0 * c - x1 * s;
        vec[idx1] = x0 * s + x1 * c;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void rope_inplace_bf16(
    u16* q,
    u16* k,
    const i32* positions,
    u32 num_tokens,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 rotary_dim,
    i32 pos_offset,
    float rope_theta,
    u32 interleaved,
    u32 pdl
) {
    pdl_wait(pdl);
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
    i32 pos = positions ? positions[tok] : (pos_offset + (i32)tok);
    u32 half = rotary_dim >> 1;
    for (u32 i = threadIdx.x; i < half; i += blockDim.x) {
        double freq = pow((double)rope_theta, -2.0 * (double)i / (double)rotary_dim);
        double angle = (double)pos * freq;
        float c = (float)cos(angle);
        float s = (float)sin(angle);
        u32 idx0 = interleaved ? (2u * i) : i;
        u32 idx1 = interleaved ? (2u * i + 1u) : (i + half);
        float x0 = bf16_to_f32(vec[idx0]);
        float x1 = bf16_to_f32(vec[idx1]);
        vec[idx0] = f32_to_bf16(x0 * c - x1 * s);
        vec[idx1] = f32_to_bf16(x0 * s + x1 * c);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    u32 n,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    for (u32 i = idx; i < n; i += stride) {
        float g = gate[i];
        float u = up[i];
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * u;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void swiglu_bf16(
    const u16* gate,
    const u16* up,
    u16* out,
    u32 n,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    for (u32 i = idx; i < n; i += stride) {
        float g = bf16_to_f32(gate[i]);
        float u = bf16_to_f32(up[i]);
        float silu = g / (1.0f + expf(-g));
        out[i] = f32_to_bf16(silu * u);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void decode_gemv_bf16_f32(
    const u16* x,
    const u16* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    const u16* w_row = w + (u64)row * k;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    u32 k_vec = k & ~3u;
    for (u32 j = lane * 4u; j < k_vec; j += 128u) {
        u16 w0 = w_row[j];
        u16 w1 = w_row[j + 1u];
        u16 w2 = w_row[j + 2u];
        u16 w3 = w_row[j + 3u];
        float fw0 = bf16_to_f32(w0);
        float fw1 = bf16_to_f32(w1);
        float fw2 = bf16_to_f32(w2);
        float fw3 = bf16_to_f32(w3);

        const u16* x0 = x + j;
        acc0 += fw0 * bf16_to_f32(x0[0]) + fw1 * bf16_to_f32(x0[1]) +
                fw2 * bf16_to_f32(x0[2]) + fw3 * bf16_to_f32(x0[3]);
        if (m > 1u) {
            const u16* x1 = x + k + j;
            acc1 += fw0 * bf16_to_f32(x1[0]) + fw1 * bf16_to_f32(x1[1]) +
                    fw2 * bf16_to_f32(x1[2]) + fw3 * bf16_to_f32(x1[3]);
        }
        if (m > 2u) {
            const u16* x2 = x + (u64)2u * k + j;
            acc2 += fw0 * bf16_to_f32(x2[0]) + fw1 * bf16_to_f32(x2[1]) +
                    fw2 * bf16_to_f32(x2[2]) + fw3 * bf16_to_f32(x2[3]);
        }
        if (m > 3u) {
            const u16* x3 = x + (u64)3u * k + j;
            acc3 += fw0 * bf16_to_f32(x3[0]) + fw1 * bf16_to_f32(x3[1]) +
                    fw2 * bf16_to_f32(x3[2]) + fw3 * bf16_to_f32(x3[3]);
        }
    }
    for (u32 j = k_vec + lane; j < k; j += 32u) {
        float fw = bf16_to_f32(w_row[j]);
        acc0 += fw * bf16_to_f32(x[j]);
        if (m > 1u) acc1 += fw * bf16_to_f32(x[k + j]);
        if (m > 2u) acc2 += fw * bf16_to_f32(x[(u64)2u * k + j]);
        if (m > 3u) acc3 += fw * bf16_to_f32(x[(u64)3u * k + j]);
    }

    acc0 = warp_reduce_sum(acc0);
    if (m > 1u) acc1 = warp_reduce_sum(acc1);
    if (m > 2u) acc2 = warp_reduce_sum(acc2);
    if (m > 3u) acc3 = warp_reduce_sum(acc3);

    if (lane == 0u) {
        y[row] = acc0;
        if (m > 1u) y[(u64)n + row] = acc1;
        if (m > 2u) y[(u64)2u * n + row] = acc2;
        if (m > 3u) y[(u64)3u * n + row] = acc3;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void decode_gemv_bf16_bf16(
    const u16* x,
    const u16* w,
    u16* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    const u16* w_row = w + (u64)row * k;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (u32 j = lane; j < k; j += 32u) {
        float fw = bf16_to_f32(w_row[j]);
        acc0 += fw * bf16_to_f32(x[j]);
        if (m > 1u) acc1 += fw * bf16_to_f32(x[k + j]);
        if (m > 2u) acc2 += fw * bf16_to_f32(x[(u64)2u * k + j]);
        if (m > 3u) acc3 += fw * bf16_to_f32(x[(u64)3u * k + j]);
    }

    acc0 = warp_reduce_sum(acc0);
    if (m > 1u) acc1 = warp_reduce_sum(acc1);
    if (m > 2u) acc2 = warp_reduce_sum(acc2);
    if (m > 3u) acc3 = warp_reduce_sum(acc3);

    if (lane == 0u) {
        y[row] = f32_to_bf16(acc0);
        if (m > 1u) y[(u64)n + row] = f32_to_bf16(acc1);
        if (m > 2u) y[(u64)2u * n + row] = f32_to_bf16(acc2);
        if (m > 3u) y[(u64)3u * n + row] = f32_to_bf16(acc3);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void decode_gemv_q8_0_f32(
    const float* x,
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
    u32 row = blockIdx.x * 4u + warp_id;
    if (row >= n) return;

    u32 n_blocks = k >> 5;
    const u8* w_row = w + (u64)row * (u64)n_blocks * 34ull;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (u32 b = 0u; b < n_blocks; ++b) {
        const u8* blk = w_row + (u64)b * 34ull;
        float d = 0.0f;
        if (lane == 0u) {
            u16 h = (u16)blk[0] | ((u16)blk[1] << 8);
            d = f16_to_f32(h);
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        float fw = d * (float)((i8)blk[2u + lane]);
        u32 col = b * 32u + lane;
        acc0 += fw * x[col];
        if (m > 1u) acc1 += fw * x[k + col];
        if (m > 2u) acc2 += fw * x[(u64)2u * k + col];
        if (m > 3u) acc3 += fw * x[(u64)3u * k + col];
    }

    acc0 = warp_reduce_sum(acc0);
    if (m > 1u) acc1 = warp_reduce_sum(acc1);
    if (m > 2u) acc2 = warp_reduce_sum(acc2);
    if (m > 3u) acc3 = warp_reduce_sum(acc3);

    if (lane == 0u) {
        y[row] = acc0;
        if (m > 1u) y[(u64)n + row] = acc1;
        if (m > 2u) y[(u64)2u * n + row] = acc2;
        if (m > 3u) y[(u64)3u * n + row] = acc3;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void kv_cache_append_f32_to_bf16(
    const float* k_in,
    const float* v_in,
    u16* k_cache,
    u16* v_cache,
    const u32* block_table,
    u32 num_tokens,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    u32 start_pos
) {
    u32 tok = blockIdx.x;
    u32 kh = blockIdx.y;
    if (tok >= num_tokens || kh >= num_kv_heads) return;
    u32 pos = start_pos + tok;
    u32 page_id = block_table[pos / page_size];
    u32 page_off = pos % page_size;
    u64 src_base = ((u64)tok * num_kv_heads + kh) * head_dim;
    u64 dst_base = (((u64)page_id * num_kv_heads + kh) * page_size + page_off) * head_dim;
    for (u32 d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_cache[dst_base + d] = f32_to_bf16(k_in[src_base + d]);
        v_cache[dst_base + d] = f32_to_bf16(v_in[src_base + d]);
    }
}

extern "C" __global__ void kv_cache_append_bf16_to_bf16(
    const u16* k_in,
    const u16* v_in,
    u16* k_cache,
    u16* v_cache,
    const u32* block_table,
    u32 num_tokens,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    u32 start_pos
) {
    u32 tok = blockIdx.x;
    u32 kh = blockIdx.y;
    if (tok >= num_tokens || kh >= num_kv_heads) return;
    u32 pos = start_pos + tok;
    u32 page_id = block_table[pos / page_size];
    u32 page_off = pos % page_size;
    u64 src_base = ((u64)tok * num_kv_heads + kh) * head_dim;
    u64 dst_base = (((u64)page_id * num_kv_heads + kh) * page_size + page_off) * head_dim;
    for (u32 d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_cache[dst_base + d] = k_in[src_base + d];
        v_cache[dst_base + d] = v_in[src_base + d];
    }
}

extern "C" __global__ void kv_cache_append_f32_to_fp8(
    const float* k_in,
    const float* v_in,
    u8* k_cache,
    u8* v_cache,
    const u32* block_table,
    u32 num_tokens,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    u32 start_pos,
    float inv_k_scale,
    float inv_v_scale
) {
    u32 tok = blockIdx.x;
    u32 kh = blockIdx.y;
    if (tok >= num_tokens || kh >= num_kv_heads) return;
    u32 pos = start_pos + tok;
    u32 page_id = block_table[pos / page_size];
    u32 page_off = pos % page_size;
    u64 src_base = ((u64)tok * num_kv_heads + kh) * head_dim;
    u64 dst_base = (((u64)page_id * num_kv_heads + kh) * page_size + page_off) * head_dim;
    for (u32 d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_cache[dst_base + d] = f32_to_fp8_e4m3(k_in[src_base + d] * inv_k_scale);
        v_cache[dst_base + d] = f32_to_fp8_e4m3(v_in[src_base + d] * inv_v_scale);
    }
}

extern "C" __global__ void kv_cache_append_bf16_to_fp8(
    const u16* k_in,
    const u16* v_in,
    u8* k_cache,
    u8* v_cache,
    const u32* block_table,
    u32 num_tokens,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    u32 start_pos,
    float inv_k_scale,
    float inv_v_scale
) {
    u32 tok = blockIdx.x;
    u32 kh = blockIdx.y;
    if (tok >= num_tokens || kh >= num_kv_heads) return;
    u32 pos = start_pos + tok;
    u32 page_id = block_table[pos / page_size];
    u32 page_off = pos % page_size;
    u64 src_base = ((u64)tok * num_kv_heads + kh) * head_dim;
    u64 dst_base = (((u64)page_id * num_kv_heads + kh) * page_size + page_off) * head_dim;
    for (u32 d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_cache[dst_base + d] = f32_to_fp8_e4m3(bf16_to_f32(k_in[src_base + d]) * inv_k_scale);
        v_cache[dst_base + d] = f32_to_fp8_e4m3(bf16_to_f32(v_in[src_base + d]) * inv_v_scale);
    }
}

extern "C" __global__ void paged_gqa_attention_f32_bf16(
    const float* q,
    const u16* k_cache,
    const u16* v_cache,
    const u32* block_table,
    float* out,
    u32 q_len,
    u32 past_len,
    u32 total_kv_len,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    float scale,
    u32 causal,
    u32 sliding_window,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 qh = blockIdx.x;
    u32 tq = blockIdx.y;
    if (qh >= num_q_heads || tq >= q_len) return;
    u32 gqa_ratio = num_q_heads / num_kv_heads;
    u32 kvh = qh / gqa_ratio;
    u32 kv_end = causal ? (past_len + tq + 1u) : total_kv_len;
    if (kv_end > total_kv_len) kv_end = total_kv_len;
    u32 kv_start = (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    const float* q_ptr = q + ((u64)tq * num_q_heads + qh) * head_dim;
    float q_reg[8];
    float o_acc[8];
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        o_acc[j] = 0.0f;
    }

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;

    for (u32 t = kv_start + warp_id; t < kv_end; t += 4u) {
        u32 page_id = block_table[t / page_size];
        u32 page_off = t % page_size;
        u64 kv_base = (((u64)page_id * num_kv_heads + kvh) * page_size + page_off) * head_dim;
        float dot = 0.0f;
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                dot += q_reg[j] * bf16_to_f32(k_cache[kv_base + d]);
            }
        }
        float score = warp_reduce_sum(dot) * scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                o_acc[j] = o_acc[j] * alpha + p * bf16_to_f32(v_cache[kv_base + d]);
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
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        if (d < head_dim) {
            sm_o[warp_id][d] = o_acc[j];
        }
    }
    __syncthreads();

    float* out_ptr = out + ((u64)tq * num_q_heads + qh) * head_dim;
    for (u32 d = tid; d < head_dim; d += 128u) {
        float m_glob = -3.402823466e+38f;
        for (u32 w = 0u; w < 4u; ++w) {
            if (sm_l[w] > 0.0f) m_glob = fmaxf(m_glob, sm_m[w]);
        }
        float l_glob = 0.0f;
        float o_glob = 0.0f;
        for (u32 w = 0u; w < 4u; ++w) {
            if (sm_l[w] > 0.0f) {
                float c = expf(sm_m[w] - m_glob);
                l_glob += sm_l[w] * c;
                o_glob += sm_o[w][d] * c;
            }
        }
        out_ptr[d] = (l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void paged_gqa_attention_bf16_bf16(
    const u16* q,
    const u16* k_cache,
    const u16* v_cache,
    const u32* block_table,
    u16* out,
    u32 q_len,
    u32 past_len,
    u32 total_kv_len,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 page_size,
    float scale,
    u32 causal,
    u32 sliding_window,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 qh = blockIdx.x;
    u32 tq = blockIdx.y;
    if (qh >= num_q_heads || tq >= q_len) return;
    u32 gqa_ratio = num_q_heads / num_kv_heads;
    u32 kvh = qh / gqa_ratio;
    u32 kv_end = causal ? (past_len + tq + 1u) : total_kv_len;
    if (kv_end > total_kv_len) kv_end = total_kv_len;
    u32 kv_start = (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    const u16* q_ptr = q + ((u64)tq * num_q_heads + qh) * head_dim;
    float q_reg[8];
    float o_acc[8];
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        o_acc[j] = 0.0f;
    }

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;

    for (u32 t = kv_start + warp_id; t < kv_end; t += 4u) {
        u32 page_id = block_table[t / page_size];
        u32 page_off = t % page_size;
        u64 kv_base = (((u64)page_id * num_kv_heads + kvh) * page_size + page_off) * head_dim;
        float dot = 0.0f;
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                dot += q_reg[j] * bf16_to_f32(k_cache[kv_base + d]);
            }
        }
        float score = warp_reduce_sum(dot) * scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                o_acc[j] = o_acc[j] * alpha + p * bf16_to_f32(v_cache[kv_base + d]);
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
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        if (d < head_dim) {
            sm_o[warp_id][d] = o_acc[j];
        }
    }
    __syncthreads();

    u16* out_ptr = out + ((u64)tq * num_q_heads + qh) * head_dim;
    for (u32 d = tid; d < head_dim; d += 128u) {
        float m_glob = -3.402823466e+38f;
        for (u32 w = 0u; w < 4u; ++w) {
            if (sm_l[w] > 0.0f) m_glob = fmaxf(m_glob, sm_m[w]);
        }
        float l_glob = 0.0f;
        float o_glob = 0.0f;
        for (u32 w = 0u; w < 4u; ++w) {
            if (sm_l[w] > 0.0f) {
                float c = expf(sm_m[w] - m_glob);
                l_glob += sm_l[w] * c;
                o_glob += sm_o[w][d] * c;
            }
        }
        out_ptr[d] = f32_to_bf16((l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void paged_gqa_attention_f32_fp8(
    const float* q,
    const u8* k_cache,
    const u8* v_cache,
    const u32* block_table,
    float* out,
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
    u32 sliding_window,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 qh = blockIdx.x;
    u32 tq = blockIdx.y;
    if (qh >= num_q_heads || tq >= q_len) return;
    u32 gqa_ratio = num_q_heads / num_kv_heads;
    u32 kvh = qh / gqa_ratio;
    u32 kv_end = causal ? (past_len + tq + 1u) : total_kv_len;
    if (kv_end > total_kv_len) kv_end = total_kv_len;
    u32 kv_start = (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    const float* q_ptr = q + ((u64)tq * num_q_heads + qh) * head_dim;
    float q_reg[8];
    float o_acc[8];
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        o_acc[j] = 0.0f;
    }

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float qk_scale = scale * k_scale;

    for (u32 t = kv_start + warp_id; t < kv_end; t += 4u) {
        u32 page_id = block_table[t / page_size];
        u32 page_off = t % page_size;
        u64 kv_base = (((u64)page_id * num_kv_heads + kvh) * page_size + page_off) * head_dim;
        float dot = 0.0f;
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                dot += q_reg[j] * fp8_e4m3_to_f32(k_cache[kv_base + d]);
            }
        }
        float score = warp_reduce_sum(dot) * qk_scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                o_acc[j] = o_acc[j] * alpha + p * (fp8_e4m3_to_f32(v_cache[kv_base + d]) * v_scale);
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
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        if (d < head_dim) {
            sm_o[warp_id][d] = o_acc[j];
        }
    }
    __syncthreads();

    float* out_ptr = out + ((u64)tq * num_q_heads + qh) * head_dim;
    for (u32 d = tid; d < head_dim; d += 128u) {
        float m_glob = -3.402823466e+38f;
        for (u32 w = 0u; w < 4u; ++w) {
            if (sm_l[w] > 0.0f) m_glob = fmaxf(m_glob, sm_m[w]);
        }
        float l_glob = 0.0f;
        float o_glob = 0.0f;
        for (u32 w = 0u; w < 4u; ++w) {
            if (sm_l[w] > 0.0f) {
                float c = expf(sm_m[w] - m_glob);
                l_glob += sm_l[w] * c;
                o_glob += sm_o[w][d] * c;
            }
        }
        out_ptr[d] = (l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void paged_gqa_attention_bf16_fp8(
    const u16* q,
    const u8* k_cache,
    const u8* v_cache,
    const u32* block_table,
    u16* out,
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
    u32 sliding_window,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 qh = blockIdx.x;
    u32 tq = blockIdx.y;
    if (qh >= num_q_heads || tq >= q_len) return;
    u32 gqa_ratio = num_q_heads / num_kv_heads;
    u32 kvh = qh / gqa_ratio;
    u32 kv_end = causal ? (past_len + tq + 1u) : total_kv_len;
    if (kv_end > total_kv_len) kv_end = total_kv_len;
    u32 kv_start = (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    const u16* q_ptr = q + ((u64)tq * num_q_heads + qh) * head_dim;
    float q_reg[8];
    float o_acc[8];
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        o_acc[j] = 0.0f;
    }

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float qk_scale = scale * k_scale;

    for (u32 t = kv_start + warp_id; t < kv_end; t += 4u) {
        u32 page_id = block_table[t / page_size];
        u32 page_off = t % page_size;
        u64 kv_base = (((u64)page_id * num_kv_heads + kvh) * page_size + page_off) * head_dim;
        float dot = 0.0f;
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                dot += q_reg[j] * fp8_e4m3_to_f32(k_cache[kv_base + d]);
            }
        }
        float score = warp_reduce_sum(dot) * qk_scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = lane + j * 32u;
            if (d < head_dim) {
                o_acc[j] = o_acc[j] * alpha + p * (fp8_e4m3_to_f32(v_cache[kv_base + d]) * v_scale);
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
    for (u32 j = 0u; j < 8u; ++j) {
        u32 d = lane + j * 32u;
        if (d < head_dim) {
            sm_o[warp_id][d] = o_acc[j];
        }
    }
    __syncthreads();

    u16* out_ptr = out + ((u64)tq * num_q_heads + qh) * head_dim;
    for (u32 d = tid; d < head_dim; d += 128u) {
        float m_glob = -3.402823466e+38f;
        for (u32 w = 0u; w < 4u; ++w) {
            if (sm_l[w] > 0.0f) m_glob = fmaxf(m_glob, sm_m[w]);
        }
        float l_glob = 0.0f;
        float o_glob = 0.0f;
        for (u32 w = 0u; w < 4u; ++w) {
            if (sm_l[w] > 0.0f) {
                float c = expf(sm_m[w] - m_glob);
                l_glob += sm_l[w] * c;
                o_glob += sm_o[w][d] * c;
            }
        }
        out_ptr[d] = f32_to_bf16((l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void embed_lookup_f32(
    const float* table,
    const u32* token_ids,
    float* out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) return;
    u32 id = token_ids[tok];
    float* dst = out + (u64)tok * hidden_size;
    u32 base = blockIdx.y * blockDim.x + threadIdx.x;
    if (base >= hidden_size) return;
    if (id < vocab_size) {
        dst[base] = table[(u64)id * hidden_size + base];
    } else {
        dst[base] = 0.0f;
    }
}

extern "C" __global__ void embed_lookup_bf16(
    const u16* table,
    const u32* token_ids,
    u16* out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) return;
    u32 id = token_ids[tok];
    u16* dst = out + (u64)tok * hidden_size;
    u32 base = blockIdx.y * blockDim.x + threadIdx.x;
    if (base >= hidden_size) return;
    if (id < vocab_size) {
        dst[base] = table[(u64)id * hidden_size + base];
    } else {
        dst[base] = 0u;
    }
}

extern "C" __global__ void embed_lookup_bf16_to_f32(
    const u16* table,
    const u32* token_ids,
    float* out,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size
) {
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) return;
    u32 id = token_ids[tok];
    float* dst = out + (u64)tok * hidden_size;
    u32 base = blockIdx.y * blockDim.x + threadIdx.x;
    if (base >= hidden_size) return;
    if (id < vocab_size) {
        dst[base] = bf16_to_f32(table[(u64)id * hidden_size + base]);
    } else {
        dst[base] = 0.0f;
    }
}

extern "C" __global__ void softmax_f32(
    const float* input,
    float* output,
    u32 rows,
    u32 cols,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    const float* x = input + (u64)row * cols;
    float* y = output + (u64)row * cols;

    float local_max = -3.402823466e+38f;
    for (u32 i = tid; i < cols; i += 256u) {
        local_max = fmaxf(local_max, x[i]);
    }
    float row_max = block_reduce_max_256(local_max, s_warp);

    float local_sum = 0.0f;
    for (u32 i = tid; i < cols; i += 256u) {
        local_sum += expf(x[i] - row_max);
    }
    float row_sum = block_reduce_sum_256(local_sum, s_warp);
    float inv_sum = 1.0f / row_sum;

    for (u32 i = tid; i < cols; i += 256u) {
        y[i] = expf(x[i] - row_max) * inv_sum;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void softmax_bf16(
    const u16* input,
    u16* output,
    u32 rows,
    u32 cols,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    const u16* x = input + (u64)row * cols;
    u16* y = output + (u64)row * cols;

    float local_max = -3.402823466e+38f;
    for (u32 i = tid; i < cols; i += 256u) {
        local_max = fmaxf(local_max, bf16_to_f32(x[i]));
    }
    float row_max = block_reduce_max_256(local_max, s_warp);

    float local_sum = 0.0f;
    for (u32 i = tid; i < cols; i += 256u) {
        local_sum += expf(bf16_to_f32(x[i]) - row_max);
    }
    float row_sum = block_reduce_sum_256(local_sum, s_warp);
    float inv_sum = 1.0f / row_sum;

    for (u32 i = tid; i < cols; i += 256u) {
        y[i] = f32_to_bf16(expf(bf16_to_f32(x[i]) - row_max) * inv_sum);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void argmax_f32(
    const float* logits,
    u32* out_idx,
    float* out_val,
    u32 rows,
    u32 cols
) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    const float* x = logits + (u64)row * cols;

    float best_v = -3.402823466e+38f;
    u32 best_i = 0xffffffffu;
    for (u32 i = tid; i < cols; i += 256u) {
        float v = x[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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

    __shared__ float s_v[8];
    __shared__ u32 s_i[8];
    if ((tid & 31u) == 0u) {
        s_v[tid >> 5] = best_v;
        s_i[tid >> 5] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float gv = s_v[0];
        u32 gi = s_i[0];
        for (u32 w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) {
                gv = s_v[w];
                gi = s_i[w];
            }
        }
        out_idx[row] = gi;
        if (out_val) out_val[row] = gv;
    }
}

extern "C" __global__ void argmax_bf16(
    const u16* logits,
    u32* out_idx,
    float* out_val,
    u32 rows,
    u32 cols
) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    const u16* x = logits + (u64)row * cols;

    float best_v = -3.402823466e+38f;
    u32 best_i = 0xffffffffu;
    for (u32 i = tid; i < cols; i += 256u) {
        float v = bf16_to_f32(x[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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

    __shared__ float s_v[8];
    __shared__ u32 s_i[8];
    if ((tid & 31u) == 0u) {
        s_v[tid >> 5] = best_v;
        s_i[tid >> 5] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float gv = s_v[0];
        u32 gi = s_i[0];
        for (u32 w = 1u; w < 8u; ++w) {
            if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) {
                gv = s_v[w];
                gi = s_i[w];
            }
        }
        out_idx[row] = gi;
        if (out_val) out_val[row] = gv;
    }
}

extern "C" __global__ void add_bias_f32(
    float* x,
    const float* bias,
    u32 rows,
    u32 cols,
    u32 pdl
) {
    pdl_wait(pdl);
    u64 total = (u64)rows * cols;
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = idx; i < total; i += stride) {
        x[i] += bias[i % cols];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void add_bias_bf16(
    u16* x,
    const u16* bias,
    u32 rows,
    u32 cols,
    u32 pdl
) {
    pdl_wait(pdl);
    u64 total = (u64)rows * cols;
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = idx; i < total; i += stride) {
        x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(bias[i % cols]));
    }
    pdl_launch_dependents(pdl);
}
"#;

pub const SM120_MMA_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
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

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 smem_addr = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src));
#else
    (void)dst;
    (void)src;
#endif
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ u32 load_u32_e4m3(const u8* mat, u32 row, u32 max_rows, u32 k_off, u32 k) {
    if (row >= max_rows || k_off >= k) return 0u;
    const u8* p = mat + (u64)row * k + k_off;
    u32 b0 = (u32)p[0];
    u32 b1 = (k_off + 1u < k) ? (u32)p[1] : 0u;
    u32 b2 = (k_off + 2u < k) ? (u32)p[2] : 0u;
    u32 b3 = (k_off + 3u < k) ? (u32)p[3] : 0u;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

extern "C" __global__ void decode_gemv_fp8_qmma_f32(
    const u8* x,
    const u8* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    float scale,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32 n_base = blockIdx.x * 16u;
    if (n_base >= n) return;

    u32 row0 = n_base + group;
    u32 row1 = n_base + group + 8u;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    const u32 sfa = 0x7f7f7f7fu;
    const u32 sfb = 0x7f7f7f7fu;

    for (u32 k_base = warp_id * 32u; k_base < k; k_base += 128u) {
        u32 a0 = load_u32_e4m3(w, row0, n, k_base + tid * 4u, k);
        u32 a1 = load_u32_e4m3(w, row1, n, k_base + tid * 4u, k);
        u32 a2 = load_u32_e4m3(w, row0, n, k_base + 16u + tid * 4u, k);
        u32 a3 = load_u32_e4m3(w, row1, n, k_base + 16u + tid * 4u, k);

        u32 b0 = (group < m) ? load_u32_e4m3(x, group, m, k_base + tid * 4u, k) : 0u;
        u32 b1 = (group < m) ? load_u32_e4m3(x, group, m, k_base + 16u + tid * 4u, k) : 0u;

        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );
    }

    __shared__ float smem_c[4][16][4];
    u32 col0 = tid * 2u;
    u32 col1 = tid * 2u + 1u;
    if (col0 < 4u) {
        smem_c[warp_id][group][col0] = c0;
        smem_c[warp_id][group + 8u][col0] = c2;
    }
    if (col1 < 4u) {
        smem_c[warp_id][group][col1] = c1;
        smem_c[warp_id][group + 8u][col1] = c3;
    }
    __syncthreads();

    u32 total = 16u * m;
    if (threadIdx.x < total) {
        u32 r = threadIdx.x & 15u;
        u32 mi = threadIdx.x >> 4;
        if (n_base + r < n) {
            float sum = smem_c[0][r][mi] + smem_c[1][r][mi] + smem_c[2][r][mi] + smem_c[3][r][mi];
            y[(u64)mi * n + n_base + r] = sum * scale;
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float e8m0_to_f32_dev(u8 e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(((u32)e) << 23);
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
    u32 sign = (s < 0.0f) ? 8u : 0u;
    float a = fabsf(s);
    u32 code;
    float mag;
    if (a < 0.25f) {
        code = 0u;
        mag = 0.0f;
    } else if (a < 0.75f) {
        code = 1u;
        mag = 0.5f;
    } else if (a < 1.25f) {
        code = 2u;
        mag = 1.0f;
    } else if (a < 1.75f) {
        code = 3u;
        mag = 1.5f;
    } else if (a < 2.5f) {
        code = 4u;
        mag = 2.0f;
    } else if (a < 3.5f) {
        code = 5u;
        mag = 3.0f;
    } else if (a < 5.0f) {
        code = 6u;
        mag = 4.0f;
    } else {
        code = 7u;
        mag = 6.0f;
    }
    dequant_unit = sign ? -mag : mag;
    return sign | code;
}

__device__ __forceinline__ u32 load_mxfp4_u32_block(
    const u8* mat,
    u32 row,
    u32 max_rows,
    u32 blk_idx,
    u32 n_blocks,
    u32 tid
) {
    if (row >= max_rows || blk_idx >= n_blocks) return 0u;
    const u8* blk = mat + ((u64)row * n_blocks + blk_idx) * 17ull;
    u32 shift = (tid >> 1) * 4u;
    u32 off = 1u + ((tid & 1u) * 8u);
    u32 packed = 0u;
    for (u32 i = 0u; i < 8u; ++i) {
        u32 nib = ((u32)blk[off + i] >> shift) & 0x0fu;
        packed |= (nib << (i * 4u));
    }
    return packed;
}

__device__ __forceinline__ u8 load_mxfp4_scale_block(
    const u8* mat,
    u32 row,
    u32 max_rows,
    u32 blk_idx,
    u32 n_blocks
) {
    if (row >= max_rows || blk_idx >= n_blocks) return 0x7fu;
    const u8* blk = mat + ((u64)row * n_blocks + blk_idx) * 17ull;
    return blk[0];
}

extern "C" __global__ void decode_gemv_mxfp4_quant_mma_f32(
    const u8* x,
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
    u32 n_base = blockIdx.x * 16u;
    if (n_base >= n) return;

    u32 n_blocks = k >> 5;
    u32 row0 = n_base + group;
    u32 row1 = n_base + group + 8u;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (u32 blk0 = warp_id * 2u; blk0 < n_blocks; blk0 += 8u) {
        u32 blk1 = blk0 + 1u;
        u32 a0 = load_mxfp4_u32_block(w, row0, n, blk0, n_blocks, tid);
        u32 a1 = load_mxfp4_u32_block(w, row1, n, blk0, n_blocks, tid);
        u32 a2 = load_mxfp4_u32_block(w, row0, n, blk1, n_blocks, tid);
        u32 a3 = load_mxfp4_u32_block(w, row1, n, blk1, n_blocks, tid);

        u32 b0 = load_mxfp4_u32_block(x, group, m, blk0, n_blocks, tid);
        u32 b1 = load_mxfp4_u32_block(x, group, m, blk1, n_blocks, tid);

        u32 sfa_row = (tid == 1u) ? row1 : row0;
        u8 sa0 = load_mxfp4_scale_block(w, sfa_row, n, blk0, n_blocks);
        u8 sa1 = load_mxfp4_scale_block(w, sfa_row, n, blk1, n_blocks);
        u32 sfa = (u32)sa0 | ((u32)sa1 << 8);

        u8 sb0 = load_mxfp4_scale_block(x, group, m, blk0, n_blocks);
        u8 sb1 = load_mxfp4_scale_block(x, group, m, blk1, n_blocks);
        u32 sfb = (u32)sb0 | ((u32)sb1 << 8);

        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );
    }

    __shared__ float smem_c[4][16][4];
    u32 col0 = tid * 2u;
    u32 col1 = tid * 2u + 1u;
    if (col0 < 4u) {
        smem_c[warp_id][group][col0] = c0;
        smem_c[warp_id][group + 8u][col0] = c2;
    }
    if (col1 < 4u) {
        smem_c[warp_id][group][col1] = c1;
        smem_c[warp_id][group + 8u][col1] = c3;
    }
    __syncthreads();

    u32 total = 16u * m;
    if (threadIdx.x < total) {
        u32 r = threadIdx.x & 15u;
        u32 mi = threadIdx.x >> 4;
        if (n_base + r < n) {
            y[(u64)mi * n + n_base + r] =
                smem_c[0][r][mi] + smem_c[1][r][mi] + smem_c[2][r][mi] + smem_c[3][r][mi];
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void decode_gemv_mxfp4_mma_f32(
    const float* x,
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
    u32 n_base = blockIdx.x * 16u;
    if (n_base >= n) return;

    u32 n_blocks = k >> 5;
    u32 row0 = n_base + group;
    u32 row1 = n_base + group + 8u;

    float c0_lo = 0.0f, c1_lo = 0.0f, c2_lo = 0.0f, c3_lo = 0.0f;
    float c0_hi = 0.0f, c1_hi = 0.0f, c2_hi = 0.0f, c3_hi = 0.0f;

    for (u32 blk0 = warp_id * 2u; blk0 < n_blocks; blk0 += 8u) {
        u32 blk1 = blk0 + 1u;
        u32 a0 = load_mxfp4_u32_block(w, row0, n, blk0, n_blocks, tid);
        u32 a1 = load_mxfp4_u32_block(w, row1, n, blk0, n_blocks, tid);
        u32 a2 = load_mxfp4_u32_block(w, row0, n, blk1, n_blocks, tid);
        u32 a3 = load_mxfp4_u32_block(w, row1, n, blk1, n_blocks, tid);

        u32 sfa_row = (tid == 1u) ? row1 : row0;
        u8 sa0 = load_mxfp4_scale_block(w, sfa_row, n, blk0, n_blocks);
        u8 sa1 = load_mxfp4_scale_block(w, sfa_row, n, blk1, n_blocks);
        u32 sfa = (u32)sa0 | ((u32)sa1 << 8);

        u32 b0 = 0u, b1 = 0u;
        u8 sb0 = 0x7fu, sb1 = 0x7fu;
        u32 m_first = (m < 2u) ? m : 2u;
        for (u32 mi = 0u; mi < m_first; ++mi) {
            float r0 = (blk0 * 32u + lane < k) ? x[(u64)mi * k + blk0 * 32u + lane] : 0.0f;
            float r1 = (blk1 < n_blocks && blk1 * 32u + lane < k) ? x[(u64)mi * k + blk1 * 32u + lane] : 0.0f;
            for (u32 term = 0u; term < 3u; ++term) {
                u32 col = mi * 3u + term;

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

                if (group == col) {
                    b0 = p0_t;
                    b1 = p1_t;
                    sb0 = (e0 > 0u) ? e0 : 0x7fu;
                    sb1 = (e1 > 0u) ? e1 : 0x7fu;
                }
            }
        }
        u32 sfb = (u32)sb0 | ((u32)sb1 << 8);

        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
            : "+f"(c0_lo), "+f"(c1_lo), "+f"(c2_lo), "+f"(c3_lo)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );

        if (m > 2u) {
            u32 b0h = 0u, b1h = 0u;
            u8 sb0h = 0x7fu, sb1h = 0x7fu;
            u32 m_rem = m - 2u;
            for (u32 mi = 0u; mi < m_rem; ++mi) {
                u32 tok = mi + 2u;
                float r0 = (blk0 * 32u + lane < k) ? x[(u64)tok * k + blk0 * 32u + lane] : 0.0f;
                float r1 = (blk1 < n_blocks && blk1 * 32u + lane < k) ? x[(u64)tok * k + blk1 * 32u + lane] : 0.0f;
                for (u32 term = 0u; term < 3u; ++term) {
                    u32 col = mi * 3u + term;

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

                    if (group == col) {
                        b0h = p0_t;
                        b1h = p1_t;
                        sb0h = (e0 > 0u) ? e0 : 0x7fu;
                        sb1h = (e1 > 0u) ? e1 : 0x7fu;
                    }
                }
            }
            u32 sfbh = (u32)sb0h | ((u32)sb1h << 8);

            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
                : "+f"(c0_hi), "+f"(c1_hi), "+f"(c2_hi), "+f"(c3_hi)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0h), "r"(b1h), "r"(sfa), "r"(sfbh)
            );
        }
    }

    __shared__ float smem_terms[4][16][8];
    u32 col0 = tid * 2u;
    u32 col1 = tid * 2u + 1u;
    smem_terms[warp_id][group][col0] = c0_lo;
    smem_terms[warp_id][group][col1] = c1_lo;
    smem_terms[warp_id][group + 8u][col0] = c2_lo;
    smem_terms[warp_id][group + 8u][col1] = c3_lo;
    __syncthreads();

    u32 m_first = (m < 2u) ? m : 2u;
    if (threadIdx.x < 16u * m_first) {
        u32 r = threadIdx.x & 15u;
        u32 mi = threadIdx.x >> 4;
        if (n_base + r < n) {
            float sum = 0.0f;
            for (u32 w = 0u; w < 4u; ++w) {
                sum += smem_terms[w][r][mi * 3u]
                     + smem_terms[w][r][mi * 3u + 1u]
                     + smem_terms[w][r][mi * 3u + 2u];
            }
            y[(u64)mi * n + n_base + r] = sum;
        }
    }

    if (m > 2u) {
        __syncthreads();
        smem_terms[warp_id][group][col0] = c0_hi;
        smem_terms[warp_id][group][col1] = c1_hi;
        smem_terms[warp_id][group + 8u][col0] = c2_hi;
        smem_terms[warp_id][group + 8u][col1] = c3_hi;
        __syncthreads();

        u32 m_rem = m - 2u;
        if (threadIdx.x < 16u * m_rem) {
            u32 r = threadIdx.x & 15u;
            u32 mi = threadIdx.x >> 4;
            if (n_base + r < n) {
                float sum = 0.0f;
                for (u32 w = 0u; w < 4u; ++w) {
                    sum += smem_terms[w][r][mi * 3u]
                         + smem_terms[w][r][mi * 3u + 1u]
                         + smem_terms[w][r][mi * 3u + 2u];
                }
                y[(u64)(mi + 2u) * n + n_base + r] = sum;
            }
        }
    }
    pdl_launch_dependents(pdl);
}
"#;
