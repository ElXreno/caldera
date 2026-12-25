use crate::common::check_cu;
use caldera_cuda::{
    CuDevicePtr, CuFunction, CuModule, CuStream, CudaError, CudaRuntime, NvrtcApi, PdlLaunchConfig,
};
use std::ffi::{CString, c_void};
use std::path::Path;

const MISTRAL5_AUX_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

__device__ __forceinline__ void pdl_wait(u32 enable_pdl) {
#if __CUDA_ARCH__ >= 900
    if (enable_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif
}

__device__ __forceinline__ void pdl_launch_dependents(u32 enable_pdl) {
#if __CUDA_ARCH__ >= 900
    if (enable_pdl) {
        asm volatile("griddepcontrol.launch_dependents;" :::);
    }
#endif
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

extern "C" __global__ void aux_f32_to_bf16_vec(
    const float* src,
    u16* dst,
    u64 count,
    u32 pdl
) {
    pdl_wait(pdl);
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = idx; i < count; i += stride) {
        dst[i] = f32_to_bf16(src[i]);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_bf16_to_f32_vec(
    const u16* src,
    float* dst,
    u64 count,
    u32 pdl
) {
    pdl_wait(pdl);
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = idx; i < count; i += stride) {
        dst[i] = bf16_to_f32(src[i]);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_replicate_embd_to_streams(
    const u16* embd_bf16,
    float* streams,
    u32 rows,
    u32 hidden_size,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y;
    u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= hidden_size) return;
    float v = bf16_to_f32(embd_bf16[(u64)row * hidden_size + col]);
    u64 base = (u64)row * 3ull * hidden_size + col;
    streams[base] = v;
    streams[base + hidden_size] = v;
    streams[base + 2ull * hidden_size] = v;
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float bf16_dot8(
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    const float* xm,
    float acc
) {
    float4 a0 = __ldg((const float4*)(xm));
    float4 a1 = __ldg((const float4*)(xm + 4u));
    acc = fmaf(w0, a0.x, acc);
    acc = fmaf(w1, a0.y, acc);
    acc = fmaf(w2, a0.z, acc);
    acc = fmaf(w3, a0.w, acc);
    acc = fmaf(w4, a1.x, acc);
    acc = fmaf(w5, a1.y, acc);
    acc = fmaf(w6, a1.z, acc);
    acc = fmaf(w7, a1.w, acc);
    return acc;
}

template <int WPR, int RPB>
__device__ __forceinline__ void aux_gemv_f32_bf16_f32_impl(
    const float* x,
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
    u32 local_row = (WPR == 1) ? warp_id : (warp_id / (u32)WPR);
    u32 sub_warp = (WPR == 1) ? 0u : (warp_id - local_row * (u32)WPR);
    u32 row = blockIdx.x * (u32)RPB + local_row;
    u32 m_clamped = (m <= 8u) ? m : 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if (row < n) {
        const u16* w_row = w + (u64)row * k;
        if ((k & 7u) == 0u && (((u64)w_row | (u64)x) & 15ull) == 0ull) {
            u32 j_step = (u32)WPR * 256u;
            u32 j_start = (sub_warp * 32u + lane) * 8u;
            if (m_clamped == 1u) {
                for (u32 j = j_start; j < k; j += j_step) {
                    uint4 raw;
                    asm volatile(
                        "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                        : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                        : "l"(w_row + j)
                    );
                    float w0 = bf16_to_f32((u16)(raw.x & 0xffffu));
                    float w1 = bf16_to_f32((u16)(raw.x >> 16));
                    float w2 = bf16_to_f32((u16)(raw.y & 0xffffu));
                    float w3 = bf16_to_f32((u16)(raw.y >> 16));
                    float w4 = bf16_to_f32((u16)(raw.z & 0xffffu));
                    float w5 = bf16_to_f32((u16)(raw.z >> 16));
                    float w6 = bf16_to_f32((u16)(raw.w & 0xffffu));
                    float w7 = bf16_to_f32((u16)(raw.w >> 16));
                    a0 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + j, a0);
                }
            } else if (m_clamped == 2u) {
                for (u32 j = j_start; j < k; j += j_step) {
                    uint4 raw;
                    asm volatile(
                        "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                        : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                        : "l"(w_row + j)
                    );
                    float w0 = bf16_to_f32((u16)(raw.x & 0xffffu));
                    float w1 = bf16_to_f32((u16)(raw.x >> 16));
                    float w2 = bf16_to_f32((u16)(raw.y & 0xffffu));
                    float w3 = bf16_to_f32((u16)(raw.y >> 16));
                    float w4 = bf16_to_f32((u16)(raw.z & 0xffffu));
                    float w5 = bf16_to_f32((u16)(raw.z >> 16));
                    float w6 = bf16_to_f32((u16)(raw.w & 0xffffu));
                    float w7 = bf16_to_f32((u16)(raw.w >> 16));
                    a0 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + j, a0);
                    a1 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + (u64)k + j, a1);
                }
            } else if (m_clamped == 4u) {
                for (u32 j = j_start; j < k; j += j_step) {
                    uint4 raw;
                    asm volatile(
                        "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                        : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                        : "l"(w_row + j)
                    );
                    float w0 = bf16_to_f32((u16)(raw.x & 0xffffu));
                    float w1 = bf16_to_f32((u16)(raw.x >> 16));
                    float w2 = bf16_to_f32((u16)(raw.y & 0xffffu));
                    float w3 = bf16_to_f32((u16)(raw.y >> 16));
                    float w4 = bf16_to_f32((u16)(raw.z & 0xffffu));
                    float w5 = bf16_to_f32((u16)(raw.z >> 16));
                    float w6 = bf16_to_f32((u16)(raw.w & 0xffffu));
                    float w7 = bf16_to_f32((u16)(raw.w >> 16));
                    a0 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + j, a0);
                    a1 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + (u64)k + j, a1);
                    a2 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + 2ull * (u64)k + j, a2);
                    a3 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + 3ull * (u64)k + j, a3);
                }
            } else {
                for (u32 j = j_start; j < k; j += j_step) {
                    uint4 raw;
                    asm volatile(
                        "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                        : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                        : "l"(w_row + j)
                    );
                    float w0 = bf16_to_f32((u16)(raw.x & 0xffffu));
                    float w1 = bf16_to_f32((u16)(raw.x >> 16));
                    float w2 = bf16_to_f32((u16)(raw.y & 0xffffu));
                    float w3 = bf16_to_f32((u16)(raw.y >> 16));
                    float w4 = bf16_to_f32((u16)(raw.z & 0xffffu));
                    float w5 = bf16_to_f32((u16)(raw.z >> 16));
                    float w6 = bf16_to_f32((u16)(raw.w & 0xffffu));
                    float w7 = bf16_to_f32((u16)(raw.w >> 16));
                    if (m_clamped > 0u) a0 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + j, a0);
                    if (m_clamped > 1u) a1 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + (u64)k + j, a1);
                    if (m_clamped > 2u) a2 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + 2ull * (u64)k + j, a2);
                    if (m_clamped > 3u) a3 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + 3ull * (u64)k + j, a3);
                    if (m_clamped > 4u) a4 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + 4ull * (u64)k + j, a4);
                    if (m_clamped > 5u) a5 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + 5ull * (u64)k + j, a5);
                    if (m_clamped > 6u) a6 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + 6ull * (u64)k + j, a6);
                    if (m_clamped > 7u) a7 = bf16_dot8(w0, w1, w2, w3, w4, w5, w6, w7, x + 7ull * (u64)k + j, a7);
                }
            }
        } else {
            u32 j_step = (u32)WPR * 32u;
            u32 j_start = sub_warp * 32u + lane;
            for (u32 j = j_start; j < k; j += j_step) {
                float fw = bf16_to_f32(w_row[j]);
                if (m_clamped > 0u) a0 = fmaf(fw, x[j], a0);
                if (m_clamped > 1u) a1 = fmaf(fw, x[(u64)k + j], a1);
                if (m_clamped > 2u) a2 = fmaf(fw, x[2ull * (u64)k + j], a2);
                if (m_clamped > 3u) a3 = fmaf(fw, x[3ull * (u64)k + j], a3);
                if (m_clamped > 4u) a4 = fmaf(fw, x[4ull * (u64)k + j], a4);
                if (m_clamped > 5u) a5 = fmaf(fw, x[5ull * (u64)k + j], a5);
                if (m_clamped > 6u) a6 = fmaf(fw, x[6ull * (u64)k + j], a6);
                if (m_clamped > 7u) a7 = fmaf(fw, x[7ull * (u64)k + j], a7);
            }
        }
        if (m_clamped > 0u) a0 = warp_reduce_sum(a0);
        if (m_clamped > 1u) a1 = warp_reduce_sum(a1);
        if (m_clamped > 2u) a2 = warp_reduce_sum(a2);
        if (m_clamped > 3u) a3 = warp_reduce_sum(a3);
        if (m_clamped > 4u) a4 = warp_reduce_sum(a4);
        if (m_clamped > 5u) a5 = warp_reduce_sum(a5);
        if (m_clamped > 6u) a6 = warp_reduce_sum(a6);
        if (m_clamped > 7u) a7 = warp_reduce_sum(a7);
    }

    if constexpr (WPR == 1) {
        if (lane == 0u && row < n) {
            if (m_clamped > 0u) y[row] = a0;
            if (m_clamped > 1u) y[(u64)n + row] = a1;
            if (m_clamped > 2u) y[2ull * (u64)n + row] = a2;
            if (m_clamped > 3u) y[3ull * (u64)n + row] = a3;
            if (m_clamped > 4u) y[4ull * (u64)n + row] = a4;
            if (m_clamped > 5u) y[5ull * (u64)n + row] = a5;
            if (m_clamped > 6u) y[6ull * (u64)n + row] = a6;
            if (m_clamped > 7u) y[7ull * (u64)n + row] = a7;
        }
    } else {
        __shared__ float s_red[RPB * WPR * 8];
        if (lane == 0u && local_row < (u32)RPB) {
            u32 base = (local_row * (u32)WPR + sub_warp) * 8u;
            s_red[base + 0u] = a0;
            s_red[base + 1u] = a1;
            s_red[base + 2u] = a2;
            s_red[base + 3u] = a3;
            s_red[base + 4u] = a4;
            s_red[base + 5u] = a5;
            s_red[base + 6u] = a6;
            s_red[base + 7u] = a7;
        }
        __syncthreads();
        u32 total_out = (u32)RPB * m_clamped;
        if (threadIdx.x < total_out) {
            u32 r_loc = threadIdx.x / m_clamped;
            u32 mi = threadIdx.x - r_loc * m_clamped;
            u32 r_glob = blockIdx.x * (u32)RPB + r_loc;
            if (r_glob < n) {
                float sum = 0.0f;
                #pragma unroll
                for (int w_i = 0; w_i < WPR; ++w_i) {
                    sum += s_red[(r_loc * (u32)WPR + (u32)w_i) * 8u + mi];
                }
                y[(u64)mi * (u64)n + (u64)r_glob] = sum;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_gemv_f32_bf16_f32(
    const float* x,
    const u16* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    aux_gemv_f32_bf16_f32_impl<1, 4>(x, w, y, m, n, k, pdl);
}

extern "C" __global__ void aux_gemv_f32_bf16_f32_w4(
    const float* x,
    const u16* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    aux_gemv_f32_bf16_f32_impl<4, 2>(x, w, y, m, n, k, pdl);
}

extern "C" __global__ void aux_gemv_f32_bf16_f32_w8(
    const float* x,
    const u16* w,
    float* y,
    u32 m,
    u32 n,
    u32 k,
    u32 pdl
) {
    aux_gemv_f32_bf16_f32_impl<8, 1>(x, w, y, m, n, k, pdl);
}

extern "C" __global__ void aux_vec_add_f32(
    const float* a,
    const float* b,
    float* out,
    u64 count,
    u32 pdl
) {
    pdl_wait(pdl);
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = idx; i < count; i += stride) {
        out[i] = a[i] + b[i];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_vec_add3_f32(
    const float* a,
    const float* b,
    const float* c,
    float* out,
    u64 count,
    u32 pdl
) {
    pdl_wait(pdl);
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = idx; i < count; i += stride) {
        out[i] = a[i] + b[i] + c[i];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_concat_two_f32(
    const float* a,
    const float* b,
    float* out,
    u32 rows,
    u32 dim_a,
    u32 dim_b,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.y;
    u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    u32 total = dim_a + dim_b;
    if (row >= rows || col >= total) return;
    if (col < dim_a) {
        out[(u64)row * total + col] = a[(u64)row * dim_a + col];
    } else {
        out[(u64)row * total + col] = b[(u64)row * dim_b + (col - dim_a)];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_argmax_pmax_f32(
    const float* logits,
    u32* out_idx,
    float* out_pmax,
    u32 rows,
    u32 cols,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) return;
    const float* x = logits + (u64)row * cols;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_id = tid >> 5;

    float best_val = -3.402823466e+38f * 2.0f;
    u32 best_idx = 0u;
    if ((cols & 3u) == 0u && (((u64)x) & 15ull) == 0ull) {
        u32 vec_n = cols >> 2;
        const float4* xv = (const float4*)x;
        for (u32 vi = tid; vi < vec_n; vi += blockDim.x) {
            float4 v = xv[vi];
            u32 base = vi << 2;
            if (v.x > best_val || (v.x == best_val && base < best_idx)) {
                best_val = v.x;
                best_idx = base;
            }
            if (v.y > best_val || (v.y == best_val && (base + 1u) < best_idx)) {
                best_val = v.y;
                best_idx = base + 1u;
            }
            if (v.z > best_val || (v.z == best_val && (base + 2u) < best_idx)) {
                best_val = v.z;
                best_idx = base + 2u;
            }
            if (v.w > best_val || (v.w == best_val && (base + 3u) < best_idx)) {
                best_val = v.w;
                best_idx = base + 3u;
            }
        }
    } else {
        for (u32 i = tid; i < cols; i += blockDim.x) {
            float v = x[i];
            if (v > best_val || (v == best_val && i < best_idx)) {
                best_val = v;
                best_idx = i;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_val, off);
        u32 oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    __shared__ float s_val[32];
    __shared__ u32 s_idx[32];
    __shared__ float s_row_max;
    __shared__ u32 s_row_idx;
    if (lane == 0u) {
        s_val[warp_id] = best_val;
        s_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0u) {
        u32 n_warps = blockDim.x >> 5;
        float v = (lane < n_warps) ? s_val[lane] : (-3.402823466e+38f * 2.0f);
        u32 idx = (lane < n_warps) ? s_idx[lane] : 0xffffffffu;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            u32 oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            s_row_max = v;
            s_row_idx = idx;
        }
    }
    __syncthreads();

    float row_max = s_row_max;
    if (!isfinite(row_max)) {
        if (tid == 0u) {
            if (out_idx) out_idx[row] = 0u;
            if (out_pmax) out_pmax[row] = 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }
    if (!out_pmax) {
        if (tid == 0u) {
            if (out_idx) out_idx[row] = s_row_idx;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    float local_sum = 0.0f;
    if ((cols & 3u) == 0u && (((u64)x) & 15ull) == 0ull) {
        u32 vec_n = cols >> 2;
        const float4* xv = (const float4*)x;
        for (u32 vi = tid; vi < vec_n; vi += blockDim.x) {
            float4 v = xv[vi];
            float d0 = v.x - row_max;
            float d1 = v.y - row_max;
            float d2 = v.z - row_max;
            float d3 = v.w - row_max;
            if (d0 > -20.0f) local_sum += expf(d0);
            if (d1 > -20.0f) local_sum += expf(d1);
            if (d2 > -20.0f) local_sum += expf(d2);
            if (d3 > -20.0f) local_sum += expf(d3);
        }
    } else {
        for (u32 i = tid; i < cols; i += blockDim.x) {
            float d = x[i] - row_max;
            if (d > -20.0f) {
                local_sum += expf(d);
            }
        }
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0u) {
        s_val[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0u) {
        u32 n_warps = blockDim.x >> 5;
        float v = (lane < n_warps) ? s_val[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) {
            if (out_idx) out_idx[row] = s_row_idx;
            out_pmax[row] = (v > 0.0f) ? (1.0f / v) : 1.0f;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_scatter_bell_weighted_f32(
    const float* payload_out,
    const float* expert_weights,
    const u32* task_ids,
    float* moe_gpu_out,
    u32 n_tasks,
    u32 latent_dim,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 slot = blockIdx.y;
    u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < n_tasks && d < latent_dim) {
        u32 t_idx = task_ids[slot];
        float w = expert_weights[t_idx];
        moe_gpu_out[(u64)t_idx * latent_dim + d] =
            payload_out[(u64)slot * latent_dim + d] * w;
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float aux_warp_reduce_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float aux_e8m0_to_f32(u8 e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(((u32)e) << 23);
}

__device__ __forceinline__ u8 aux_amax_to_e8m0(float amax) {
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

#if __CUDA_ARCH__ >= 1200
__device__ __forceinline__ u32 aux_quantize_e2m1(float v, float inv_scale, float& dequant_unit) {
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
#endif

struct __align__(16) AuxMxFp4QuantBlock3 {
    u32 q[3][4];
    u8 s[4];
    u32 _pad[3];
};

extern "C" __global__ void aux_mxfp4_quantize_x_3term_indexed(
    const float* x,
    AuxMxFp4QuantBlock3* out_q,
    const u32* row_indices,
    u32 num_indices,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
#if __CUDA_ARCH__ >= 1200
    u32 idx = blockIdx.x;
    u32 n_blocks = k >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 blk = blockIdx.y * 8u + warp_id;
    if (idx >= num_indices || blk >= n_blocks) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 row = row_indices[idx];
    if (row == 0xffffffffu) {
        pdl_launch_dependents(pdl);
        return;
    }
    float r = x[(u64)row * k + (u64)blk * 32ull + lane];
    AuxMxFp4QuantBlock3* dst = out_q + (u64)row * n_blocks + blk;

    #pragma unroll
    for (u32 term = 0u; term < 3u; ++term) {
        float amax = aux_warp_reduce_max(fabsf(r));
        u8 e = aux_amax_to_e8m0(amax);
        float sc = (e > 0u) ? aux_e8m0_to_f32(e) : 1.0f;
        float inv = (e > 0u) ? (1.0f / sc) : 0.0f;
        float dq = 0.0f;
        u32 nib = (e > 0u) ? aux_quantize_e2m1(r, inv, dq) : 0u;
        r -= dq * sc;

        u32 p = nib << ((lane & 7u) * 4u);
        p |= __shfl_xor_sync(0xffffffffu, p, 1);
        p |= __shfl_xor_sync(0xffffffffu, p, 2);
        p |= __shfl_xor_sync(0xffffffffu, p, 4);
        if ((lane & 7u) == 0u) {
            dst->q[term][lane >> 3] = p;
        }
        if (lane == 0u) {
            dst->s[term] = (e > 0u) ? e : 0x7fu;
        }
    }
    if (lane == 0u) {
        dst->s[3] = 0x7fu;
    }
#else
    (void)x;
    (void)out_q;
    (void)row_indices;
    (void)num_indices;
    (void)k;
#endif
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float aux_relu2_clamped(float z, float clamp) {
    if (z <= 0.0f || clamp <= 0.0f) return 0.0f;
    float v = fmaxf(clamp * tanhf(z / clamp), 0.0f);
    return v * v;
}

__device__ __forceinline__ u32 aux_pack_lo_nibbles_8(u32 w0, u32 w1) {
    u32 a = w0 & 0x0f0f0f0fu;
    u32 b = w1 & 0x0f0f0f0fu;
    a = (a | (a >> 4)) & 0x00ff00ffu;
    b = (b | (b >> 4)) & 0x00ff00ffu;
    return __byte_perm(a, b, 0x6420u);
}

__device__ __forceinline__ u32 aux_load_mxfp4_smem_u32(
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
    return aux_pack_lo_nibbles_8(w0, w1);
}

__device__ __forceinline__ u8 aux_load_mxfp4_smem_scale(
    const u32* smem_row,
    u32 blk_local
) {
    u32 byte_off = blk_local * 17u;
    return (u8)((smem_row[byte_off >> 2] >> ((byte_off & 3u) * 8u)) & 0xffu);
}

extern "C" __global__ void aux_mxfp4_moe_smem_splitk_prequant(
    const AuxMxFp4QuantBlock3* qx,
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
#if __CUDA_ARCH__ >= 1200
    u32 g = blockIdx.y;
    u32 n_base = blockIdx.x * 16u;
    if (g >= num_groups || n_base >= n) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 start;
    u32 end;
    u32 eid;
    if (group_offsets && group_expert_ids) {
        start = group_offsets[g];
        end = group_offsets[g + 1u];
        eid = group_expert_ids[g];
    } else {
        start = g;
        end = g + 1u;
        eid = task_expert_ids[g];
    }
    u32 m_cnt = end - start;
    if (m_cnt == 0u) {
        pdl_launch_dependents(pdl);
        return;
    }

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

    extern __shared__ u32 smem_raw[];
    u32 num_warps = blockDim.x >> 5;
    u32 warp_id = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;
    u32* my_w = smem_raw + warp_id * (16u * 35u);
    const u8* w = (const u8*)(base_ptr + blob_offset_bytes);
    u32 n_blocks = k >> 5;
    u32 n_tiles = n_blocks >> 3;
    u64 row_stride = (u64)n_blocks * 17ull;
    bool full_tile = (n_base + 16u <= n);
    u32 row0 = n_base + group;
    u32 row1 = n_base + group + 8u;
    const u32* sr0 = my_w + group * 35u;
    const u32* sr1 = my_w + (group + 8u) * 35u;
    u32 col0 = tid * 2u;
    u32 col1 = tid * 2u + 1u;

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

        for (u32 tile = warp_id; tile < n_tiles; tile += num_warps) {
            const u8* tile_base = w + (u64)n_base * row_stride + (u64)tile * 136ull;
            if (full_tile) {
                #pragma unroll
                for (u32 r = 0u; r < 16u; ++r) {
                    const u32* src = (const u32*)(tile_base + (u64)r * row_stride);
                    my_w[r * 35u + lane] = src[lane];
                    if (lane < 2u) {
                        my_w[r * 35u + 32u + lane] = src[32u + lane];
                    }
                }
            } else {
                for (u32 r = 0u; r < 16u; ++r) {
                    if (n_base + r < n) {
                        const u32* src = (const u32*)(tile_base + (u64)r * row_stride);
                        my_w[r * 35u + lane] = src[lane];
                        if (lane < 2u) {
                            my_w[r * 35u + 32u + lane] = src[32u + lane];
                        }
                    } else {
                        my_w[r * 35u + lane] = 0u;
                        if (lane < 2u) my_w[r * 35u + 32u + lane] = 0u;
                    }
                }
            }
            __syncwarp();

            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                u32 bl_loc = p * 2u;
                u32 blk0 = tile * 8u + bl_loc;
                u32 blk1 = blk0 + 1u;

                u32 a0 = (full_tile || row0 < n) ? aux_load_mxfp4_smem_u32(sr0, bl_loc, tid) : 0u;
                u32 a2 = (full_tile || row0 < n) ? aux_load_mxfp4_smem_u32(sr0, bl_loc + 1u, tid) : 0u;
                u8 sa0_0 = (full_tile || row0 < n) ? aux_load_mxfp4_smem_scale(sr0, bl_loc) : 0x7fu;
                u8 sa1_0 = (full_tile || row0 < n) ? aux_load_mxfp4_smem_scale(sr0, bl_loc + 1u) : 0x7fu;

                u32 a1 = (full_tile || row1 < n) ? aux_load_mxfp4_smem_u32(sr1, bl_loc, tid) : 0u;
                u32 a3 = (full_tile || row1 < n) ? aux_load_mxfp4_smem_u32(sr1, bl_loc + 1u, tid) : 0u;
                u8 sa0_1 = (full_tile || row1 < n) ? aux_load_mxfp4_smem_scale(sr1, bl_loc) : 0x7fu;
                u8 sa1_1 = (full_tile || row1 < n) ? aux_load_mxfp4_smem_scale(sr1, bl_loc + 1u) : 0x7fu;

                u32 sfa = (tid == 1u)
                    ? ((u32)sa0_1 | ((u32)sa1_1 << 8))
                    : ((u32)sa0_0 | ((u32)sa1_0 << 8));

                u32 b0 = 0u, b1 = 0u;
                u8 sb0 = 0x7fu, sb1 = 0x7fu;
                if (group < 3u) {
                    const AuxMxFp4QuantBlock3* qr = qx + (u64)tok_id[0] * n_blocks;
                    b0 = qr[blk0].q[group][tid];
                    sb0 = qr[blk0].s[group];
                    b1 = qr[blk1].q[group][tid];
                    sb1 = qr[blk1].s[group];
                } else if (group < 6u && cur_m >= 2u) {
                    u32 term = group - 3u;
                    const AuxMxFp4QuantBlock3* qr = qx + (u64)tok_id[1] * n_blocks;
                    b0 = qr[blk0].q[term][tid];
                    sb0 = qr[blk0].s[term];
                    b1 = qr[blk1].q[term][tid];
                    sb1 = qr[blk1].s[term];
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
                        const AuxMxFp4QuantBlock3* qr = qx + (u64)tok_id[2] * n_blocks;
                        b0b = qr[blk0].q[group][tid];
                        sb0b = qr[blk0].s[group];
                        b1b = qr[blk1].q[group][tid];
                        sb1b = qr[blk1].s[group];
                    } else if (group < 6u && cur_m >= 4u) {
                        u32 term = group - 3u;
                        const AuxMxFp4QuantBlock3* qr = qx + (u64)tok_id[3] * n_blocks;
                        b0b = qr[blk0].q[term][tid];
                        sb0b = qr[blk0].s[term];
                        b1b = qr[blk1].q[term][tid];
                        sb1b = qr[blk1].s[term];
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
            __syncwarp();
        }

        __syncthreads();
        float* smem_c = (float*)smem_raw;
        smem_c[((warp_id * 16u + group) * 8u) + col0] = c0a;
        smem_c[((warp_id * 16u + group) * 8u) + col1] = c1a;
        smem_c[((warp_id * 16u + group + 8u) * 8u) + col0] = c2a;
        smem_c[((warp_id * 16u + group + 8u) * 8u) + col1] = c3a;
        __syncthreads();

        if (threadIdx.x < 32u) {
            u32 r = threadIdx.x & 15u;
            u32 j = threadIdx.x >> 4;
            if (j < cur_m && n_base + r < n) {
                u32 cb = j * 3u;
                float sum = 0.0f;
                for (u32 w_idx = 0u; w_idx < num_warps; ++w_idx) {
                    u32 base = (w_idx * 16u + r) * 8u + cb;
                    sum += smem_c[base] + smem_c[base + 1u] + smem_c[base + 2u];
                }
                if (relu2_clamp > 0.0f) sum = aux_relu2_clamped(sum, relu2_clamp);
                y[(u64)t_idx[j] * n + n_base + r] = sum * w_tok[j];
            }
        }

        if (has_b) {
            __syncthreads();
            smem_c[((warp_id * 16u + group) * 8u) + col0] = c0b;
            smem_c[((warp_id * 16u + group) * 8u) + col1] = c1b;
            smem_c[((warp_id * 16u + group + 8u) * 8u) + col0] = c2b;
            smem_c[((warp_id * 16u + group + 8u) * 8u) + col1] = c3b;
            __syncthreads();

            if (threadIdx.x < 32u) {
                u32 r = threadIdx.x & 15u;
                u32 j = 2u + (threadIdx.x >> 4);
                if (j < cur_m && n_base + r < n) {
                    u32 cb = (j - 2u) * 3u;
                    float sum = 0.0f;
                    for (u32 w_idx = 0u; w_idx < num_warps; ++w_idx) {
                        u32 base = (w_idx * 16u + r) * 8u + cb;
                        sum += smem_c[base] + smem_c[base + 1u] + smem_c[base + 2u];
                    }
                    if (relu2_clamp > 0.0f) sum = aux_relu2_clamped(sum, relu2_clamp);
                    y[(u64)t_idx[j] * n + n_base + r] = sum * w_tok[j];
                }
            }
        }

        if (mi_base + 4u < m_cnt) {
            __syncthreads();
        }
    }
#else
    (void)qx; (void)expert_table; (void)task_expert_ids; (void)task_token_ids;
    (void)task_weights; (void)group_expert_ids; (void)group_offsets; (void)sorted_task_ids;
    (void)y; (void)blob_offset_bytes; (void)num_groups; (void)num_tasks;
    (void)num_experts; (void)n; (void)k; (void)relu2_clamp; (void)zero_missing;
#endif
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_gather_rows_f32(
    const float* src,
    const u32* row_indices,
    float* dst,
    u32 num_rows,
    u32 cols,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 r = blockIdx.x;
    u32 c = blockIdx.y * blockDim.x + threadIdx.x;
    if (r < num_rows && c < cols) {
        u32 src_row = row_indices[r];
        dst[(u64)r * cols + c] = src[(u64)src_row * cols + c];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_mtp_concat_rmsnorm(
    const float* a,
    const float* b,
    const float* wa,
    const float* wb,
    float* out,
    u32 rows,
    u32 dim,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 half_idx = blockIdx.x;
    u32 r = blockIdx.y;
    if (half_idx >= 2u || r >= rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    const float* src = (half_idx == 0u ? a : b) + (u64)r * dim;
    const float* w = (half_idx == 0u) ? wa : wb;
    float* dst = out + (u64)r * (2u * dim) + (u64)half_idx * dim;
    float acc = 0.0f;
    for (u32 i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = src[i];
        acc += v * v;
    }
    acc = warp_reduce_sum(acc);
    __shared__ float s_sum[8];
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    if (lane == 0u) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) s_sum[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (u32 i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = src[i] * inv * w[i];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_add_rmsnorm(
    const float* a,
    const float* b,
    const float* w,
    float* res_out,
    float* norm_out,
    u32 rows,
    u32 dim,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 r = blockIdx.x;
    if (r >= rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u64 base = (u64)r * dim;
    float acc = 0.0f;
    for (u32 i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = a[base + i] + b[base + i];
        if (res_out) res_out[base + i] = v;
        acc += v * v;
    }
    acc = warp_reduce_sum(acc);
    __shared__ float s_sum[8];
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    if (lane == 0u) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) s_sum[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (u32 i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = res_out ? res_out[base + i] : (a[base + i] + b[base + i]);
        norm_out[base + i] = v * inv * w[i];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_add3_rmsnorm(
    const float* a,
    const float* b,
    const float* c,
    const float* w,
    float* norm_out,
    u32 rows,
    u32 dim,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 r = blockIdx.x;
    if (r >= rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u64 base = (u64)r * dim;
    float acc = 0.0f;
    for (u32 i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = a[base + i] + b[base + i] + c[base + i];
        acc += v * v;
    }
    acc = warp_reduce_sum(acc);
    __shared__ float s_sum[8];
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    if (lane == 0u) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) s_sum[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (u32 i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = a[base + i] + b[base + i] + c[base + i];
        norm_out[base + i] = v * inv * w[i];
    }
    pdl_launch_dependents(pdl);
}

struct __align__(4) AuxQ8Block36 {
    float d;
    signed char q[32];
};

static_assert(sizeof(AuxQ8Block36) == 36, "AuxQ8Block36 must be 36 bytes");

extern "C" __global__ void aux_relu2_q8_1_mask(
    const float* x,
    AuxQ8Block36* q8_out,
    u32* mask_out,
    const u32* row_indices,
    u32 num_entries,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 entry = blockIdx.x;
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 ng = k >> 5;
    u32 cg = blockIdx.y * 8u + warp;
    if (entry < num_entries && cg < ng) {
        u32 src_row = row_indices ? row_indices[entry] : entry;
        if (src_row == 0xffffffffu) {
            pdl_launch_dependents(pdl);
            return;
        }
        float v = x[(u64)src_row * k + (u64)cg * 32u + lane];
        float a = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        }
        AuxQ8Block36* dst = q8_out + (u64)entry * ng + cg;
        if (a == 0.0f) {
            if (lane == 0u) {
                dst->d = 0.0f;
                mask_out[(u64)entry * ng + cg] = 0u;
            }
        } else {
            float d = a * (1.0f / 127.0f);
            float inv = 127.0f / a;
            int qi = __float2int_rn(v * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            dst->q[lane] = (signed char)qi;
            u32 mask = __ballot_sync(0xffffffffu, qi != 0);
            if (lane == 0u) {
                dst->d = d;
                mask_out[(u64)entry * ng + cg] = mask;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ float aux_e8m0_half(u8 e) {
    if (e == 0u) return __uint_as_float(0x00200000u);
    if (e == 1u) return __uint_as_float(0x00400000u);
    return __uint_as_float(((u32)(e - 1u)) << 23);
}

__device__ __forceinline__ int aux_sp_row(int b, int lo) {
    return lo + 2 * (b >> 2) + ((b & 3) >> 1) + 32 * (b & 1);
}

template <int CH>
__device__ __forceinline__ u32 aux_sp_load_col(const u8* p) {
    if constexpr (CH == 1) {
        return (u32)__ldg(p);
    } else {
        return (u32)__ldg((const u16*)p);
    }
}

__device__ __forceinline__ u32 aux_sp_decode_word(u32 x) {
    const u32 t0 = 0x03020100u;
    const u32 t1 = 0x0C080604u;
    const u32 t2 = 0xFDFEFF00u;
    const u32 t3 = 0xF4F8FAFCu;
    u32 pos = __byte_perm(t0, t1, x);
    u32 neg = __byte_perm(t2, t3, x);
    return __byte_perm(pos, neg, 0x3210u | ((x & 0x8888u) >> 1));
}

__device__ __forceinline__ void aux_cp_async_16(void* smem_ptr, const void* glob_ptr) {
    u32 addr = (u32)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void aux_cp_async_4(void* smem_ptr, const void* glob_ptr) {
    u32 addr = (u32)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(addr), "l"(glob_ptr));
}

template <int CH>
__device__ __forceinline__ void aux_sp_entry(
    const u8* __restrict__ wd,
    int n_embd,
    int r0,
    const u32* __restrict__ mask_row,
    const u8* __restrict__ sq,
    const u8* __restrict__ ssc,
    int cw0,
    int cw1,
    int lane,
    float (&acc)[2 * CH]
) {
    constexpr int R = 2 * CH;
    constexpr int ROWS = 64 * CH;
    const u32 gbytes = (u32)n_embd * 17u;
    const u32 col_stride = (u32)(n_embd >> 1);
    const u8* colbase = wd + n_embd + (r0 >> 1) + lane * CH;
    const int lo = ((lane * CH) >> 5) * 64 + ((lane * CH) & 31);
    #pragma unroll
    for (int b = 0; b < R; ++b) acc[b] = 0.0f;

    for (int wb = cw0; wb < cw1; wb += 32) {
        u32 m = (wb + lane < cw1) ? __ldg(mask_row + wb + lane) : 0u;
        int pc = (__popc(m) + 3) & ~3;
        int P = pc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int v = __shfl_up_sync(0xffffffffu, P, o);
            if (lane >= o) P += v;
        }
        int T = __shfl_sync(0xffffffffu, P, 31);
        int cur = -1;
        int isum[R];
        #pragma unroll
        for (int b = 0; b < R; ++b) isum[b] = 0;

        for (int base = 0; base < T; base += 32) {
            int t = base + lane;
            int k = 0;
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                int pp = __shfl_sync(0xffffffffu, P, k + s - 1);
                if (pp <= t) k += s;
            }
            u32 mk = __shfl_sync(0xffffffffu, m, k);
            int r = t - (__shfl_sync(0xffffffffu, P, k) - __shfl_sync(0xffffffffu, pc, k));
            bool real = (t < T) && (r < __popc(mk));
            int c = 0;
            u32 x = mk;
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                int cl = __popc(x & ((1u << s) - 1u));
                if (r >= cl) {
                    r -= cl;
                    x >>= s;
                    c += s;
                }
            }
            int nb = T - base;
            if (nb > 32) nb = 32;
            int k_last = __shfl_sync(0xffffffffu, k, nb - 1);
            if (t >= T) k = k_last;
            u32 off = real ? ((u32)(wb + k) * gbytes + (u32)c * col_stride) : ~0u;
            int q = real ? (int)(*(const signed char*)(sq + (wb + k) * 36 + 4 + c)) : 0;
            u32 q1 = __shfl_down_sync(0xffffffffu, (u32)q, 1);
            u32 q2 = __shfl_down_sync(0xffffffffu, (u32)q, 2);
            u32 q3 = __shfl_down_sync(0xffffffffu, (u32)q, 3);
            u32 Q = ((u32)q & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | (q3 << 24);

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                u32 wv[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    u32 oj = __shfl_sync(0xffffffffu, off, half * 16 + j);
                    wv[j] = (oj != ~0u) ? aux_sp_load_col<CH>(colbase + oj) : 0u;
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int item_lane = half * 16 + 4 * u;
                    int ku = __shfl_sync(0xffffffffu, k, item_lane);
                    int Qu = (int)__shfl_sync(0xffffffffu, Q, item_lane);
                    if (ku != cur) {
                        if (cur >= 0) {
                            int cg_f = wb + cur;
                            float d_f = *(const float*)(sq + cg_f * 36);
                            #pragma unroll
                            for (int b = 0; b < R; ++b) {
                                acc[b] += (aux_e8m0_half(ssc[cg_f * ROWS + aux_sp_row(b, lo)]) * d_f) * (float)isum[b];
                                isum[b] = 0;
                            }
                        }
                        cur = ku;
                    }
                    u32 c0 = aux_sp_decode_word(wv[4 * u + 0] & 0xFFFFu);
                    u32 c1 = aux_sp_decode_word(wv[4 * u + 1] & 0xFFFFu);
                    u32 c2 = aux_sp_decode_word(wv[4 * u + 2] & 0xFFFFu);
                    u32 c3 = aux_sp_decode_word(wv[4 * u + 3] & 0xFFFFu);
                    u32 a = __byte_perm(c0, c1, 0x5140u);
                    u32 bb = __byte_perm(c0, c1, 0x7362u);
                    u32 cc = __byte_perm(c2, c3, 0x5140u);
                    u32 dd = __byte_perm(c2, c3, 0x7362u);
                    isum[0] = __dp4a((int)__byte_perm(a, cc, 0x5410u), Qu, isum[0]);
                    isum[1] = __dp4a((int)__byte_perm(a, cc, 0x7632u), Qu, isum[1]);
                    if constexpr (CH > 1) {
                        isum[2] = __dp4a((int)__byte_perm(bb, dd, 0x5410u), Qu, isum[2]);
                        isum[3] = __dp4a((int)__byte_perm(bb, dd, 0x7632u), Qu, isum[3]);
                    }
                }
            }
        }
        if (cur >= 0) {
            int cg_f = wb + cur;
            float d_f = *(const float*)(sq + cg_f * 36);
            #pragma unroll
            for (int b = 0; b < R; ++b) {
                acc[b] += (aux_e8m0_half(ssc[cg_f * ROWS + aux_sp_row(b, lo)]) * d_f) * (float)isum[b];
                isum[b] = 0;
            }
        }
    }
}

template <int CH>
__device__ __forceinline__ void aux_mxfp4_moe_down_colmajor_sparse_impl(
    const AuxQ8Block36* __restrict__ q8_in,
    const u32* __restrict__ act_mask,
    const u64* __restrict__ expert_table,
    const u32* __restrict__ task_expert_ids,
    const float* __restrict__ task_weights,
    const u32* __restrict__ group_expert_ids,
    const u32* __restrict__ group_offsets,
    const u32* __restrict__ sorted_task_ids,
    float* __restrict__ y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n_embd,
    u32 n_ff,
    u32 q_indexed_by_pos,
    u32 zero_missing,
    u32 pdl
) {
    constexpr int ROWS = 64 * CH;
    constexpr int R = 2 * CH;
    extern __shared__ __align__(16) u8 sp_smem[];
    pdl_wait(pdl);
    u32 g = blockIdx.y;
    int r0 = (int)(blockIdx.x * ROWS);
    if (g >= num_groups || (u32)r0 >= n_embd) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 start;
    u32 end;
    u32 eid;
    if (group_offsets && group_expert_ids) {
        start = group_offsets[g];
        end = group_offsets[g + 1u];
        eid = group_expert_ids[g];
    } else if (sorted_task_ids) {
        u32 t_idx = sorted_task_ids[g];
        if (t_idx >= num_tasks) {
            pdl_launch_dependents(pdl);
            return;
        }
        start = g;
        end = g + 1u;
        eid = task_expert_ids[t_idx];
    } else {
        start = g;
        end = g + 1u;
        eid = task_expert_ids[g];
    }
    if (start >= end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u64 base_ptr = (eid < num_experts) ? expert_table[eid] : 0ull;
    if (base_ptr == 0ull) {
        if (zero_missing && threadIdx.x < (u32)ROWS) {
            for (u32 pos = start; pos < end; ++pos) {
                u32 t_idx = sorted_task_ids ? sorted_task_ids[pos] : pos;
                if (t_idx < num_tasks) {
                    y[(u64)t_idx * n_embd + (u32)r0 + threadIdx.x] = 0.0f;
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    int ng = (int)(n_ff >> 5);
    u32 q_bytes = ((u32)ng * 36u + 15u) & ~15u;
    u32 red_bytes = 8u * (u32)ROWS * 4u;
    u32 a_bytes = (q_bytes > red_bytes) ? q_bytes : red_bytes;
    u8* sq = sp_smem;
    u8* ssc = sp_smem + a_bytes;
    float* sred = (float*)sp_smem;

    const u8* wd = (const u8*)(base_ptr + blob_offset_bytes);
    const u64 gbytes = (u64)n_embd * 17ull;
    constexpr int kParts = ROWS / 16;
    for (int u = (int)threadIdx.x; u < ng * kParts; u += 256) {
        int cg = u / kParts;
        int p = u - cg * kParts;
        aux_cp_async_16(ssc + cg * ROWS + p * 16, wd + (u64)cg * gbytes + (u64)r0 + (u64)(p * 16));
    }

    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31u);
    int cw0 = (warp * ng) / 8;
    int cw1 = ((warp + 1) * ng) / 8;
    int lo = ((lane * CH) >> 5) * 64 + ((lane * CH) & 31);
    bool q16 = (ng & 3) == 0;
    const u8* q8b = (const u8*)q8_in;

    for (u32 pos = start; pos < end; ++pos) {
        u32 t_idx = sorted_task_ids ? sorted_task_ids[pos] : pos;
        u32 q_entry = q_indexed_by_pos ? pos : t_idx;
        const u8* hrow = q8b + (u64)q_entry * (u64)ng * 36ull;
        if (q16) {
            for (int u = (int)threadIdx.x; u < ng * 36 / 16; u += 256) {
                aux_cp_async_16(sq + u * 16, hrow + u * 16);
            }
        } else {
            for (int u = (int)threadIdx.x; u < ng * 36 / 4; u += 256) {
                aux_cp_async_4(sq + u * 4, hrow + u * 4);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        float acc[R];
        aux_sp_entry<CH>(wd, (int)n_embd, r0, act_mask + (u64)q_entry * (u64)ng, sq, ssc, cw0, cw1, lane, acc);
        __syncthreads();

        #pragma unroll
        for (int b = 0; b < R; ++b) {
            sred[warp * ROWS + aux_sp_row(b, lo)] = acc[b];
        }
        __syncthreads();

        if (threadIdx.x < (u32)ROWS && t_idx < num_tasks) {
            float sum = 0.0f;
            #pragma unroll
            for (int w_i = 0; w_i < 8; ++w_i) {
                sum += sred[w_i * ROWS + (int)threadIdx.x];
            }
            float w_tok = task_weights ? task_weights[t_idx] : 1.0f;
            y[(u64)t_idx * n_embd + (u32)r0 + threadIdx.x] = sum * w_tok;
        }
        if (pos + 1u < end) {
            __syncthreads();
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void __launch_bounds__(256, 3) aux_mxfp4_moe_down_colmajor_sparse_ch1(
    const AuxQ8Block36* __restrict__ q8_in,
    const u32* __restrict__ act_mask,
    const u64* __restrict__ expert_table,
    const u32* __restrict__ task_expert_ids,
    const float* __restrict__ task_weights,
    const u32* __restrict__ group_expert_ids,
    const u32* __restrict__ group_offsets,
    const u32* __restrict__ sorted_task_ids,
    float* __restrict__ y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n_embd,
    u32 n_ff,
    u32 q_indexed_by_pos,
    u32 zero_missing,
    u32 pdl
) {
    aux_mxfp4_moe_down_colmajor_sparse_impl<1>(
        q8_in, act_mask, expert_table, task_expert_ids, task_weights,
        group_expert_ids, group_offsets, sorted_task_ids, y, blob_offset_bytes,
        num_groups, num_tasks, num_experts, n_embd, n_ff, q_indexed_by_pos, zero_missing, pdl
    );
}

extern "C" __global__ void __launch_bounds__(256, 3) aux_mxfp4_moe_down_colmajor_sparse_ch2(
    const AuxQ8Block36* __restrict__ q8_in,
    const u32* __restrict__ act_mask,
    const u64* __restrict__ expert_table,
    const u32* __restrict__ task_expert_ids,
    const float* __restrict__ task_weights,
    const u32* __restrict__ group_expert_ids,
    const u32* __restrict__ group_offsets,
    const u32* __restrict__ sorted_task_ids,
    float* __restrict__ y,
    u64 blob_offset_bytes,
    u32 num_groups,
    u32 num_tasks,
    u32 num_experts,
    u32 n_embd,
    u32 n_ff,
    u32 q_indexed_by_pos,
    u32 zero_missing,
    u32 pdl
) {
    aux_mxfp4_moe_down_colmajor_sparse_impl<2>(
        q8_in, act_mask, expert_table, task_expert_ids, task_weights,
        group_expert_ids, group_offsets, sorted_task_ids, y, blob_offset_bytes,
        num_groups, num_tasks, num_experts, n_embd, n_ff, q_indexed_by_pos, zero_missing, pdl
    );
}

struct __align__(4) AuxBellExpertTaskDev {
    u32 expert_id;
    u32 batch_count;
    u32 lat_offset_elems;
    u32 out_offset_elems;
    float weight;
    u32 flags;
    u32 status;
    u32 reserved;
};

struct __align__(64) AuxBellControlBlockDev {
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
    AuxBellExpertTaskDev tasks[80];
};

static_assert(sizeof(AuxBellExpertTaskDev) == 32, "AuxBellExpertTaskDev must be 32 bytes");
static_assert(sizeof(AuxBellControlBlockDev) == 2624, "AuxBellControlBlockDev must be 2624 bytes");

extern "C" __global__ void aux_moe_ring_single_graph(
    const float* lat,
    const u32* expert_ids,
    const u64* expert_table,
    AuxBellControlBlockDev* ctrl,
    float* payload,
    i32* task_cpu_slot,
    u32* seq_counter,
    u32* layer_seq_out,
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
    bool down_colmajor = (ring_flags & 4u) != 0u;
    u32 task_flags = (allow_multi ? 2u : 0u) | (down_colmajor ? 4u : 0u);
    u32 total_tasks = batch * top_k;
    if (total_tasks > 80u) total_tasks = 80u;

    __shared__ i32 s_cpu_slot[80];
    __shared__ u32 s_tok_map[80];
    __shared__ u32 s_multi_tok[80];
    __shared__ u32 s_n_slots;
    __shared__ u32 s_n_multi;
    __shared__ u32 s_n_bell;
    bool dedup_lat = (batch + total_tasks <= 80u);

    if (tid == 0u) {
        for (u32 i = 0u; i < total_tasks; ++i) {
            s_cpu_slot[i] = -1;
        }
        u32 n_bell = 0u;
        u32 n_slots = 0u;
        u32 n_multi = 0u;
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
            u32 lat_slot;
            if (dedup_lat) {
                if (bc == 1u) {
                    lat_slot = s_tok_map[start_slot];
                } else {
                    lat_slot = batch + n_multi;
                    for (u32 k = 0u; k < bc; ++k) {
                        s_multi_tok[n_multi + k] = s_tok_map[start_slot + k];
                    }
                    n_multi += bc;
                }
            } else {
                lat_slot = start_slot;
            }
            ctrl->tasks[n_bell].expert_id = eid;
            ctrl->tasks[n_bell].batch_count = bc;
            ctrl->tasks[n_bell].lat_offset_elems = lat_slot * latent_dim;
            ctrl->tasks[n_bell].out_offset_elems = (80u + start_slot) * latent_dim;
            ctrl->tasks[n_bell].weight = 1.0f;
            ctrl->tasks[n_bell].flags = task_flags;
            ctrl->tasks[n_bell].status = 0u;
            ctrl->tasks[n_bell].reserved = 0u;
            n_bell += 1u;
        }
        s_n_slots = n_slots;
        s_n_multi = n_multi;
        s_n_bell = n_bell;
    }
    __syncthreads();

    for (u32 i = tid; i < total_tasks; i += blockDim.x) {
        if (task_cpu_slot) task_cpu_slot[i] = s_cpu_slot[i];
    }

    u32 n_bell = s_n_bell;
    if (n_bell == 0u && !ring_empty) {
        if (tid == 0u && layer_seq_out) {
            *layer_seq_out = 0u;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 n_slots = s_n_slots;
    u32 n_multi = s_n_multi;
    bool aligned4 = ((latent_dim & 3u) == 0u) && ((((u64)lat | (u64)payload) & 15ull) == 0ull);
    if (dedup_lat) {
        if (aligned4) {
            u32 lat_v4 = latent_dim >> 2;
            u32 base_v4 = batch * lat_v4;
            const float4* src4 = (const float4*)lat;
            float4* dst4 = (float4*)payload;
            for (u32 d = tid; d < base_v4; d += blockDim.x) {
                dst4[d] = src4[d];
            }
            for (u32 m = 0u; m < n_multi; ++m) {
                u32 tok = s_multi_tok[m];
                const float4* msrc4 = (const float4*)(lat + (u64)tok * latent_dim);
                float4* mdst4 = (float4*)(payload + (u64)(batch + m) * latent_dim);
                for (u32 d = tid; d < lat_v4; d += blockDim.x) {
                    mdst4[d] = msrc4[d];
                }
            }
        } else {
            u32 base_n = batch * latent_dim;
            for (u32 d = tid; d < base_n; d += blockDim.x) {
                payload[d] = lat[d];
            }
            for (u32 m = 0u; m < n_multi; ++m) {
                u32 tok = s_multi_tok[m];
                const float* msrc = lat + (u64)tok * latent_dim;
                float* mdst = payload + (u64)(batch + m) * latent_dim;
                for (u32 d = tid; d < latent_dim; d += blockDim.x) {
                    mdst[d] = msrc[d];
                }
            }
        }
    } else if (aligned4) {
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

    if (tid == 0u) {
        ctrl->layer = layer;
        ctrl->num_tasks = n_bell;
        ctrl->latent_dim = latent_dim;
        ctrl->hidden_dim = hidden_dim;
        ctrl->clamp = clamp;
        ctrl->status = 0u;
        u32 next_seq = seq_counter ? (atomicAdd(seq_counter, 1u) + 1u) : (ctrl->doorbell + 1u);
        if (layer_seq_out) *layer_seq_out = next_seq;
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(&ctrl->doorbell), "r"(next_seq) : "memory");
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void aux_moe_merge_wait_prefetch(
    const float* gpu_out,
    AuxBellControlBlockDev* ctrl,
    const float* payload,
    const i32* task_cpu_slot,
    const float* task_weights,
    const u32* layer_seq_in,
    const float* norm_weight,
    float* lat_sum_out,
    u32 batch,
    u32 top_k,
    u32 latent_dim,
    float eps,
    u64 warm_ptr,
    u64 warm_bytes,
    u32 merge_blocks,
    u32 pdl
) {
    pdl_wait(pdl);
    __shared__ u32 s_want;
    __shared__ u32 s_aborted;
    if (threadIdx.x == 0u) {
        s_want = layer_seq_in ? *layer_seq_in : 0u;
        s_aborted = 0u;
    }
    __syncthreads();

    if (blockIdx.x >= merge_blocks) {
        if (s_want != 0u && warm_ptr != 0ull && warm_bytes >= 128ull) {
            u64 lines = warm_bytes >> 7;
            u64 wb = (u64)(gridDim.x - merge_blocks);
            u64 per = (lines + wb - 1ull) / wb;
            u64 l0 = (u64)(blockIdx.x - merge_blocks) * per;
            u64 l1 = l0 + per;
            if (l1 > lines) l1 = lines;
            const char* base = (const char*)warm_ptr;
            for (u64 l = l0 + threadIdx.x; l < l1; l += blockDim.x) {
                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(base + (l << 7)));
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    if (s_want != 0u && ctrl != 0) {
        if (threadIdx.x == 0u) {
            u32 polls = 0u;
            for (;;) {
                u32 done = 0u;
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(done) : "l"(&ctrl->done_seq) : "memory");
                if ((i32)(done - s_want) >= 0) break;
                if ((++polls & 7u) == 0u) {
                    u32 st = 0u;
                    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];\n" : "=r"(st) : "l"(&ctrl->stop) : "memory");
                    if (st != 0u) {
                        s_aborted = 1u;
                        break;
                    }
                }
                asm volatile("nanosleep.u32 64;\n" ::);
            }
        }
        __syncthreads();
        if (s_aborted != 0u) {
            pdl_launch_dependents(pdl);
            return;
        }
    }

    if (norm_weight != 0 && latent_dim <= 1024u) {
        u32 tok = blockIdx.x;
        if (tok < batch) {
            u32 tid = threadIdx.x;
            u32 base = tok * top_k;
            auto sum_d = [&](u32 d) -> float {
                float sum = 0.0f;
                for (u32 j = 0u; j < top_k; ++j) {
                    u32 task_idx = base + j;
                    i32 cpu_slot = task_cpu_slot ? task_cpu_slot[task_idx] : -1;
                    if (cpu_slot >= 0) {
                        float v = __ldcv(payload + (u64)(80u + (u32)cpu_slot) * latent_dim + d);
                        float w = task_weights ? task_weights[task_idx] : 1.0f;
                        sum += v * w;
                    } else {
                        sum += gpu_out[(u64)task_idx * latent_dim + d];
                    }
                }
                return sum;
            };
            float v0 = (tid < latent_dim) ? sum_d(tid) : 0.0f;
            float v1 = (tid + 256u < latent_dim) ? sum_d(tid + 256u) : 0.0f;
            float v2 = (tid + 512u < latent_dim) ? sum_d(tid + 512u) : 0.0f;
            float v3 = (tid + 768u < latent_dim) ? sum_d(tid + 768u) : 0.0f;
            float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            sq = warp_reduce_sum(sq);
            __shared__ float s_norm[8];
            u32 warp_id = tid >> 5;
            u32 lane = tid & 31u;
            if (lane == 0u) s_norm[warp_id] = sq;
            __syncthreads();
            if (warp_id == 0u) {
                float tot = (lane < 8u) ? s_norm[lane] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (lane == 0u) s_norm[0] = rsqrtf(tot / (float)latent_dim + eps);
            }
            __syncthreads();
            float inv = s_norm[0];
            float* dst = lat_sum_out + (u64)tok * latent_dim;
            if (tid < latent_dim) dst[tid] = (v0 * inv) * __ldg(norm_weight + tid);
            if (tid + 256u < latent_dim) dst[tid + 256u] = (v1 * inv) * __ldg(norm_weight + tid + 256u);
            if (tid + 512u < latent_dim) dst[tid + 512u] = (v2 * inv) * __ldg(norm_weight + tid + 512u);
            if (tid + 768u < latent_dim) dst[tid + 768u] = (v3 * inv) * __ldg(norm_weight + tid + 768u);
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 blocks_per_tok = (latent_dim + blockDim.x - 1u) / blockDim.x;
    u32 tok = blockIdx.x / blocks_per_tok;
    u32 d = (blockIdx.x % blocks_per_tok) * blockDim.x + threadIdx.x;
    if (tok < batch && d < latent_dim) {
        float sum = 0.0f;
        u32 base = tok * top_k;
        for (u32 j = 0u; j < top_k; ++j) {
            u32 task_idx = base + j;
            i32 cpu_slot = task_cpu_slot ? task_cpu_slot[task_idx] : -1;
            if (cpu_slot >= 0) {
                float v = __ldcv(payload + (u64)(80u + (u32)cpu_slot) * latent_dim + d);
                float w = task_weights ? task_weights[task_idx] : 1.0f;
                sum += v * w;
            } else {
                sum += gpu_out[(u64)task_idx * latent_dim + d];
            }
        }
        lat_sum_out[(u64)tok * latent_dim + d] = sum;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void __launch_bounds__(512, 1) aux_moe_sort_512(
    const u32* __restrict__ expert_ids,
    u32* __restrict__ group_offs,
    u32* __restrict__ sorted_tids,
    u32 num_tasks,
    u32 num_experts,
    u32 pdl
) {
    pdl_wait(pdl);
    __shared__ u32 s_cnt[512];
    __shared__ u32 s_scan[512];
    __shared__ u32 s_cur[512];
    u32 tid = threadIdx.x;
    s_cnt[tid] = 0u;
    __syncthreads();
    for (u32 i = tid; i < num_tasks; i += 512u) {
        u32 eid = expert_ids[i];
        if (eid < num_experts) {
            atomicAdd(&s_cnt[eid], 1u);
        }
    }
    __syncthreads();
    u32 my_cnt = (tid < num_experts) ? s_cnt[tid] : 0u;
    s_scan[tid] = my_cnt;
    __syncthreads();
    for (u32 o = 1u; o < 512u; o <<= 1) {
        u32 v = (tid >= o) ? s_scan[tid - o] : 0u;
        __syncthreads();
        s_scan[tid] += v;
        __syncthreads();
    }
    u32 off = s_scan[tid] - my_cnt;
    if (tid < num_experts) {
        group_offs[tid] = off;
        s_cur[tid] = off;
    }
    if (tid == 0u) {
        group_offs[num_experts] = (num_experts > 0u) ? s_scan[num_experts - 1u] : 0u;
    }
    __syncthreads();
    for (u32 i = tid; i < num_tasks; i += 512u) {
        u32 eid = expert_ids[i];
        if (eid < num_experts) {
            u32 pos = atomicAdd(&s_cur[eid], 1u);
            sorted_tids[pos] = i;
        }
    }
    pdl_launch_dependents(pdl);
}
"#;

pub(crate) struct AuxKernelLib<'a> {
    rt: &'a CudaRuntime,
    module: CuModule,
    f32_to_bf16_vec: CuFunction,
    bf16_to_f32_vec: CuFunction,
    replicate_embd_to_streams: CuFunction,
    gemv_f32_bf16_f32: CuFunction,
    gemv_f32_bf16_f32_w4: CuFunction,
    gemv_f32_bf16_f32_w8: CuFunction,
    vec_add_f32: CuFunction,
    vec_add3_f32: CuFunction,
    concat_two_f32: CuFunction,
    argmax_pmax_f32: CuFunction,
    scatter_bell_weighted_f32: CuFunction,
    mxfp4_quantize_x_3term_indexed: CuFunction,
    mxfp4_moe_smem_splitk_prequant: CuFunction,
    gather_rows_f32: CuFunction,
    mtp_concat_rmsnorm: CuFunction,
    add_rmsnorm: CuFunction,
    add3_rmsnorm: CuFunction,
    relu2_q8_1_mask: CuFunction,
    mxfp4_moe_down_colmajor_sparse_ch1: CuFunction,
    mxfp4_moe_down_colmajor_sparse_ch2: CuFunction,
    moe_ring_single_graph: CuFunction,
    moe_merge_wait_prefetch: CuFunction,
    moe_sort_512: CuFunction,
}

unsafe impl Send for AuxKernelLib<'_> {}
unsafe impl Sync for AuxKernelLib<'_> {}

impl<'a> AuxKernelLib<'a> {
    pub(crate) fn load(rt: &'a CudaRuntime, cache_dir: Option<&Path>) -> Result<Self, CudaError> {
        let nvrtc = NvrtcApi::load()?;
        let arch = rt.info.arch_family();
        let prog = nvrtc.compile_cached_with_driver(
            MISTRAL5_AUX_KERNELS_SRC,
            &arch,
            rt.info.driver_version,
            cache_dir,
        )?;
        let mut module: CuModule = std::ptr::null_mut();
        unsafe {
            check_cu((rt.api.cu_module_load_data)(
                &mut module,
                prog.image.as_ptr() as *const c_void,
            ))?;
        }
        let get_fn = |name: &str| -> Result<CuFunction, CudaError> {
            let cname = CString::new(name).unwrap();
            let mut f: CuFunction = std::ptr::null_mut();
            unsafe {
                check_cu((rt.api.cu_module_get_function)(
                    &mut f,
                    module,
                    cname.as_ptr(),
                ))?;
            }
            Ok(f)
        };
        let res = (|| -> Result<Self, CudaError> {
            Ok(Self {
                rt,
                module,
                f32_to_bf16_vec: get_fn("aux_f32_to_bf16_vec")?,
                bf16_to_f32_vec: get_fn("aux_bf16_to_f32_vec")?,
                replicate_embd_to_streams: get_fn("aux_replicate_embd_to_streams")?,
                gemv_f32_bf16_f32: get_fn("aux_gemv_f32_bf16_f32")?,
                gemv_f32_bf16_f32_w4: get_fn("aux_gemv_f32_bf16_f32_w4")?,
                gemv_f32_bf16_f32_w8: get_fn("aux_gemv_f32_bf16_f32_w8")?,
                vec_add_f32: get_fn("aux_vec_add_f32")?,
                vec_add3_f32: get_fn("aux_vec_add3_f32")?,
                concat_two_f32: get_fn("aux_concat_two_f32")?,
                argmax_pmax_f32: get_fn("aux_argmax_pmax_f32")?,
                scatter_bell_weighted_f32: get_fn("aux_scatter_bell_weighted_f32")?,
                mxfp4_quantize_x_3term_indexed: get_fn("aux_mxfp4_quantize_x_3term_indexed")?,
                mxfp4_moe_smem_splitk_prequant: get_fn("aux_mxfp4_moe_smem_splitk_prequant")?,
                gather_rows_f32: get_fn("aux_gather_rows_f32")?,
                mtp_concat_rmsnorm: get_fn("aux_mtp_concat_rmsnorm")?,
                add_rmsnorm: get_fn("aux_add_rmsnorm")?,
                add3_rmsnorm: get_fn("aux_add3_rmsnorm")?,
                relu2_q8_1_mask: get_fn("aux_relu2_q8_1_mask")?,
                mxfp4_moe_down_colmajor_sparse_ch1: get_fn(
                    "aux_mxfp4_moe_down_colmajor_sparse_ch1",
                )?,
                mxfp4_moe_down_colmajor_sparse_ch2: get_fn(
                    "aux_mxfp4_moe_down_colmajor_sparse_ch2",
                )?,
                moe_ring_single_graph: get_fn("aux_moe_ring_single_graph")?,
                moe_merge_wait_prefetch: get_fn("aux_moe_merge_wait_prefetch")?,
                moe_sort_512: get_fn("aux_moe_sort_512")?,
            })
        })();
        if res.is_err() {
            unsafe {
                let _ = (rt.api.cu_module_unload)(module);
            }
        }
        res
    }

    pub(crate) fn f32_to_bf16_vec(
        &self,
        stream: CuStream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        mut count: u64,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let grid_x = count.div_ceil(256).min(65535) as u32;
        let mut args: [*mut c_void; 4] = [
            &mut src as *mut CuDevicePtr as *mut c_void,
            &mut dst as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.f32_to_bf16_vec, stream, &mut args) }
    }

    pub(crate) fn bf16_to_f32_vec(
        &self,
        stream: CuStream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        mut count: u64,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let grid_x = count.div_ceil(256).min(65535) as u32;
        let mut args: [*mut c_void; 4] = [
            &mut src as *mut CuDevicePtr as *mut c_void,
            &mut dst as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.bf16_to_f32_vec, stream, &mut args) }
    }

    pub(crate) fn replicate_embd_to_streams(
        &self,
        stream: CuStream,
        mut embd_bf16: CuDevicePtr,
        mut streams: CuDevicePtr,
        mut rows: u32,
        mut hidden_size: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || hidden_size == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let grid_x = hidden_size.div_ceil(256);
        let mut args: [*mut c_void; 5] = [
            &mut embd_bf16 as *mut CuDevicePtr as *mut c_void,
            &mut streams as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, rows, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.replicate_embd_to_streams, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_f32_bf16_f32(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut y: CuDevicePtr,
        mut m: u32,
        mut n: u32,
        mut k: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut y as *mut CuDevicePtr as *mut c_void,
            &mut m as *mut u32 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let (func, grid_x, block_x) = if n <= 256 && k >= 1024 {
            (self.gemv_f32_bf16_f32_w8, n, 256)
        } else if n <= 1024 && k >= 1024 {
            (self.gemv_f32_bf16_f32_w4, n.div_ceil(2), 256)
        } else {
            (self.gemv_f32_bf16_f32, n.div_ceil(4), 128)
        };
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [block_x, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, func, stream, &mut args) }
    }

    pub(crate) fn vec_add_f32(
        &self,
        stream: CuStream,
        mut a: CuDevicePtr,
        mut b: CuDevicePtr,
        mut out: CuDevicePtr,
        mut count: u64,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let grid_x = count.div_ceil(256).min(65535) as u32;
        let mut args: [*mut c_void; 5] = [
            &mut a as *mut CuDevicePtr as *mut c_void,
            &mut b as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.vec_add_f32, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vec_add3_f32(
        &self,
        stream: CuStream,
        mut a: CuDevicePtr,
        mut b: CuDevicePtr,
        mut c: CuDevicePtr,
        mut out: CuDevicePtr,
        mut count: u64,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let grid_x = count.div_ceil(256).min(65535) as u32;
        let mut args: [*mut c_void; 6] = [
            &mut a as *mut CuDevicePtr as *mut c_void,
            &mut b as *mut CuDevicePtr as *mut c_void,
            &mut c as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u64 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.vec_add3_f32, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn concat_two_f32(
        &self,
        stream: CuStream,
        mut a: CuDevicePtr,
        mut b: CuDevicePtr,
        mut out: CuDevicePtr,
        mut rows: u32,
        mut dim_a: u32,
        mut dim_b: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        let total = dim_a + dim_b;
        if rows == 0 || total == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let grid_x = total.div_ceil(256);
        let mut args: [*mut c_void; 7] = [
            &mut a as *mut CuDevicePtr as *mut c_void,
            &mut b as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut dim_a as *mut u32 as *mut c_void,
            &mut dim_b as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, rows, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.concat_two_f32, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn argmax_pmax_f32(
        &self,
        stream: CuStream,
        mut logits: CuDevicePtr,
        mut out_idx: CuDevicePtr,
        mut out_pmax: CuDevicePtr,
        mut rows: u32,
        mut cols: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 6] = [
            &mut logits as *mut CuDevicePtr as *mut c_void,
            &mut out_idx as *mut CuDevicePtr as *mut c_void,
            &mut out_pmax as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([rows, 1, 1], [1024, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.argmax_pmax_f32, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scatter_bell_weighted_f32(
        &self,
        stream: CuStream,
        mut payload_out: CuDevicePtr,
        mut expert_weights: CuDevicePtr,
        mut task_ids: CuDevicePtr,
        mut moe_gpu_out: CuDevicePtr,
        mut n_tasks: u32,
        mut latent_dim: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if n_tasks == 0 || latent_dim == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let grid_x = latent_dim.div_ceil(256);
        let mut args: [*mut c_void; 7] = [
            &mut payload_out as *mut CuDevicePtr as *mut c_void,
            &mut expert_weights as *mut CuDevicePtr as *mut c_void,
            &mut task_ids as *mut CuDevicePtr as *mut c_void,
            &mut moe_gpu_out as *mut CuDevicePtr as *mut c_void,
            &mut n_tasks as *mut u32 as *mut c_void,
            &mut latent_dim as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid_x, n_tasks, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.scatter_bell_weighted_f32, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mxfp4_quantize_x_3term_indexed(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut out_q: CuDevicePtr,
        mut row_indices: CuDevicePtr,
        mut num_indices: u32,
        mut k: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if num_indices == 0 || k == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let n_blocks = k / 32;
        let grid_y = n_blocks.div_ceil(8);
        let mut args: [*mut c_void; 6] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut out_q as *mut CuDevicePtr as *mut c_void,
            &mut row_indices as *mut CuDevicePtr as *mut c_void,
            &mut num_indices as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([num_indices, grid_y, 1], [256, 1, 1], 0, enable_pdl);
        unsafe {
            cfg.launch(
                self.rt,
                self.mxfp4_quantize_x_3term_indexed,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather_rows_f32(
        &self,
        stream: CuStream,
        mut src: CuDevicePtr,
        mut row_indices: CuDevicePtr,
        mut dst: CuDevicePtr,
        mut num_rows: u32,
        mut cols: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if num_rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let grid_y = cols.div_ceil(256);
        let mut args: [*mut c_void; 6] = [
            &mut src as *mut CuDevicePtr as *mut c_void,
            &mut row_indices as *mut CuDevicePtr as *mut c_void,
            &mut dst as *mut CuDevicePtr as *mut c_void,
            &mut num_rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([num_rows, grid_y, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.gather_rows_f32, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mxfp4_moe_smem_splitk_prequant(
        &self,
        stream: CuStream,
        mut qx: CuDevicePtr,
        mut expert_table: CuDevicePtr,
        mut task_expert_ids: CuDevicePtr,
        mut task_token_ids: CuDevicePtr,
        mut task_weights: CuDevicePtr,
        mut group_expert_ids: CuDevicePtr,
        mut group_offsets: CuDevicePtr,
        mut sorted_task_ids: CuDevicePtr,
        mut y: CuDevicePtr,
        mut blob_offset_bytes: u64,
        mut num_groups: u32,
        mut num_tasks: u32,
        mut num_experts: u32,
        mut n: u32,
        mut k: u32,
        mut relu2_clamp: f32,
        zero_missing: bool,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if num_groups == 0 || num_tasks == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let mut zm = u32::from(zero_missing);
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 18] = [
            &mut qx as *mut CuDevicePtr as *mut c_void,
            &mut expert_table as *mut CuDevicePtr as *mut c_void,
            &mut task_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut task_token_ids as *mut CuDevicePtr as *mut c_void,
            &mut task_weights as *mut CuDevicePtr as *mut c_void,
            &mut group_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut group_offsets as *mut CuDevicePtr as *mut c_void,
            &mut sorted_task_ids as *mut CuDevicePtr as *mut c_void,
            &mut y as *mut CuDevicePtr as *mut c_void,
            &mut blob_offset_bytes as *mut u64 as *mut c_void,
            &mut num_groups as *mut u32 as *mut c_void,
            &mut num_tasks as *mut u32 as *mut c_void,
            &mut num_experts as *mut u32 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
            &mut relu2_clamp as *mut f32 as *mut c_void,
            &mut zm as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let grid_x = n.div_ceil(16);
        let smem_bytes = 8 * 16 * 35 * 4;
        let cfg =
            PdlLaunchConfig::new([grid_x, num_groups, 1], [256, 1, 1], smem_bytes, enable_pdl);
        unsafe {
            cfg.launch(
                self.rt,
                self.mxfp4_moe_smem_splitk_prequant,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mtp_concat_rmsnorm(
        &self,
        stream: CuStream,
        mut a: CuDevicePtr,
        mut b: CuDevicePtr,
        mut wa: CuDevicePtr,
        mut wb: CuDevicePtr,
        mut out: CuDevicePtr,
        mut rows: u32,
        mut dim: u32,
        mut eps: f32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 9] = [
            &mut a as *mut CuDevicePtr as *mut c_void,
            &mut b as *mut CuDevicePtr as *mut c_void,
            &mut wa as *mut CuDevicePtr as *mut c_void,
            &mut wb as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut dim as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([2, rows, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.mtp_concat_rmsnorm, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_rmsnorm(
        &self,
        stream: CuStream,
        mut a: CuDevicePtr,
        mut b: CuDevicePtr,
        mut w: CuDevicePtr,
        mut res_out: CuDevicePtr,
        mut norm_out: CuDevicePtr,
        mut rows: u32,
        mut dim: u32,
        mut eps: f32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 9] = [
            &mut a as *mut CuDevicePtr as *mut c_void,
            &mut b as *mut CuDevicePtr as *mut c_void,
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut res_out as *mut CuDevicePtr as *mut c_void,
            &mut norm_out as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut dim as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.add_rmsnorm, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add3_rmsnorm(
        &self,
        stream: CuStream,
        mut a: CuDevicePtr,
        mut b: CuDevicePtr,
        mut c: CuDevicePtr,
        mut w: CuDevicePtr,
        mut norm_out: CuDevicePtr,
        mut rows: u32,
        mut dim: u32,
        mut eps: f32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 9] = [
            &mut a as *mut CuDevicePtr as *mut c_void,
            &mut b as *mut CuDevicePtr as *mut c_void,
            &mut c as *mut CuDevicePtr as *mut c_void,
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut norm_out as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut dim as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.add3_rmsnorm, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn relu2_q8_1_mask(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut q8_out: CuDevicePtr,
        mut mask_out: CuDevicePtr,
        mut row_indices: CuDevicePtr,
        mut num_entries: u32,
        mut k: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if num_entries == 0 || k == 0 {
            return Ok(());
        }
        let mut pdl = u32::from(enable_pdl);
        let ng = k / 32;
        let grid_y = ng.div_ceil(8);
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut q8_out as *mut CuDevicePtr as *mut c_void,
            &mut mask_out as *mut CuDevicePtr as *mut c_void,
            &mut row_indices as *mut CuDevicePtr as *mut c_void,
            &mut num_entries as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([num_entries, grid_y, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.relu2_q8_1_mask, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mxfp4_moe_down_colmajor_sparse(
        &self,
        stream: CuStream,
        mut q8_in: CuDevicePtr,
        mut act_mask: CuDevicePtr,
        mut expert_table: CuDevicePtr,
        mut task_expert_ids: CuDevicePtr,
        mut task_weights: CuDevicePtr,
        mut group_expert_ids: CuDevicePtr,
        mut group_offsets: CuDevicePtr,
        mut sorted_task_ids: CuDevicePtr,
        mut y: CuDevicePtr,
        mut blob_offset_bytes: u64,
        mut num_groups: u32,
        mut num_tasks: u32,
        mut num_experts: u32,
        mut n_embd: u32,
        mut n_ff: u32,
        q_indexed_by_pos: bool,
        zero_missing: bool,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if num_groups == 0 || num_tasks == 0 || n_embd == 0 || n_ff == 0 {
            return Ok(());
        }
        let ch: u32 = if n_embd.is_multiple_of(128) && num_groups > 20 {
            2
        } else {
            1
        };
        let rows = 64 * ch;
        let ng = n_ff / 32;
        let q_bytes = (ng * 36).div_ceil(16) * 16;
        let red_bytes = 8 * rows * 4;
        let a_bytes = q_bytes.max(red_bytes);
        let sc_bytes = (ng * rows).div_ceil(16) * 16;
        let smem_bytes = a_bytes + sc_bytes;
        let mut q_by_pos = u32::from(q_indexed_by_pos);
        let mut zm = u32::from(zero_missing);
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 18] = [
            &mut q8_in as *mut CuDevicePtr as *mut c_void,
            &mut act_mask as *mut CuDevicePtr as *mut c_void,
            &mut expert_table as *mut CuDevicePtr as *mut c_void,
            &mut task_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut task_weights as *mut CuDevicePtr as *mut c_void,
            &mut group_expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut group_offsets as *mut CuDevicePtr as *mut c_void,
            &mut sorted_task_ids as *mut CuDevicePtr as *mut c_void,
            &mut y as *mut CuDevicePtr as *mut c_void,
            &mut blob_offset_bytes as *mut u64 as *mut c_void,
            &mut num_groups as *mut u32 as *mut c_void,
            &mut num_tasks as *mut u32 as *mut c_void,
            &mut num_experts as *mut u32 as *mut c_void,
            &mut n_embd as *mut u32 as *mut c_void,
            &mut n_ff as *mut u32 as *mut c_void,
            &mut q_by_pos as *mut u32 as *mut c_void,
            &mut zm as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let func = if ch == 2 {
            self.mxfp4_moe_down_colmajor_sparse_ch2
        } else {
            self.mxfp4_moe_down_colmajor_sparse_ch1
        };
        let grid_x = n_embd / rows;
        let cfg =
            PdlLaunchConfig::new([grid_x, num_groups, 1], [256, 1, 1], smem_bytes, enable_pdl);
        unsafe { cfg.launch(self.rt, func, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn moe_ring_single_graph(
        &self,
        stream: CuStream,
        mut lat: CuDevicePtr,
        mut expert_ids: CuDevicePtr,
        mut expert_table: CuDevicePtr,
        mut ctrl_dev: CuDevicePtr,
        mut payload_dev: CuDevicePtr,
        mut task_cpu_slot: CuDevicePtr,
        mut seq_counter: CuDevicePtr,
        mut layer_seq_out: CuDevicePtr,
        mut batch: u32,
        mut top_k: u32,
        mut layer: u32,
        mut latent_dim: u32,
        mut hidden_dim: u32,
        mut clamp: f32,
        ring_empty: bool,
        allow_multi_batch: bool,
        down_colmajor: bool,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if batch == 0 || top_k == 0 {
            return Ok(());
        }
        let mut ring_flags = u32::from(ring_empty)
            | (u32::from(allow_multi_batch) << 1)
            | (u32::from(down_colmajor) << 2);
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut lat as *mut CuDevicePtr as *mut c_void,
            &mut expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut expert_table as *mut CuDevicePtr as *mut c_void,
            &mut ctrl_dev as *mut CuDevicePtr as *mut c_void,
            &mut payload_dev as *mut CuDevicePtr as *mut c_void,
            &mut task_cpu_slot as *mut CuDevicePtr as *mut c_void,
            &mut seq_counter as *mut CuDevicePtr as *mut c_void,
            &mut layer_seq_out as *mut CuDevicePtr as *mut c_void,
            &mut batch as *mut u32 as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
            &mut layer as *mut u32 as *mut c_void,
            &mut latent_dim as *mut u32 as *mut c_void,
            &mut hidden_dim as *mut u32 as *mut c_void,
            &mut clamp as *mut f32 as *mut c_void,
            &mut ring_flags as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([1, 1, 1], [256, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.moe_ring_single_graph, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn moe_merge_wait_prefetch(
        &self,
        stream: CuStream,
        mut gpu_out: CuDevicePtr,
        mut ctrl_dev: CuDevicePtr,
        mut payload_dev: CuDevicePtr,
        mut task_cpu_slot: CuDevicePtr,
        mut task_weights: CuDevicePtr,
        mut layer_seq_in: CuDevicePtr,
        mut norm_weight: CuDevicePtr,
        mut lat_sum_out: CuDevicePtr,
        mut batch: u32,
        mut top_k: u32,
        mut latent_dim: u32,
        mut eps: f32,
        mut warm_ptr: CuDevicePtr,
        mut warm_bytes: u64,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if batch == 0 || latent_dim == 0 {
            return Ok(());
        }
        let use_fused_norm = norm_weight != 0 && latent_dim <= 1024;
        let blocks_per_tok = if use_fused_norm {
            1
        } else {
            latent_dim.div_ceil(256)
        };
        let mut merge_blocks = batch * blocks_per_tok;
        let warm_blocks = if warm_ptr != 0 && warm_bytes >= 128 {
            16u32
        } else {
            0u32
        };
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 16] = [
            &mut gpu_out as *mut CuDevicePtr as *mut c_void,
            &mut ctrl_dev as *mut CuDevicePtr as *mut c_void,
            &mut payload_dev as *mut CuDevicePtr as *mut c_void,
            &mut task_cpu_slot as *mut CuDevicePtr as *mut c_void,
            &mut task_weights as *mut CuDevicePtr as *mut c_void,
            &mut layer_seq_in as *mut CuDevicePtr as *mut c_void,
            &mut norm_weight as *mut CuDevicePtr as *mut c_void,
            &mut lat_sum_out as *mut CuDevicePtr as *mut c_void,
            &mut batch as *mut u32 as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
            &mut latent_dim as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut warm_ptr as *mut CuDevicePtr as *mut c_void,
            &mut warm_bytes as *mut u64 as *mut c_void,
            &mut merge_blocks as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new(
            [merge_blocks + warm_blocks, 1, 1],
            [256, 1, 1],
            0,
            enable_pdl,
        );
        unsafe { cfg.launch(self.rt, self.moe_merge_wait_prefetch, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_sort_512(
        &self,
        stream: CuStream,
        mut expert_ids: CuDevicePtr,
        mut group_offs: CuDevicePtr,
        mut sorted_tids: CuDevicePtr,
        mut num_tasks: u32,
        mut num_experts: u32,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if num_experts == 0 || num_experts > 512 {
            return Err(CudaError::InvalidArg(format!(
                "aux_moe_sort_512 requires 1..=512 experts, got {num_experts}"
            )));
        }
        let mut pdl = u32::from(enable_pdl);
        let mut args: [*mut c_void; 6] = [
            &mut expert_ids as *mut CuDevicePtr as *mut c_void,
            &mut group_offs as *mut CuDevicePtr as *mut c_void,
            &mut sorted_tids as *mut CuDevicePtr as *mut c_void,
            &mut num_tasks as *mut u32 as *mut c_void,
            &mut num_experts as *mut u32 as *mut c_void,
            &mut pdl as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([1, 1, 1], [512, 1, 1], 0, enable_pdl);
        unsafe { cfg.launch(self.rt, self.moe_sort_512, stream, &mut args) }
    }

    #[cfg(test)]
    pub(crate) fn local_mem_bytes(&self, f: CuFunction) -> Result<i32, CudaError> {
        let mut v: i32 = 0;
        unsafe {
            check_cu((self.rt.api.cu_func_get_attribute)(&mut v, 3, f))?;
        }
        Ok(v)
    }

    #[cfg(test)]
    pub(crate) fn verify_zero_local_spills(&self) -> Result<Vec<(&'static str, i32)>, CudaError> {
        let funcs: [(&'static str, CuFunction); 12] = [
            ("aux_gemv_f32_bf16_f32", self.gemv_f32_bf16_f32),
            ("aux_gemv_f32_bf16_f32_w4", self.gemv_f32_bf16_f32_w4),
            ("aux_gemv_f32_bf16_f32_w8", self.gemv_f32_bf16_f32_w8),
            ("aux_mtp_concat_rmsnorm", self.mtp_concat_rmsnorm),
            ("aux_add_rmsnorm", self.add_rmsnorm),
            ("aux_add3_rmsnorm", self.add3_rmsnorm),
            ("aux_relu2_q8_1_mask", self.relu2_q8_1_mask),
            (
                "aux_mxfp4_moe_down_colmajor_sparse_ch1",
                self.mxfp4_moe_down_colmajor_sparse_ch1,
            ),
            (
                "aux_mxfp4_moe_down_colmajor_sparse_ch2",
                self.mxfp4_moe_down_colmajor_sparse_ch2,
            ),
            ("aux_moe_ring_single_graph", self.moe_ring_single_graph),
            ("aux_moe_merge_wait_prefetch", self.moe_merge_wait_prefetch),
            ("aux_moe_sort_512", self.moe_sort_512),
        ];
        let mut out = Vec::with_capacity(funcs.len());
        for (name, f) in funcs {
            out.push((name, self.local_mem_bytes(f)?));
        }
        Ok(out)
    }
}

impl Drop for AuxKernelLib<'_> {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.rt.api.cu_module_unload)(self.module);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_cpu::{BellControlBlock, mxfp4_permute_down_colmajor};
    use caldera_cuda::MappedBellBuffer;
    use std::sync::atomic::Ordering;

    fn test_cos_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }

    #[test]
    fn aux_colmajor_sparse_down_ch1_ch2_parity_and_local_zero() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let aux = AuxKernelLib::load(&rt, None).expect("aux kernels");
        let spills = aux.verify_zero_local_spills().expect("query local mem");
        for (name, bytes) in &spills {
            assert_eq!(*bytes, 0, "kernel {name} spilled {bytes} B local memory");
        }

        let cases = [(64usize, 256usize, 2usize, false), (768, 4096, 4, true)];
        let enable_pdl = rt.info.is_sm120();
        for (n_embd, n_ff, num_tasks, grouped) in cases {
            let n_groups = n_ff / 32;
            let row_bytes = n_groups * 17;
            let down_bytes = n_embd * row_bytes;
            let mut w_row = vec![0u8; down_bytes];
            let mut state = 0x1234_5678u64;
            let mut next_u32 = || -> u32 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 32) as u32
            };
            for r in 0..n_embd {
                for cg in 0..n_groups {
                    let base = r * row_bytes + cg * 17;
                    w_row[base] = (124 + (next_u32() % 6)) as u8;
                    for b in 0..16 {
                        let lo = (next_u32() & 0x0f) as u8;
                        let hi = (next_u32() & 0x0f) as u8;
                        w_row[base + 1 + b] = lo | (hi << 4);
                    }
                }
            }

            let mut x_h = vec![0.0f32; num_tasks * n_ff];
            let mut weights_h = vec![0.0f32; num_tasks];
            for t in 0..num_tasks {
                weights_h[t] = 0.25 + 0.15 * (t as f32);
                for c in 0..n_ff {
                    if (next_u32() % 10) == 0 {
                        let v = ((next_u32() % 200) as f32) * 0.05;
                        x_h[t * n_ff + c] = v * v;
                    }
                }
            }

            let mut ref_out = vec![0.0f32; num_tasks * n_embd];
            for t in 0..num_tasks {
                let x_row = &x_h[t * n_ff..(t + 1) * n_ff];
                for r in 0..n_embd {
                    let w_r = &w_row[r * row_bytes..(r + 1) * row_bytes];
                    ref_out[t * n_embd + r] =
                        caldera_cpu::mxfp4_dot_scalar(w_r, x_row) * weights_h[t];
                }
            }

            let mut w_col = w_row.clone();
            mxfp4_permute_down_colmajor(&mut w_col, n_embd, n_ff);

            let d_w = rt.alloc_bytes(down_bytes).unwrap();
            let d_tab = rt.alloc_bytes(16).unwrap();
            let d_x = rt.alloc_bytes(num_tasks * n_ff * 4).unwrap();
            let d_q8 = rt.alloc_bytes(num_tasks * n_groups * 36).unwrap();
            let d_mask = rt.alloc_bytes(num_tasks * n_groups * 4).unwrap();
            let d_eids = rt.alloc_bytes(num_tasks * 4).unwrap();
            let d_wts = rt.alloc_bytes(num_tasks * 4).unwrap();
            let d_geids = rt.alloc_bytes(4).unwrap();
            let d_goffs = rt.alloc_bytes(8).unwrap();
            let d_stids = rt.alloc_bytes(num_tasks * 4).unwrap();
            let d_y = rt.alloc_bytes(num_tasks * n_embd * 4).unwrap();

            rt.copy_htod_sync(d_w, &w_col).unwrap();
            rt.copy_htod_sync(d_tab, &[d_w, 0u64]).unwrap();
            rt.copy_htod_sync(d_x, &x_h).unwrap();
            rt.copy_htod_sync(d_eids, &vec![0u32; num_tasks]).unwrap();
            rt.copy_htod_sync(d_wts, &weights_h).unwrap();
            rt.copy_htod_sync(d_geids, &[0u32]).unwrap();
            rt.copy_htod_sync(d_goffs, &[0u32, num_tasks as u32])
                .unwrap();
            let stids: Vec<u32> = (0..num_tasks as u32).rev().collect();
            rt.copy_htod_sync(d_stids, &stids).unwrap();

            let stream = rt.compute_stream;
            aux.relu2_q8_1_mask(
                stream,
                d_x,
                d_q8,
                d_mask,
                if grouped { d_stids } else { 0 },
                num_tasks as u32,
                n_ff as u32,
                enable_pdl,
            )
            .unwrap();
            aux.mxfp4_moe_down_colmajor_sparse(
                stream,
                d_q8,
                d_mask,
                d_tab,
                d_eids,
                d_wts,
                if grouped { d_geids } else { 0 },
                if grouped { d_goffs } else { 0 },
                if grouped { d_stids } else { 0 },
                d_y,
                0,
                if grouped { 1 } else { num_tasks as u32 },
                num_tasks as u32,
                2,
                n_embd as u32,
                n_ff as u32,
                grouped,
                true,
                enable_pdl,
            )
            .unwrap();
            rt.blocking_sync_compute().unwrap();

            let mut got = vec![0.0f32; num_tasks * n_embd];
            rt.copy_dtoh_sync(&mut got, d_y).unwrap();
            let cos = test_cos_sim(&ref_out, &got);
            assert!(
                cos >= 0.9999,
                "colmajor sparse down ({n_embd}x{n_ff}, grouped={grouped}) cos={cos}"
            );

            let _ = rt.free_bytes(d_y);
            let _ = rt.free_bytes(d_stids);
            let _ = rt.free_bytes(d_goffs);
            let _ = rt.free_bytes(d_geids);
            let _ = rt.free_bytes(d_wts);
            let _ = rt.free_bytes(d_eids);
            let _ = rt.free_bytes(d_mask);
            let _ = rt.free_bytes(d_q8);
            let _ = rt.free_bytes(d_x);
            let _ = rt.free_bytes(d_tab);
            let _ = rt.free_bytes(d_w);
        }
    }

    #[test]
    fn aux_single_graph_moe_ring_and_merge_wait_prefetch() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let aux = AuxKernelLib::load(&rt, None).expect("aux kernels");
        let enable_pdl = rt.info.is_sm120();
        let batch = 2usize;
        let top_k = 2usize;
        let lat_dim = 64usize;
        let num_tasks = batch * top_k;

        let bell_ctrl =
            MappedBellBuffer::allocate(&rt, std::mem::size_of::<BellControlBlock>().max(4096))
                .expect("bell_ctrl");
        let bell_payload =
            MappedBellBuffer::allocate(&rt, 160 * lat_dim * 4).expect("bell_payload");
        unsafe {
            std::ptr::write_bytes(
                bell_ctrl.host_ptr(),
                0,
                std::mem::size_of::<BellControlBlock>(),
            );
            std::ptr::write_bytes(bell_payload.host_ptr(), 0, 160 * lat_dim * 4);
        }

        let d_lat = rt.alloc_bytes(batch * lat_dim * 4).unwrap();
        let d_eids = rt.alloc_bytes(num_tasks * 4).unwrap();
        let d_wts = rt.alloc_bytes(num_tasks * 4).unwrap();
        let d_tab = rt.alloc_bytes(4 * 8).unwrap();
        let d_cpu_slot = rt.alloc_bytes(num_tasks * 4).unwrap();
        let d_seq = rt.alloc_bytes(4).unwrap();
        let d_layer_seq = rt.alloc_bytes(4).unwrap();
        let d_gpu_out = rt.alloc_bytes(num_tasks * lat_dim * 4).unwrap();
        let d_lat_sum = rt.alloc_bytes(batch * lat_dim * 4).unwrap();
        let d_warm = rt.alloc_bytes(4096).unwrap();

        let lat_h: Vec<f32> = (0..batch * lat_dim).map(|i| (i as f32) * 0.1).collect();
        let wts_h = [0.5f32, 0.25, 0.75, 0.5];
        let gpu_out_h: Vec<f32> = (0..num_tasks * lat_dim)
            .map(|i| 1.0 + (i as f32) * 0.01)
            .collect();
        rt.copy_htod_sync(d_lat, &lat_h).unwrap();
        rt.copy_htod_sync(d_wts, &wts_h).unwrap();
        rt.copy_htod_sync(d_gpu_out, &gpu_out_h).unwrap();
        rt.copy_htod_sync(d_eids, &[0u32, 1u32, 0u32, 1u32])
            .unwrap();
        rt.copy_htod_sync(d_tab, &[0x1000u64, 0x2000u64, 0u64, 0u64])
            .unwrap();
        rt.copy_htod_sync(d_seq, &[0u32]).unwrap();

        let stream = rt.compute_stream;
        aux.moe_ring_single_graph(
            stream,
            d_lat,
            d_eids,
            d_tab,
            bell_ctrl.dev_ptr(),
            bell_payload.dev_ptr(),
            d_cpu_slot,
            d_seq,
            d_layer_seq,
            batch as u32,
            top_k as u32,
            0,
            lat_dim as u32,
            128,
            16.0,
            false,
            true,
            false,
            enable_pdl,
        )
        .unwrap();
        aux.moe_merge_wait_prefetch(
            stream,
            d_gpu_out,
            bell_ctrl.dev_ptr(),
            bell_payload.dev_ptr(),
            d_cpu_slot,
            d_wts,
            d_layer_seq,
            0,
            d_lat_sum,
            batch as u32,
            top_k as u32,
            lat_dim as u32,
            1e-5,
            d_warm,
            4096,
            enable_pdl,
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();

        let mut layer_seq_out = [99u32];
        rt.copy_dtoh_sync(&mut layer_seq_out, d_layer_seq).unwrap();
        assert_eq!(layer_seq_out[0], 0);
        let mut sum_hot = vec![0.0f32; batch * lat_dim];
        rt.copy_dtoh_sync(&mut sum_hot, d_lat_sum).unwrap();
        for tok in 0..batch {
            for d in 0..lat_dim {
                let exp = gpu_out_h[(tok * top_k) * lat_dim + d]
                    + gpu_out_h[(tok * top_k + 1) * lat_dim + d];
                assert!((sum_hot[tok * lat_dim + d] - exp).abs() < 1e-5);
            }
        }

        rt.copy_htod_sync(d_tab, &[0x1000u64, 0u64, 0u64, 0u64])
            .unwrap();
        let ctrl_ptr_usize = bell_ctrl.host_ptr() as usize;
        let payload_ptr_usize = bell_payload.host_ptr() as usize;
        let helper = std::thread::spawn(move || {
            let ctrl = unsafe { &*(ctrl_ptr_usize as *const BellControlBlock) };
            let payload = unsafe {
                std::slice::from_raw_parts_mut(payload_ptr_usize as *mut f32, 160 * lat_dim)
            };
            while ctrl.doorbell.load(Ordering::Acquire) < 1 {
                std::thread::yield_now();
            }
            let seq = ctrl.doorbell.load(Ordering::Acquire);
            assert_eq!(ctrl.num_tasks, 1);
            assert_eq!(ctrl.tasks[0].batch_count, 2);
            for slot in 0..2 {
                let lat_off = slot * lat_dim;
                let out_off = (80 + slot) * lat_dim;
                for d in 0..lat_dim {
                    payload[out_off + d] = payload[lat_off + d] * 2.0 + 3.0;
                }
            }
            ctrl.done_seq.store(seq, Ordering::Release);
        });

        aux.moe_ring_single_graph(
            stream,
            d_lat,
            d_eids,
            d_tab,
            bell_ctrl.dev_ptr(),
            bell_payload.dev_ptr(),
            d_cpu_slot,
            d_seq,
            d_layer_seq,
            batch as u32,
            top_k as u32,
            0,
            lat_dim as u32,
            128,
            16.0,
            false,
            true,
            true,
            enable_pdl,
        )
        .unwrap();
        aux.moe_merge_wait_prefetch(
            stream,
            d_gpu_out,
            bell_ctrl.dev_ptr(),
            bell_payload.dev_ptr(),
            d_cpu_slot,
            d_wts,
            d_layer_seq,
            0,
            d_lat_sum,
            batch as u32,
            top_k as u32,
            lat_dim as u32,
            1e-5,
            d_warm,
            4096,
            enable_pdl,
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        helper.join().unwrap();

        let mut sum_cold = vec![0.0f32; batch * lat_dim];
        rt.copy_dtoh_sync(&mut sum_cold, d_lat_sum).unwrap();
        for tok in 0..batch {
            for d in 0..lat_dim {
                let gpu_part = gpu_out_h[(tok * top_k) * lat_dim + d];
                let cpu_val = lat_h[tok * lat_dim + d] * 2.0 + 3.0;
                let exp = gpu_part + cpu_val * wts_h[tok * top_k + 1];
                assert!((sum_cold[tok * lat_dim + d] - exp).abs() < 1e-4);
            }
        }

        let _ = rt.free_bytes(d_warm);
        let _ = rt.free_bytes(d_lat_sum);
        let _ = rt.free_bytes(d_gpu_out);
        let _ = rt.free_bytes(d_layer_seq);
        let _ = rt.free_bytes(d_seq);
        let _ = rt.free_bytes(d_cpu_slot);
        let _ = rt.free_bytes(d_tab);
        let _ = rt.free_bytes(d_wts);
        let _ = rt.free_bytes(d_eids);
        let _ = rt.free_bytes(d_lat);
    }

    #[test]
    fn aux_moe_sort_512_parity_and_local_zero() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let aux = AuxKernelLib::load(&rt, None).expect("aux kernels");
        let spills = aux.verify_zero_local_spills().expect("query local mem");
        for (name, bytes) in &spills {
            assert_eq!(*bytes, 0, "kernel {name} spilled {bytes} B local memory");
        }
        let num_experts = 512usize;
        let num_tokens = 257usize;
        let top_k = 10usize;
        let num_tasks = num_tokens * top_k;
        let mut eids = Vec::with_capacity(num_tasks);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..num_tasks {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            eids.push(((state >> 32) as usize % num_experts) as u32);
        }
        let d_eids = rt.alloc_bytes(num_tasks * 4).unwrap();
        let d_offs = rt.alloc_bytes((num_experts + 1) * 4).unwrap();
        let d_stids = rt.alloc_bytes(num_tasks * 4).unwrap();
        rt.copy_htod_sync(d_eids, &eids).unwrap();
        aux.moe_sort_512(
            rt.compute_stream,
            d_eids,
            d_offs,
            d_stids,
            num_tasks as u32,
            num_experts as u32,
            rt.info.is_sm120(),
        )
        .unwrap();
        rt.blocking_sync_compute().unwrap();
        let mut offs = vec![0u32; num_experts + 1];
        let mut stids = vec![0u32; num_tasks];
        rt.copy_dtoh_sync(&mut offs, d_offs).unwrap();
        rt.copy_dtoh_sync(&mut stids, d_stids).unwrap();
        assert_eq!(offs[0], 0);
        assert_eq!(offs[num_experts], num_tasks as u32);
        let mut counts = vec![0u32; num_experts];
        for &e in &eids {
            counts[e as usize] += 1;
        }
        let mut seen = vec![false; num_tasks];
        let mut run = 0u32;
        for e in 0..num_experts {
            assert_eq!(offs[e], run);
            let next = offs[e + 1];
            assert_eq!(next - run, counts[e]);
            for &tid in &stids[run as usize..next as usize] {
                let idx = tid as usize;
                assert!(idx < num_tasks);
                assert!(!seen[idx]);
                seen[idx] = true;
                assert_eq!(eids[idx], e as u32);
            }
            run = next;
        }
        assert!(seen.iter().all(|&v| v));
        let _ = rt.free_bytes(d_stids);
        let _ = rt.free_bytes(d_offs);
        let _ = rt.free_bytes(d_eids);
    }
}
