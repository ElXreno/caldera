use crate::ModelError;
use crate::common::{TENSOR_ALIGN, align_up, check_cu};
use caldera_cpu::bf16_to_f32;
use caldera_cuda::{
    CuDevicePtr, CuEvent, CuFunction, CuModule, CuStream, CudaError, CudaRuntime, GemmExOp,
    HostMmapBuffer, NvrtcApi, NvrtcGemmBackend, PinnedHostMmap,
};
use caldera_formats::{BasaltFile, Mistral5VisionPackMeta};
use caldera_hal::DType;
use caldera_io::{
    DIRECT_IO_ALIGN, DIRECT_STREAM_SQE_BYTES, DirectChunkRead, DirectFile, DirectUringReader,
    IoError,
};
use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;

pub const MAX_VISION_IMAGE_PIXELS: u64 = 64 << 20;
const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

const VISION_KERNELS_SRC: &str = r#"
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

__device__ __forceinline__ void ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(u32& r0, u32& r1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(u32& r0, u32& r1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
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

__device__ __forceinline__ float block_sum_256(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    if (lane == 0u) red[warp] = v;
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (u32 i = 0u; i < 8u; ++i) t += red[i];
    __syncthreads();
    return t;
}

extern "C" __global__ __launch_bounds__(256, 4) void vision_patches_f32(
    const float* __restrict__ planar,
    float* __restrict__ out,
    u32 gx,
    u32 gy,
    u32 patch,
    u32 r0
) {
    u32 local_r = blockIdx.x;
    u32 r = r0 + local_r;
    u32 py = r / gx;
    u32 px = r % gx;
    u32 w_px = gx * patch;
    u32 h_px = gy * patch;
    u32 per = patch * patch;
    u32 pp = 3u * per;
    for (u32 i = threadIdx.x; i < pp; i += 256u) {
        u32 c = i / per;
        u32 rem = i - c * per;
        u32 ky = rem / patch;
        u32 kx = rem - ky * patch;
        u64 src_idx = ((u64)c * h_px + (u64)py * patch + ky) * w_px + (u64)px * patch + kx;
        out[(u64)local_r * pp + i] = planar[src_idx];
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void vision_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    u32 n,
    float eps
) {
    __shared__ float red[8];
    const float* xr = x + (u64)blockIdx.x * n;
    float* yr = out + (u64)blockIdx.x * n;
    float ss = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += 256u) {
        float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_sum_256(ss, red) / (float)n + eps);
    for (u32 i = threadIdx.x; i < n; i += 256u) {
        yr[i] = xr[i] * inv * w[i];
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void vision_rms_norm_bf16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    u16* __restrict__ out,
    u32 n,
    float eps
) {
    __shared__ float red[8];
    const float* xr = x + (u64)blockIdx.x * n;
    u16* yr = out + (u64)blockIdx.x * n;
    float ss = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += 256u) {
        float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_sum_256(ss, red) / (float)n + eps);
    for (u32 i = threadIdx.x; i < n; i += 256u) {
        yr[i] = f32_to_bf16(xr[i] * inv * w[i]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void vision_qkv_2d_rope_bf16(
    const float* __restrict__ qkv,
    u16* __restrict__ q,
    u16* __restrict__ k,
    u16* __restrict__ v,
    u32 r0,
    u32 n_total,
    u32 gx,
    u32 heads,
    u32 hd,
    float theta
) {
    __shared__ float sf[128];
    u32 local_r = blockIdx.x;
    u32 r = r0 + local_r;
    u32 part = blockIdx.y;
    u32 width = heads * hd;
    const float* src = qkv + (u64)local_r * 3ull * width + (u64)part * width;
    if (part == 2u) {
        for (u32 i = threadIdx.x; i < width; i += 256u) {
            u32 h = i / hd;
            u32 d = i - h * hd;
            v[((u64)h * n_total + r) * hd + d] = f32_to_bf16(src[i]);
        }
        return;
    }
    u32 half = hd >> 1;
    u32 quarter = half >> 1;
    for (u32 i = threadIdx.x; i < half; i += 256u) {
        u32 m = (i < quarter) ? (2u * i) : (2u * (i - quarter) + 1u);
        sf[i] = (float)pow((double)theta, -2.0 * (double)m / (double)hd);
    }
    __syncthreads();
    u16* dst = (part == 0u) ? q : k;
    float py = (float)(r / gx);
    float px = (float)(r % gx);
    u32 total_pairs = width >> 1;
    for (u32 j = threadIdx.x; j < total_pairs; j += 256u) {
        u32 h = j / half;
        u32 i = j - h * half;
        float ang = ((i < quarter) ? py : px) * sf[i];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float a = src[2u * j];
        float b = src[2u * j + 1u];
        u64 out_idx = ((u64)h * n_total + r) * hd + 2u * i;
        dst[out_idx] = f32_to_bf16(a * cs - b * sn);
        dst[out_idx + 1u] = f32_to_bf16(a * sn + b * cs);
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void vision_flash_attn_bf16_hd128(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    u16* __restrict__ O,
    u32 n,
    u32 heads,
    float scale
) {
    constexpr u32 BR = 64u;
    constexpr u32 BC = 32u;
    constexpr u32 HD = 128u;
    constexpr u32 STRIDE = 136u;
    __shared__ __align__(128) u16 sQ[BR * STRIDE];
    __shared__ __align__(128) u16 sK[BC * STRIDE];
    __shared__ __align__(128) u16 sV[BC * STRIDE];

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 ql = lane & 3u;

    u32 q0 = blockIdx.x * BR;
    u32 head = blockIdx.y;
    u32 width = heads * HD;
    u64 head_off = (u64)head * n * HD;
    const u16* qh = Q + head_off;
    const u16* kh = K + head_off;
    const u16* vh = V + head_off;

#pragma unroll
    for (u32 step = 0u; step < 8u; ++step) {
        u32 idx = tid + step * 128u;
        u32 r = idx >> 4;
        u32 seg = idx & 15u;
        u32 gr = q0 + r;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (gr < n) {
            val = *(const uint4*)(qh + (u64)gr * HD + (seg << 3));
        }
        *(uint4*)(sQ + r * STRIDE + (seg << 3)) = val;
    }
    __syncthreads();

    float acc_o[16][4];
#pragma unroll
    for (u32 d = 0u; d < 16u; ++d) {
#pragma unroll
        for (u32 l = 0u; l < 4u; ++l) {
            acc_o[d][l] = 0.0f;
        }
    }
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    u32 wm_row = warp * 16u;
    u32 a_row_off = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 a_col_off = ((lane >> 4) & 1u) << 3;
    u32 b_row_off = lane & 7u;
    u32 b_col_off = ((lane >> 3) & 1u) << 3;
    u32 vt_row_off = lane & 15u;

    for (u32 kv0 = 0u; kv0 < n; kv0 += BC) {
#pragma unroll
        for (u32 step = 0u; step < 4u; ++step) {
            u32 idx = tid + step * 128u;
            u32 r = idx >> 4;
            u32 seg = idx & 15u;
            u32 gr = kv0 + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (gr < n) {
                kv = *(const uint4*)(kh + (u64)gr * HD + (seg << 3));
                vv = *(const uint4*)(vh + (u64)gr * HD + (seg << 3));
            }
            *(uint4*)(sK + r * STRIDE + (seg << 3)) = kv;
            *(uint4*)(sV + r * STRIDE + (seg << 3)) = vv;
        }
        __syncthreads();

        float acc_s[4][4];
#pragma unroll
        for (u32 tj = 0u; tj < 4u; ++tj) {
            acc_s[tj][0] = 0.0f;
            acc_s[tj][1] = 0.0f;
            acc_s[tj][2] = 0.0f;
            acc_s[tj][3] = 0.0f;
        }

#pragma unroll
        for (u32 kd = 0u; kd < HD; kd += 16u) {
            u32 qa[4];
            ldmatrix_x4(
                qa[0], qa[1], qa[2], qa[3],
                smem_u32(sQ + (wm_row + a_row_off) * STRIDE + kd + a_col_off)
            );
#pragma unroll
            for (u32 tj = 0u; tj < 4u; ++tj) {
                u32 kb0, kb1;
                ldmatrix_x2(
                    kb0, kb1,
                    smem_u32(sK + (tj * 8u + b_row_off) * STRIDE + kd + b_col_off)
                );
                mma_bf16_16816(acc_s[tj], qa, kb0, kb1);
            }
        }

        float rm0 = -1e30f;
        float rm1 = -1e30f;
#pragma unroll
        for (u32 tj = 0u; tj < 4u; ++tj) {
            u32 c0 = kv0 + tj * 8u + (ql << 1);
            u32 c1 = c0 + 1u;
            acc_s[tj][0] = (c0 < n) ? (acc_s[tj][0] * scale) : -1e30f;
            acc_s[tj][1] = (c1 < n) ? (acc_s[tj][1] * scale) : -1e30f;
            acc_s[tj][2] = (c0 < n) ? (acc_s[tj][2] * scale) : -1e30f;
            acc_s[tj][3] = (c1 < n) ? (acc_s[tj][3] * scale) : -1e30f;
            rm0 = fmaxf(rm0, fmaxf(acc_s[tj][0], acc_s[tj][1]));
            rm1 = fmaxf(rm1, fmaxf(acc_s[tj][2], acc_s[tj][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        float m0_new = fmaxf(m0, rm0);
        float m1_new = fmaxf(m1, rm1);
        float a0 = (m0 > -1e29f) ? expf(m0 - m0_new) : 0.0f;
        float a1 = (m1 > -1e29f) ? expf(m1 - m1_new) : 0.0f;
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (u32 d = 0u; d < 16u; ++d) {
            acc_o[d][0] *= a0;
            acc_o[d][1] *= a0;
            acc_o[d][2] *= a1;
            acc_o[d][3] *= a1;
        }

        float ps0 = 0.0f;
        float ps1 = 0.0f;
        u32 ap[2][4];
#pragma unroll
        for (u32 kt = 0u; kt < 2u; ++kt) {
            u32 t0 = kt * 2u;
            u32 t1 = t0 + 1u;
            u32 c00 = kv0 + t0 * 8u + (ql << 1);
            u32 c01 = c00 + 1u;
            u32 c10 = kv0 + t1 * 8u + (ql << 1);
            u32 c11 = c10 + 1u;

            float p00 = (c00 < n) ? expf(acc_s[t0][0] - m0_new) : 0.0f;
            float p01 = (c01 < n) ? expf(acc_s[t0][1] - m0_new) : 0.0f;
            float p02 = (c00 < n) ? expf(acc_s[t0][2] - m1_new) : 0.0f;
            float p03 = (c01 < n) ? expf(acc_s[t0][3] - m1_new) : 0.0f;

            float p10 = (c10 < n) ? expf(acc_s[t1][0] - m0_new) : 0.0f;
            float p11 = (c11 < n) ? expf(acc_s[t1][1] - m0_new) : 0.0f;
            float p12 = (c10 < n) ? expf(acc_s[t1][2] - m1_new) : 0.0f;
            float p13 = (c11 < n) ? expf(acc_s[t1][3] - m1_new) : 0.0f;

            ps0 += (p00 + p01) + (p10 + p11);
            ps1 += (p02 + p03) + (p12 + p13);

            ap[kt][0] = f32x2_to_bf16x2(p00, p01);
            ap[kt][1] = f32x2_to_bf16x2(p02, p03);
            ap[kt][2] = f32x2_to_bf16x2(p10, p11);
            ap[kt][3] = f32x2_to_bf16x2(p12, p13);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 += ps0;
        l1 += ps1;
        m0 = m0_new;
        m1 = m1_new;

#pragma unroll
        for (u32 kt = 0u; kt < 2u; ++kt) {
            u32 v_row = kt * 16u + vt_row_off;
#pragma unroll
            for (u32 dt = 0u; dt < 16u; ++dt) {
                u32 vb0, vb1;
                ldmatrix_x2_trans(
                    vb0, vb1,
                    smem_u32(sV + v_row * STRIDE + dt * 8u)
                );
                mma_bf16_16816(acc_o[dt], ap[kt], vb0, vb1);
            }
        }
        __syncthreads();
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    u32 row0 = q0 + wm_row + g;
    u32 row1 = row0 + 8u;
    if (row0 < n) {
        u16* dst0 = O + (u64)row0 * width + head * HD;
#pragma unroll
        for (u32 dt = 0u; dt < 16u; ++dt) {
            *(u32*)(dst0 + dt * 8u + (ql << 1)) =
                f32x2_to_bf16x2(acc_o[dt][0] * inv0, acc_o[dt][1] * inv0);
        }
    }
    if (row1 < n) {
        u16* dst1 = O + (u64)row1 * width + head * HD;
#pragma unroll
        for (u32 dt = 0u; dt < 16u; ++dt) {
            *(u32*)(dst1 + dt * 8u + (ql << 1)) =
                f32x2_to_bf16x2(acc_o[dt][2] * inv1, acc_o[dt][3] * inv1);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void vision_flash_attn_bf16_generic(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    u16* __restrict__ O,
    u32 n,
    u32 heads,
    u32 hd,
    float scale
) {
    __shared__ float q_smem[256];
    __shared__ float scores_smem[128];
    __shared__ float red_max[4];
    __shared__ float red_sum[4];

    u32 q_row = blockIdx.x;
    u32 head = blockIdx.y;
    if (q_row >= n || head >= heads) return;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 width = heads * hd;
    u64 head_off = (u64)head * n * hd;
    const u16* qh = Q + head_off + (u64)q_row * hd;
    const u16* kh = K + head_off;
    const u16* vh = V + head_off;

    for (u32 d = tid; d < hd; d += 128u) {
        q_smem[d] = bf16_to_f32(qh[d]);
    }
    __syncthreads();

    float o_acc0 = 0.0f;
    float o_acc1 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    for (u32 kv0 = 0u; kv0 < n; kv0 += 128u) {
        u32 k_row = kv0 + tid;
        float sc = -1e30f;
        if (k_row < n) {
            const u16* kr = kh + (u64)k_row * hd;
            float dot = 0.0f;
            for (u32 d = 0u; d < hd; ++d) {
                dot = fmaf(q_smem[d], bf16_to_f32(kr[d]), dot);
            }
            sc = dot * scale;
        }
        float wm = sc;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
        if (lane == 0u) red_max[warp] = wm;
        __syncthreads();
        float bm = fmaxf(fmaxf(red_max[0], red_max[1]), fmaxf(red_max[2], red_max[3]));
        float m_new = fmaxf(m_run, bm);
        float p = (k_row < n) ? expf(sc - m_new) : 0.0f;
        scores_smem[tid] = p;
        float ws = p;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
        if (lane == 0u) red_sum[warp] = ws;
        __syncthreads();
        float bs = (red_sum[0] + red_sum[1]) + (red_sum[2] + red_sum[3]);
        float alpha = (m_run > -1e29f) ? expf(m_run - m_new) : 0.0f;
        l_run = l_run * alpha + bs;
        o_acc0 *= alpha;
        o_acc1 *= alpha;
        m_run = m_new;

        u32 cnt = (n - kv0 < 128u) ? (n - kv0) : 128u;
        if (tid < hd) {
            float acc = o_acc0;
            for (u32 j = 0u; j < cnt; ++j) {
                acc = fmaf(scores_smem[j], bf16_to_f32(vh[(u64)(kv0 + j) * hd + tid]), acc);
            }
            o_acc0 = acc;
        }
        if (tid + 128u < hd) {
            float acc = o_acc1;
            for (u32 j = 0u; j < cnt; ++j) {
                acc = fmaf(scores_smem[j], bf16_to_f32(vh[(u64)(kv0 + j) * hd + tid + 128u]), acc);
            }
            o_acc1 = acc;
        }
        __syncthreads();
    }

    float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    u16* dst = O + (u64)q_row * width + head * hd;
    if (tid < hd) dst[tid] = f32_to_bf16(o_acc0 * inv);
    if (tid + 128u < hd) dst[tid + 128u] = f32_to_bf16(o_acc1 * inv);
}

extern "C" __global__ __launch_bounds__(256, 4) void vision_swiglu_bf16(
    const float* __restrict__ gu,
    u16* __restrict__ out,
    u32 f
) {
    const float* row = gu + (u64)blockIdx.x * 2ull * f;
    u16* dst = out + (u64)blockIdx.x * f;
    for (u32 i = threadIdx.x; i < f; i += 256u) {
        float g = row[i];
        float silu = g / (1.0f + expf(-g));
        dst[i] = f32_to_bf16(silu * row[f + i]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void vision_unfold2_bf16(
    const u16* __restrict__ x,
    u16* __restrict__ out,
    u32 gx,
    u32 width
) {
    u32 mr = blockIdx.x;
    u32 mx = gx >> 1;
    u32 by = mr / mx;
    u32 bx = mr - by * mx;
    u32 total = 4u * width;
    u16* dst = out + (u64)mr * total;
    for (u32 i = threadIdx.x; i < total; i += 256u) {
        u32 c = i >> 2;
        u32 rem = i & 3u;
        u32 ky = rem >> 1;
        u32 kx = rem & 1u;
        u64 src_r = (u64)(2u * by + ky) * gx + (2u * bx + kx);
        dst[i] = x[src_r * width + c];
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void vision_gelu_bf16(
    const float* __restrict__ x,
    u16* __restrict__ out,
    u64 count
) {
    u64 idx = (u64)blockIdx.x * 256ull + threadIdx.x;
    u64 stride = (u64)gridDim.x * 256ull;
    for (u64 i = idx; i < count; i += stride) {
        float v = x[i];
        float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        out[i] = f32_to_bf16(0.5f * v * (1.0f + t));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void vision_splice_streams_f32(
    const float* __restrict__ vision_rows,
    const u32* __restrict__ src_rows,
    const u32* __restrict__ dst_toks,
    float* __restrict__ streams,
    u32 count,
    u32 hidden_size
) {
    u32 item = blockIdx.y;
    u32 col = blockIdx.x * 256u + threadIdx.x;
    if (item >= count || col >= hidden_size) return;
    u32 sr = src_rows[item];
    u32 dt = dst_toks[item];
    float v = vision_rows[(u64)sr * hidden_size + col];
    u64 base = (u64)dt * 3ull * hidden_size + col;
    streams[base] = v;
    streams[base + hidden_size] = v;
    streams[base + 2ull * hidden_size] = v;
}
"#;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImagePlan {
    pub cols: usize,
    pub rows: usize,
    pub patch_size: usize,
    pub merge_size: usize,
}

impl ImagePlan {
    pub const fn cell_pixels(self) -> usize {
        self.patch_size * self.merge_size
    }

    pub const fn width_px(self) -> usize {
        self.cols * self.cell_pixels()
    }

    pub const fn height_px(self) -> usize {
        self.rows * self.cell_pixels()
    }

    pub const fn grid_x(self) -> usize {
        self.cols * self.merge_size
    }

    pub const fn grid_y(self) -> usize {
        self.rows * self.merge_size
    }

    pub const fn patch_count(self) -> usize {
        self.grid_x() * self.grid_y()
    }

    pub const fn merged_count(self) -> usize {
        self.cols * self.rows
    }

    pub const fn block_rows(self) -> usize {
        self.rows * (self.cols + 1)
    }
}

pub fn plan_image(
    width: usize,
    height: usize,
    image_size: usize,
    patch_size: usize,
    merge_size: usize,
) -> Result<ImagePlan, ModelError> {
    let cell = patch_size * merge_size;
    if width == 0 || height == 0 || cell == 0 || image_size == 0 {
        return Err(ModelError::InvalidConfig(
            "invalid image or encoder geometry".to_string(),
        ));
    }
    let mut fw = width as f64;
    let mut fh = height as f64;
    let img_sz = image_size as f64;
    let ratio = (fh / img_sz).max(fw / img_sz);
    if ratio > 1.0 {
        fw = (fw / ratio).round_ties_even().max(1.0);
        fh = (fh / ratio).round_ties_even().max(1.0);
    }
    let cols = ((fw as usize).saturating_sub(1)) / cell + 1;
    let rows = ((fh as usize).saturating_sub(1)) / cell + 1;
    Ok(ImagePlan {
        cols,
        rows,
        patch_size,
        merge_size,
    })
}

fn cubic_weights(x: f32) -> [f32; 4] {
    let a = -0.75f32;
    let xp1 = x + 1.0;
    let omx = 1.0 - x;
    let w0 = ((a * xp1 - 5.0 * a) * xp1 + 8.0 * a) * xp1 - 4.0 * a;
    let w1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let w2 = ((a + 2.0) * omx - (a + 3.0)) * omx * omx + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

struct CubicTaps {
    at: Vec<usize>,
    w: Vec<f32>,
}

fn build_cubic_taps(src: usize, dst: usize) -> CubicTaps {
    let mut at = Vec::with_capacity(dst * 4);
    let mut w = Vec::with_capacity(dst * 4);
    let scale = (src as f64) / (dst as f64);
    let max_idx = (src as isize) - 1;
    for d in 0..dst {
        let f_raw = (((d as f64) + 0.5) * scale - 0.5) as f32;
        let s = f_raw.floor() as isize;
        let frac = f_raw - (s as f32);
        let cw = cubic_weights(frac);
        w.extend_from_slice(&cw);
        for k in 0..4isize {
            let clamped = (s - 1 + k).clamp(0, max_idx) as usize;
            at.push(clamped);
        }
    }
    CubicTaps { at, w }
}

pub fn preprocess_mistral5(src: &DecodedImage, plan: ImagePlan) -> Vec<f32> {
    let dst_w = plan.width_px();
    let dst_h = plan.height_px();
    let sw = src.width;
    let sh = src.height;
    let mut horiz = vec![0.0f32; sh * dst_w * 3];
    if dst_w == sw && dst_h == sh {
        for (o, &b) in horiz.iter_mut().zip(src.rgb.iter()) {
            *o = b as f32;
        }
    } else {
        let tx = build_cubic_taps(sw, dst_w);
        for y in 0..sh {
            let src_row = &src.rgb[y * sw * 3..(y + 1) * sw * 3];
            let dst_row = &mut horiz[y * dst_w * 3..(y + 1) * dst_w * 3];
            for x in 0..dst_w {
                let b = x * 4;
                let i0 = tx.at[b] * 3;
                let i1 = tx.at[b + 1] * 3;
                let i2 = tx.at[b + 2] * 3;
                let i3 = tx.at[b + 3] * 3;
                let w0 = tx.w[b];
                let w1 = tx.w[b + 1];
                let w2 = tx.w[b + 2];
                let w3 = tx.w[b + 3];
                for c in 0..3 {
                    dst_row[x * 3 + c] = (src_row[i0 + c] as f32) * w0
                        + (src_row[i1 + c] as f32) * w1
                        + (src_row[i2 + c] as f32) * w2
                        + (src_row[i3 + c] as f32) * w3;
                }
            }
        }
    }

    let mut planar = vec![0.0f32; 3 * dst_h * dst_w];
    let plane = dst_h * dst_w;
    if dst_w == sw && dst_h == sh {
        for y in 0..dst_h {
            for x in 0..dst_w {
                let idx = (y * dst_w + x) * 3;
                for c in 0..3 {
                    let n = (horiz[idx + c] / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
                    planar[c * plane + y * dst_w + x] = n;
                }
            }
        }
    } else {
        let ty = build_cubic_taps(sh, dst_h);
        for y in 0..dst_h {
            let b = y * 4;
            let r0 = &horiz[ty.at[b] * dst_w * 3..(ty.at[b] + 1) * dst_w * 3];
            let r1 = &horiz[ty.at[b + 1] * dst_w * 3..(ty.at[b + 1] + 1) * dst_w * 3];
            let r2 = &horiz[ty.at[b + 2] * dst_w * 3..(ty.at[b + 2] + 1) * dst_w * 3];
            let r3 = &horiz[ty.at[b + 3] * dst_w * 3..(ty.at[b + 3] + 1) * dst_w * 3];
            let w0 = ty.w[b];
            let w1 = ty.w[b + 1];
            let w2 = ty.w[b + 2];
            let w3 = ty.w[b + 3];
            for x in 0..dst_w {
                let x3 = x * 3;
                for c in 0..3 {
                    let v = r0[x3 + c] * w0 + r1[x3 + c] * w1 + r2[x3 + c] * w2 + r3[x3 + c] * w3;
                    let n = (v / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
                    planar[c * plane + y * dst_w + x] = n;
                }
            }
        }
    }
    planar
}

pub fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedImage, ModelError> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        decode_png(bytes)
    } else if bytes.len() >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8 {
        decode_jpeg(bytes)
    } else {
        Err(ModelError::InvalidConfig(
            "unsupported image format (expected PNG or baseline JPEG)".to_string(),
        ))
    }
}

fn composite_alpha_over_white(rgb: &mut [u8], alpha: &[u8]) {
    for (i, &a_u8) in alpha.iter().enumerate() {
        let a = a_u8 as i32;
        if a == 255 {
            continue;
        }
        let inv = 255 - a;
        let base = i * 3;
        for c in 0..3 {
            let s = rgb[base + c] as i32;
            let t = 255 * inv + s * a + 128;
            rgb[base + c] = (((t >> 8) + t) >> 8) as u8;
        }
    }
}

struct InflateBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> InflateBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    fn ensure(&mut self, n: u32) -> Result<(), ModelError> {
        while self.bits < n && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        if self.bits < n {
            return Err(ModelError::InvalidConfig(
                "truncated deflate bitstream".to_string(),
            ));
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, ModelError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bits & 7;
        self.buf >>= drop_bits;
        self.bits -= drop_bits;
    }

    fn read_u16_le_aligned(&mut self) -> Result<u16, ModelError> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
}

struct InflateHuff {
    count: [u16; 16],
    first_code: [u32; 16],
    first_sym: [u16; 16],
    syms: Vec<u16>,
    max_len: usize,
}

impl InflateHuff {
    fn build(lengths: &[u8]) -> Result<Self, ModelError> {
        let mut count = [0u16; 16];
        let mut max_len = 0usize;
        for &l in lengths {
            if l > 15 {
                return Err(ModelError::InvalidConfig(
                    "invalid deflate huffman code length".to_string(),
                ));
            }
            if l > 0 {
                count[l as usize] += 1;
                max_len = max_len.max(l as usize);
            }
        }
        let mut first_code = [0u32; 16];
        let mut first_sym = [0u16; 16];
        let mut code = 0u32;
        let mut sym_idx = 0u16;
        for bits in 1..=15 {
            first_code[bits] = code;
            first_sym[bits] = sym_idx;
            sym_idx = sym_idx.wrapping_add(count[bits]);
            code = (code + count[bits] as u32) << 1;
        }
        let mut syms = vec![0u16; sym_idx as usize];
        let mut offs = first_sym;
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offs[l as usize] as usize;
                syms[idx] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self {
            count,
            first_code,
            first_sym,
            syms,
            max_len,
        })
    }

    fn decode(&self, br: &mut InflateBitReader<'_>) -> Result<u16, ModelError> {
        let mut code = 0u32;
        for len in 1..=self.max_len {
            let bit = br.read_bits(1)?;
            code = (code << 1) | bit;
            let cnt = self.count[len] as u32;
            let fc = self.first_code[len];
            if cnt > 0 && code >= fc && (code - fc) < cnt {
                let idx = self.first_sym[len] as usize + (code - fc) as usize;
                return Ok(self.syms[idx]);
            }
        }
        Err(ModelError::InvalidConfig(
            "invalid deflate huffman code".to_string(),
        ))
    }
}

fn inflate_zlib(data: &[u8], max_out: usize) -> Result<Vec<u8>, ModelError> {
    if data.len() < 6 {
        return Err(ModelError::InvalidConfig(
            "truncated zlib stream".to_string(),
        ));
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0f) != 8 || !(((cmf as u16) << 8) | flg as u16).is_multiple_of(31) {
        return Err(ModelError::InvalidConfig("invalid zlib header".to_string()));
    }
    if (flg & 0x20) != 0 {
        return Err(ModelError::InvalidConfig(
            "preset zlib dictionary not supported".to_string(),
        ));
    }
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = InflateBitReader::new(&data[2..]);
    let mut out = Vec::with_capacity(max_out.min(1 << 20));
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            let len = br.read_u16_le_aligned()? as usize;
            let nlen = br.read_u16_le_aligned()?;
            if (len as u16) != !nlen {
                return Err(ModelError::InvalidConfig(
                    "invalid deflate stored block length".to_string(),
                ));
            }
            if out.len().saturating_add(len) > max_out {
                return Err(ModelError::InvalidConfig(
                    "deflate output exceeds image buffer bound".to_string(),
                ));
            }
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_huff, dist_huff) = if btype == 1 {
                let mut lit_lens = [0u8; 288];
                lit_lens[..144].fill(8);
                lit_lens[144..256].fill(9);
                lit_lens[256..280].fill(7);
                lit_lens[280..288].fill(8);
                let dist_lens = [5u8; 32];
                (
                    InflateHuff::build(&lit_lens)?,
                    InflateHuff::build(&dist_lens)?,
                )
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_huff = InflateHuff::build(&cl_lens)?;
                let total = hlit + hdist;
                let mut lens = Vec::with_capacity(total);
                while lens.len() < total {
                    let sym = cl_huff.decode(&mut br)?;
                    match sym {
                        0..=15 => lens.push(sym as u8),
                        16 => {
                            let prev = *lens.last().ok_or_else(|| {
                                ModelError::InvalidConfig("invalid deflate repeat code".to_string())
                            })?;
                            let rep = br.read_bits(2)? as usize + 3;
                            for _ in 0..rep {
                                lens.push(prev);
                            }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            lens.resize(lens.len() + rep, 0);
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            lens.resize(lens.len() + rep, 0);
                        }
                        _ => {
                            return Err(ModelError::InvalidConfig(
                                "invalid deflate code length symbol".to_string(),
                            ));
                        }
                    }
                }
                if lens.len() > total {
                    return Err(ModelError::InvalidConfig(
                        "deflate code length table overflow".to_string(),
                    ));
                }
                (
                    InflateHuff::build(&lens[..hlit])?,
                    InflateHuff::build(&lens[hlit..])?,
                )
            };

            loop {
                let sym = lit_huff.decode(&mut br)?;
                if sym < 256 {
                    if out.len() >= max_out {
                        return Err(ModelError::InvalidConfig(
                            "deflate output exceeds image buffer bound".to_string(),
                        ));
                    }
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else if sym <= 285 {
                    let li = (sym - 257) as usize;
                    let length =
                        LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                    let dsym = dist_huff.decode(&mut br)? as usize;
                    if dsym >= 30 {
                        return Err(ModelError::InvalidConfig(
                            "invalid deflate distance symbol".to_string(),
                        ));
                    }
                    let dist =
                        DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err(ModelError::InvalidConfig(
                            "invalid deflate back-reference distance".to_string(),
                        ));
                    }
                    if out.len().saturating_add(length) > max_out {
                        return Err(ModelError::InvalidConfig(
                            "deflate output exceeds image buffer bound".to_string(),
                        ));
                    }
                    let start = out.len() - dist;
                    for k in 0..length {
                        let b = out[start + k];
                        out.push(b);
                    }
                } else {
                    return Err(ModelError::InvalidConfig(
                        "invalid deflate literal/length symbol".to_string(),
                    ));
                }
            }
        } else {
            return Err(ModelError::InvalidConfig(
                "invalid deflate block type 3".to_string(),
            ));
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i32;
    let bi = b as i32;
    let ci = c as i32;
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn unfilter_png_pass(
    raw: &[u8],
    offset: &mut usize,
    pass_w: usize,
    pass_h: usize,
    bits_per_pixel: usize,
) -> Result<Vec<u8>, ModelError> {
    let row_bytes = (pass_w * bits_per_pixel).div_ceil(8);
    let bpp = bits_per_pixel.div_ceil(8).max(1);
    let mut out = vec![0u8; pass_h * row_bytes];
    for y in 0..pass_h {
        if *offset + 1 + row_bytes > raw.len() {
            return Err(ModelError::InvalidConfig(
                "truncated PNG scanline data".to_string(),
            ));
        }
        let filter = raw[*offset];
        *offset += 1;
        let src = &raw[*offset..*offset + row_bytes];
        *offset += row_bytes;
        let cur_start = y * row_bytes;
        let prev_start = if y > 0 { (y - 1) * row_bytes } else { 0 };
        match filter {
            0 => {
                out[cur_start..cur_start + row_bytes].copy_from_slice(src);
            }
            1 => {
                for x in 0..row_bytes {
                    let left = if x >= bpp {
                        out[cur_start + x - bpp]
                    } else {
                        0
                    };
                    out[cur_start + x] = src[x].wrapping_add(left);
                }
            }
            2 => {
                for x in 0..row_bytes {
                    let up = if y > 0 { out[prev_start + x] } else { 0 };
                    out[cur_start + x] = src[x].wrapping_add(up);
                }
            }
            3 => {
                for x in 0..row_bytes {
                    let left = if x >= bpp {
                        out[cur_start + x - bpp] as u16
                    } else {
                        0
                    };
                    let up = if y > 0 { out[prev_start + x] as u16 } else { 0 };
                    out[cur_start + x] = src[x].wrapping_add(((left + up) >> 1) as u8);
                }
            }
            4 => {
                for x in 0..row_bytes {
                    let a = if x >= bpp {
                        out[cur_start + x - bpp]
                    } else {
                        0
                    };
                    let b = if y > 0 { out[prev_start + x] } else { 0 };
                    let c = if y > 0 && x >= bpp {
                        out[prev_start + x - bpp]
                    } else {
                        0
                    };
                    out[cur_start + x] = src[x].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported PNG filter type {other}"
                )));
            }
        }
    }
    Ok(out)
}

fn scale_sample_to_u8(val: u16, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => {
            if val != 0 {
                255
            } else {
                0
            }
        }
        2 => (val as u8) * 85,
        4 => (val as u8) * 17,
        8 => val as u8,
        16 => (val >> 8) as u8,
        _ => val as u8,
    }
}

fn read_packed_sample(row: &[u8], idx: usize, bit_depth: u8) -> u16 {
    match bit_depth {
        1 => ((row[idx >> 3] >> (7 - (idx & 7))) & 1) as u16,
        2 => ((row[idx >> 2] >> (6 - 2 * (idx & 3))) & 3) as u16,
        4 => ((row[idx >> 1] >> (4 - 4 * (idx & 1))) & 15) as u16,
        8 => row[idx] as u16,
        16 => u16::from_be_bytes([row[idx * 2], row[idx * 2 + 1]]),
        _ => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_png_pass_pixels(
    pass_data: &[u8],
    pass_w: usize,
    pass_h: usize,
    x0: usize,
    y0: usize,
    dx: usize,
    dy: usize,
    full_w: usize,
    bit_depth: u8,
    color_type: u8,
    palette: &[u8],
    trns: &[u8],
    rgb: &mut [u8],
    alpha: &mut Option<Vec<u8>>,
) -> Result<(), ModelError> {
    let channels: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported PNG color_type {color_type}"
            )));
        }
    };
    let row_bytes = (pass_w * channels * bit_depth as usize).div_ceil(8);
    let trns_gray = if color_type == 0 && trns.len() >= 2 {
        Some(u16::from_be_bytes([trns[0], trns[1]]))
    } else {
        None
    };
    let trns_rgb = if color_type == 2 && trns.len() >= 6 {
        Some([
            u16::from_be_bytes([trns[0], trns[1]]),
            u16::from_be_bytes([trns[2], trns[3]]),
            u16::from_be_bytes([trns[4], trns[5]]),
        ])
    } else {
        None
    };

    for py in 0..pass_h {
        let row = &pass_data[py * row_bytes..(py + 1) * row_bytes];
        let fy = y0 + py * dy;
        for px in 0..pass_w {
            let fx = x0 + px * dx;
            let dst_px = fy * full_w + fx;
            let dst = dst_px * 3;
            match color_type {
                0 => {
                    let raw_g = read_packed_sample(row, px, bit_depth);
                    let g = scale_sample_to_u8(raw_g, bit_depth);
                    rgb[dst] = g;
                    rgb[dst + 1] = g;
                    rgb[dst + 2] = g;
                    if let Some(ref mut al) = *alpha {
                        al[dst_px] = if trns_gray == Some(raw_g) { 0 } else { 255 };
                    }
                }
                2 => {
                    let r_raw = read_packed_sample(row, px * 3, bit_depth);
                    let g_raw = read_packed_sample(row, px * 3 + 1, bit_depth);
                    let b_raw = read_packed_sample(row, px * 3 + 2, bit_depth);
                    rgb[dst] = scale_sample_to_u8(r_raw, bit_depth);
                    rgb[dst + 1] = scale_sample_to_u8(g_raw, bit_depth);
                    rgb[dst + 2] = scale_sample_to_u8(b_raw, bit_depth);
                    if let Some(ref mut al) = *alpha {
                        al[dst_px] = if trns_rgb == Some([r_raw, g_raw, b_raw]) {
                            0
                        } else {
                            255
                        };
                    }
                }
                3 => {
                    let pi = read_packed_sample(row, px, bit_depth) as usize;
                    if pi * 3 + 2 >= palette.len() {
                        return Err(ModelError::InvalidConfig(
                            "PNG palette index out of bounds".to_string(),
                        ));
                    }
                    rgb[dst] = palette[pi * 3];
                    rgb[dst + 1] = palette[pi * 3 + 1];
                    rgb[dst + 2] = palette[pi * 3 + 2];
                    if let Some(ref mut al) = *alpha {
                        al[dst_px] = if pi < trns.len() { trns[pi] } else { 255 };
                    }
                }
                4 => {
                    let g =
                        scale_sample_to_u8(read_packed_sample(row, px * 2, bit_depth), bit_depth);
                    let a = scale_sample_to_u8(
                        read_packed_sample(row, px * 2 + 1, bit_depth),
                        bit_depth,
                    );
                    rgb[dst] = g;
                    rgb[dst + 1] = g;
                    rgb[dst + 2] = g;
                    if let Some(ref mut al) = *alpha {
                        al[dst_px] = a;
                    }
                }
                6 => {
                    let r =
                        scale_sample_to_u8(read_packed_sample(row, px * 4, bit_depth), bit_depth);
                    let g = scale_sample_to_u8(
                        read_packed_sample(row, px * 4 + 1, bit_depth),
                        bit_depth,
                    );
                    let b = scale_sample_to_u8(
                        read_packed_sample(row, px * 4 + 2, bit_depth),
                        bit_depth,
                    );
                    let a = scale_sample_to_u8(
                        read_packed_sample(row, px * 4 + 3, bit_depth),
                        bit_depth,
                    );
                    rgb[dst] = r;
                    rgb[dst + 1] = g;
                    rgb[dst + 2] = b;
                    if let Some(ref mut al) = *alpha {
                        al[dst_px] = a;
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(())
}

fn decode_png(bytes: &[u8]) -> Result<DecodedImage, ModelError> {
    if bytes.len() < 33 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(ModelError::InvalidConfig(
            "invalid PNG signature".to_string(),
        ));
    }
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut saw_ihdr = false;
    let mut palette: Vec<u8> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let kind = &bytes[pos + 4..pos + 8];
        pos += 8;
        if pos + len + 4 > bytes.len() {
            return Err(ModelError::InvalidConfig("truncated PNG chunk".to_string()));
        }
        let chunk = &bytes[pos..pos + len];
        pos += len + 4;
        match kind {
            b"IHDR" => {
                if len != 13 {
                    return Err(ModelError::InvalidConfig(
                        "invalid PNG IHDR length".to_string(),
                    ));
                }
                width = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                height = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as usize;
                bit_depth = chunk[8];
                color_type = chunk[9];
                if chunk[10] != 0 || chunk[11] != 0 || chunk[12] > 1 {
                    return Err(ModelError::InvalidConfig(
                        "unsupported PNG compression/filter/interlace".to_string(),
                    ));
                }
                interlace = chunk[12];
                if width == 0
                    || height == 0
                    || (width as u64).saturating_mul(height as u64) > MAX_VISION_IMAGE_PIXELS
                {
                    return Err(ModelError::InvalidConfig(format!(
                        "PNG dimensions {width}x{height} out of bounds"
                    )));
                }
                saw_ihdr = true;
            }
            b"PLTE" => {
                palette.extend_from_slice(chunk);
            }
            b"tRNS" => {
                trns.extend_from_slice(chunk);
            }
            b"IDAT" => {
                idat.extend_from_slice(chunk);
            }
            b"IEND" => break,
            _ => {}
        }
    }
    if !saw_ihdr || idat.is_empty() {
        return Err(ModelError::InvalidConfig(
            "PNG missing IHDR or IDAT".to_string(),
        ));
    }
    let channels: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        other => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported PNG color type {other}"
            )));
        }
    };
    let bits_per_pixel = channels * (bit_depth as usize);
    let max_raw = if interlace == 0 {
        height * (1 + (width * bits_per_pixel).div_ceil(8)) + 64
    } else {
        height * (1 + (width * bits_per_pixel).div_ceil(8)) * 2 + 4096
    };
    let raw = inflate_zlib(&idat, max_raw)?;
    let has_alpha = color_type == 4 || color_type == 6 || !trns.is_empty();
    let mut rgb = vec![0u8; width * height * 3];
    let mut alpha = if has_alpha {
        Some(vec![255u8; width * height])
    } else {
        None
    };

    let mut off = 0usize;
    if interlace == 0 {
        let pass = unfilter_png_pass(&raw, &mut off, width, height, bits_per_pixel)?;
        decode_png_pass_pixels(
            &pass, width, height, 0, 0, 1, 1, width, bit_depth, color_type, &palette, &trns,
            &mut rgb, &mut alpha,
        )?;
    } else {
        const ADAM7: [(usize, usize, usize, usize); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        for (x0, y0, dx, dy) in ADAM7 {
            if width <= x0 || height <= y0 {
                continue;
            }
            let pw = (width - x0).div_ceil(dx);
            let ph = (height - y0).div_ceil(dy);
            let pass = unfilter_png_pass(&raw, &mut off, pw, ph, bits_per_pixel)?;
            decode_png_pass_pixels(
                &pass, pw, ph, x0, y0, dx, dy, width, bit_depth, color_type, &palette, &trns,
                &mut rgb, &mut alpha,
            )?;
        }
    }
    if let Some(ref al) = alpha {
        composite_alpha_over_white(&mut rgb, al);
    }
    Ok(DecodedImage { width, height, rgb })
}

#[derive(Clone, Default)]
struct JpegHuff {
    count: [u16; 17],
    first_code: [u32; 17],
    first_sym: [u16; 17],
    syms: Vec<u8>,
    valid: bool,
}

impl JpegHuff {
    fn from_dht(counts: &[u8; 16], syms: &[u8]) -> Self {
        let mut count = [0u16; 17];
        let mut first_code = [0u32; 17];
        let mut first_sym = [0u16; 17];
        let mut code = 0u32;
        let mut idx = 0u16;
        for bits in 1..=16 {
            count[bits] = counts[bits - 1] as u16;
            first_code[bits] = code;
            first_sym[bits] = idx;
            idx = idx.wrapping_add(count[bits]);
            code = (code + count[bits] as u32) << 1;
        }
        Self {
            count,
            first_code,
            first_sym,
            syms: syms.to_vec(),
            valid: true,
        }
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    bits: u32,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
        }
    }

    fn next_byte(&mut self) -> Result<u8, ModelError> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == 0xff {
            while self.pos < self.data.len() && self.data[self.pos] == 0xff {
                self.pos += 1;
            }
            if self.pos < self.data.len() {
                let next = self.data[self.pos];
                if next == 0x00 {
                    self.pos += 1;
                    return Ok(0xff);
                }
                self.pos -= 1;
                return Ok(0);
            }
        }
        Ok(b)
    }

    fn read_bit(&mut self) -> Result<u32, ModelError> {
        if self.bits == 0 {
            let b = self.next_byte()? as u32;
            self.buf = b;
            self.bits = 8;
        }
        self.bits -= 1;
        Ok((self.buf >> self.bits) & 1)
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, ModelError> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    fn decode_huff(&mut self, h: &JpegHuff) -> Result<u8, ModelError> {
        if !h.valid {
            return Err(ModelError::InvalidConfig(
                "missing JPEG Huffman table".to_string(),
            ));
        }
        let mut code = 0u32;
        for len in 1..=16 {
            code = (code << 1) | self.read_bit()?;
            let cnt = h.count[len] as u32;
            let fc = h.first_code[len];
            if cnt > 0 && code >= fc && (code - fc) < cnt {
                let idx = h.first_sym[len] as usize + (code - fc) as usize;
                if idx < h.syms.len() {
                    return Ok(h.syms[idx]);
                }
            }
        }
        Err(ModelError::InvalidConfig(
            "invalid JPEG Huffman code".to_string(),
        ))
    }

    fn consume_restart(&mut self) {
        self.bits = 0;
        self.buf = 0;
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xff {
                let m = self.data[self.pos + 1];
                if (0xd0..=0xd7).contains(&m) {
                    self.pos += 2;
                    return;
                }
                if m == 0x00 {
                    self.pos += 2;
                    continue;
                }
                return;
            }
            self.pos += 1;
        }
    }
}

fn jpeg_extend(v: u32, nbits: u32) -> i32 {
    if nbits == 0 {
        return 0;
    }
    let half = 1u32 << (nbits - 1);
    if v < half {
        (v as i32) - ((1i32 << nbits) - 1)
    } else {
        v as i32
    }
}

fn build_idct_cos_table() -> [[f32; 8]; 8] {
    let mut tab = [[0.0f32; 8]; 8];
    let pi = std::f64::consts::PI;
    for (u, row) in tab.iter_mut().enumerate() {
        let cu = if u == 0 {
            (0.125f64).sqrt()
        } else {
            (0.25f64).sqrt()
        };
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = (cu * (((2 * x + 1) * u) as f64 * pi / 16.0).cos()) as f32;
        }
    }
    tab
}

fn idct_8x8(coeffs: &[i32; 64], cos_tab: &[[f32; 8]; 8], out: &mut [u8; 64]) {
    let mut tmp = [0.0f32; 64];
    for r in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f32;
            for u in 0..8 {
                sum += (coeffs[r * 8 + u] as f32) * cos_tab[u][x];
            }
            tmp[r * 8 + x] = sum;
        }
    }
    for x in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0f32;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * cos_tab[v][y];
            }
            out[y * 8 + x] = (sum + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn decode_jpeg(bytes: &[u8]) -> Result<DecodedImage, ModelError> {
    const ZIGZAG: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    if bytes.len() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8 {
        return Err(ModelError::InvalidConfig("invalid JPEG SOI".to_string()));
    }
    let mut qt = [[0i32; 64]; 4];
    let mut dc_huff: [JpegHuff; 4] = Default::default();
    let mut ac_huff: [JpegHuff; 4] = Default::default();
    let mut restart_interval = 0usize;
    let mut width = 0usize;
    let mut height = 0usize;
    #[derive(Clone, Copy, Default)]
    struct Comp {
        id: u8,
        h: usize,
        v: usize,
        q_id: usize,
        dc_id: usize,
        ac_id: usize,
    }
    let mut comps: Vec<Comp> = Vec::new();
    let mut scan_start = 0usize;
    let mut i = 2usize;
    while i + 1 < bytes.len() {
        if bytes[i] != 0xff {
            i += 1;
            continue;
        }
        while i < bytes.len() && bytes[i] == 0xff {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        if marker == 0xd9 {
            break;
        }
        if marker == 0x00 || marker == 0x01 || (0xd0..=0xd8).contains(&marker) {
            continue;
        }
        if i + 2 > bytes.len() {
            return Err(ModelError::InvalidConfig(
                "truncated JPEG marker".to_string(),
            ));
        }
        let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > bytes.len() {
            return Err(ModelError::InvalidConfig(
                "truncated JPEG segment".to_string(),
            ));
        }
        let seg = &bytes[i + 2..i + seg_len];
        i += seg_len;
        match marker {
            0xdb => {
                let mut p = 0usize;
                while p < seg.len() {
                    let info = seg[p];
                    p += 1;
                    let prec = info >> 4;
                    let id = (info & 0x0f) as usize;
                    if id >= 4 {
                        return Err(ModelError::InvalidConfig("invalid JPEG DQT id".to_string()));
                    }
                    if prec == 0 {
                        if p + 64 > seg.len() {
                            return Err(ModelError::InvalidConfig(
                                "truncated JPEG DQT".to_string(),
                            ));
                        }
                        for k in 0..64 {
                            qt[id][k] = seg[p + k] as i32;
                        }
                        p += 64;
                    } else {
                        if p + 128 > seg.len() {
                            return Err(ModelError::InvalidConfig(
                                "truncated JPEG DQT16".to_string(),
                            ));
                        }
                        for k in 0..64 {
                            qt[id][k] =
                                u16::from_be_bytes([seg[p + 2 * k], seg[p + 2 * k + 1]]) as i32;
                        }
                        p += 128;
                    }
                }
            }
            0xc4 => {
                let mut p = 0usize;
                while p + 17 <= seg.len() {
                    let info = seg[p];
                    p += 1;
                    let tc = info >> 4;
                    let th = (info & 0x0f) as usize;
                    if th >= 4 {
                        return Err(ModelError::InvalidConfig("invalid JPEG DHT id".to_string()));
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[p..p + 16]);
                    p += 16;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if p + total > seg.len() {
                        return Err(ModelError::InvalidConfig("truncated JPEG DHT".to_string()));
                    }
                    let table = JpegHuff::from_dht(&counts, &seg[p..p + total]);
                    p += total;
                    if tc == 0 {
                        dc_huff[th] = table;
                    } else {
                        ac_huff[th] = table;
                    }
                }
            }
            0xdd => {
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xc0 | 0xc1 => {
                if seg.len() < 6 {
                    return Err(ModelError::InvalidConfig("truncated JPEG SOF".to_string()));
                }
                if seg[0] != 8 {
                    return Err(ModelError::InvalidConfig(
                        "unsupported JPEG precision != 8".to_string(),
                    ));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                if width == 0
                    || height == 0
                    || (width as u64).saturating_mul(height as u64) > MAX_VISION_IMAGE_PIXELS
                {
                    return Err(ModelError::InvalidConfig(format!(
                        "JPEG dimensions {width}x{height} out of bounds"
                    )));
                }
                let ncomp = seg[5] as usize;
                if (ncomp != 1 && ncomp != 3) || seg.len() < 6 + ncomp * 3 {
                    return Err(ModelError::InvalidConfig(
                        "unsupported JPEG component count".to_string(),
                    ));
                }
                comps.clear();
                for c in 0..ncomp {
                    let base = 6 + c * 3;
                    let h = ((seg[base + 1] >> 4) as usize).max(1);
                    let v = ((seg[base + 1] & 0x0f) as usize).max(1);
                    let q_id = (seg[base + 2] as usize).min(3);
                    comps.push(Comp {
                        id: seg[base],
                        h,
                        v,
                        q_id,
                        dc_id: 0,
                        ac_id: 0,
                    });
                }
            }
            0xc2 => {
                return Err(ModelError::InvalidConfig(
                    "progressive JPEG not supported (expected baseline JPEG or PNG)".to_string(),
                ));
            }
            0xda => {
                if seg.is_empty() {
                    return Err(ModelError::InvalidConfig("empty JPEG SOS".to_string()));
                }
                let ns = seg[0] as usize;
                if seg.len() < 1 + ns * 2 + 3 {
                    return Err(ModelError::InvalidConfig("truncated JPEG SOS".to_string()));
                }
                for c in 0..ns {
                    let cid = seg[1 + c * 2];
                    let sel = seg[2 + c * 2];
                    if let Some(comp) = comps.iter_mut().find(|x| x.id == cid) {
                        comp.dc_id = ((sel >> 4) as usize).min(3);
                        comp.ac_id = ((sel & 0x0f) as usize).min(3);
                    }
                }
                scan_start = i;
                break;
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 || comps.is_empty() || scan_start == 0 {
        return Err(ModelError::InvalidConfig(
            "JPEG missing SOF or SOS scan data".to_string(),
        ));
    }

    let max_h = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let max_v = comps.iter().map(|c| c.v).max().unwrap_or(1);
    let mcu_w = max_h * 8;
    let mcu_h = max_v * 8;
    let mcu_cols = width.div_ceil(mcu_w);
    let mcu_rows = height.div_ceil(mcu_h);

    let mut br = JpegBitReader::new(bytes, scan_start);
    let cos_tab = build_idct_cos_table();
    let mut rgb = vec![0u8; width * height * 3];
    let mut dc_pred = [0i32; 4];
    let mut mcu_count = 0usize;

    let mut comp_bufs: Vec<Vec<u8>> = comps.iter().map(|c| vec![0u8; c.h * 8 * c.v * 8]).collect();

    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            if restart_interval > 0 && mcu_count > 0 && mcu_count.is_multiple_of(restart_interval) {
                br.consume_restart();
                dc_pred = [0; 4];
            }
            mcu_count += 1;
            for (ci, comp) in comps.iter().enumerate() {
                let cw = comp.h * 8;
                let qtab = &qt[comp.q_id];
                let dh = &dc_huff[comp.dc_id];
                let ah = &ac_huff[comp.ac_id];
                for by in 0..comp.v {
                    for bx in 0..comp.h {
                        let mut coeffs = [0i32; 64];
                        let s = br.decode_huff(dh)? as u32;
                        let diff = if s > 0 {
                            let bits = br.read_bits(s)?;
                            jpeg_extend(bits, s)
                        } else {
                            0
                        };
                        dc_pred[ci] += diff;
                        coeffs[0] = dc_pred[ci] * qtab[0];
                        let mut k = 1usize;
                        while k < 64 {
                            let rs = br.decode_huff(ah)?;
                            if rs == 0 {
                                break;
                            }
                            let run = (rs >> 4) as usize;
                            let size = (rs & 0x0f) as u32;
                            if size == 0 {
                                if run == 15 {
                                    k += 16;
                                } else {
                                    break;
                                }
                            } else {
                                k += run;
                                if k >= 64 {
                                    break;
                                }
                                let bits = br.read_bits(size)?;
                                coeffs[ZIGZAG[k]] = jpeg_extend(bits, size) * qtab[k];
                                k += 1;
                            }
                        }
                        let mut block = [0u8; 64];
                        idct_8x8(&coeffs, &cos_tab, &mut block);
                        let cb = &mut comp_bufs[ci];
                        for py in 0..8 {
                            let dst_row = (by * 8 + py) * cw + bx * 8;
                            cb[dst_row..dst_row + 8].copy_from_slice(&block[py * 8..py * 8 + 8]);
                        }
                    }
                }
            }

            let y_base = my * mcu_h;
            let x_base = mx * mcu_w;
            for py in 0..mcu_h {
                let gy = y_base + py;
                if gy >= height {
                    break;
                }
                for px in 0..mcu_w {
                    let gx = x_base + px;
                    if gx >= width {
                        break;
                    }
                    let dst = (gy * width + gx) * 3;
                    if comps.len() == 1 {
                        let c0 = &comps[0];
                        let sy = py * c0.v / max_v;
                        let sx = px * c0.h / max_h;
                        let yv = comp_bufs[0][sy * (c0.h * 8) + sx];
                        rgb[dst] = yv;
                        rgb[dst + 1] = yv;
                        rgb[dst + 2] = yv;
                    } else {
                        let c0 = &comps[0];
                        let c1 = &comps[1];
                        let c2 = &comps[2];
                        let yv = comp_bufs[0]
                            [(py * c0.v / max_v) * (c0.h * 8) + (px * c0.h / max_h)]
                            as f32;
                        let cb = comp_bufs[1]
                            [(py * c1.v / max_v) * (c1.h * 8) + (px * c1.h / max_h)]
                            as f32
                            - 128.0;
                        let cr = comp_bufs[2]
                            [(py * c2.v / max_v) * (c2.h * 8) + (px * c2.h / max_h)]
                            as f32
                            - 128.0;
                        rgb[dst] = (yv + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                        rgb[dst + 1] = (yv - 0.344136 * cb - 0.714136 * cr)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        rgb[dst + 2] = (yv + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }

    Ok(DecodedImage { width, height, rgb })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionEncoderConfig {
    pub width: usize,
    pub ff_dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub image_size: usize,
    pub layers: usize,
    pub text_hidden_size: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub text_eps: f32,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
}

impl VisionEncoderConfig {
    pub fn from_pack_meta(
        v: &Mistral5VisionPackMeta,
        text_hidden_size: usize,
        text_rms_eps: f64,
    ) -> Result<Self, ModelError> {
        if v.head_count == 0 || !v.embedding_length.is_multiple_of(v.head_count) {
            return Err(ModelError::InvalidConfig(
                "vision embedding_length not divisible by head_count".to_string(),
            ));
        }
        let head_dim = v.embedding_length / v.head_count;
        if !head_dim.is_multiple_of(4) {
            return Err(ModelError::InvalidConfig(format!(
                "vision head_dim {head_dim} not divisible by 4"
            )));
        }
        Ok(Self {
            width: v.embedding_length,
            ff_dim: v.feed_forward_length,
            heads: v.head_count,
            head_dim,
            patch_size: v.patch_size,
            merge_size: v.spatial_merge_size,
            image_size: v.image_size,
            layers: v.block_count,
            text_hidden_size,
            rope_theta: v.rope_freq_base as f32,
            eps: 1e-5,
            text_eps: text_rms_eps as f32,
            image_token_id: v.image_token_id,
            image_break_token_id: v.image_break_token_id,
            image_end_token_id: v.image_end_token_id,
        })
    }

    pub fn max_patches(&self) -> usize {
        let cell = self.patch_size * self.merge_size;
        let side = (self.image_size.saturating_sub(1)) / cell + 1;
        side * side * self.merge_size * self.merge_size
    }

    pub fn plan_for(&self, width: usize, height: usize) -> Result<ImagePlan, ModelError> {
        plan_image(
            width,
            height,
            self.image_size,
            self.patch_size,
            self.merge_size,
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct GlobalSlices {
    patch_embd_f32: usize,
    ln_pre: usize,
    pre_proj_norm: usize,
    merger: usize,
    adapter_in: usize,
    adapter_out: usize,
    total_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct LayerSlices {
    attn_norm: usize,
    ffn_norm: usize,
    attn_qkv: usize,
    attn_out: usize,
    ffn_gate_up: usize,
    ffn_down: usize,
    total_bytes: usize,
}

impl GlobalSlices {
    fn for_cfg(cfg: &VisionEncoderConfig) -> Self {
        let w = cfg.width;
        let e = cfg.text_hidden_size;
        let pp = 3 * cfg.patch_size * cfg.patch_size;
        let mut o = 0usize;
        let mut take = |bytes: usize| -> usize {
            let at = align_up(o, TENSOR_ALIGN);
            o = at + bytes;
            at
        };
        let patch_embd_f32 = take(w * pp * 4);
        let ln_pre = take(w * 4);
        let pre_proj_norm = take(w * 4);
        let merger = take(w * w * 4 * 2);
        let adapter_in = take(e * w * 2);
        let adapter_out = take(e * e * 2);
        let total_bytes = align_up(o, TENSOR_ALIGN);
        Self {
            patch_embd_f32,
            ln_pre,
            pre_proj_norm,
            merger,
            adapter_in,
            adapter_out,
            total_bytes,
        }
    }
}

impl LayerSlices {
    fn for_cfg(cfg: &VisionEncoderConfig) -> Self {
        let w = cfg.width;
        let f = cfg.ff_dim;
        let mut o = 0usize;
        let mut take = |bytes: usize| -> usize {
            let at = align_up(o, TENSOR_ALIGN);
            o = at + bytes;
            at
        };
        let attn_norm = take(w * 4);
        let ffn_norm = take(w * 4);
        let attn_qkv = take(3 * w * w * 2);
        let attn_out = take(w * w * 2);
        let ffn_gate_up = take(2 * f * w * 2);
        let ffn_down = take(w * f * 2);
        let total_bytes = align_up(o, TENSOR_ALIGN);
        Self {
            attn_norm,
            ffn_norm,
            attn_qkv,
            attn_out,
            ffn_gate_up,
            ffn_down,
            total_bytes,
        }
    }
}

pub struct VisionPinGate {
    state: Mutex<(bool, bool)>,
    cv: Condvar,
}

impl Default for VisionPinGate {
    fn default() -> Self {
        Self::new()
    }
}

impl VisionPinGate {
    pub fn new() -> Self {
        Self {
            state: Mutex::new((false, false)),
            cv: Condvar::new(),
        }
    }

    pub fn allow(&self) {
        let mut s = self.state.lock().unwrap();
        s.0 = true;
        self.cv.notify_all();
    }

    pub fn cancel(&self) {
        let mut s = self.state.lock().unwrap();
        s.1 = true;
        self.cv.notify_all();
    }

    fn wait(&self) -> bool {
        let mut s = self.state.lock().unwrap();
        while !s.0 && !s.1 {
            s = self.cv.wait(s).unwrap();
        }
        s.0 && !s.1
    }
}

pub struct PinnedVisionWeights<'a> {
    cfg: VisionEncoderConfig,
    globals: GlobalSlices,
    layer_slices: LayerSlices,
    globals_buf: PinnedHostMmap<'a>,
    layer_bufs: Vec<PinnedHostMmap<'a>>,
    disk_bytes: u64,
}

unsafe impl Send for PinnedVisionWeights<'_> {}
unsafe impl Sync for PinnedVisionWeights<'_> {}

impl<'a> PinnedVisionWeights<'a> {
    pub fn load_from_basalt(
        rt: &'a CudaRuntime,
        basalt: &BasaltFile,
        cfg: VisionEncoderConfig,
    ) -> Result<Self, ModelError> {
        Self::load_from_basalt_gated(rt, basalt, cfg, None)
    }

    pub fn load_from_basalt_gated(
        rt: &'a CudaRuntime,
        basalt: &BasaltFile,
        cfg: VisionEncoderConfig,
        pin_gate: Option<&VisionPinGate>,
    ) -> Result<Self, ModelError> {
        let globals = GlobalSlices::for_cfg(&cfg);
        let layer_slices = LayerSlices::for_cfg(&cfg);
        let w = cfg.width;
        let f = cfg.ff_dim;
        let e = cfg.text_hidden_size;
        let pp = 3 * cfg.patch_size * cfg.patch_size;

        let read_exact_tensor = |name: &str,
                                 expected_dtype: DType,
                                 expected_bytes: usize|
         -> Result<Vec<u8>, ModelError> {
            let meta = basalt
                .tensor(name)
                .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
            if meta.dtype != expected_dtype || meta.bytes as usize != expected_bytes {
                return Err(ModelError::ShapeMismatch(format!(
                    "{name}: expected {expected_dtype:?} {expected_bytes}B, got {:?} {}B",
                    meta.dtype, meta.bytes
                )));
            }
            Ok(basalt.read_tensor_bytes(name)?)
        };

        let total_host_est = globals.total_bytes + cfg.layers * layer_slices.total_bytes;
        let mut globals_host =
            HostMmapBuffer::alloc(globals.total_bytes.max(DIRECT_IO_ALIGN), total_host_est)?;
        let mut disk_bytes = 0u64;

        {
            let patch_bf16 = read_exact_tensor("v.patch_embd", DType::Bf16, w * pp * 2)?;
            disk_bytes += patch_bf16.len() as u64;
            let dst_f32 = unsafe {
                std::slice::from_raw_parts_mut(
                    globals_host.as_mut_ptr().add(globals.patch_embd_f32) as *mut f32,
                    w * pp,
                )
            };
            for (d, &c) in dst_f32.iter_mut().zip(patch_bf16.as_chunks::<2>().0.iter()) {
                *d = bf16_to_f32(u16::from_le_bytes(c));
            }

            let global_copies: [(&str, DType, usize, usize); 5] = [
                ("v.ln_pre", DType::F32, w * 4, globals.ln_pre),
                ("v.pre_proj_norm", DType::F32, w * 4, globals.pre_proj_norm),
                ("v.merger", DType::Bf16, w * w * 4 * 2, globals.merger),
                ("v.adapter_in", DType::Bf16, e * w * 2, globals.adapter_in),
                ("v.adapter_out", DType::Bf16, e * e * 2, globals.adapter_out),
            ];
            let g_slice = globals_host.as_mut_slice();
            for (name, dt, len, off) in global_copies {
                let raw = read_exact_tensor(name, dt, len)?;
                disk_bytes += raw.len() as u64;
                g_slice[off..off + len].copy_from_slice(&raw);
            }
        }

        let mut layer_specs: Vec<(u8, u64, usize)> = Vec::with_capacity(cfg.layers);
        let mut all_contiguous_aligned = cfg.layers > 0;
        let mut shared_part: Option<u8> = None;

        for l in 0..cfg.layers {
            let pfx = format!("v.blk.{l}.");
            let expected: [(&str, DType, usize, usize); 6] = [
                ("attn_norm", DType::F32, w * 4, layer_slices.attn_norm),
                ("ffn_norm", DType::F32, w * 4, layer_slices.ffn_norm),
                (
                    "attn_qkv",
                    DType::Bf16,
                    3 * w * w * 2,
                    layer_slices.attn_qkv,
                ),
                ("attn_out", DType::Bf16, w * w * 2, layer_slices.attn_out),
                (
                    "ffn_gate_up",
                    DType::Bf16,
                    2 * f * w * 2,
                    layer_slices.ffn_gate_up,
                ),
                ("ffn_down", DType::Bf16, w * f * 2, layer_slices.ffn_down),
            ];
            let mut base_off: Option<u64> = None;
            let mut layer_ok = true;
            for (suffix, dt, len, rel_off) in expected {
                let tname = format!("{pfx}{suffix}");
                let loc = basalt.tensor_disk_location(&tname)?;
                if loc.dtype != dt || loc.byte_len as usize != len {
                    return Err(ModelError::ShapeMismatch(format!(
                        "{tname}: expected {dt:?} {len}B, got {:?} {}B",
                        loc.dtype, loc.byte_len
                    )));
                }
                disk_bytes += loc.byte_len;
                if let Some(sp) = shared_part {
                    if loc.part != sp {
                        layer_ok = false;
                    }
                } else {
                    shared_part = Some(loc.part);
                }
                match base_off {
                    None => {
                        if !loc.file_offset.is_multiple_of(DIRECT_IO_ALIGN as u64) {
                            layer_ok = false;
                        }
                        base_off = Some(loc.file_offset);
                    }
                    Some(bo) => {
                        if loc.file_offset != bo + rel_off as u64 {
                            layer_ok = false;
                        }
                    }
                }
            }
            if !layer_ok || !layer_slices.total_bytes.is_multiple_of(DIRECT_IO_ALIGN) {
                all_contiguous_aligned = false;
            }
            if let (Some(part), Some(bo)) = (shared_part, base_off) {
                layer_specs.push((part, bo, layer_slices.total_bytes));
            }
        }

        let globals_buf: PinnedHostMmap<'a>;
        let mut layer_bufs: Vec<PinnedHostMmap<'a>> = Vec::with_capacity(cfg.layers);
        if all_contiguous_aligned && let Some(part) = shared_part {
            let part_path = basalt
                .part_path(part)
                .ok_or_else(|| ModelError::InvalidConfig("missing basalt part path".to_string()))?;
            let direct_file = DirectFile::open_readonly(part_path)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            let mut ring = DirectUringReader::new(32, 64 << 10)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            let alloc_len = layer_slices.total_bytes.max(DIRECT_IO_ALIGN);
            let n_layers = cfg.layers;
            let n_prep = std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(2))
                .unwrap_or(2)
                .clamp(1, 4)
                .min(n_layers);
            let reg_cap = if pin_gate.is_some() {
                n_layers.max(4)
            } else {
                3
            };
            let (reg_tx, reg_rx) = mpsc::sync_channel::<(usize, HostMmapBuffer)>(reg_cap);
            let mut prep_txs = Vec::with_capacity(n_prep);
            let mut prep_rxs = Vec::with_capacity(n_prep);
            for _ in 0..n_prep {
                let (tx, rx) = mpsc::sync_channel::<Result<(usize, HostMmapBuffer), String>>(1);
                prep_txs.push(tx);
                prep_rxs.push(rx);
            }

            let mut pinned_slots: Vec<Option<PinnedHostMmap<'a>>> =
                (0..n_layers).map(|_| None).collect();
            let mut pinned_globals: Option<PinnedHostMmap<'a>> = None;
            thread::scope(|scope| {
                let mut prep_handles = Vec::with_capacity(n_prep);
                for (w_idx, tx) in prep_txs.into_iter().enumerate() {
                    prep_handles.push(scope.spawn(move || {
                        let mut l = w_idx;
                        while l < n_layers {
                            let rem = (n_layers - l).saturating_mul(alloc_len);
                            let res = HostMmapBuffer::alloc(alloc_len, rem)
                                .map(|mut b| {
                                    b.prefault_write();
                                    (l, b)
                                })
                                .map_err(|e| e.to_string());
                            let is_err = res.is_err();
                            if tx.send(res).is_err() || is_err {
                                break;
                            }
                            l += n_prep;
                        }
                    }));
                }

                type PinnedRegResult<'b> = Result<
                    Option<(PinnedHostMmap<'b>, Vec<(usize, PinnedHostMmap<'b>)>)>,
                    CudaError,
                >;
                let reg_handle = scope.spawn(move || -> PinnedRegResult<'a> {
                    if let Some(g) = pin_gate
                        && !g.wait()
                    {
                        return Ok(None);
                    }
                    rt.bind_current_thread()?;
                    let gb = PinnedHostMmap::register_existing(rt, globals_host)?;
                    let mut out = Vec::with_capacity(n_layers);
                    while let Ok((l, buf)) = reg_rx.recv() {
                        out.push((l, PinnedHostMmap::register_existing(rt, buf)?));
                    }
                    Ok(Some((gb, out)))
                });

                let active: std::cell::RefCell<std::collections::HashMap<usize, HostMmapBuffer>> =
                    std::cell::RefCell::new(std::collections::HashMap::with_capacity(4));
                let mut next_l = 0usize;
                let io_res = unsafe {
                    ring.stream_fd_direct_chunks(
                        &direct_file,
                        DIRECT_STREAM_SQE_BYTES,
                        2,
                        || {
                            if next_l >= n_layers {
                                return Ok(None);
                            }
                            let l = next_l;
                            next_l += 1;
                            let (_, file_off, len) = layer_specs[l];
                            let (got_l, mut buf) = prep_rxs[l % n_prep]
                                .recv()
                                .map_err(|_| {
                                    IoError::ExternalHook("vision prep worker exited".into())
                                })?
                                .map_err(IoError::ExternalHook)?;
                            if got_l != l {
                                return Err(IoError::ExternalHook(format!(
                                    "vision prep out of order: got {got_l} expected {l}"
                                )));
                            }
                            let dst_ptr = buf.as_mut_ptr();
                            let dst_cap = buf.len();
                            active.borrow_mut().insert(l, buf);
                            Ok(Some(DirectChunkRead {
                                file_offset: file_off,
                                dst_ptr,
                                dst_capacity: dst_cap,
                                len,
                                tag: l,
                            }))
                        },
                        |l, _| {
                            let buf = active.borrow_mut().remove(&l).ok_or_else(|| {
                                IoError::ExternalHook(format!("missing vision buffer {l}"))
                            })?;
                            reg_tx.send((l, buf)).map_err(|_| {
                                IoError::ExternalHook("vision reg worker stopped".into())
                            })?;
                            Ok(())
                        },
                    )
                };
                drop(prep_rxs);
                drop(reg_tx);
                drop(active);
                for h in prep_handles {
                    let _ = h.join();
                }
                let reg_out = reg_handle.join().map_err(|_| {
                    ModelError::InvalidConfig("vision cuda registration thread panicked".into())
                })??;
                io_res.map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
                let Some((gb, reg_layers)) = reg_out else {
                    return Err(ModelError::InvalidConfig("vision load cancelled".into()));
                };
                pinned_globals = Some(gb);
                for (l, p) in reg_layers {
                    pinned_slots[l] = Some(p);
                }
                Ok::<(), ModelError>(())
            })?;
            globals_buf = pinned_globals.ok_or_else(|| {
                ModelError::InvalidConfig("missing loaded vision globals buffer".into())
            })?;
            for slot in pinned_slots {
                layer_bufs.push(slot.ok_or_else(|| {
                    ModelError::InvalidConfig("missing loaded vision layer buffer".into())
                })?);
            }
        } else {
            let mut layer_hosts: Vec<HostMmapBuffer> = Vec::with_capacity(cfg.layers);
            for l in 0..cfg.layers {
                let rem = (cfg.layers - l).saturating_mul(layer_slices.total_bytes);
                let mut host =
                    HostMmapBuffer::alloc(layer_slices.total_bytes.max(DIRECT_IO_ALIGN), rem)?;
                let dst = host.as_mut_slice();
                let pfx = format!("v.blk.{l}.");
                let copies: [(&str, DType, usize, usize); 6] = [
                    ("attn_norm", DType::F32, w * 4, layer_slices.attn_norm),
                    ("ffn_norm", DType::F32, w * 4, layer_slices.ffn_norm),
                    (
                        "attn_qkv",
                        DType::Bf16,
                        3 * w * w * 2,
                        layer_slices.attn_qkv,
                    ),
                    ("attn_out", DType::Bf16, w * w * 2, layer_slices.attn_out),
                    (
                        "ffn_gate_up",
                        DType::Bf16,
                        2 * f * w * 2,
                        layer_slices.ffn_gate_up,
                    ),
                    ("ffn_down", DType::Bf16, w * f * 2, layer_slices.ffn_down),
                ];
                for (suffix, dt, len, off) in copies {
                    let tname = format!("{pfx}{suffix}");
                    let raw = read_exact_tensor(&tname, dt, len)?;
                    dst[off..off + len].copy_from_slice(&raw);
                }
                layer_hosts.push(host);
            }
            if let Some(g) = pin_gate
                && !g.wait()
            {
                return Err(ModelError::InvalidConfig("vision load cancelled".into()));
            }
            rt.bind_current_thread()?;
            globals_buf = PinnedHostMmap::register_existing(rt, globals_host)?;
            for host in layer_hosts {
                layer_bufs.push(PinnedHostMmap::register_existing(rt, host)?);
            }
        }

        Ok(Self {
            cfg,
            globals,
            layer_slices,
            globals_buf,
            layer_bufs,
            disk_bytes,
        })
    }

    pub fn config(&self) -> &VisionEncoderConfig {
        &self.cfg
    }

    pub fn host_bytes(&self) -> usize {
        self.globals_buf.len()
            + self
                .layer_bufs
                .iter()
                .map(PinnedHostMmap::len)
                .sum::<usize>()
    }

    pub fn disk_bytes(&self) -> u64 {
        self.disk_bytes
    }
}

pub struct VisionKernelLib<'a> {
    rt: &'a CudaRuntime,
    module: CuModule,
    patches_f32: CuFunction,
    rms_norm_f32: CuFunction,
    rms_norm_bf16: CuFunction,
    qkv_2d_rope_bf16: CuFunction,
    flash_attn_bf16_hd128: CuFunction,
    flash_attn_bf16_generic: CuFunction,
    swiglu_bf16: CuFunction,
    unfold2_bf16: CuFunction,
    gelu_bf16: CuFunction,
    splice_streams_f32: CuFunction,
}

unsafe impl Send for VisionKernelLib<'_> {}
unsafe impl Sync for VisionKernelLib<'_> {}

fn load_vision_fn(rt: &CudaRuntime, module: CuModule, name: &str) -> Result<CuFunction, CudaError> {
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
}

impl<'a> VisionKernelLib<'a> {
    pub fn load(rt: &'a CudaRuntime, cache_dir: Option<&Path>) -> Result<Self, CudaError> {
        let nvrtc = NvrtcApi::load()?;
        let default_cache = if cache_dir.is_none() {
            caldera_cuda::default_nvrtc_cache_dir()
        } else {
            None
        };
        let eff_cache = cache_dir.or(default_cache.as_deref());
        let arch = rt.info.arch_accelerated();
        let prog = nvrtc.compile_cached_with_driver(
            VISION_KERNELS_SRC,
            &arch,
            rt.info.driver_version,
            eff_cache,
        )?;
        let mut module: CuModule = std::ptr::null_mut();
        unsafe {
            check_cu((rt.api.cu_module_load_data)(
                &mut module,
                prog.image.as_ptr() as *const c_void,
            ))?;
        }
        let res = (|| -> Result<Self, CudaError> {
            Ok(Self {
                rt,
                module,
                patches_f32: load_vision_fn(rt, module, "vision_patches_f32")?,
                rms_norm_f32: load_vision_fn(rt, module, "vision_rms_norm_f32")?,
                rms_norm_bf16: load_vision_fn(rt, module, "vision_rms_norm_bf16")?,
                qkv_2d_rope_bf16: load_vision_fn(rt, module, "vision_qkv_2d_rope_bf16")?,
                flash_attn_bf16_hd128: load_vision_fn(rt, module, "vision_flash_attn_bf16_hd128")?,
                flash_attn_bf16_generic: load_vision_fn(
                    rt,
                    module,
                    "vision_flash_attn_bf16_generic",
                )?,
                swiglu_bf16: load_vision_fn(rt, module, "vision_swiglu_bf16")?,
                unfold2_bf16: load_vision_fn(rt, module, "vision_unfold2_bf16")?,
                gelu_bf16: load_vision_fn(rt, module, "vision_gelu_bf16")?,
                splice_streams_f32: load_vision_fn(rt, module, "vision_splice_streams_f32")?,
            })
        })();
        if res.is_err() {
            unsafe {
                let _ = (rt.api.cu_module_unload)(module);
            }
        }
        res
    }

    pub fn kernel_resource_stats(&self) -> Vec<(&'static str, i32, i32, i32)> {
        let funcs: [(&'static str, CuFunction); 10] = [
            ("vision_patches_f32", self.patches_f32),
            ("vision_rms_norm_f32", self.rms_norm_f32),
            ("vision_rms_norm_bf16", self.rms_norm_bf16),
            ("vision_qkv_2d_rope_bf16", self.qkv_2d_rope_bf16),
            ("vision_flash_attn_bf16_hd128", self.flash_attn_bf16_hd128),
            (
                "vision_flash_attn_bf16_generic",
                self.flash_attn_bf16_generic,
            ),
            ("vision_swiglu_bf16", self.swiglu_bf16),
            ("vision_unfold2_bf16", self.unfold2_bf16),
            ("vision_gelu_bf16", self.gelu_bf16),
            ("vision_splice_streams_f32", self.splice_streams_f32),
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_patches_f32(
        &self,
        stream: CuStream,
        mut planar: CuDevicePtr,
        mut out: CuDevicePtr,
        mut gx: u32,
        mut gy: u32,
        mut patch: u32,
        mut r0: u32,
        rc: u32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 6] = [
            &mut planar as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut gx as *mut u32 as *mut c_void,
            &mut gy as *mut u32 as *mut c_void,
            &mut patch as *mut u32 as *mut c_void,
            &mut r0 as *mut u32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.patches_f32,
                rc,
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_rms_norm_f32(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: u32,
        mut n: u32,
        mut eps: f32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 5] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.rms_norm_f32,
                rows,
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_rms_norm_bf16(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: u32,
        mut n: u32,
        mut eps: f32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 5] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.rms_norm_bf16,
                rows,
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qkv_2d_rope_bf16(
        &self,
        stream: CuStream,
        mut qkv: CuDevicePtr,
        mut q: CuDevicePtr,
        mut k: CuDevicePtr,
        mut v: CuDevicePtr,
        mut r0: u32,
        rc: u32,
        mut n_total: u32,
        mut gx: u32,
        mut heads: u32,
        mut hd: u32,
        mut theta: f32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 10] = [
            &mut qkv as *mut CuDevicePtr as *mut c_void,
            &mut q as *mut CuDevicePtr as *mut c_void,
            &mut k as *mut CuDevicePtr as *mut c_void,
            &mut v as *mut CuDevicePtr as *mut c_void,
            &mut r0 as *mut u32 as *mut c_void,
            &mut n_total as *mut u32 as *mut c_void,
            &mut gx as *mut u32 as *mut c_void,
            &mut heads as *mut u32 as *mut c_void,
            &mut hd as *mut u32 as *mut c_void,
            &mut theta as *mut f32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.qkv_2d_rope_bf16,
                rc,
                3,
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_flash_attn_bf16(
        &self,
        stream: CuStream,
        mut q: CuDevicePtr,
        mut k: CuDevicePtr,
        mut v: CuDevicePtr,
        mut o: CuDevicePtr,
        mut n: u32,
        mut heads: u32,
        mut hd: u32,
    ) -> Result<(), CudaError> {
        let mut scale = 1.0f32 / (hd as f32).sqrt();
        if hd == 128 {
            let mut args: [*mut c_void; 7] = [
                &mut q as *mut CuDevicePtr as *mut c_void,
                &mut k as *mut CuDevicePtr as *mut c_void,
                &mut v as *mut CuDevicePtr as *mut c_void,
                &mut o as *mut CuDevicePtr as *mut c_void,
                &mut n as *mut u32 as *mut c_void,
                &mut heads as *mut u32 as *mut c_void,
                &mut scale as *mut f32 as *mut c_void,
            ];
            unsafe {
                check_cu((self.rt.api.cu_launch_kernel)(
                    self.flash_attn_bf16_hd128,
                    n.div_ceil(64),
                    heads,
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ))
            }
        } else {
            let mut args: [*mut c_void; 8] = [
                &mut q as *mut CuDevicePtr as *mut c_void,
                &mut k as *mut CuDevicePtr as *mut c_void,
                &mut v as *mut CuDevicePtr as *mut c_void,
                &mut o as *mut CuDevicePtr as *mut c_void,
                &mut n as *mut u32 as *mut c_void,
                &mut heads as *mut u32 as *mut c_void,
                &mut hd as *mut u32 as *mut c_void,
                &mut scale as *mut f32 as *mut c_void,
            ];
            unsafe {
                check_cu((self.rt.api.cu_launch_kernel)(
                    self.flash_attn_bf16_generic,
                    n,
                    heads,
                    1,
                    128,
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

    pub(crate) fn launch_swiglu_bf16(
        &self,
        stream: CuStream,
        mut gu: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: u32,
        mut f: u32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 3] = [
            &mut gu as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut f as *mut u32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.swiglu_bf16,
                rows,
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

    pub(crate) fn launch_unfold2_bf16(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut out: CuDevicePtr,
        mut gx: u32,
        gy: u32,
        mut width: u32,
    ) -> Result<(), CudaError> {
        let nm = (gx / 2) * (gy / 2);
        let mut args: [*mut c_void; 4] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut gx as *mut u32 as *mut c_void,
            &mut width as *mut u32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.unfold2_bf16,
                nm,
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

    pub(crate) fn launch_gelu_bf16(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut out: CuDevicePtr,
        mut count: u64,
    ) -> Result<(), CudaError> {
        let grid = count.div_ceil(256).min(4096) as u32;
        let mut args: [*mut c_void; 3] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u64 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.gelu_bf16,
                grid.max(1),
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_splice_streams_f32(
        &self,
        stream: CuStream,
        mut vision_rows: CuDevicePtr,
        mut src_rows: CuDevicePtr,
        mut dst_toks: CuDevicePtr,
        mut streams: CuDevicePtr,
        mut count: u32,
        mut hidden_size: u32,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 6] = [
            &mut vision_rows as *mut CuDevicePtr as *mut c_void,
            &mut src_rows as *mut CuDevicePtr as *mut c_void,
            &mut dst_toks as *mut CuDevicePtr as *mut c_void,
            &mut streams as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.splice_streams_f32,
                hidden_size.div_ceil(256),
                count,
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
}

impl Drop for VisionKernelLib<'_> {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.rt.api.cu_module_unload)(self.module);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct VisionWorkspaceLayout {
    x: CuDevicePtr,
    h: CuDevicePtr,
    q: CuDevicePtr,
    k: CuDevicePtr,
    v: CuDevicePtr,
    big: CuDevicePtr,
    big_bytes: usize,
    globals: CuDevicePtr,
    layer: [CuDevicePtr; 2],
    total_bytes: usize,
}

pub struct VisionEncoder<'a> {
    rt: &'a CudaRuntime,
    weights: PinnedVisionWeights<'a>,
    kernels: VisionKernelLib<'a>,
    ready_evs: [CuEvent; 2],
    freed_evs: [CuEvent; 2],
    done_ev: CuEvent,
}

unsafe impl Send for VisionEncoder<'_> {}
unsafe impl Sync for VisionEncoder<'_> {}

impl<'a> VisionEncoder<'a> {
    pub fn load_from_basalt(
        rt: &'a CudaRuntime,
        basalt: &BasaltFile,
        cfg: VisionEncoderConfig,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let weights = PinnedVisionWeights::load_from_basalt(rt, basalt, cfg)?;
        Self::from_weights(rt, weights, nvrtc_cache_dir)
    }

    pub fn from_weights(
        rt: &'a CudaRuntime,
        weights: PinnedVisionWeights<'a>,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let kernels = VisionKernelLib::load(rt, nvrtc_cache_dir)?;
        let ready_evs = [rt.create_blocking_event()?, rt.create_blocking_event()?];
        let freed_evs = [rt.create_blocking_event()?, rt.create_blocking_event()?];
        let done_ev = rt.create_blocking_event()?;
        Ok(Self {
            rt,
            weights,
            kernels,
            ready_evs,
            freed_evs,
            done_ev,
        })
    }

    pub fn config(&self) -> &VisionEncoderConfig {
        self.weights.config()
    }

    pub fn kernels(&self) -> &VisionKernelLib<'a> {
        &self.kernels
    }

    pub fn host_weights_bytes(&self) -> usize {
        self.weights.host_bytes()
    }

    pub fn disk_bytes(&self) -> u64 {
        self.weights.disk_bytes()
    }

    pub fn done_event(&self) -> CuEvent {
        self.done_ev
    }

    fn carve_workspace(&self, base: CuDevicePtr, n: usize) -> VisionWorkspaceLayout {
        let cfg = &self.weights.cfg;
        let w = cfg.width;
        let f = cfg.ff_dim;
        let e = cfg.text_hidden_size;
        let pp = 3 * cfg.patch_size * cfg.patch_size;
        let nm = n / 4;
        let mut o = 0usize;
        let mut take = |bytes: usize| -> CuDevicePtr {
            let at = align_up(o, TENSOR_ALIGN);
            o = at + bytes.max(TENSOR_ALIGN);
            base + at as u64
        };
        let x = take(n * w * 4);
        let h = take(n * w * 2);
        let q = take(n * w * 2);
        let k = take(n * w * 2);
        let v = take(n * w * 2);

        let patch_chunk = n.min(2048);
        let patch_need = align_up(n * pp * 4, TENSOR_ALIGN)
            + align_up(patch_chunk * pp * 4, TENSOR_ALIGN)
            + align_up(patch_chunk * w * 4, TENSOR_ALIGN);
        let qkv_chunk = n.min(2048);
        let qkv_need = qkv_chunk * 3 * w * 4;
        let ffn_chunk = n.min(1024);
        let ffn_need = align_up(ffn_chunk * 2 * f * 4, TENSOR_ALIGN)
            + align_up(ffn_chunk * f * 2, TENSOR_ALIGN);
        let adapter_need = align_up(nm * e * 4, TENSOR_ALIGN) + align_up(nm * e * 2, TENSOR_ALIGN);
        let big_bytes = patch_need.max(qkv_need).max(ffn_need).max(adapter_need);
        let big = take(big_bytes);
        let globals = take(self.weights.globals.total_bytes);
        let layer0 = take(self.weights.layer_slices.total_bytes);
        let layer1 = take(self.weights.layer_slices.total_bytes);
        let total_bytes = align_up(o, TENSOR_ALIGN);
        VisionWorkspaceLayout {
            x,
            h,
            q,
            k,
            v,
            big,
            big_bytes,
            globals,
            layer: [layer0, layer1],
            total_bytes,
        }
    }

    pub fn workspace_bytes_for_patches(&self, n_patches: usize) -> usize {
        self.carve_workspace(0, n_patches).total_bytes
    }

    pub fn output_bytes_for_plan(&self, plan: ImagePlan) -> usize {
        align_up(
            plan.merged_count() * self.weights.cfg.text_hidden_size * 4,
            TENSOR_ALIGN,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_planar_into_borrowed_arena(
        &self,
        gemm: &NvrtcGemmBackend<'_>,
        work_base: CuDevicePtr,
        work_bytes: usize,
        planar: &[f32],
        plan: ImagePlan,
        out_dev_ptr: CuDevicePtr,
    ) -> Result<CuEvent, ModelError> {
        let cfg = &self.weights.cfg;
        let gx = plan.grid_x();
        let gy = plan.grid_y();
        let n = plan.patch_count();
        let nm = plan.merged_count();
        let w = cfg.width;
        let f = cfg.ff_dim;
        let e = cfg.text_hidden_size;
        let pp = 3 * cfg.patch_size * cfg.patch_size;

        if plan.cols == 0
            || plan.rows == 0
            || n > cfg.max_patches()
            || planar.len() != 3 * plan.width_px() * plan.height_px()
        {
            return Err(ModelError::InvalidConfig(
                "planar image outside vision encoder plan".to_string(),
            ));
        }

        let ws = self.carve_workspace(work_base, n);
        if ws.total_bytes > work_bytes {
            return Err(ModelError::InvalidConfig(format!(
                "borrowed vision arena {}B < required {}B",
                work_bytes, ws.total_bytes
            )));
        }

        let s = self.rt.compute_stream;
        let cs = self.rt.copy_stream;
        let gs = self.weights.globals;
        let ls = self.weights.layer_slices;

        self.rt.copy_htod_async_raw(
            ws.globals,
            self.weights.globals_buf.as_ptr() as *const c_void,
            gs.total_bytes,
            s,
        )?;

        let fetch_layer = |l: usize| -> Result<(), ModelError> {
            let b = l & 1;
            if l >= 2 {
                self.rt.stream_wait_event(cs, self.freed_evs[b])?;
            }
            self.rt.copy_htod_async_raw(
                ws.layer[b],
                self.weights.layer_bufs[l].as_ptr() as *const c_void,
                ls.total_bytes,
                cs,
            )?;
            self.rt.record_event(self.ready_evs[b], cs)?;
            Ok(())
        };

        if cfg.layers > 0 {
            fetch_layer(0)?;
        }
        if cfg.layers > 1 {
            fetch_layer(1)?;
        }

        let planar_bytes = planar.len() * 4;
        let planar_dev = ws.big;
        let patch_rows_dev = ws.big + align_up(planar_bytes, TENSOR_ALIGN) as u64;
        let patch_chunk = n.min(2048);
        let pl_out_dev = patch_rows_dev + align_up(patch_chunk * pp * 4, TENSOR_ALIGN) as u64;

        let mut planar_pinned = HostMmapBuffer::alloc(planar_bytes.max(DIRECT_IO_ALIGN), 0)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                planar.as_ptr() as *const u8,
                planar_pinned.as_mut_ptr(),
                planar_bytes,
            );
        }
        let planar_pinned = PinnedHostMmap::register_existing(self.rt, planar_pinned)?;
        self.rt.copy_htod_async_raw(
            planar_dev,
            planar_pinned.as_ptr() as *const c_void,
            planar_bytes,
            s,
        )?;
        let mut r0 = 0usize;
        while r0 < n {
            let rc = (n - r0).min(patch_chunk);
            self.kernels.launch_patches_f32(
                s,
                planar_dev,
                patch_rows_dev,
                gx as u32,
                gy as u32,
                cfg.patch_size as u32,
                r0 as u32,
                rc as u32,
            )?;
            gemm.matmul_ex(
                s,
                GemmExOp {
                    m: rc,
                    n: w,
                    k: pp,
                    a: patch_rows_dev,
                    b: ws.globals + gs.patch_embd_f32 as u64,
                    c: pl_out_dev,
                    d: pl_out_dev,
                    a_dtype: DType::F32,
                    b_dtype: DType::F32,
                    c_dtype: DType::F32,
                    d_dtype: DType::F32,
                    trans_a: false,
                    trans_b: true,
                    alpha: 1.0,
                    beta: 0.0,
                    a_scale: None,
                    b_scale: None,
                    d_scale: None,
                },
            )?;
            self.kernels.launch_rms_norm_f32(
                s,
                pl_out_dev,
                ws.globals + gs.ln_pre as u64,
                ws.x + (r0 * w * 4) as u64,
                rc as u32,
                w as u32,
                cfg.eps,
            )?;
            r0 += rc;
        }

        let qkv_chunk = n.min(2048);
        let ffn_chunk = (ws.big_bytes / (2 * f * 4 + f * 2 + TENSOR_ALIGN)).clamp(1, n);

        for l in 0..cfg.layers {
            let b = l & 1;
            self.rt.stream_wait_event(s, self.ready_evs[b])?;
            let l_base = ws.layer[b];

            self.kernels.launch_rms_norm_bf16(
                s,
                ws.x,
                l_base + ls.attn_norm as u64,
                ws.h,
                n as u32,
                w as u32,
                cfg.eps,
            )?;

            let mut qr0 = 0usize;
            while qr0 < n {
                let rc = (n - qr0).min(qkv_chunk);
                gemm.matmul_ex(
                    s,
                    GemmExOp {
                        m: rc,
                        n: 3 * w,
                        k: w,
                        a: ws.h + (qr0 * w * 2) as u64,
                        b: l_base + ls.attn_qkv as u64,
                        c: ws.big,
                        d: ws.big,
                        a_dtype: DType::Bf16,
                        b_dtype: DType::Bf16,
                        c_dtype: DType::F32,
                        d_dtype: DType::F32,
                        trans_a: false,
                        trans_b: true,
                        alpha: 1.0,
                        beta: 0.0,
                        a_scale: None,
                        b_scale: None,
                        d_scale: None,
                    },
                )?;
                self.kernels.launch_qkv_2d_rope_bf16(
                    s,
                    ws.big,
                    ws.q,
                    ws.k,
                    ws.v,
                    qr0 as u32,
                    rc as u32,
                    n as u32,
                    gx as u32,
                    cfg.heads as u32,
                    cfg.head_dim as u32,
                    cfg.rope_theta,
                )?;
                qr0 += rc;
            }

            self.kernels.launch_flash_attn_bf16(
                s,
                ws.q,
                ws.k,
                ws.v,
                ws.h,
                n as u32,
                cfg.heads as u32,
                cfg.head_dim as u32,
            )?;

            gemm.matmul_ex(
                s,
                GemmExOp {
                    m: n,
                    n: w,
                    k: w,
                    a: ws.h,
                    b: l_base + ls.attn_out as u64,
                    c: ws.x,
                    d: ws.x,
                    a_dtype: DType::Bf16,
                    b_dtype: DType::Bf16,
                    c_dtype: DType::F32,
                    d_dtype: DType::F32,
                    trans_a: false,
                    trans_b: true,
                    alpha: 1.0,
                    beta: 1.0,
                    a_scale: None,
                    b_scale: None,
                    d_scale: None,
                },
            )?;

            self.kernels.launch_rms_norm_bf16(
                s,
                ws.x,
                l_base + ls.ffn_norm as u64,
                ws.h,
                n as u32,
                w as u32,
                cfg.eps,
            )?;

            let mut fr0 = 0usize;
            while fr0 < n {
                let rc = (n - fr0).min(ffn_chunk);
                let gu_dev = ws.big;
                let act_dev = ws.big + align_up(rc * 2 * f * 4, TENSOR_ALIGN) as u64;
                gemm.matmul_ex(
                    s,
                    GemmExOp {
                        m: rc,
                        n: 2 * f,
                        k: w,
                        a: ws.h + (fr0 * w * 2) as u64,
                        b: l_base + ls.ffn_gate_up as u64,
                        c: gu_dev,
                        d: gu_dev,
                        a_dtype: DType::Bf16,
                        b_dtype: DType::Bf16,
                        c_dtype: DType::F32,
                        d_dtype: DType::F32,
                        trans_a: false,
                        trans_b: true,
                        alpha: 1.0,
                        beta: 0.0,
                        a_scale: None,
                        b_scale: None,
                        d_scale: None,
                    },
                )?;
                self.kernels
                    .launch_swiglu_bf16(s, gu_dev, act_dev, rc as u32, f as u32)?;
                let x_row = ws.x + (fr0 * w * 4) as u64;
                gemm.matmul_ex(
                    s,
                    GemmExOp {
                        m: rc,
                        n: w,
                        k: f,
                        a: act_dev,
                        b: l_base + ls.ffn_down as u64,
                        c: x_row,
                        d: x_row,
                        a_dtype: DType::Bf16,
                        b_dtype: DType::Bf16,
                        c_dtype: DType::F32,
                        d_dtype: DType::F32,
                        trans_a: false,
                        trans_b: true,
                        alpha: 1.0,
                        beta: 1.0,
                        a_scale: None,
                        b_scale: None,
                        d_scale: None,
                    },
                )?;
                fr0 += rc;
            }

            self.rt.record_event(self.freed_evs[b], s)?;
            if l + 2 < cfg.layers {
                fetch_layer(l + 2)?;
            }
        }

        self.kernels.launch_rms_norm_bf16(
            s,
            ws.x,
            ws.globals + gs.pre_proj_norm as u64,
            ws.h,
            n as u32,
            w as u32,
            cfg.text_eps,
        )?;
        self.kernels
            .launch_unfold2_bf16(s, ws.h, ws.q, gx as u32, gy as u32, w as u32)?;
        gemm.matmul_ex(
            s,
            GemmExOp {
                m: nm,
                n: w,
                k: 4 * w,
                a: ws.q,
                b: ws.globals + gs.merger as u64,
                c: ws.k,
                d: ws.k,
                a_dtype: DType::Bf16,
                b_dtype: DType::Bf16,
                c_dtype: DType::Bf16,
                d_dtype: DType::Bf16,
                trans_a: false,
                trans_b: true,
                alpha: 1.0,
                beta: 0.0,
                a_scale: None,
                b_scale: None,
                d_scale: None,
            },
        )?;
        let a_f32 = ws.big;
        let a_bf16 = ws.big + align_up(nm * e * 4, TENSOR_ALIGN) as u64;
        gemm.matmul_ex(
            s,
            GemmExOp {
                m: nm,
                n: e,
                k: w,
                a: ws.k,
                b: ws.globals + gs.adapter_in as u64,
                c: a_f32,
                d: a_f32,
                a_dtype: DType::Bf16,
                b_dtype: DType::Bf16,
                c_dtype: DType::F32,
                d_dtype: DType::F32,
                trans_a: false,
                trans_b: true,
                alpha: 1.0,
                beta: 0.0,
                a_scale: None,
                b_scale: None,
                d_scale: None,
            },
        )?;
        self.kernels
            .launch_gelu_bf16(s, a_f32, a_bf16, (nm * e) as u64)?;
        gemm.matmul_ex(
            s,
            GemmExOp {
                m: nm,
                n: e,
                k: e,
                a: a_bf16,
                b: ws.globals + gs.adapter_out as u64,
                c: out_dev_ptr,
                d: out_dev_ptr,
                a_dtype: DType::Bf16,
                b_dtype: DType::Bf16,
                c_dtype: DType::F32,
                d_dtype: DType::F32,
                trans_a: false,
                trans_b: true,
                alpha: 1.0,
                beta: 0.0,
                a_scale: None,
                b_scale: None,
                d_scale: None,
            },
        )?;

        self.rt.record_event(self.done_ev, s)?;
        self.rt.synchronize_event(self.done_ev)?;
        drop(planar_pinned);
        Ok(self.done_ev)
    }
}

impl Drop for VisionEncoder<'_> {
    fn drop(&mut self) {
        for ev in self.ready_evs {
            let _ = self.rt.destroy_event(ev);
        }
        for ev in self.freed_evs {
            let _ = self.rt.destroy_event(ev);
        }
        let _ = self.rt.destroy_event(self.done_ev);
    }
}

#[derive(Debug, Clone)]
pub struct CachedVisionEmbedding {
    pub hash: [u8; 32],
    pub plan: ImagePlan,
    pub hidden_size: usize,
    pub rows_f32: Vec<f32>,
}

impl CachedVisionEmbedding {
    pub fn byte_len(&self) -> usize {
        self.rows_f32.len() * 4
    }
}

pub struct VisionMediaCache {
    max_entries: usize,
    max_bytes: usize,
    cur_bytes: usize,
    entries: VecDeque<Arc<CachedVisionEmbedding>>,
    hits: u64,
    misses: u64,
}

impl Default for VisionMediaCache {
    fn default() -> Self {
        Self::new(16, 128 << 20)
    }
}

impl VisionMediaCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1 << 20),
            cur_bytes: 0,
            entries: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn hash_bytes(raw: &[u8]) -> [u8; 32] {
        *blake3::hash(raw).as_bytes()
    }

    pub fn get(&mut self, hash: &[u8; 32]) -> Option<Arc<CachedVisionEmbedding>> {
        if let Some(pos) = self.entries.iter().position(|e| &e.hash == hash) {
            let item = self.entries.remove(pos).unwrap();
            self.entries.push_back(Arc::clone(&item));
            self.hits += 1;
            Some(item)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, entry: Arc<CachedVisionEmbedding>) {
        let bytes = entry.byte_len();
        if bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.hash == entry.hash)
            && let Some(old) = self.entries.remove(pos)
        {
            self.cur_bytes = self.cur_bytes.saturating_sub(old.byte_len());
        }
        while self.entries.len() >= self.max_entries
            || self.cur_bytes.saturating_add(bytes) > self.max_bytes
        {
            if let Some(old) = self.entries.pop_front() {
                self.cur_bytes = self.cur_bytes.saturating_sub(old.byte_len());
            } else {
                break;
            }
        }
        self.cur_bytes = self.cur_bytes.saturating_add(bytes);
        self.entries.push_back(entry);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }
}

pub struct CpuVisionRef {
    cfg: VisionEncoderConfig,
    patch_embd: Vec<f32>,
    ln_pre: Vec<f32>,
    pre_proj_norm: Vec<f32>,
    merger: Vec<f32>,
    adapter_in: Vec<f32>,
    adapter_out: Vec<f32>,
    layers: Vec<CpuVisionLayer>,
}

struct CpuVisionLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_qkv: Vec<f32>,
    attn_out: Vec<f32>,
    ffn_gate_up: Vec<f32>,
    ffn_down: Vec<f32>,
}

fn read_tensor_f32_cpu(basalt: &BasaltFile, name: &str) -> Result<Vec<f32>, ModelError> {
    let meta = basalt
        .tensor(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
    let raw = basalt.read_tensor_bytes(name)?;
    match meta.dtype {
        DType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        DType::Bf16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect()),
        other => Err(ModelError::InvalidConfig(format!(
            "unsupported vision tensor dtype {other:?} for {name}"
        ))),
    }
}

fn cpu_rms_norm(x: &[f32], w: &[f32], rows: usize, n: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * n..(r + 1) * n];
        let yr = &mut out[r * n..(r + 1) * n];
        let mut ss = 0.0f64;
        for &v in xr {
            ss += (v as f64) * (v as f64);
        }
        let inv = (1.0 / (ss / (n as f64) + eps as f64).sqrt()) as f32;
        for i in 0..n {
            yr[i] = xr[i] * inv * w[i];
        }
    }
    out
}

fn cpu_linear_nt(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(m.max(1));
    if n_threads <= 1 || m * n * k < 1_000_000 {
        for r in 0..m {
            let ar = &a[r * k..(r + 1) * k];
            let yr = &mut out[r * n..(r + 1) * n];
            for col in 0..n {
                let wr = &w[col * k..(col + 1) * k];
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += (ar[j] as f64) * (wr[j] as f64);
                }
                yr[col] = acc as f32;
            }
        }
        return out;
    }
    let rows_per = m.div_ceil(n_threads);
    thread::scope(|scope| {
        for (ti, chunk) in out.chunks_mut(rows_per * n).enumerate() {
            let r_start = ti * rows_per;
            let r_cnt = chunk.len() / n;
            scope.spawn(move || {
                for lr in 0..r_cnt {
                    let r = r_start + lr;
                    let ar = &a[r * k..(r + 1) * k];
                    let yr = &mut chunk[lr * n..(lr + 1) * n];
                    for col in 0..n {
                        let wr = &w[col * k..(col + 1) * k];
                        let mut acc = 0.0f64;
                        for j in 0..k {
                            acc += (ar[j] as f64) * (wr[j] as f64);
                        }
                        yr[col] = acc as f32;
                    }
                }
            });
        }
    });
    out
}

impl CpuVisionRef {
    pub fn open(basalt: &BasaltFile, cfg: VisionEncoderConfig) -> Result<Self, ModelError> {
        let patch_embd = read_tensor_f32_cpu(basalt, "v.patch_embd")?;
        let ln_pre = read_tensor_f32_cpu(basalt, "v.ln_pre")?;
        let pre_proj_norm = read_tensor_f32_cpu(basalt, "v.pre_proj_norm")?;
        let merger = read_tensor_f32_cpu(basalt, "v.merger")?;
        let adapter_in = read_tensor_f32_cpu(basalt, "v.adapter_in")?;
        let adapter_out = read_tensor_f32_cpu(basalt, "v.adapter_out")?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let pfx = format!("v.blk.{l}.");
            layers.push(CpuVisionLayer {
                attn_norm: read_tensor_f32_cpu(basalt, &format!("{pfx}attn_norm"))?,
                ffn_norm: read_tensor_f32_cpu(basalt, &format!("{pfx}ffn_norm"))?,
                attn_qkv: read_tensor_f32_cpu(basalt, &format!("{pfx}attn_qkv"))?,
                attn_out: read_tensor_f32_cpu(basalt, &format!("{pfx}attn_out"))?,
                ffn_gate_up: read_tensor_f32_cpu(basalt, &format!("{pfx}ffn_gate_up"))?,
                ffn_down: read_tensor_f32_cpu(basalt, &format!("{pfx}ffn_down"))?,
            });
        }
        Ok(Self {
            cfg,
            patch_embd,
            ln_pre,
            pre_proj_norm,
            merger,
            adapter_in,
            adapter_out,
            layers,
        })
    }

    pub fn forward_planar(&self, planar: &[f32], plan: ImagePlan) -> Vec<f32> {
        let gx = plan.grid_x();
        let n = plan.patch_count();
        let nm = plan.merged_count();
        let w = self.cfg.width;
        let f = self.cfg.ff_dim;
        let e = self.cfg.text_hidden_size;
        let heads = self.cfg.heads;
        let hd = self.cfg.head_dim;
        let patch = self.cfg.patch_size;
        let per = patch * patch;
        let pp = 3 * per;
        let w_px = plan.width_px();
        let h_px = plan.height_px();

        let mut patch_rows = vec![0.0f32; n * pp];
        for r in 0..n {
            let py = r / gx;
            let px = r % gx;
            for c in 0..3 {
                for ky in 0..patch {
                    for kx in 0..patch {
                        let i = c * per + ky * patch + kx;
                        patch_rows[r * pp + i] =
                            planar[(c * h_px + py * patch + ky) * w_px + px * patch + kx];
                    }
                }
            }
        }
        let pl = cpu_linear_nt(&patch_rows, &self.patch_embd, n, w, pp);
        let mut x = cpu_rms_norm(&pl, &self.ln_pre, n, w, self.cfg.eps);

        let half = hd / 2;
        let quarter = half / 2;
        let mut freqs = vec![0.0f64; half];
        for (i, freq) in freqs.iter_mut().enumerate().take(half) {
            let m = if i < quarter {
                2 * i
            } else {
                2 * (i - quarter) + 1
            };
            *freq = (self.cfg.rope_theta as f64).powf(-2.0 * (m as f64) / (hd as f64));
        }
        let scale = 1.0 / (hd as f64).sqrt();

        for layer in &self.layers {
            let h_norm = cpu_rms_norm(&x, &layer.attn_norm, n, w, self.cfg.eps);
            let qkv = cpu_linear_nt(&h_norm, &layer.attn_qkv, n, 3 * w, w);
            let mut q = vec![0.0f32; heads * n * hd];
            let mut k = vec![0.0f32; heads * n * hd];
            let mut v = vec![0.0f32; heads * n * hd];
            for r in 0..n {
                let py = (r / gx) as f64;
                let px = (r % gx) as f64;
                let base = r * 3 * w;
                for h in 0..heads {
                    for i in 0..half {
                        let ang = (if i < quarter { py } else { px }) * freqs[i];
                        let (sn, cs) = ang.sin_cos();
                        let qa = qkv[base + h * hd + 2 * i] as f64;
                        let qb = qkv[base + h * hd + 2 * i + 1] as f64;
                        let ka = qkv[base + w + h * hd + 2 * i] as f64;
                        let kb = qkv[base + w + h * hd + 2 * i + 1] as f64;
                        let dst = (h * n + r) * hd + 2 * i;
                        q[dst] = (qa * cs - qb * sn) as f32;
                        q[dst + 1] = (qa * sn + qb * cs) as f32;
                        k[dst] = (ka * cs - kb * sn) as f32;
                        k[dst + 1] = (ka * sn + kb * cs) as f32;
                    }
                    for d in 0..hd {
                        v[(h * n + r) * hd + d] = qkv[base + 2 * w + h * hd + d];
                    }
                }
            }

            let mut attn_out_h = vec![0.0f32; n * w];
            for h in 0..heads {
                for qr in 0..n {
                    let qrow = &q[(h * n + qr) * hd..(h * n + qr + 1) * hd];
                    let mut scores = vec![0.0f64; n];
                    let mut mx = f64::NEG_INFINITY;
                    for kr in 0..n {
                        let krow = &k[(h * n + kr) * hd..(h * n + kr + 1) * hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (qrow[d] as f64) * (krow[d] as f64);
                        }
                        let sc = dot * scale;
                        scores[kr] = sc;
                        mx = mx.max(sc);
                    }
                    let mut sum = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    let dst = &mut attn_out_h[qr * w + h * hd..qr * w + (h + 1) * hd];
                    for kr in 0..n {
                        let p = scores[kr] * inv;
                        let vrow = &v[(h * n + kr) * hd..(h * n + kr + 1) * hd];
                        for d in 0..hd {
                            dst[d] += (p * (vrow[d] as f64)) as f32;
                        }
                    }
                }
            }
            let o_proj = cpu_linear_nt(&attn_out_h, &layer.attn_out, n, w, w);
            for (xi, oi) in x.iter_mut().zip(o_proj.iter()) {
                *xi += *oi;
            }

            let ffn_in = cpu_rms_norm(&x, &layer.ffn_norm, n, w, self.cfg.eps);
            let gu = cpu_linear_nt(&ffn_in, &layer.ffn_gate_up, n, 2 * f, w);
            let mut act = vec![0.0f32; n * f];
            for r in 0..n {
                for i in 0..f {
                    let g = gu[r * 2 * f + i] as f64;
                    let u = gu[r * 2 * f + f + i] as f64;
                    act[r * f + i] = ((g / (1.0 + (-g).exp())) * u) as f32;
                }
            }
            let ffn_out = cpu_linear_nt(&act, &layer.ffn_down, n, w, f);
            for (xi, fi) in x.iter_mut().zip(ffn_out.iter()) {
                *xi += *fi;
            }
        }

        let pre_proj = cpu_rms_norm(&x, &self.pre_proj_norm, n, w, self.cfg.text_eps);
        let mx = gx / 2;
        let mut unfolded = vec![0.0f32; nm * 4 * w];
        for mr in 0..nm {
            let by = mr / mx;
            let bx = mr % mx;
            for c in 0..w {
                for ky in 0..2 {
                    for kx in 0..2 {
                        let src_r = (2 * by + ky) * gx + (2 * bx + kx);
                        unfolded[mr * 4 * w + c * 4 + ky * 2 + kx] = pre_proj[src_r * w + c];
                    }
                }
            }
        }
        let merged = cpu_linear_nt(&unfolded, &self.merger, nm, w, 4 * w);
        let a = cpu_linear_nt(&merged, &self.adapter_in, nm, e, w);
        let mut a_gelu = vec![0.0f32; nm * e];
        for (dst, &val) in a_gelu.iter_mut().zip(a.iter()) {
            let v = val as f64;
            let t = (0.7978845608028654 * (v + 0.044715 * v * v * v)).tanh();
            *dst = (0.5 * v * (1.0 + t)) as f32;
        }
        cpu_linear_nt(&a_gelu, &self.adapter_out, nm, e, e)
    }
}
