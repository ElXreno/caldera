use super::{
    CachedVisionEmbedding, DecodedImage, ImagePlan, VisionMediaCache,
    borrow_vision_transient_workspace, decode_image_bytes, plan_image,
};
use crate::ModelError;
use crate::common::{TENSOR_ALIGN, align_up};
use caldera_cpu::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use caldera_cuda::{
    CuDevicePtr, CuStream, CudaError, CudaRuntime, CudaRuntimeRef, GemmExOp, GpuBuffer,
    HostMmapBuffer, KernelArg, NvrtcGemmBackend, OwnedCuEvent, OwnedCuModule, OwnedKernelFn,
    PinnedHostMmap, VramBroker,
};
use caldera_formats::GgufFile;
use caldera_hal::DType;
use caldera_io::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader, ReadSpan};
use std::borrow::Cow;
use std::fs::File;
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const QWEN3VL_VISION_KERNELS_SRC: &str = r#"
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

extern "C" __global__ __launch_bounds__(256, 4) void qwen3vl_vision_add_bias_pos_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ pos_tbl,
    u32 gx,
    u32 gy,
    u32 pos_grid,
    u32 e_dim
) {
    u32 t = blockIdx.x;
    u32 half_gx = gx >> 1;
    u32 g = t >> 2;
    u32 r = t & 3u;
    u32 py = (g / half_gx) * 2u + (r >> 1);
    u32 px = (g % half_gx) * 2u + (r & 1u);

    float sfx = (gx > 1u && pos_grid > 1u)
        ? ((float)(gx - 1u) / (float)(pos_grid - 1u))
        : ((float)gx / (float)pos_grid);
    float sfy = (gy > 1u && pos_grid > 1u)
        ? ((float)(gy - 1u) / (float)(pos_grid - 1u))
        : ((float)gy / (float)pos_grid);

    float vx = (float)px / sfx;
    i32 max_g = (i32)pos_grid - 1;
    i32 x0 = (i32)floorf(vx);
    if (x0 < 0) x0 = 0;
    if (x0 > max_g) x0 = max_g;
    i32 x1 = (x0 + 1 < max_g) ? (x0 + 1) : max_g;
    float dx = vx - (float)x0;
    if (dx < 0.0f) dx = 0.0f;
    if (dx > 1.0f) dx = 1.0f;

    float vy = (float)py / sfy;
    i32 y0 = (i32)floorf(vy);
    if (y0 < 0) y0 = 0;
    if (y0 > max_g) y0 = max_g;
    i32 y1 = (y0 + 1 < max_g) ? (y0 + 1) : max_g;
    float dy = vy - (float)y0;
    if (dy < 0.0f) dy = 0.0f;
    if (dy > 1.0f) dy = 1.0f;

    float w00 = (1.0f - dx) * (1.0f - dy);
    float w01 = dx * (1.0f - dy);
    float w10 = (1.0f - dx) * dy;
    float w11 = dx * dy;

    const float* pa = pos_tbl + ((u64)y0 * pos_grid + (u64)x0) * e_dim;
    const float* pb = pos_tbl + ((u64)y0 * pos_grid + (u64)x1) * e_dim;
    const float* pc = pos_tbl + ((u64)y1 * pos_grid + (u64)x0) * e_dim;
    const float* pd = pos_tbl + ((u64)y1 * pos_grid + (u64)x1) * e_dim;
    float* xr = x + (u64)t * e_dim;

    for (u32 c = threadIdx.x; c < e_dim; c += 256u) {
        float pe = pa[c] * w00 + pb[c] * w01 + pc[c] * w10 + pd[c] * w11;
        xr[c] += bias[c] + pe;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void qwen3vl_vision_layer_norm_bf16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    u16* __restrict__ out,
    u32 cols,
    float eps
) {
    __shared__ float red[8];
    const float* xr = x + (u64)blockIdx.x * cols;
    u16* yr = out + (u64)blockIdx.x * cols;
    float sum = 0.0f;
    for (u32 i = threadIdx.x; i < cols; i += 256u) {
        sum += xr[i];
    }
    float mean = block_sum_256(sum, red) / (float)cols;
    float sq = 0.0f;
    for (u32 i = threadIdx.x; i < cols; i += 256u) {
        float d = xr[i] - mean;
        sq = fmaf(d, d, sq);
    }
    float inv = rsqrtf(block_sum_256(sq, red) / (float)cols + eps);
    for (u32 i = threadIdx.x; i < cols; i += 256u) {
        yr[i] = f32_to_bf16((xr[i] - mean) * inv * w[i] + b[i]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void qwen3vl_vision_qkv_bias_rope_bf16(
    const float* __restrict__ qkv,
    const float* __restrict__ bias,
    u16* __restrict__ q,
    u16* __restrict__ k,
    u16* __restrict__ v,
    u32 r0,
    u32 n_total,
    u32 gx,
    u32 heads,
    u32 hd
) {
    __shared__ float sf[64];
    u32 local_r = blockIdx.x;
    u32 t = r0 + local_r;
    u32 part = blockIdx.y;
    u32 width = heads * hd;
    const float* src = qkv + (u64)local_r * 3ull * width + (u64)part * width;
    const float* bp = bias + (u64)part * width;

    if (part == 2u) {
        for (u32 i = threadIdx.x; i < width; i += 256u) {
            u32 h = i / hd;
            u32 d = i - h * hd;
            v[((u64)h * n_total + t) * hd + d] = f32_to_bf16(src[i] + bp[i]);
        }
        return;
    }

    u32 half = hd >> 1;
    u32 quarter = half >> 1;
    for (u32 i = threadIdx.x; i < quarter; i += 256u) {
        sf[i] = (float)pow(10000.0, -2.0 * (double)i / (double)half);
    }
    __syncthreads();

    u32 half_gx = gx >> 1;
    u32 g = t >> 2;
    u32 r = t & 3u;
    float py = (float)((g / half_gx) * 2u + (r >> 1));
    float px = (float)((g % half_gx) * 2u + (r & 1u));
    u16* dst = (part == 0u) ? q : k;
    u32 total_pairs = heads * half;
    for (u32 idx = threadIdx.x; idx < total_pairs; idx += 256u) {
        u32 h = idx / half;
        u32 j = idx - h * half;
        float ang = (j < quarter) ? (py * sf[j]) : (px * sf[j - quarter]);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        u32 base = h * hd;
        float a = src[base + j] + bp[base + j];
        float b = src[base + j + half] + bp[base + j + half];
        u64 out_base = ((u64)h * n_total + t) * hd;
        dst[out_base + j] = f32_to_bf16(a * cs - b * sn);
        dst[out_base + j + half] = f32_to_bf16(a * sn + b * cs);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen3vl_vision_flash_attn_bf16_hd72(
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
    constexpr u32 HD = 72u;
    constexpr u32 HD_PAD = 80u;
    constexpr u32 STRIDE = 88u;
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
    for (u32 step = 0u; step < 5u; ++step) {
        u32 idx = tid + step * 128u;
        u32 r = idx / 10u;
        u32 seg = idx - r * 10u;
        u32 gr = q0 + r;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (seg < 9u && gr < n) {
            val = *(const uint4*)(qh + (u64)gr * HD + (seg << 3));
        }
        *(uint4*)(sQ + r * STRIDE + (seg << 3)) = val;
    }
    __syncthreads();

    float acc_o[9][4];
#pragma unroll
    for (u32 d = 0u; d < 9u; ++d) {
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
        for (u32 idx = tid; idx < 320u; idx += 128u) {
            u32 r = idx / 10u;
            u32 seg = idx - r * 10u;
            u32 gr = kv0 + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (seg < 9u && gr < n) {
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
        for (u32 kd = 0u; kd < HD_PAD; kd += 16u) {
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
        for (u32 d = 0u; d < 9u; ++d) {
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
            for (u32 dt = 0u; dt < 9u; ++dt) {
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
        for (u32 dt = 0u; dt < 9u; ++dt) {
            *(u32*)(dst0 + dt * 8u + (ql << 1)) =
                f32x2_to_bf16x2(acc_o[dt][0] * inv0, acc_o[dt][1] * inv0);
        }
    }
    if (row1 < n) {
        u16* dst1 = O + (u64)row1 * width + head * HD;
#pragma unroll
        for (u32 dt = 0u; dt < 9u; ++dt) {
            *(u32*)(dst1 + dt * 8u + (ql << 1)) =
                f32x2_to_bf16x2(acc_o[dt][2] * inv1, acc_o[dt][3] * inv1);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen3vl_vision_flash_attn_bf16_generic(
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

extern "C" __global__ __launch_bounds__(256, 4) void qwen3vl_vision_add_bias_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    u32 cols
) {
    float* xr = x + (u64)blockIdx.x * cols;
    for (u32 c = threadIdx.x; c < cols; c += 256u) {
        xr[c] += bias[c];
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void qwen3vl_vision_bias_gelu_bf16(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    u16* __restrict__ out,
    u32 cols
) {
    const float* xr = x + (u64)blockIdx.x * cols;
    u16* yr = out + (u64)blockIdx.x * cols;
    for (u32 c = threadIdx.x; c < cols; c += 256u) {
        float v = xr[c] + bias[c];
        float t = tanhf(0.7978845608028654f * v * (1.0f + 0.044715f * v * v));
        yr[c] = f32_to_bf16(0.5f * v * (1.0f + t));
    }
}
"#;

#[derive(Debug, Clone, Copy)]
pub struct Qwen3VlVisionConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub e_dim: usize,
    pub heads: usize,
    pub hd: usize,
    pub f_dim: usize,
    pub eps: f32,
    pub pos_grid: usize,
    pub num_layers: usize,
    pub target_hidden: usize,
}

impl Qwen3VlVisionConfig {
    pub const fn patch_elems(self) -> usize {
        3 * self.patch_size * self.patch_size
    }
}

#[derive(Debug, Clone, Copy)]
struct Qwen3VlVisionGlobalOffsets {
    patch_bias: usize,
    post_ln_w: usize,
    post_ln_b: usize,
    mm0_bias: usize,
    mm2_bias: usize,
    small_bytes: usize,
    patch_w_host: usize,
    patch_w_bytes: usize,
    pos_tbl_host: usize,
    pos_tbl_bytes: usize,
    mm0_w_host: usize,
    mm0_w_bytes: usize,
    mm2_w_host: usize,
    mm2_w_bytes: usize,
    layers_host_base: usize,
    layer_stride: usize,
    total_host_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct Qwen3VlVisionLayerOffsets {
    ln1_w: usize,
    ln1_b: usize,
    ln2_w: usize,
    ln2_b: usize,
    qkv_b: usize,
    out_b: usize,
    up_b: usize,
    down_b: usize,
    qkv_w: usize,
    out_w: usize,
    up_w: usize,
    down_w: usize,
    total_bytes: usize,
}

impl Qwen3VlVisionLayerOffsets {
    fn compute(cfg: &Qwen3VlVisionConfig) -> Self {
        let mut cur = 0usize;
        let mut take = |bytes: usize| -> usize {
            let at = align_up(cur, TENSOR_ALIGN);
            cur = at + bytes.max(TENSOR_ALIGN);
            at
        };
        let e = cfg.e_dim;
        let f = cfg.f_dim;
        let ln1_w = take(e * 4);
        let ln1_b = take(e * 4);
        let ln2_w = take(e * 4);
        let ln2_b = take(e * 4);
        let qkv_b = take(3 * e * 4);
        let out_b = take(e * 4);
        let up_b = take(f * 4);
        let down_b = take(e * 4);
        let qkv_w = take(3 * e * e * 2);
        let out_w = take(e * e * 2);
        let up_w = take(f * e * 2);
        let down_w = take(e * f * 2);
        let total_bytes = align_up(cur, TENSOR_ALIGN);
        Self {
            ln1_w,
            ln1_b,
            ln2_w,
            ln2_b,
            qkv_b,
            out_b,
            up_b,
            down_b,
            qkv_w,
            out_w,
            up_w,
            down_w,
            total_bytes,
        }
    }
}

impl Qwen3VlVisionGlobalOffsets {
    fn compute(cfg: &Qwen3VlVisionConfig, ls: &Qwen3VlVisionLayerOffsets) -> Self {
        let mut cur = 0usize;
        let take = |c: &mut usize, bytes: usize| -> usize {
            let at = align_up(*c, TENSOR_ALIGN);
            *c = at + bytes.max(TENSOR_ALIGN);
            at
        };
        let e = cfg.e_dim;
        let m4 = 4 * e;
        let patch_bias = take(&mut cur, e * 4);
        let post_ln_w = take(&mut cur, e * 4);
        let post_ln_b = take(&mut cur, e * 4);
        let mm0_bias = take(&mut cur, m4 * 4);
        let mm2_bias = take(&mut cur, cfg.target_hidden * 4);
        let small_bytes = align_up(cur, TENSOR_ALIGN);
        cur = small_bytes;

        let patch_w_bytes = e * cfg.patch_elems() * 4;
        let patch_w_host = take(&mut cur, patch_w_bytes);
        let pos_tbl_bytes = cfg.pos_grid * cfg.pos_grid * e * 4;
        let pos_tbl_host = take(&mut cur, pos_tbl_bytes);
        let mm0_w_bytes = m4 * m4 * 2;
        let mm0_w_host = take(&mut cur, mm0_w_bytes);
        let mm2_w_bytes = cfg.target_hidden * m4 * 2;
        let mm2_w_host = take(&mut cur, mm2_w_bytes);

        let layers_host_base = align_up(cur, TENSOR_ALIGN);
        let layer_stride = ls.total_bytes;
        let total_host_bytes = align_up(
            layers_host_base + cfg.num_layers * layer_stride,
            DIRECT_IO_ALIGN,
        );
        Self {
            patch_bias,
            post_ln_w,
            post_ln_b,
            mm0_bias,
            mm2_bias,
            small_bytes,
            patch_w_host,
            patch_w_bytes,
            pos_tbl_host,
            pos_tbl_bytes,
            mm0_w_host,
            mm0_w_bytes,
            mm2_w_host,
            mm2_w_bytes,
            layers_host_base,
            layer_stride,
            total_host_bytes,
        }
    }
}

struct Qwen3VlVisionKernelLib {
    _module: Arc<OwnedCuModule>,
    add_bias_pos_f32: OwnedKernelFn,
    layer_norm_bf16: OwnedKernelFn,
    qkv_bias_rope_bf16: OwnedKernelFn,
    flash_attn_bf16_hd72: OwnedKernelFn,
    flash_attn_bf16_generic: OwnedKernelFn,
    add_bias_f32: OwnedKernelFn,
    bias_gelu_bf16: OwnedKernelFn,
}

impl Qwen3VlVisionKernelLib {
    fn load(rt: impl CudaRuntimeRef, cache_dir: Option<&Path>) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        let module = OwnedCuModule::compile_and_load(
            &rt,
            "qwen3vl_vision_kernels",
            QWEN3VL_VISION_KERNELS_SRC,
            &[],
            cache_dir,
        )?;
        Ok(Self {
            add_bias_pos_f32: module.get_function("qwen3vl_vision_add_bias_pos_f32")?,
            layer_norm_bf16: module.get_function("qwen3vl_vision_layer_norm_bf16")?,
            qkv_bias_rope_bf16: module.get_function("qwen3vl_vision_qkv_bias_rope_bf16")?,
            flash_attn_bf16_hd72: module.get_function("qwen3vl_vision_flash_attn_bf16_hd72")?,
            flash_attn_bf16_generic: module
                .get_function("qwen3vl_vision_flash_attn_bf16_generic")?,
            add_bias_f32: module.get_function("qwen3vl_vision_add_bias_f32")?,
            bias_gelu_bf16: module.get_function("qwen3vl_vision_bias_gelu_bf16")?,
            _module: module,
        })
    }

    pub fn kernel_resource_stats(&self) -> Vec<(&'static str, i32, i32, i32)> {
        let funcs: [(&'static str, &OwnedKernelFn); 7] = [
            ("qwen3vl_vision_add_bias_pos_f32", &self.add_bias_pos_f32),
            ("qwen3vl_vision_layer_norm_bf16", &self.layer_norm_bf16),
            (
                "qwen3vl_vision_qkv_bias_rope_bf16",
                &self.qkv_bias_rope_bf16,
            ),
            (
                "qwen3vl_vision_flash_attn_bf16_hd72",
                &self.flash_attn_bf16_hd72,
            ),
            (
                "qwen3vl_vision_flash_attn_bf16_generic",
                &self.flash_attn_bf16_generic,
            ),
            ("qwen3vl_vision_add_bias_f32", &self.add_bias_f32),
            ("qwen3vl_vision_bias_gelu_bf16", &self.bias_gelu_bf16),
        ];
        let mut out = Vec::with_capacity(funcs.len());
        for (name, f) in funcs {
            let regs = f.num_regs().unwrap_or(0);
            let local = f.local_size_bytes().unwrap_or(0);
            let smem = f.shared_size_bytes().unwrap_or(0);
            out.push((name, regs, local, smem));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_add_bias_pos_f32(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        bias: CuDevicePtr,
        pos_tbl: CuDevicePtr,
        gx: u32,
        gy: u32,
        pos_grid: u32,
        e_dim: u32,
        n: u32,
    ) -> Result<(), CudaError> {
        self.add_bias_pos_f32.launch(
            stream,
            (n, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(x),
                KernelArg::Ptr(bias),
                KernelArg::Ptr(pos_tbl),
                KernelArg::U32(gx),
                KernelArg::U32(gy),
                KernelArg::U32(pos_grid),
                KernelArg::U32(e_dim),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_layer_norm_bf16(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        w: CuDevicePtr,
        b: CuDevicePtr,
        out: CuDevicePtr,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<(), CudaError> {
        self.layer_norm_bf16.launch(
            stream,
            (rows, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(x),
                KernelArg::Ptr(w),
                KernelArg::Ptr(b),
                KernelArg::Ptr(out),
                KernelArg::U32(cols),
                KernelArg::F32(eps),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_qkv_bias_rope_bf16(
        &self,
        stream: CuStream,
        qkv: CuDevicePtr,
        bias: CuDevicePtr,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        r0: u32,
        rc: u32,
        n_total: u32,
        gx: u32,
        heads: u32,
        hd: u32,
    ) -> Result<(), CudaError> {
        self.qkv_bias_rope_bf16.launch(
            stream,
            (rc, 3, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(qkv),
                KernelArg::Ptr(bias),
                KernelArg::Ptr(q),
                KernelArg::Ptr(k),
                KernelArg::Ptr(v),
                KernelArg::U32(r0),
                KernelArg::U32(n_total),
                KernelArg::U32(gx),
                KernelArg::U32(heads),
                KernelArg::U32(hd),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_flash_attn_bf16(
        &self,
        stream: CuStream,
        q: CuDevicePtr,
        k: CuDevicePtr,
        v: CuDevicePtr,
        o: CuDevicePtr,
        n: u32,
        heads: u32,
        hd: u32,
    ) -> Result<(), CudaError> {
        let scale = 1.0f32 / (hd as f32).sqrt();
        if hd == 72 {
            self.flash_attn_bf16_hd72.launch(
                stream,
                (n.div_ceil(64), heads, 1),
                (128, 1, 1),
                0,
                &[
                    KernelArg::Ptr(q),
                    KernelArg::Ptr(k),
                    KernelArg::Ptr(v),
                    KernelArg::Ptr(o),
                    KernelArg::U32(n),
                    KernelArg::U32(heads),
                    KernelArg::F32(scale),
                ],
            )
        } else {
            self.flash_attn_bf16_generic.launch(
                stream,
                (n, heads, 1),
                (128, 1, 1),
                0,
                &[
                    KernelArg::Ptr(q),
                    KernelArg::Ptr(k),
                    KernelArg::Ptr(v),
                    KernelArg::Ptr(o),
                    KernelArg::U32(n),
                    KernelArg::U32(heads),
                    KernelArg::U32(hd),
                    KernelArg::F32(scale),
                ],
            )
        }
    }

    fn launch_add_bias_f32(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        bias: CuDevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<(), CudaError> {
        self.add_bias_f32.launch(
            stream,
            (rows, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(x),
                KernelArg::Ptr(bias),
                KernelArg::U32(cols),
            ],
        )
    }

    fn launch_bias_gelu_bf16(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        bias: CuDevicePtr,
        out: CuDevicePtr,
        rows: u32,
        cols: u32,
    ) -> Result<(), CudaError> {
        self.bias_gelu_bf16.launch(
            stream,
            (rows, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(x),
                KernelArg::Ptr(bias),
                KernelArg::Ptr(out),
                KernelArg::U32(cols),
            ],
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct Qwen3VlVisionWorkspace {
    x: CuDevicePtr,
    h: CuDevicePtr,
    q: CuDevicePtr,
    k: CuDevicePtr,
    v: CuDevicePtr,
    small_globals: CuDevicePtr,
    stage: CuDevicePtr,
    layer: [CuDevicePtr; 2],
    big: CuDevicePtr,
    qkv_chunk: usize,
    ffn_chunk: usize,
    total_bytes: usize,
}

struct Qwen3VlOnDemandSource {
    part_path: PathBuf,
    sec_off: u64,
    sec_len: usize,
}

struct Qwen3VlVisionEngine {
    rt: Arc<CudaRuntime>,
    cfg: Qwen3VlVisionConfig,
    gs: Qwen3VlVisionGlobalOffsets,
    ls: Qwen3VlVisionLayerOffsets,
    kernels: Qwen3VlVisionKernelLib,
    ready_evs: [OwnedCuEvent; 2],
    freed_evs: [OwnedCuEvent; 2],
    done_ev: OwnedCuEvent,
}

pub struct Qwen3VlVisionEncoder {
    engine: Qwen3VlVisionEngine,
    weights_host: Option<PinnedHostMmap>,
    io_host: Option<PinnedHostMmap>,
    on_demand: Option<Qwen3VlOnDemandSource>,
}

struct SpanReader {
    file: File,
    base: u64,
    len: u64,
    pos: u64,
}

impl SpanReader {
    fn open(path: &Path, base: u64, len: u64) -> Result<Self, ModelError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let end = base
            .checked_add(len)
            .ok_or_else(|| ModelError::InvalidConfig("mmproj span offset overflow".into()))?;
        if end > file_len {
            return Err(ModelError::InvalidConfig(format!(
                "mmproj span {base}..{end} exceeds file length {file_len}"
            )));
        }
        Ok(Self {
            file,
            base,
            len,
            pos: 0,
        })
    }
}

impl Read for SpanReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let rem = self.len.saturating_sub(self.pos) as usize;
        if rem == 0 || buf.is_empty() {
            return Ok(0);
        }
        let want = buf.len().min(rem);
        let got = self.file.read_at(&mut buf[..want], self.base + self.pos)?;
        self.pos = self.pos.saturating_add(got as u64);
        Ok(got)
    }
}

impl Seek for SpanReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let next: i128 = match pos {
            SeekFrom::Start(o) => i128::from(o),
            SeekFrom::End(d) => i128::from(self.len) + i128::from(d),
            SeekFrom::Current(d) => i128::from(self.pos) + i128::from(d),
        };
        let next_u64 = u64::try_from(next).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek position outside u64 range in mmproj span",
            )
        })?;
        self.pos = next_u64;
        Ok(self.pos)
    }
}

fn open_gguf_header_from_span(
    part_path: &Path,
    sec_off: u64,
    sec_len: usize,
) -> Result<GgufFile, ModelError> {
    let sr = SpanReader::open(part_path, sec_off, sec_len as u64)?;
    let mut br = BufReader::with_capacity(256 << 10, sr);
    Ok(GgufFile::read_from(&mut br)?)
}

fn read_mmproj_plan_params_from_gguf(gf: &GgufFile) -> Result<(usize, usize, usize), ModelError> {
    let image_size = gf
        .metadata
        .get("clip.vision.image_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(768);
    let patch_size = gf
        .metadata
        .get("clip.vision.patch_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(16);
    let merge_size = gf
        .metadata
        .get("clip.vision.spatial_merge_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(2);
    if image_size == 0 || patch_size == 0 || merge_size == 0 {
        return Err(ModelError::InvalidConfig(format!(
            "invalid mmproj plan metadata image_size={image_size} patch_size={patch_size} merge_size={merge_size}"
        )));
    }
    Ok((image_size, patch_size, merge_size))
}

pub fn read_mmproj_plan_params_from_bytes(
    mmproj_bytes: &[u8],
) -> Result<(usize, usize, usize), ModelError> {
    let mut cur = Cursor::new(mmproj_bytes);
    let gf = GgufFile::read_from(&mut cur)?;
    read_mmproj_plan_params_from_gguf(&gf)
}

pub fn read_mmproj_plan_params_from_span(
    part_path: &Path,
    sec_off: u64,
    sec_len: usize,
) -> Result<(usize, usize, usize), ModelError> {
    let gf = open_gguf_header_from_span(part_path, sec_off, sec_len)?;
    read_mmproj_plan_params_from_gguf(&gf)
}

pub fn read_mmproj_plan_params_from_path(
    mmproj_path: &Path,
) -> Result<(usize, usize, usize), ModelError> {
    let gf = GgufFile::open_single(mmproj_path)?;
    read_mmproj_plan_params_from_gguf(&gf)
}

fn parse_and_validate_qwen3vl_header(
    gf: &GgufFile,
    target_hidden: usize,
) -> Result<
    (
        Qwen3VlVisionConfig,
        Qwen3VlVisionGlobalOffsets,
        Qwen3VlVisionLayerOffsets,
    ),
    ModelError,
> {
    let image_size = gf
        .metadata
        .get("clip.vision.image_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(768);
    let patch_size = gf
        .metadata
        .get("clip.vision.patch_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(16);
    let merge_size = gf
        .metadata
        .get("clip.vision.spatial_merge_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(2);
    let e_dim = gf
        .metadata
        .get("clip.vision.embedding_length")
        .and_then(|v| v.as_usize())
        .unwrap_or(1152);
    let heads = gf
        .metadata
        .get("clip.vision.attention.head_count")
        .and_then(|v| v.as_usize())
        .unwrap_or(16);
    let f_dim = gf
        .metadata
        .get("clip.vision.feed_forward_length")
        .and_then(|v| v.as_usize())
        .unwrap_or(4304);
    let eps = gf
        .metadata
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(|v| v.as_f32())
        .unwrap_or(1e-6);

    if heads == 0 || !e_dim.is_multiple_of(heads) || !(e_dim / heads).is_multiple_of(4) {
        return Err(ModelError::InvalidConfig(format!(
            "invalid qwen3vl vision head geometry e_dim={e_dim} heads={heads}"
        )));
    }
    let hd = e_dim / heads;

    let mut num_layers = 0usize;
    while gf
        .tensors
        .contains_key(&format!("v.blk.{num_layers}.ln1.weight"))
    {
        num_layers += 1;
    }
    if num_layers == 0 {
        return Err(ModelError::InvalidConfig(
            "mmproj has 0 vision blocks".into(),
        ));
    }

    let pos_td = gf
        .tensors
        .get("v.position_embd.weight")
        .ok_or_else(|| ModelError::MissingTensor("mmproj:v.position_embd.weight".into()))?;
    let pos_elem_bytes = match pos_td.dtype {
        DType::F32 => 4usize,
        DType::Bf16 | DType::F16 => 2usize,
        other => {
            return Err(ModelError::InvalidConfig(format!(
                "mmproj:v.position_embd.weight unexpected dtype {other:?}"
            )));
        }
    };
    let pos_rows = (pos_td.byte_len as usize) / (pos_elem_bytes * e_dim);
    let pos_grid = (pos_rows as f64).sqrt().round() as usize;
    if pos_grid == 0 || pos_grid * pos_grid != pos_rows {
        return Err(ModelError::ShapeMismatch(format!(
            "mmproj:v.position_embd.weight non-square grid rows={pos_rows}"
        )));
    }

    let cfg = Qwen3VlVisionConfig {
        image_size,
        patch_size,
        merge_size,
        e_dim,
        heads,
        hd,
        f_dim,
        eps,
        pos_grid,
        num_layers,
        target_hidden,
    };

    let check_float = |name: &str, expected_elems: usize| -> Result<(), ModelError> {
        let td = gf
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(format!("mmproj:{name}")))?;
        let elem_bytes = match td.dtype {
            DType::F32 => 4usize,
            DType::Bf16 | DType::F16 => 2usize,
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "mmproj tensor {name} unexpected dtype {other:?}"
                )));
            }
        };
        if td.byte_len as usize != expected_elems * elem_bytes {
            return Err(ModelError::ShapeMismatch(format!(
                "mmproj:{name} expected {expected_elems} {:?} elems ({}B), got {}B",
                td.dtype,
                expected_elems * elem_bytes,
                td.byte_len
            )));
        }
        Ok(())
    };

    let pp = cfg.patch_elems();
    let m4 = 4 * e_dim;
    check_float("v.patch_embd.weight", e_dim * pp)?;
    if gf.tensors.contains_key("v.patch_embd.weight.1") {
        check_float("v.patch_embd.weight.1", e_dim * pp)?;
    }
    check_float("v.patch_embd.bias", e_dim)?;
    check_float("v.position_embd.weight", pos_grid * pos_grid * e_dim)?;
    check_float("v.post_ln.weight", e_dim)?;
    check_float("v.post_ln.bias", e_dim)?;
    check_float("mm.0.weight", m4 * m4)?;
    check_float("mm.0.bias", m4)?;
    check_float("mm.2.weight", target_hidden * m4)?;
    check_float("mm.2.bias", target_hidden)?;
    for l in 0..num_layers {
        let pfx = format!("v.blk.{l}.");
        check_float(&format!("{pfx}ln1.weight"), e_dim)?;
        check_float(&format!("{pfx}ln1.bias"), e_dim)?;
        check_float(&format!("{pfx}ln2.weight"), e_dim)?;
        check_float(&format!("{pfx}ln2.bias"), e_dim)?;
        check_float(&format!("{pfx}attn_qkv.bias"), 3 * e_dim)?;
        check_float(&format!("{pfx}attn_out.bias"), e_dim)?;
        check_float(&format!("{pfx}ffn_up.bias"), f_dim)?;
        check_float(&format!("{pfx}ffn_down.bias"), e_dim)?;
        check_float(&format!("{pfx}attn_qkv.weight"), 3 * e_dim * e_dim)?;
        check_float(&format!("{pfx}attn_out.weight"), e_dim * e_dim)?;
        check_float(&format!("{pfx}ffn_up.weight"), f_dim * e_dim)?;
        check_float(&format!("{pfx}ffn_down.weight"), e_dim * f_dim)?;
    }

    let ls = Qwen3VlVisionLayerOffsets::compute(&cfg);
    let gs = Qwen3VlVisionGlobalOffsets::compute(&cfg, &ls);
    Ok((cfg, gs, ls))
}

fn decode_raw_to_f32_into(
    raw: &[u8],
    dtype: DType,
    expected: usize,
    name: &str,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    let dst_chunks = &mut dst[..expected * 4].as_chunks_mut::<4>().0;
    match dtype {
        DType::F32 if raw.len() == expected * 4 => {
            dst[..expected * 4].copy_from_slice(raw);
            Ok(())
        }
        DType::Bf16 if raw.len() == expected * 2 => {
            for (d, ch) in dst_chunks.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *d = bf16_to_f32(u16::from_le_bytes(*ch)).to_le_bytes();
            }
            Ok(())
        }
        DType::F16 if raw.len() == expected * 2 => {
            for (d, ch) in dst_chunks.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                *d = f16_to_f32(u16::from_le_bytes(*ch)).to_le_bytes();
            }
            Ok(())
        }
        other => Err(ModelError::ShapeMismatch(format!(
            "mmproj:{name} expected {expected} F32/BF16/F16 elems, got {other:?} {}B",
            raw.len()
        ))),
    }
}

fn decode_raw_to_bf16_into(
    raw: &[u8],
    dtype: DType,
    expected: usize,
    name: &str,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    match dtype {
        DType::Bf16 if raw.len() == expected * 2 => {
            dst[..expected * 2].copy_from_slice(raw);
            Ok(())
        }
        DType::F16 if raw.len() == expected * 2 => {
            let dst_chunks = &mut dst[..expected * 2].as_chunks_mut::<2>().0;
            for (d, ch) in dst_chunks.iter_mut().zip(raw.as_chunks::<2>().0.iter()) {
                let v = f16_to_f32(u16::from_le_bytes(*ch));
                *d = f32_to_bf16(v).to_le_bytes();
            }
            Ok(())
        }
        DType::F32 if raw.len() == expected * 4 => {
            let dst_chunks = &mut dst[..expected * 2].as_chunks_mut::<2>().0;
            for (d, ch) in dst_chunks.iter_mut().zip(raw.as_chunks::<4>().0.iter()) {
                let v = f32::from_le_bytes(*ch);
                *d = f32_to_bf16(v).to_le_bytes();
            }
            Ok(())
        }
        other => Err(ModelError::ShapeMismatch(format!(
            "mmproj:{name} expected {expected} BF16/F16/F32 elems, got {other:?} {}B",
            raw.len()
        ))),
    }
}

fn pack_qwen3vl_weights_from_span(
    part_path: &Path,
    sec_off: u64,
    gf: &GgufFile,
    cfg: &Qwen3VlVisionConfig,
    gs: &Qwen3VlVisionGlobalOffsets,
    ls: &Qwen3VlVisionLayerOffsets,
) -> Result<HostMmapBuffer, ModelError> {
    enum ConvertOp {
        ToF32 {
            file_offset: u64,
            byte_len: usize,
            dtype: DType,
            expected_elems: usize,
            dst_offset: usize,
            name: String,
        },
        ToBf16 {
            file_offset: u64,
            byte_len: usize,
            dtype: DType,
            expected_elems: usize,
            dst_offset: usize,
            name: String,
        },
    }

    struct PackPlanner<'a> {
        gf: &'a GgufFile,
        sec_off: u64,
        direct_spans: Vec<ReadSpan>,
        convert_ops: Vec<ConvertOp>,
    }

    impl<'a> PackPlanner<'a> {
        fn plan_f32(
            &mut self,
            name: &str,
            expected_elems: usize,
            dst_offset: usize,
        ) -> Result<(), ModelError> {
            let td = self
                .gf
                .tensors
                .get(name)
                .ok_or_else(|| ModelError::MissingTensor(format!("mmproj:{name}")))?;
            let file_offset = self.sec_off + td.file_offset;
            let byte_len = td.byte_len as usize;
            if td.dtype == DType::F32 && byte_len == expected_elems * 4 {
                self.direct_spans.push(ReadSpan {
                    file_offset,
                    len: byte_len,
                    dst_offset,
                });
            } else {
                self.convert_ops.push(ConvertOp::ToF32 {
                    file_offset,
                    byte_len,
                    dtype: td.dtype,
                    expected_elems,
                    dst_offset,
                    name: name.to_string(),
                });
            }
            Ok(())
        }

        fn plan_bf16(
            &mut self,
            name: &str,
            expected_elems: usize,
            dst_offset: usize,
        ) -> Result<(), ModelError> {
            let td = self
                .gf
                .tensors
                .get(name)
                .ok_or_else(|| ModelError::MissingTensor(format!("mmproj:{name}")))?;
            let file_offset = self.sec_off + td.file_offset;
            let byte_len = td.byte_len as usize;
            if td.dtype == DType::Bf16 && byte_len == expected_elems * 2 {
                self.direct_spans.push(ReadSpan {
                    file_offset,
                    len: byte_len,
                    dst_offset,
                });
            } else {
                self.convert_ops.push(ConvertOp::ToBf16 {
                    file_offset,
                    byte_len,
                    dtype: td.dtype,
                    expected_elems,
                    dst_offset,
                    name: name.to_string(),
                });
            }
            Ok(())
        }
    }

    let mut host_buf = HostMmapBuffer::alloc(gs.total_host_bytes, 0)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let mut planner = PackPlanner {
        gf,
        sec_off,
        direct_spans: Vec::with_capacity(16 + cfg.num_layers * 12),
        convert_ops: Vec::new(),
    };

    let e_dim = cfg.e_dim;
    let f_dim = cfg.f_dim;
    let m4 = 4 * e_dim;
    let pp = cfg.patch_elems();
    let has_patch_w1 = gf.tensors.contains_key("v.patch_embd.weight.1");
    if !has_patch_w1 {
        planner.plan_f32("v.patch_embd.weight", e_dim * pp, gs.patch_w_host)?;
    }
    planner.plan_f32("v.patch_embd.bias", e_dim, gs.patch_bias)?;
    planner.plan_f32(
        "v.position_embd.weight",
        cfg.pos_grid * cfg.pos_grid * e_dim,
        gs.pos_tbl_host,
    )?;
    planner.plan_f32("v.post_ln.weight", e_dim, gs.post_ln_w)?;
    planner.plan_f32("v.post_ln.bias", e_dim, gs.post_ln_b)?;
    planner.plan_bf16("mm.0.weight", m4 * m4, gs.mm0_w_host)?;
    planner.plan_f32("mm.0.bias", m4, gs.mm0_bias)?;
    planner.plan_bf16("mm.2.weight", cfg.target_hidden * m4, gs.mm2_w_host)?;
    planner.plan_f32("mm.2.bias", cfg.target_hidden, gs.mm2_bias)?;

    for l in 0..cfg.num_layers {
        let base = gs.layers_host_base + l * gs.layer_stride;
        let pfx = format!("v.blk.{l}.");
        planner.plan_f32(&format!("{pfx}ln1.weight"), e_dim, base + ls.ln1_w)?;
        planner.plan_f32(&format!("{pfx}ln1.bias"), e_dim, base + ls.ln1_b)?;
        planner.plan_f32(&format!("{pfx}ln2.weight"), e_dim, base + ls.ln2_w)?;
        planner.plan_f32(&format!("{pfx}ln2.bias"), e_dim, base + ls.ln2_b)?;
        planner.plan_f32(&format!("{pfx}attn_qkv.bias"), 3 * e_dim, base + ls.qkv_b)?;
        planner.plan_f32(&format!("{pfx}attn_out.bias"), e_dim, base + ls.out_b)?;
        planner.plan_f32(&format!("{pfx}ffn_up.bias"), f_dim, base + ls.up_b)?;
        planner.plan_f32(&format!("{pfx}ffn_down.bias"), e_dim, base + ls.down_b)?;
        planner.plan_bf16(
            &format!("{pfx}attn_qkv.weight"),
            3 * e_dim * e_dim,
            base + ls.qkv_w,
        )?;
        planner.plan_bf16(
            &format!("{pfx}attn_out.weight"),
            e_dim * e_dim,
            base + ls.out_w,
        )?;
        planner.plan_bf16(
            &format!("{pfx}ffn_up.weight"),
            f_dim * e_dim,
            base + ls.up_w,
        )?;
        planner.plan_bf16(
            &format!("{pfx}ffn_down.weight"),
            e_dim * f_dim,
            base + ls.down_w,
        )?;
    }

    let mut direct_spans = planner.direct_spans;
    let convert_ops = planner.convert_ops;

    let df = DirectFile::open_readonly(part_path)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let mut ring = DirectUringReader::new(16, 4 << 20)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;

    if !direct_spans.is_empty() {
        direct_spans.sort_unstable_by_key(|s| s.file_offset);
        let expected_direct: usize = direct_spans.iter().map(|s| s.len).sum();
        let got = ring
            .read_fd_spans_into_buffer(&df, &direct_spans, host_buf.as_mut_slice())
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if got != expected_direct {
            return Err(ModelError::InvalidConfig(
                "short direct read packing qwen3vl vision weights".into(),
            ));
        }
    }

    fn read_span_into(
        ring: &mut DirectUringReader,
        df: &DirectFile,
        file_offset: u64,
        len: usize,
        scratch: &mut Vec<u8>,
    ) -> Result<(), ModelError> {
        scratch.resize(len, 0);
        let got = ring
            .read_fd_spans_into_buffer(
                df,
                &[ReadSpan {
                    file_offset,
                    len,
                    dst_offset: 0,
                }],
                scratch,
            )
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if got != len {
            return Err(ModelError::InvalidConfig(
                "short direct read converting qwen3vl vision tensor".into(),
            ));
        }
        Ok(())
    }

    let mut scratch: Vec<u8> = Vec::new();
    let dst = host_buf.as_mut_slice();
    if has_patch_w1 {
        let patch_elems = e_dim * pp;
        let td0 = gf
            .tensors
            .get("v.patch_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("mmproj:v.patch_embd.weight".into()))?;
        read_span_into(
            &mut ring,
            &df,
            sec_off + td0.file_offset,
            td0.byte_len as usize,
            &mut scratch,
        )?;
        decode_raw_to_f32_into(
            &scratch[..td0.byte_len as usize],
            td0.dtype,
            patch_elems,
            "v.patch_embd.weight",
            &mut dst[gs.patch_w_host..],
        )?;
        let td1 = gf
            .tensors
            .get("v.patch_embd.weight.1")
            .ok_or_else(|| ModelError::MissingTensor("mmproj:v.patch_embd.weight.1".into()))?;
        read_span_into(
            &mut ring,
            &df,
            sec_off + td1.file_offset,
            td1.byte_len as usize,
            &mut scratch,
        )?;
        let mut w1_bytes = vec![0u8; patch_elems * 4];
        decode_raw_to_f32_into(
            &scratch[..td1.byte_len as usize],
            td1.dtype,
            patch_elems,
            "v.patch_embd.weight.1",
            &mut w1_bytes,
        )?;
        let dst_chunks = &mut dst[gs.patch_w_host..gs.patch_w_host + patch_elems * 4]
            .as_chunks_mut::<4>()
            .0;
        for (a, b) in dst_chunks
            .iter_mut()
            .zip(w1_bytes.as_chunks::<4>().0.iter())
        {
            let sum = f32::from_le_bytes(*a) + f32::from_le_bytes(*b);
            *a = sum.to_le_bytes();
        }
    }

    for op in convert_ops {
        match op {
            ConvertOp::ToF32 {
                file_offset,
                byte_len,
                dtype,
                expected_elems,
                dst_offset,
                name,
            } => {
                read_span_into(&mut ring, &df, file_offset, byte_len, &mut scratch)?;
                decode_raw_to_f32_into(
                    &scratch[..byte_len],
                    dtype,
                    expected_elems,
                    &name,
                    &mut dst[dst_offset..],
                )?;
            }
            ConvertOp::ToBf16 {
                file_offset,
                byte_len,
                dtype,
                expected_elems,
                dst_offset,
                name,
            } => {
                read_span_into(&mut ring, &df, file_offset, byte_len, &mut scratch)?;
                decode_raw_to_bf16_into(
                    &scratch[..byte_len],
                    dtype,
                    expected_elems,
                    &name,
                    &mut dst[dst_offset..],
                )?;
            }
        }
    }

    Ok(host_buf)
}

const BICUBIC_BITS: i32 = 22;

struct BicubicTaps {
    ksize: usize,
    max_count: usize,
    start: Vec<usize>,
    count: Vec<usize>,
    w: Vec<i32>,
}

#[inline]
fn catmull_rom_cubic(mut x: f64) -> f64 {
    const A: f64 = -0.5;
    x = x.abs();
    if x < 1.0 {
        return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    }
    if x < 2.0 {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * A;
    }
    0.0
}

#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn make_bicubic_taps(in_len: usize, out_len: usize) -> BicubicTaps {
    let scale = (in_len as f64) / (out_len as f64);
    let fscale = scale.max(1.0);
    let support = 2.0 * fscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut start = vec![0usize; out_len];
    let mut count = vec![0usize; out_len];
    let mut w = vec![0i32; out_len * ksize];
    let mut tmp = vec![0.0f64; ksize];
    let mut max_cnt = 0usize;
    let ss = 1.0 / fscale;
    let fp_one = (1i64 << BICUBIC_BITS) as f64;
    for o in 0..out_len {
        let center = (o as f64 + 0.5) * scale;
        let lo_raw = (center - support + 0.5) as isize;
        let hi_raw = (center + support + 0.5) as isize;
        let lo = lo_raw.max(0) as usize;
        let hi_clamped = (hi_raw.max(0) as usize).min(in_len);
        let cnt = hi_clamped.saturating_sub(lo);
        let mut sum = 0.0f64;
        for (i, slot) in tmp.iter_mut().enumerate().take(cnt) {
            let v = catmull_rom_cubic(((i + lo) as f64 - center + 0.5) * ss);
            *slot = v;
            sum += v;
        }
        for (i, &tv) in tmp.iter().enumerate().take(cnt) {
            let v = if sum != 0.0 { tv / sum } else { tv };
            let s = v * fp_one;
            w[o * ksize + i] = (s + if v < 0.0 { -0.5 } else { 0.5 }) as i32;
        }
        start[o] = lo;
        count[o] = cnt;
        if cnt > max_cnt {
            max_cnt = cnt;
        }
    }
    BicubicTaps {
        ksize,
        max_count: max_cnt,
        start,
        count,
        w,
    }
}

fn bicubic_resample_x(
    src: &[u8],
    dst: &mut [u8],
    iw: usize,
    ih: usize,
    ow: usize,
    t: &BicubicTaps,
) {
    let bias = 1i32 << (BICUBIC_BITS - 1);
    for y in 0..ih {
        let row = &src[y * iw * 3..(y + 1) * iw * 3];
        let d = &mut dst[y * ow * 3..(y + 1) * ow * 3];
        for x in 0..ow {
            let k = &t.w[x * t.ksize..x * t.ksize + t.count[x]];
            let p_base = t.start[x] * 3;
            let mut s0 = bias;
            let mut s1 = bias;
            let mut s2 = bias;
            for (i, &w) in k.iter().enumerate() {
                let off = p_base + i * 3;
                s0 += (row[off] as i32) * w;
                s1 += (row[off + 1] as i32) * w;
                s2 += (row[off + 2] as i32) * w;
            }
            d[x * 3] = clip_u8(s0 >> BICUBIC_BITS);
            d[x * 3 + 1] = clip_u8(s1 >> BICUBIC_BITS);
            d[x * 3 + 2] = clip_u8(s2 >> BICUBIC_BITS);
        }
    }
}

fn bicubic_resample_y_row_ring(
    ring: &[u8],
    ring_cap: usize,
    start_slot: usize,
    cnt: usize,
    k: &[i32],
    dst_row: &mut [u8],
    row_bytes: usize,
) {
    const TILE: usize = 256;
    let n0 = cnt.min(ring_cap - start_slot);
    let n1 = cnt - n0;
    let bias = 1i32 << (BICUBIC_BITS - 1);
    let mut acc = [0i32; TILE];
    let mut j0 = 0usize;
    while j0 < row_bytes {
        let len = TILE.min(row_bytes - j0);
        for a in &mut acc[..len] {
            *a = bias;
        }
        let mut accum_seg = |base_off: usize, ks: &[i32], n: usize| {
            let mut i = 0usize;
            while i + 4 <= n {
                let s0 = &ring[base_off + i * row_bytes + j0..base_off + i * row_bytes + j0 + len];
                let s1 = &ring[base_off + (i + 1) * row_bytes + j0
                    ..base_off + (i + 1) * row_bytes + j0 + len];
                let s2 = &ring[base_off + (i + 2) * row_bytes + j0
                    ..base_off + (i + 2) * row_bytes + j0 + len];
                let s3 = &ring[base_off + (i + 3) * row_bytes + j0
                    ..base_off + (i + 3) * row_bytes + j0 + len];
                let (k0, k1, k2, k3) = (ks[i], ks[i + 1], ks[i + 2], ks[i + 3]);
                for j in 0..len {
                    acc[j] += (s0[j] as i32) * k0
                        + (s1[j] as i32) * k1
                        + (s2[j] as i32) * k2
                        + (s3[j] as i32) * k3;
                }
                i += 4;
            }
            while i < n {
                let s = &ring[base_off + i * row_bytes + j0..base_off + i * row_bytes + j0 + len];
                let ki = ks[i];
                for j in 0..len {
                    acc[j] += (s[j] as i32) * ki;
                }
                i += 1;
            }
        };
        accum_seg(start_slot * row_bytes, k, n0);
        if n1 > 0 {
            accum_seg(0, &k[n0..], n1);
        }
        for j in 0..len {
            dst_row[j0 + j] = clip_u8(acc[j] >> BICUBIC_BITS);
        }
        j0 += TILE;
    }
}

fn resize_rgb_bicubic_u8(src: &[u8], sw: usize, sh: usize, ow: usize, oh: usize) -> Vec<u8> {
    if sw == 0 || sh == 0 || ow == 0 || oh == 0 {
        return Vec::new();
    }
    let hx = ow != sw;
    let hy = oh != sh;
    if hx && hy {
        let tx = make_bicubic_taps(sw, ow);
        let ty = make_bicubic_taps(sh, oh);
        let mut dst = vec![0u8; ow * oh * 3];
        let ring_cap = sh.min((ty.max_count + 15) & !7).max(1);
        let src_row = sw * 3;
        let mid_row = ow * 3;
        let mut ring = vec![0u8; ring_cap * mid_row];
        let mut produced = 0usize;
        for y in 0..oh {
            let need = ty.start[y] + ty.count[y];
            while produced < need {
                let rem_ring = ring_cap - (produced % ring_cap);
                let batch = 8usize.min(sh - produced).min(rem_ring);
                let slot = produced % ring_cap;
                bicubic_resample_x(
                    &src[produced * src_row..(produced + batch) * src_row],
                    &mut ring[slot * mid_row..(slot + batch) * mid_row],
                    sw,
                    batch,
                    ow,
                    &tx,
                );
                produced += batch;
            }
            bicubic_resample_y_row_ring(
                &ring,
                ring_cap,
                ty.start[y] % ring_cap,
                ty.count[y],
                &ty.w[y * ty.ksize..y * ty.ksize + ty.count[y]],
                &mut dst[y * mid_row..(y + 1) * mid_row],
                mid_row,
            );
        }
        dst
    } else if hx {
        let tx = make_bicubic_taps(sw, ow);
        let mut dst = vec![0u8; ow * sh * 3];
        bicubic_resample_x(src, &mut dst, sw, sh, ow, &tx);
        dst
    } else if hy {
        let ty = make_bicubic_taps(sh, oh);
        let mut dst = vec![0u8; sw * oh * 3];
        let row = sw * 3;
        for y in 0..oh {
            let cnt = ty.count[y].max(1);
            let base = ty.start[y] * row;
            bicubic_resample_y_row_ring(
                &src[base..base + ty.count[y] * row],
                cnt,
                0,
                ty.count[y],
                &ty.w[y * ty.ksize..y * ty.ksize + ty.count[y]],
                &mut dst[y * row..(y + 1) * row],
                row,
            );
        }
        dst
    } else {
        src[..ow * oh * 3].to_vec()
    }
}

pub fn try_preprocess_qwen3vl_merge_patches(
    src: &DecodedImage,
    plan: ImagePlan,
) -> Result<Vec<f32>, ModelError> {
    let ps = plan.patch_size;
    let gx = plan.grid_x();
    let gy = plan.grid_y();
    if ps == 0 || gx == 0 || gy == 0 || !gx.is_multiple_of(2) || !gy.is_multiple_of(2) {
        return Err(ModelError::InvalidConfig(format!(
            "invalid qwen3vl vision patch grid gx={gx} gy={gy} patch_size={ps} (requires non-zero even gx, gy)"
        )));
    }
    if src.width == 0 || src.height == 0 || src.rgb.len() < src.width * src.height * 3 {
        return Err(ModelError::InvalidConfig(
            "invalid decoded image dimensions in qwen3vl vision preprocess".into(),
        ));
    }

    let dst_w = plan.width_px();
    let dst_h = plan.height_px();
    let resized_u8 = resize_rgb_bicubic_u8(&src.rgb, src.width, src.height, dst_w, dst_h);

    let p2 = ps * ps;
    let pp = 3 * p2;
    let n_patches = gx * gy;
    let mut patches = vec![0.0f32; n_patches * pp];
    let half_gx = gx / 2;
    let inv_norm = 1.0f32 / 127.5f32;
    for t in 0..n_patches {
        let g = t / 4;
        let r = t % 4;
        let py = (g / half_gx) * 2 + r / 2;
        let px = (g % half_gx) * 2 + r % 2;
        let dst = &mut patches[t * pp..(t + 1) * pp];
        for c in 0..3 {
            for ky in 0..ps {
                let y = py * ps + ky;
                let row_base = (y * dst_w + px * ps) * 3 + c;
                let dst_row = &mut dst[c * p2 + ky * ps..c * p2 + (ky + 1) * ps];
                for kx in 0..ps {
                    let v = resized_u8[row_base + kx * 3] as f32;
                    dst_row[kx] = (v - 127.5f32) * inv_norm;
                }
            }
        }
    }
    Ok(patches)
}

pub fn preprocess_qwen3vl_merge_patches(src: &DecodedImage, plan: ImagePlan) -> Vec<f32> {
    try_preprocess_qwen3vl_merge_patches(src, plan)
        .expect("qwen3vl vision preprocess requires non-zero even patch grid")
}

impl Qwen3VlVisionEncoder {
    fn init_engine(
        rt: Arc<CudaRuntime>,
        cfg: Qwen3VlVisionConfig,
        gs: Qwen3VlVisionGlobalOffsets,
        ls: Qwen3VlVisionLayerOffsets,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Qwen3VlVisionEngine, ModelError> {
        let kernels = Qwen3VlVisionKernelLib::load(&rt, nvrtc_cache_dir)?;
        let ready_evs = [
            OwnedCuEvent::new_blocking(&rt)?,
            OwnedCuEvent::new_blocking(&rt)?,
        ];
        let freed_evs = [
            OwnedCuEvent::new_blocking(&rt)?,
            OwnedCuEvent::new_blocking(&rt)?,
        ];
        let done_ev = OwnedCuEvent::new_blocking(&rt)?;
        Ok(Qwen3VlVisionEngine {
            rt,
            cfg,
            gs,
            ls,
            kernels,
            ready_evs,
            freed_evs,
            done_ev,
        })
    }

    fn from_packed_host(
        rt: Arc<CudaRuntime>,
        cfg: Qwen3VlVisionConfig,
        gs: Qwen3VlVisionGlobalOffsets,
        ls: Qwen3VlVisionLayerOffsets,
        host_buf: HostMmapBuffer,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let weights_host = PinnedHostMmap::register_existing(&rt, host_buf)?;
        let pp = cfg.patch_elems();
        let max_cells = (cfg.image_size / (cfg.patch_size * cfg.merge_size)).max(1);
        let max_n = max_cells * max_cells * cfg.merge_size * cfg.merge_size;
        let io_bytes = align_up(
            (max_n * pp * 4).max((max_n / 4).max(1) * cfg.target_hidden * 4),
            DIRECT_IO_ALIGN,
        );
        let io_host = PinnedHostMmap::alloc_and_register(&rt, io_bytes, 0)?;
        let engine = Self::init_engine(rt, cfg, gs, ls, nvrtc_cache_dir)?;
        Ok(Self {
            engine,
            weights_host: Some(weights_host),
            io_host: Some(io_host),
            on_demand: None,
        })
    }

    pub fn load_from_span(
        rt: impl CudaRuntimeRef,
        part_path: &Path,
        sec_off: u64,
        sec_len: usize,
        target_hidden: usize,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        let gf = open_gguf_header_from_span(part_path, sec_off, sec_len)?;
        let (cfg, gs, ls) = parse_and_validate_qwen3vl_header(&gf, target_hidden)?;
        let host_buf = pack_qwen3vl_weights_from_span(part_path, sec_off, &gf, &cfg, &gs, &ls)?;
        Self::from_packed_host(rt, cfg, gs, ls, host_buf, nvrtc_cache_dir)
    }

    pub fn load_from_gguf_path(
        rt: impl CudaRuntimeRef,
        mmproj_path: &Path,
        target_hidden: usize,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let file_len = usize::try_from(std::fs::metadata(mmproj_path)?.len())
            .map_err(|_| ModelError::InvalidConfig("mmproj file size overflow".into()))?;
        Self::load_from_span(rt, mmproj_path, 0, file_len, target_hidden, nvrtc_cache_dir)
    }

    pub fn open_on_demand_from_span(
        rt: impl CudaRuntimeRef,
        part_path: &Path,
        sec_off: u64,
        sec_len: usize,
        target_hidden: usize,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        let gf = open_gguf_header_from_span(part_path, sec_off, sec_len)?;
        let (cfg, gs, ls) = parse_and_validate_qwen3vl_header(&gf, target_hidden)?;
        let engine = Self::init_engine(rt, cfg, gs, ls, nvrtc_cache_dir)?;
        Ok(Self {
            engine,
            weights_host: None,
            io_host: None,
            on_demand: Some(Qwen3VlOnDemandSource {
                part_path: part_path.to_path_buf(),
                sec_off,
                sec_len,
            }),
        })
    }

    pub fn open_on_demand_from_gguf_path(
        rt: impl CudaRuntimeRef,
        mmproj_path: &Path,
        target_hidden: usize,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let file_len = usize::try_from(std::fs::metadata(mmproj_path)?.len())
            .map_err(|_| ModelError::InvalidConfig("mmproj file size overflow".into()))?;
        Self::open_on_demand_from_span(rt, mmproj_path, 0, file_len, target_hidden, nvrtc_cache_dir)
    }

    pub fn from_mmproj_bytes(
        rt: impl CudaRuntimeRef,
        mmproj_bytes: &[u8],
        target_hidden: usize,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        rt.bind_current_thread()?;
        let mut cur = Cursor::new(mmproj_bytes);
        let gf = GgufFile::read_from(&mut cur)?;
        let (cfg, gs, ls) = parse_and_validate_qwen3vl_header(&gf, target_hidden)?;
        let e_dim = cfg.e_dim;
        let f_dim = cfg.f_dim;
        let pos_grid = cfg.pos_grid;
        let num_layers = cfg.num_layers;

        let read_f32 = |name: &str, expected: usize| -> Result<Vec<f32>, ModelError> {
            let td = gf
                .tensors
                .get(name)
                .ok_or_else(|| ModelError::MissingTensor(format!("mmproj:{name}")))?;
            let raw =
                &mmproj_bytes[td.file_offset as usize..(td.file_offset + td.byte_len) as usize];
            let mut out = Vec::with_capacity(expected);
            match td.dtype {
                DType::F32 => {
                    for ch in raw.as_chunks::<4>().0 {
                        out.push(f32::from_le_bytes(*ch));
                    }
                }
                DType::Bf16 => {
                    for ch in raw.as_chunks::<2>().0 {
                        out.push(bf16_to_f32(u16::from_le_bytes(*ch)));
                    }
                }
                DType::F16 => {
                    for ch in raw.as_chunks::<2>().0 {
                        out.push(f16_to_f32(u16::from_le_bytes(*ch)));
                    }
                }
                other => {
                    return Err(ModelError::InvalidConfig(format!(
                        "mmproj tensor {name} unexpected dtype {other:?}"
                    )));
                }
            }
            if out.len() != expected {
                return Err(ModelError::ShapeMismatch(format!(
                    "mmproj:{name} len {} != {expected}",
                    out.len()
                )));
            }
            Ok(out)
        };

        let read_bf16_bytes = |name: &str,
                               expected_elems: usize|
         -> Result<Cow<'_, [u8]>, ModelError> {
            let td = gf
                .tensors
                .get(name)
                .ok_or_else(|| ModelError::MissingTensor(format!("mmproj:{name}")))?;
            let raw =
                &mmproj_bytes[td.file_offset as usize..(td.file_offset + td.byte_len) as usize];
            match td.dtype {
                DType::Bf16 if td.byte_len as usize == expected_elems * 2 => Ok(Cow::Borrowed(raw)),
                DType::F16 if td.byte_len as usize == expected_elems * 2 => {
                    let mut out = Vec::with_capacity(expected_elems * 2);
                    for ch in raw.as_chunks::<2>().0 {
                        let v = f16_to_f32(u16::from_le_bytes(*ch));
                        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                    Ok(Cow::Owned(out))
                }
                DType::F32 if td.byte_len as usize == expected_elems * 4 => {
                    let mut out = Vec::with_capacity(expected_elems * 2);
                    for ch in raw.as_chunks::<4>().0 {
                        let v = f32::from_le_bytes(*ch);
                        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                    Ok(Cow::Owned(out))
                }
                other => Err(ModelError::ShapeMismatch(format!(
                    "mmproj:{name} expected {expected_elems} BF16/F16/F32 elems, got {other:?} {}B",
                    td.byte_len
                ))),
            }
        };

        let mut host_buf = HostMmapBuffer::alloc(gs.total_host_bytes, 0)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let dst = host_buf.as_mut_slice();
        let write_f32 = |buf: &mut [u8], off: usize, vals: &[f32]| {
            let slice = &mut buf[off..off + vals.len() * 4];
            for (dst_c, &v) in slice.as_chunks_mut::<4>().0.iter_mut().zip(vals.iter()) {
                *dst_c = v.to_le_bytes();
            }
        };

        let pp = cfg.patch_elems();
        let w0 = read_f32("v.patch_embd.weight", e_dim * pp)?;
        let patch_w: Vec<f32> = if gf.tensors.contains_key("v.patch_embd.weight.1") {
            let w1 = read_f32("v.patch_embd.weight.1", e_dim * pp)?;
            w0.iter().zip(w1.iter()).map(|(&a, &b)| a + b).collect()
        } else {
            w0
        };
        write_f32(dst, gs.patch_w_host, &patch_w);
        write_f32(dst, gs.patch_bias, &read_f32("v.patch_embd.bias", e_dim)?);
        write_f32(
            dst,
            gs.pos_tbl_host,
            &read_f32("v.position_embd.weight", pos_grid * pos_grid * e_dim)?,
        );
        write_f32(dst, gs.post_ln_w, &read_f32("v.post_ln.weight", e_dim)?);
        write_f32(dst, gs.post_ln_b, &read_f32("v.post_ln.bias", e_dim)?);
        let m4 = 4 * e_dim;
        let wm0 = read_bf16_bytes("mm.0.weight", m4 * m4)?;
        dst[gs.mm0_w_host..gs.mm0_w_host + wm0.len()].copy_from_slice(&wm0);
        write_f32(dst, gs.mm0_bias, &read_f32("mm.0.bias", m4)?);
        let wm2 = read_bf16_bytes("mm.2.weight", target_hidden * m4)?;
        dst[gs.mm2_w_host..gs.mm2_w_host + wm2.len()].copy_from_slice(&wm2);
        write_f32(dst, gs.mm2_bias, &read_f32("mm.2.bias", target_hidden)?);

        for l in 0..num_layers {
            let base = gs.layers_host_base + l * gs.layer_stride;
            let pfx = format!("v.blk.{l}.");
            write_f32(
                dst,
                base + ls.ln1_w,
                &read_f32(&format!("{pfx}ln1.weight"), e_dim)?,
            );
            write_f32(
                dst,
                base + ls.ln1_b,
                &read_f32(&format!("{pfx}ln1.bias"), e_dim)?,
            );
            write_f32(
                dst,
                base + ls.ln2_w,
                &read_f32(&format!("{pfx}ln2.weight"), e_dim)?,
            );
            write_f32(
                dst,
                base + ls.ln2_b,
                &read_f32(&format!("{pfx}ln2.bias"), e_dim)?,
            );
            write_f32(
                dst,
                base + ls.qkv_b,
                &read_f32(&format!("{pfx}attn_qkv.bias"), 3 * e_dim)?,
            );
            write_f32(
                dst,
                base + ls.out_b,
                &read_f32(&format!("{pfx}attn_out.bias"), e_dim)?,
            );
            write_f32(
                dst,
                base + ls.up_b,
                &read_f32(&format!("{pfx}ffn_up.bias"), f_dim)?,
            );
            write_f32(
                dst,
                base + ls.down_b,
                &read_f32(&format!("{pfx}ffn_down.bias"), e_dim)?,
            );
            let wqkv = read_bf16_bytes(&format!("{pfx}attn_qkv.weight"), 3 * e_dim * e_dim)?;
            dst[base + ls.qkv_w..base + ls.qkv_w + wqkv.len()].copy_from_slice(&wqkv);
            let wo = read_bf16_bytes(&format!("{pfx}attn_out.weight"), e_dim * e_dim)?;
            dst[base + ls.out_w..base + ls.out_w + wo.len()].copy_from_slice(&wo);
            let wup = read_bf16_bytes(&format!("{pfx}ffn_up.weight"), f_dim * e_dim)?;
            dst[base + ls.up_w..base + ls.up_w + wup.len()].copy_from_slice(&wup);
            let wdn = read_bf16_bytes(&format!("{pfx}ffn_down.weight"), e_dim * f_dim)?;
            dst[base + ls.down_w..base + ls.down_w + wdn.len()].copy_from_slice(&wdn);
        }

        Self::from_packed_host(rt, cfg, gs, ls, host_buf, nvrtc_cache_dir)
    }

    pub fn config(&self) -> Qwen3VlVisionConfig {
        self.engine.cfg
    }

    pub fn is_on_demand(&self) -> bool {
        self.weights_host.is_none() && self.on_demand.is_some()
    }

    pub fn host_pinned_bytes(&self) -> usize {
        self.weights_host.as_ref().map_or(0, PinnedHostMmap::len)
            + self.io_host.as_ref().map_or(0, PinnedHostMmap::len)
    }

    pub fn kernel_resource_stats(&self) -> Vec<(&'static str, i32, i32, i32)> {
        self.engine.kernels.kernel_resource_stats()
    }

    pub fn workspace_bytes_for_patches(&self, n: usize) -> usize {
        self.engine.carve_workspace(0, n).total_bytes
    }

    pub fn encode_decoded(
        &mut self,
        gemm: &NvrtcGemmBackend,
        img: &DecodedImage,
        plan: ImagePlan,
        borrowed_arena: Option<(CuDevicePtr, usize)>,
    ) -> Result<Vec<f32>, ModelError> {
        self.encode_decoded_inner(gemm, img, plan, borrowed_arena, None)
    }

    pub fn encode_decoded_with_broker(
        &mut self,
        broker: &VramBroker,
        gemm: &NvrtcGemmBackend,
        img: &DecodedImage,
        plan: ImagePlan,
    ) -> Result<Vec<f32>, ModelError> {
        self.encode_decoded_inner(gemm, img, plan, None, Some(broker))
    }

    fn encode_decoded_inner(
        &mut self,
        gemm: &NvrtcGemmBackend,
        img: &DecodedImage,
        plan: ImagePlan,
        borrowed_arena: Option<(CuDevicePtr, usize)>,
        broker: Option<&VramBroker>,
    ) -> Result<Vec<f32>, ModelError> {
        self.engine.rt.bind_current_thread()?;
        let gx = plan.grid_x();
        let gy = plan.grid_y();
        let n = plan.patch_count();
        let nm = plan.merged_count();
        if n == 0
            || !n.is_multiple_of(4)
            || gx == 0
            || gy == 0
            || !gx.is_multiple_of(2)
            || !gy.is_multiple_of(2)
        {
            return Err(ModelError::InvalidConfig(format!(
                "invalid qwen3vl vision image plan gx={gx} gy={gy} n={n}"
            )));
        }

        let patches = try_preprocess_qwen3vl_merge_patches(img, plan)?;
        let patches_bytes = patches.len() * 4;
        let out_elems = nm * self.engine.cfg.target_hidden;
        let out_bytes = out_elems * 4;
        let need_io = align_up(patches_bytes.max(out_bytes), DIRECT_IO_ALIGN);
        let need_ws = self.workspace_bytes_for_patches(n);

        if let Some(ref weights) = self.weights_host {
            let io_host = match self.io_host {
                Some(ref mut io) if io.len() >= need_io => io,
                _ => {
                    self.io_host = Some(PinnedHostMmap::alloc_and_register(
                        &self.engine.rt,
                        need_io,
                        0,
                    )?);
                    self.io_host.as_mut().expect("set above")
                }
            };
            return self.engine.run_with_arena_and_buffers(
                gemm,
                borrowed_arena,
                broker,
                need_ws,
                &patches,
                gx,
                gy,
                n,
                nm,
                weights,
                io_host,
            );
        }

        let src = self.on_demand.as_ref().ok_or_else(|| {
            ModelError::InvalidConfig("qwen3vl vision encoder has no weights or source".into())
        })?;
        let gf = open_gguf_header_from_span(&src.part_path, src.sec_off, src.sec_len)?;
        let host_buf = pack_qwen3vl_weights_from_span(
            &src.part_path,
            src.sec_off,
            &gf,
            &self.engine.cfg,
            &self.engine.gs,
            &self.engine.ls,
        )?;
        let transient_weights = PinnedHostMmap::register_existing(&self.engine.rt, host_buf)?;
        let mut transient_io = PinnedHostMmap::alloc_and_register(&self.engine.rt, need_io, 0)?;
        let res = self.engine.run_with_arena_and_buffers(
            gemm,
            borrowed_arena,
            broker,
            need_ws,
            &patches,
            gx,
            gy,
            n,
            nm,
            &transient_weights,
            &mut transient_io,
        );
        let _ = self.engine.rt.blocking_sync_compute();
        let _ = self.engine.rt.blocking_sync_copy();
        drop(transient_io);
        drop(transient_weights);
        res
    }
}

impl Qwen3VlVisionEngine {
    fn carve_workspace(&self, base: CuDevicePtr, n: usize) -> Qwen3VlVisionWorkspace {
        let e = self.cfg.e_dim;
        let f = self.cfg.f_dim;
        let pp = self.cfg.patch_elems();
        let nm = (n / 4).max(1);
        let mut o = 0usize;
        let mut take = |bytes: usize| -> CuDevicePtr {
            let at = align_up(o, TENSOR_ALIGN);
            o = at + bytes.max(TENSOR_ALIGN);
            base + at as u64
        };
        let x = take(n * e * 4);
        let h = take(n * e * 2);
        let q = take(n * e * 2);
        let k = take(n * e * 2);
        let v = take(n * e * 2);
        let small_globals = take(self.gs.small_bytes);

        let stage_bytes = (2 * self.gs.layer_stride)
            .max(self.gs.mm0_w_bytes)
            .max(self.gs.mm2_w_bytes);
        let stage = take(stage_bytes);
        let layer0 = stage;
        let layer1 = stage + self.gs.layer_stride as u64;

        let patch_need = align_up(n * pp * 4, TENSOR_ALIGN)
            + align_up(self.gs.patch_w_bytes, TENSOR_ALIGN)
            + align_up(self.gs.pos_tbl_bytes, TENSOR_ALIGN);
        let qkv_chunk = n.clamp(1, 1024);
        let qkv_need = align_up(qkv_chunk * 3 * e * 4, TENSOR_ALIGN);
        let ffn_chunk = n.clamp(1, 1024);
        let ffn_need =
            align_up(ffn_chunk * f * 4, TENSOR_ALIGN) + align_up(ffn_chunk * f * 2, TENSOR_ALIGN);
        let merger_need = align_up(nm * 4 * e * 4, TENSOR_ALIGN)
            + align_up(nm * 4 * e * 2, TENSOR_ALIGN)
            + align_up(nm * self.cfg.target_hidden * 4, TENSOR_ALIGN);
        let big_bytes = patch_need.max(qkv_need).max(ffn_need).max(merger_need);
        let big = take(big_bytes);
        let total_bytes = align_up(o, TENSOR_ALIGN);

        Qwen3VlVisionWorkspace {
            x,
            h,
            q,
            k,
            v,
            small_globals,
            stage,
            layer: [layer0, layer1],
            big,
            qkv_chunk,
            ffn_chunk,
            total_bytes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_arena_and_buffers(
        &self,
        gemm: &NvrtcGemmBackend,
        borrowed_arena: Option<(CuDevicePtr, usize)>,
        broker: Option<&VramBroker>,
        need_ws: usize,
        patches: &[f32],
        gx: usize,
        gy: usize,
        n: usize,
        nm: usize,
        weights_host: &PinnedHostMmap,
        io_host: &mut PinnedHostMmap,
    ) -> Result<Vec<f32>, ModelError> {
        if let Some(b) = broker {
            let lease = borrow_vision_transient_workspace(b, need_ws)?;
            let res = self.encode_patches_in_arena(
                gemm,
                lease.dev_ptr(),
                patches,
                gx,
                gy,
                n,
                nm,
                weights_host,
                io_host,
            );
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
            drop(lease);
            return res;
        }

        let owned_buf = match borrowed_arena {
            Some((ptr, cap)) if ptr != 0 && cap >= need_ws => None,
            _ => Some(GpuBuffer::alloc(&self.rt, need_ws)?),
        };
        let arena_ptr = match (&owned_buf, borrowed_arena) {
            (Some(buf), _) => buf.dev_ptr(),
            (None, Some((ptr, _))) => ptr,
            (None, None) => unreachable!(),
        };

        let res = self.encode_patches_in_arena(
            gemm,
            arena_ptr,
            patches,
            gx,
            gy,
            n,
            nm,
            weights_host,
            io_host,
        );
        if res.is_err() || owned_buf.is_some() {
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
        }
        drop(owned_buf);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_patches_in_arena(
        &self,
        gemm: &NvrtcGemmBackend,
        arena_base: CuDevicePtr,
        patches: &[f32],
        gx: usize,
        gy: usize,
        n: usize,
        nm: usize,
        weights_host: &PinnedHostMmap,
        io_host: &mut PinnedHostMmap,
    ) -> Result<Vec<f32>, ModelError> {
        let ws = self.carve_workspace(arena_base, n);
        let e = self.cfg.e_dim;
        let f = self.cfg.f_dim;
        let pp = self.cfg.patch_elems();
        let m4 = 4 * e;
        let s = self.rt.compute_stream;
        let cs = self.rt.copy_stream;

        self.done_ev.record(s)?;
        self.done_ev.stream_wait(cs)?;

        self.rt.copy_htod_pinned_async(
            ws.small_globals,
            weights_host,
            0,
            self.gs.small_bytes,
            s,
        )?;

        let fetch_layer = |l: usize| -> Result<(), ModelError> {
            let b = l & 1;
            if l >= 2 {
                self.freed_evs[b].stream_wait(cs)?;
            }
            let src_off = self.gs.layers_host_base + l * self.gs.layer_stride;
            self.rt.copy_htod_pinned_async(
                ws.layer[b],
                weights_host,
                src_off,
                self.gs.layer_stride,
                cs,
            )?;
            self.ready_evs[b].record(cs)?;
            Ok(())
        };

        if self.cfg.num_layers > 0 {
            fetch_layer(0)?;
        }
        if self.cfg.num_layers > 1 {
            fetch_layer(1)?;
        }

        let patches_bytes = patches.len() * 4;
        io_host.as_f32_mut()[..patches.len()].copy_from_slice(patches);
        let patches_dev = ws.big;
        let patch_w_dev = patches_dev + align_up(patches_bytes, TENSOR_ALIGN) as u64;
        let pos_tbl_dev = patch_w_dev + align_up(self.gs.patch_w_bytes, TENSOR_ALIGN) as u64;

        self.rt
            .copy_htod_pinned_async(patches_dev, io_host, 0, patches_bytes, s)?;
        self.rt.copy_htod_pinned_async(
            patch_w_dev,
            weights_host,
            self.gs.patch_w_host,
            self.gs.patch_w_bytes,
            s,
        )?;
        self.rt.copy_htod_pinned_async(
            pos_tbl_dev,
            weights_host,
            self.gs.pos_tbl_host,
            self.gs.pos_tbl_bytes,
            s,
        )?;

        gemm.matmul_ex(
            s,
            GemmExOp {
                m: n,
                n: e,
                k: pp,
                a: patches_dev,
                b: patch_w_dev,
                c: ws.x,
                d: ws.x,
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
        self.kernels.launch_add_bias_pos_f32(
            s,
            ws.x,
            ws.small_globals + self.gs.patch_bias as u64,
            pos_tbl_dev,
            gx as u32,
            gy as u32,
            self.cfg.pos_grid as u32,
            e as u32,
            n as u32,
        )?;

        let ls = self.ls;
        for l in 0..self.cfg.num_layers {
            let b = l & 1;
            self.ready_evs[b].stream_wait(s)?;
            let lb = ws.layer[b];

            self.kernels.launch_layer_norm_bf16(
                s,
                ws.x,
                lb + ls.ln1_w as u64,
                lb + ls.ln1_b as u64,
                ws.h,
                n as u32,
                e as u32,
                self.cfg.eps,
            )?;

            let mut qr0 = 0usize;
            while qr0 < n {
                let rc = (n - qr0).min(ws.qkv_chunk);
                gemm.matmul_ex(
                    s,
                    GemmExOp {
                        m: rc,
                        n: 3 * e,
                        k: e,
                        a: ws.h + (qr0 * e * 2) as u64,
                        b: lb + ls.qkv_w as u64,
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
                self.kernels.launch_qkv_bias_rope_bf16(
                    s,
                    ws.big,
                    lb + ls.qkv_b as u64,
                    ws.q,
                    ws.k,
                    ws.v,
                    qr0 as u32,
                    rc as u32,
                    n as u32,
                    gx as u32,
                    self.cfg.heads as u32,
                    self.cfg.hd as u32,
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
                self.cfg.heads as u32,
                self.cfg.hd as u32,
            )?;

            gemm.matmul_ex(
                s,
                GemmExOp {
                    m: n,
                    n: e,
                    k: e,
                    a: ws.h,
                    b: lb + ls.out_w as u64,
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
            self.kernels
                .launch_add_bias_f32(s, ws.x, lb + ls.out_b as u64, n as u32, e as u32)?;

            self.kernels.launch_layer_norm_bf16(
                s,
                ws.x,
                lb + ls.ln2_w as u64,
                lb + ls.ln2_b as u64,
                ws.h,
                n as u32,
                e as u32,
                self.cfg.eps,
            )?;

            let mut fr0 = 0usize;
            while fr0 < n {
                let rc = (n - fr0).min(ws.ffn_chunk);
                let up_dev = ws.big;
                let act_dev = ws.big + align_up(rc * f * 4, TENSOR_ALIGN) as u64;
                gemm.matmul_ex(
                    s,
                    GemmExOp {
                        m: rc,
                        n: f,
                        k: e,
                        a: ws.h + (fr0 * e * 2) as u64,
                        b: lb + ls.up_w as u64,
                        c: up_dev,
                        d: up_dev,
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
                self.kernels.launch_bias_gelu_bf16(
                    s,
                    up_dev,
                    lb + ls.up_b as u64,
                    act_dev,
                    rc as u32,
                    f as u32,
                )?;
                let x_row = ws.x + (fr0 * e * 4) as u64;
                gemm.matmul_ex(
                    s,
                    GemmExOp {
                        m: rc,
                        n: e,
                        k: f,
                        a: act_dev,
                        b: lb + ls.down_w as u64,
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
            self.kernels
                .launch_add_bias_f32(s, ws.x, lb + ls.down_b as u64, n as u32, e as u32)?;

            self.freed_evs[b].record(s)?;
            if l + 2 < self.cfg.num_layers {
                fetch_layer(l + 2)?;
            }
        }

        self.kernels.launch_layer_norm_bf16(
            s,
            ws.x,
            ws.small_globals + self.gs.post_ln_w as u64,
            ws.small_globals + self.gs.post_ln_b as u64,
            ws.h,
            n as u32,
            e as u32,
            self.cfg.eps,
        )?;

        let mid_f32 = ws.big;
        let mid_bf16 = mid_f32 + align_up(nm * m4 * 4, TENSOR_ALIGN) as u64;
        let out_f32 = mid_bf16 + align_up(nm * m4 * 2, TENSOR_ALIGN) as u64;

        self.rt.copy_htod_pinned_async(
            ws.stage,
            weights_host,
            self.gs.mm0_w_host,
            self.gs.mm0_w_bytes,
            s,
        )?;
        gemm.matmul_ex(
            s,
            GemmExOp {
                m: nm,
                n: m4,
                k: m4,
                a: ws.h,
                b: ws.stage,
                c: mid_f32,
                d: mid_f32,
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
        self.kernels.launch_bias_gelu_bf16(
            s,
            mid_f32,
            ws.small_globals + self.gs.mm0_bias as u64,
            mid_bf16,
            nm as u32,
            m4 as u32,
        )?;

        self.rt.copy_htod_pinned_async(
            ws.stage,
            weights_host,
            self.gs.mm2_w_host,
            self.gs.mm2_w_bytes,
            s,
        )?;
        gemm.matmul_ex(
            s,
            GemmExOp {
                m: nm,
                n: self.cfg.target_hidden,
                k: m4,
                a: mid_bf16,
                b: ws.stage,
                c: out_f32,
                d: out_f32,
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
        self.kernels.launch_add_bias_f32(
            s,
            out_f32,
            ws.small_globals + self.gs.mm2_bias as u64,
            nm as u32,
            self.cfg.target_hidden as u32,
        )?;

        let out_elems = nm * self.cfg.target_hidden;
        let out_bytes = out_elems * 4;
        self.rt
            .copy_dtoh_pinned_async(io_host, 0, out_f32, out_bytes, s)?;
        self.done_ev.record(s)?;
        self.done_ev.synchronize()?;

        Ok(io_host.as_f32_slice()[..out_elems].to_vec())
    }
}

impl Drop for Qwen3VlVisionEncoder {
    fn drop(&mut self) {
        let _ = self.engine.rt.blocking_sync_compute();
        let _ = self.engine.rt.blocking_sync_copy();
    }
}

pub fn encode_qwen3vl_image_cached_arc_with_hash(
    encoder: &mut Qwen3VlVisionEncoder,
    cache: &mut VisionMediaCache,
    gemm: &NvrtcGemmBackend,
    image_bytes: &[u8],
    hash: [u8; 32],
    borrowed_arena: Option<(CuDevicePtr, usize)>,
) -> Result<Arc<CachedVisionEmbedding>, ModelError> {
    if let Some(hit) = cache.get(&hash) {
        return Ok(hit);
    }
    let cfg = encoder.config();
    let img = decode_image_bytes(image_bytes)?;
    let plan = plan_image(
        img.width,
        img.height,
        cfg.image_size,
        cfg.patch_size,
        cfg.merge_size,
    )?;
    let rows_f32 = encoder.encode_decoded(gemm, &img, plan, borrowed_arena)?;
    let entry = Arc::new(CachedVisionEmbedding {
        hash,
        plan,
        hidden_size: cfg.target_hidden,
        rows_f32,
    });
    cache.insert(Arc::clone(&entry));
    Ok(entry)
}

pub fn encode_qwen3vl_image_cached_arc_with_broker(
    encoder: &mut Qwen3VlVisionEncoder,
    cache: &mut VisionMediaCache,
    broker: &VramBroker,
    gemm: &NvrtcGemmBackend,
    image_bytes: &[u8],
    hash: [u8; 32],
) -> Result<Arc<CachedVisionEmbedding>, ModelError> {
    if let Some(hit) = cache.get(&hash) {
        return Ok(hit);
    }
    let cfg = encoder.config();
    let img = decode_image_bytes(image_bytes)?;
    let plan = plan_image(
        img.width,
        img.height,
        cfg.image_size,
        cfg.patch_size,
        cfg.merge_size,
    )?;
    let rows_f32 = encoder.encode_decoded_with_broker(broker, gemm, &img, plan)?;
    let entry = Arc::new(CachedVisionEmbedding {
        hash,
        plan,
        hidden_size: cfg.target_hidden,
        rows_f32,
    });
    cache.insert(Arc::clone(&entry));
    Ok(entry)
}

pub fn encode_qwen3vl_image_cached_arc(
    encoder: &mut Qwen3VlVisionEncoder,
    cache: &mut VisionMediaCache,
    gemm: &NvrtcGemmBackend,
    image_bytes: &[u8],
    borrowed_arena: Option<(CuDevicePtr, usize)>,
) -> Result<Arc<CachedVisionEmbedding>, ModelError> {
    let hash = VisionMediaCache::hash_bytes(image_bytes);
    encode_qwen3vl_image_cached_arc_with_hash(
        encoder,
        cache,
        gemm,
        image_bytes,
        hash,
        borrowed_arena,
    )
}

pub fn encode_qwen3vl_image_cached(
    encoder: &mut Qwen3VlVisionEncoder,
    cache: &mut VisionMediaCache,
    gemm: &NvrtcGemmBackend,
    image_bytes: &[u8],
    borrowed_arena: Option<(CuDevicePtr, usize)>,
) -> Result<(ImagePlan, Vec<f32>), ModelError> {
    let entry = encode_qwen3vl_image_cached_arc(encoder, cache, gemm, image_bytes, borrowed_arena)?;
    Ok((entry.plan, entry.rows_f32.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_reader_seek_rejects_negative_and_u64_overflow() {
        let path = std::env::temp_dir().join(format!(
            "caldera_span_reader_seek_{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, vec![0x42u8; 64]).unwrap();
        let mut sr = SpanReader::open(&path, 8, 32).unwrap();

        let err_neg = sr.seek(SeekFrom::Current(-1)).unwrap_err();
        assert_eq!(err_neg.kind(), io::ErrorKind::InvalidInput);

        let err_end_neg = sr.seek(SeekFrom::End(-33)).unwrap_err();
        assert_eq!(err_end_neg.kind(), io::ErrorKind::InvalidInput);

        assert_eq!(sr.seek(SeekFrom::Start(u64::MAX)).unwrap(), u64::MAX);
        let err_ovf = sr.seek(SeekFrom::Current(1)).unwrap_err();
        assert_eq!(err_ovf.kind(), io::ErrorKind::InvalidInput);

        let _ = std::fs::remove_file(&path);
    }
}
