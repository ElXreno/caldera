use crate::ModelError;
use crate::common::vision::{
    CachedVisionEmbedding, DecodedImage, ImagePlan, VisionMediaCache, decode_image_bytes,
    plan_image,
};
use crate::common::{TENSOR_ALIGN, align_up, check_cu};
use caldera_cpu::bf16_to_f32;
use caldera_cuda::{
    CuDevicePtr, CuEvent, CuFunction, CuModule, CuStream, CudaError, CudaRuntime, GemmExOp,
    HostMmapBuffer, NvrtcApi, NvrtcGemmBackend, PinnedHostMmap,
};
use caldera_formats::GgufFile;
use caldera_hal::DType;
use caldera_io::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader};
use std::ffi::{CString, c_void};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

const QWEN4_VISION_KERNELS_SRC: &str = r#"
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

extern "C" __global__ __launch_bounds__(256, 4) void qwen4_vision_add_bias_pos_f32(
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

extern "C" __global__ __launch_bounds__(256, 4) void qwen4_vision_layer_norm_bf16(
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

extern "C" __global__ __launch_bounds__(256, 4) void qwen4_vision_qkv_bias_rope_bf16(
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

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_vision_flash_attn_bf16_hd72(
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

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_vision_flash_attn_bf16_generic(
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

extern "C" __global__ __launch_bounds__(256, 4) void qwen4_vision_add_bias_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    u32 cols
) {
    float* xr = x + (u64)blockIdx.x * cols;
    for (u32 c = threadIdx.x; c < cols; c += 256u) {
        xr[c] += bias[c];
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void qwen4_vision_bias_gelu_bf16(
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
pub struct Qwen4VisionConfig {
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

impl Qwen4VisionConfig {
    pub const fn patch_elems(self) -> usize {
        3 * self.patch_size * self.patch_size
    }
}

#[derive(Debug, Clone, Copy)]
struct Qwen4VisionGlobalOffsets {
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
struct Qwen4VisionLayerOffsets {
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

impl Qwen4VisionLayerOffsets {
    fn compute(cfg: &Qwen4VisionConfig) -> Self {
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

impl Qwen4VisionGlobalOffsets {
    fn compute(cfg: &Qwen4VisionConfig, ls: &Qwen4VisionLayerOffsets) -> Self {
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

struct Qwen4VisionKernelLib<'a> {
    rt: &'a CudaRuntime,
    module: CuModule,
    add_bias_pos_f32: CuFunction,
    layer_norm_bf16: CuFunction,
    qkv_bias_rope_bf16: CuFunction,
    flash_attn_bf16_hd72: CuFunction,
    flash_attn_bf16_generic: CuFunction,
    add_bias_f32: CuFunction,
    bias_gelu_bf16: CuFunction,
}

unsafe impl Send for Qwen4VisionKernelLib<'_> {}
unsafe impl Sync for Qwen4VisionKernelLib<'_> {}

fn load_fn(rt: &CudaRuntime, module: CuModule, name: &str) -> Result<CuFunction, CudaError> {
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

impl<'a> Qwen4VisionKernelLib<'a> {
    fn load(rt: &'a CudaRuntime, cache_dir: Option<&Path>) -> Result<Self, CudaError> {
        let nvrtc = NvrtcApi::load()?;
        let default_cache = if cache_dir.is_none() {
            caldera_cuda::default_nvrtc_cache_dir()
        } else {
            None
        };
        let eff_cache = cache_dir.or(default_cache.as_deref());
        let arch = rt.info.arch_accelerated();
        let prog = nvrtc.compile_cached_with_driver(
            QWEN4_VISION_KERNELS_SRC,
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
                add_bias_pos_f32: load_fn(rt, module, "qwen4_vision_add_bias_pos_f32")?,
                layer_norm_bf16: load_fn(rt, module, "qwen4_vision_layer_norm_bf16")?,
                qkv_bias_rope_bf16: load_fn(rt, module, "qwen4_vision_qkv_bias_rope_bf16")?,
                flash_attn_bf16_hd72: load_fn(rt, module, "qwen4_vision_flash_attn_bf16_hd72")?,
                flash_attn_bf16_generic: load_fn(
                    rt,
                    module,
                    "qwen4_vision_flash_attn_bf16_generic",
                )?,
                add_bias_f32: load_fn(rt, module, "qwen4_vision_add_bias_f32")?,
                bias_gelu_bf16: load_fn(rt, module, "qwen4_vision_bias_gelu_bf16")?,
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
        let funcs: [(&'static str, CuFunction); 7] = [
            ("qwen4_vision_add_bias_pos_f32", self.add_bias_pos_f32),
            ("qwen4_vision_layer_norm_bf16", self.layer_norm_bf16),
            ("qwen4_vision_qkv_bias_rope_bf16", self.qkv_bias_rope_bf16),
            (
                "qwen4_vision_flash_attn_bf16_hd72",
                self.flash_attn_bf16_hd72,
            ),
            (
                "qwen4_vision_flash_attn_bf16_generic",
                self.flash_attn_bf16_generic,
            ),
            ("qwen4_vision_add_bias_f32", self.add_bias_f32),
            ("qwen4_vision_bias_gelu_bf16", self.bias_gelu_bf16),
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
    fn launch_add_bias_pos_f32(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut bias: CuDevicePtr,
        mut pos_tbl: CuDevicePtr,
        mut gx: u32,
        mut gy: u32,
        mut pos_grid: u32,
        mut e_dim: u32,
        n: u32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 7] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut bias as *mut CuDevicePtr as *mut c_void,
            &mut pos_tbl as *mut CuDevicePtr as *mut c_void,
            &mut gx as *mut u32 as *mut c_void,
            &mut gy as *mut u32 as *mut c_void,
            &mut pos_grid as *mut u32 as *mut c_void,
            &mut e_dim as *mut u32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.add_bias_pos_f32,
                n,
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
    fn launch_layer_norm_bf16(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut b: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: u32,
        mut cols: u32,
        mut eps: f32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 6] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut b as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.layer_norm_bf16,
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
    fn launch_qkv_bias_rope_bf16(
        &self,
        stream: CuStream,
        mut qkv: CuDevicePtr,
        mut bias: CuDevicePtr,
        mut q: CuDevicePtr,
        mut k: CuDevicePtr,
        mut v: CuDevicePtr,
        mut r0: u32,
        rc: u32,
        mut n_total: u32,
        mut gx: u32,
        mut heads: u32,
        mut hd: u32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 10] = [
            &mut qkv as *mut CuDevicePtr as *mut c_void,
            &mut bias as *mut CuDevicePtr as *mut c_void,
            &mut q as *mut CuDevicePtr as *mut c_void,
            &mut k as *mut CuDevicePtr as *mut c_void,
            &mut v as *mut CuDevicePtr as *mut c_void,
            &mut r0 as *mut u32 as *mut c_void,
            &mut n_total as *mut u32 as *mut c_void,
            &mut gx as *mut u32 as *mut c_void,
            &mut heads as *mut u32 as *mut c_void,
            &mut hd as *mut u32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.qkv_bias_rope_bf16,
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
    fn launch_flash_attn_bf16(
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
        if hd == 72 {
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
                    self.flash_attn_bf16_hd72,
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

    fn launch_add_bias_f32(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut bias: CuDevicePtr,
        rows: u32,
        mut cols: u32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 3] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut bias as *mut CuDevicePtr as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.add_bias_f32,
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

    fn launch_bias_gelu_bf16(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut bias: CuDevicePtr,
        mut out: CuDevicePtr,
        rows: u32,
        mut cols: u32,
    ) -> Result<(), CudaError> {
        let mut args: [*mut c_void; 4] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut bias as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.bias_gelu_bf16,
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
}

impl Drop for Qwen4VisionKernelLib<'_> {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.rt.api.cu_module_unload)(self.module);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Qwen4VisionWorkspace {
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

pub struct Qwen4VisionEncoder<'a> {
    rt: &'a CudaRuntime,
    cfg: Qwen4VisionConfig,
    gs: Qwen4VisionGlobalOffsets,
    ls: Qwen4VisionLayerOffsets,
    weights_host: PinnedHostMmap<'a>,
    io_host: PinnedHostMmap<'a>,
    kernels: Qwen4VisionKernelLib<'a>,
    ready_evs: [CuEvent; 2],
    freed_evs: [CuEvent; 2],
    done_ev: CuEvent,
}

unsafe impl Send for Qwen4VisionEncoder<'_> {}
unsafe impl Sync for Qwen4VisionEncoder<'_> {}

fn read_direct_span(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, ModelError> {
    let df =
        DirectFile::open_readonly(path).map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let file_len = df
        .file_len()
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))? as usize;
    let lead = (offset as usize) & (DIRECT_IO_ALIGN - 1);
    let aligned_off = offset - lead as u64;
    let read_len =
        align_up(lead + len, DIRECT_IO_ALIGN).min(file_len.saturating_sub(aligned_off as usize));
    let mut buf = HostMmapBuffer::alloc(read_len.max(DIRECT_IO_ALIGN), 0)?;
    let mut ring = DirectUringReader::new(16, 64 << 10)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let mut done = 0usize;
    let step = 32 << 20;
    while done < read_len {
        let take = (read_len - done).min(step);
        let got = unsafe {
            ring.read_fd_direct_into_raw(
                &df,
                aligned_off + done as u64,
                buf.as_mut_ptr().add(done),
                buf.len() - done,
                take,
            )
        }
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        if got != take {
            return Err(ModelError::InvalidConfig(
                "short direct read on vision mmproj".into(),
            ));
        }
        done += take;
    }
    let slice = unsafe { std::slice::from_raw_parts(buf.as_ptr().add(lead), len) };
    Ok(slice.to_vec())
}

pub fn read_mmproj_plan_params_from_bytes(
    mmproj_bytes: &[u8],
) -> Result<(usize, usize, usize), ModelError> {
    let mut cur = Cursor::new(mmproj_bytes);
    let gf = GgufFile::read_from(&mut cur)?;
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

pub fn read_mmproj_plan_params_from_span(
    part_path: &Path,
    sec_off: u64,
    sec_len: usize,
) -> Result<(usize, usize, usize), ModelError> {
    let probe_len = sec_len.min(2 << 20);
    let head = read_direct_span(part_path, sec_off, probe_len)?;
    if let Ok(params) = read_mmproj_plan_params_from_bytes(&head) {
        return Ok(params);
    }
    if probe_len < sec_len {
        let full = read_direct_span(part_path, sec_off, sec_len)?;
        return read_mmproj_plan_params_from_bytes(&full);
    }
    read_mmproj_plan_params_from_bytes(&head)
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
            "invalid qwen4 vision patch grid gx={gx} gy={gy} patch_size={ps} (requires non-zero even gx, gy)"
        )));
    }
    if src.width == 0 || src.height == 0 || src.rgb.len() < src.width * src.height * 3 {
        return Err(ModelError::InvalidConfig(
            "invalid decoded image dimensions in qwen4 vision preprocess".into(),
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
        .expect("qwen4 vision preprocess requires non-zero even patch grid")
}

impl<'a> Qwen4VisionEncoder<'a> {
    pub fn load_from_span(
        rt: &'a CudaRuntime,
        part_path: &Path,
        sec_off: u64,
        sec_len: usize,
        target_hidden: usize,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let mmproj_bytes = read_direct_span(part_path, sec_off, sec_len)?;
        Self::from_mmproj_bytes(rt, &mmproj_bytes, target_hidden, nvrtc_cache_dir)
    }

    pub fn from_mmproj_bytes(
        rt: &'a CudaRuntime,
        mmproj_bytes: &[u8],
        target_hidden: usize,
        nvrtc_cache_dir: Option<&Path>,
    ) -> Result<Self, ModelError> {
        rt.bind_current_thread()?;
        let mut cur = Cursor::new(mmproj_bytes);
        let gf = GgufFile::read_from(&mut cur)?;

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
                "invalid qwen4 vision head geometry e_dim={e_dim} heads={heads}"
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
            DType::Bf16 => 2usize,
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

        let cfg = Qwen4VisionConfig {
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
        let ls = Qwen4VisionLayerOffsets::compute(&cfg);
        let gs = Qwen4VisionGlobalOffsets::compute(&cfg, &ls);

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

        let read_bf16_bytes = |name: &str, expected_elems: usize| -> Result<&[u8], ModelError> {
            let td = gf
                .tensors
                .get(name)
                .ok_or_else(|| ModelError::MissingTensor(format!("mmproj:{name}")))?;
            if td.dtype != DType::Bf16 || td.byte_len as usize != expected_elems * 2 {
                return Err(ModelError::ShapeMismatch(format!(
                    "mmproj:{name} expected {expected_elems} BF16 elems, got {:?} {}B",
                    td.dtype, td.byte_len
                )));
            }
            Ok(&mmproj_bytes[td.file_offset as usize..(td.file_offset + td.byte_len) as usize])
        };

        let mut host_buf = HostMmapBuffer::alloc(gs.total_host_bytes, 0)?;
        let dst = host_buf.as_mut_slice();
        let write_f32 = |buf: &mut [u8], off: usize, vals: &[f32]| {
            let bytes =
                unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
            buf[off..off + bytes.len()].copy_from_slice(bytes);
        };

        let pp = cfg.patch_elems();
        let w0 = read_f32("v.patch_embd.weight", e_dim * pp)?;
        let w1 = read_f32("v.patch_embd.weight.1", e_dim * pp)?;
        let patch_w: Vec<f32> = w0.iter().zip(w1.iter()).map(|(&a, &b)| a + b).collect();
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
        dst[gs.mm0_w_host..gs.mm0_w_host + wm0.len()].copy_from_slice(wm0);
        write_f32(dst, gs.mm0_bias, &read_f32("mm.0.bias", m4)?);
        let wm2 = read_bf16_bytes("mm.2.weight", target_hidden * m4)?;
        dst[gs.mm2_w_host..gs.mm2_w_host + wm2.len()].copy_from_slice(wm2);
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
            dst[base + ls.qkv_w..base + ls.qkv_w + wqkv.len()].copy_from_slice(wqkv);
            let wo = read_bf16_bytes(&format!("{pfx}attn_out.weight"), e_dim * e_dim)?;
            dst[base + ls.out_w..base + ls.out_w + wo.len()].copy_from_slice(wo);
            let wup = read_bf16_bytes(&format!("{pfx}ffn_up.weight"), f_dim * e_dim)?;
            dst[base + ls.up_w..base + ls.up_w + wup.len()].copy_from_slice(wup);
            let wdn = read_bf16_bytes(&format!("{pfx}ffn_down.weight"), e_dim * f_dim)?;
            dst[base + ls.down_w..base + ls.down_w + wdn.len()].copy_from_slice(wdn);
        }

        let weights_host = PinnedHostMmap::register_existing(rt, host_buf)?;
        let max_cells = (image_size / (patch_size * merge_size)).max(1);
        let max_n = max_cells * max_cells * merge_size * merge_size;
        let io_bytes = align_up(
            (max_n * pp * 4).max((max_n / 4).max(1) * target_hidden * 4),
            DIRECT_IO_ALIGN,
        );
        let io_host = PinnedHostMmap::alloc_and_register(rt, io_bytes, 0)?;

        let kernels = Qwen4VisionKernelLib::load(rt, nvrtc_cache_dir)?;
        let ready_evs = [rt.create_blocking_event()?, rt.create_blocking_event()?];
        let freed_evs = [rt.create_blocking_event()?, rt.create_blocking_event()?];
        let done_ev = rt.create_blocking_event()?;

        Ok(Self {
            rt,
            cfg,
            gs,
            ls,
            weights_host,
            io_host,
            kernels,
            ready_evs,
            freed_evs,
            done_ev,
        })
    }

    pub fn config(&self) -> Qwen4VisionConfig {
        self.cfg
    }

    pub fn kernel_resource_stats(&self) -> Vec<(&'static str, i32, i32, i32)> {
        self.kernels.kernel_resource_stats()
    }

    fn carve_workspace(&self, base: CuDevicePtr, n: usize) -> Qwen4VisionWorkspace {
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

        Qwen4VisionWorkspace {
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

    pub fn workspace_bytes_for_patches(&self, n: usize) -> usize {
        self.carve_workspace(0, n).total_bytes
    }

    pub fn encode_decoded(
        &mut self,
        gemm: &NvrtcGemmBackend<'_>,
        img: &DecodedImage,
        plan: ImagePlan,
        borrowed_arena: Option<(CuDevicePtr, usize)>,
    ) -> Result<Vec<f32>, ModelError> {
        self.rt.bind_current_thread()?;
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
                "invalid qwen4 vision image plan gx={gx} gy={gy} n={n}"
            )));
        }

        let patches = try_preprocess_qwen3vl_merge_patches(img, plan)?;
        let patches_bytes = patches.len() * 4;
        let out_elems = nm * self.cfg.target_hidden;
        let out_bytes = out_elems * 4;
        let need_io = align_up(patches_bytes.max(out_bytes), DIRECT_IO_ALIGN);
        if self.io_host.len() < need_io {
            self.io_host = PinnedHostMmap::alloc_and_register(self.rt, need_io, 0)?;
        }

        let need_ws = self.workspace_bytes_for_patches(n);
        let (arena_ptr, owned_arena) = match borrowed_arena {
            Some((ptr, cap)) if ptr != 0 && cap >= need_ws => (ptr, false),
            _ => (self.rt.alloc_bytes(need_ws)?, true),
        };

        let res = self.encode_patches_in_arena(gemm, arena_ptr, &patches, gx, gy, n, nm);
        if res.is_err() || owned_arena {
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
        }
        if owned_arena {
            let _ = self.rt.free_bytes(arena_ptr);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_patches_in_arena(
        &mut self,
        gemm: &NvrtcGemmBackend<'_>,
        arena_base: CuDevicePtr,
        patches: &[f32],
        gx: usize,
        gy: usize,
        n: usize,
        nm: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let ws = self.carve_workspace(arena_base, n);
        let e = self.cfg.e_dim;
        let f = self.cfg.f_dim;
        let pp = self.cfg.patch_elems();
        let m4 = 4 * e;
        let s = self.rt.compute_stream;
        let cs = self.rt.copy_stream;
        let w_base = self.weights_host.as_ptr();

        self.rt.record_event(self.done_ev, s)?;
        self.rt.stream_wait_event(cs, self.done_ev)?;

        self.rt.copy_htod_async_raw(
            ws.small_globals,
            w_base as *const c_void,
            self.gs.small_bytes,
            s,
        )?;

        let fetch_layer = |l: usize| -> Result<(), ModelError> {
            let b = l & 1;
            if l >= 2 {
                self.rt.stream_wait_event(cs, self.freed_evs[b])?;
            }
            let src = unsafe { w_base.add(self.gs.layers_host_base + l * self.gs.layer_stride) };
            self.rt.copy_htod_async_raw(
                ws.layer[b],
                src as *const c_void,
                self.gs.layer_stride,
                cs,
            )?;
            self.rt.record_event(self.ready_evs[b], cs)?;
            Ok(())
        };

        if self.cfg.num_layers > 0 {
            fetch_layer(0)?;
        }
        if self.cfg.num_layers > 1 {
            fetch_layer(1)?;
        }

        let patches_bytes = patches.len() * 4;
        unsafe {
            std::ptr::copy_nonoverlapping(
                patches.as_ptr() as *const u8,
                self.io_host.as_mut_ptr(),
                patches_bytes,
            );
        }
        let patches_dev = ws.big;
        let patch_w_dev = patches_dev + align_up(patches_bytes, TENSOR_ALIGN) as u64;
        let pos_tbl_dev = patch_w_dev + align_up(self.gs.patch_w_bytes, TENSOR_ALIGN) as u64;

        self.rt.copy_htod_async_raw(
            patches_dev,
            self.io_host.as_ptr() as *const c_void,
            patches_bytes,
            s,
        )?;
        self.rt.copy_htod_async_raw(
            patch_w_dev,
            unsafe { w_base.add(self.gs.patch_w_host) as *const c_void },
            self.gs.patch_w_bytes,
            s,
        )?;
        self.rt.copy_htod_async_raw(
            pos_tbl_dev,
            unsafe { w_base.add(self.gs.pos_tbl_host) as *const c_void },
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
            self.rt.stream_wait_event(s, self.ready_evs[b])?;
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

            self.rt.record_event(self.freed_evs[b], s)?;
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

        self.rt.copy_htod_async_raw(
            ws.stage,
            unsafe { w_base.add(self.gs.mm0_w_host) as *const c_void },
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

        self.rt.copy_htod_async_raw(
            ws.stage,
            unsafe { w_base.add(self.gs.mm2_w_host) as *const c_void },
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
        self.rt.copy_dtoh_async_raw(
            self.io_host.as_mut_ptr() as *mut c_void,
            out_f32,
            out_bytes,
            s,
        )?;
        self.rt.record_event(self.done_ev, s)?;
        self.rt.synchronize_event(self.done_ev)?;

        let mut out = vec![0.0f32; out_elems];
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.io_host.as_ptr() as *const f32,
                out.as_mut_ptr(),
                out_elems,
            );
        }
        Ok(out)
    }
}

impl Drop for Qwen4VisionEncoder<'_> {
    fn drop(&mut self) {
        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.blocking_sync_copy();
        for ev in self.ready_evs {
            let _ = self.rt.destroy_event(ev);
        }
        for ev in self.freed_evs {
            let _ = self.rt.destroy_event(ev);
        }
        let _ = self.rt.destroy_event(self.done_ev);
    }
}

pub fn encode_qwen4_image_cached_arc_with_hash(
    encoder: &mut Qwen4VisionEncoder<'_>,
    cache: &mut VisionMediaCache,
    gemm: &NvrtcGemmBackend<'_>,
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

pub fn encode_qwen4_image_cached_arc(
    encoder: &mut Qwen4VisionEncoder<'_>,
    cache: &mut VisionMediaCache,
    gemm: &NvrtcGemmBackend<'_>,
    image_bytes: &[u8],
    borrowed_arena: Option<(CuDevicePtr, usize)>,
) -> Result<Arc<CachedVisionEmbedding>, ModelError> {
    let hash = VisionMediaCache::hash_bytes(image_bytes);
    encode_qwen4_image_cached_arc_with_hash(encoder, cache, gemm, image_bytes, hash, borrowed_arena)
}

pub fn encode_qwen4_image_cached(
    encoder: &mut Qwen4VisionEncoder<'_>,
    cache: &mut VisionMediaCache,
    gemm: &NvrtcGemmBackend<'_>,
    image_bytes: &[u8],
    borrowed_arena: Option<(CuDevicePtr, usize)>,
) -> Result<(ImagePlan, Vec<f32>), ModelError> {
    let entry = encode_qwen4_image_cached_arc(encoder, cache, gemm, image_bytes, borrowed_arena)?;
    Ok((entry.plan, entry.rows_f32.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_cpu::f32_to_bf16;

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_gguf_u32_kv(out: &mut Vec<u8>, k: &str, v: u32) {
        write_gguf_str(out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn write_gguf_f32_kv(out: &mut Vec<u8>, k: &str, v: f32) {
        write_gguf_str(out, k);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }

    struct SynthTensor {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        data: Vec<u8>,
    }

    fn build_synthetic_mmproj(cfg: Qwen4VisionConfig) -> Vec<u8> {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let next_f = |s: &mut u64, scale: f32| -> f32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*s >> 40) as f32 / 16777216.0) * 2.0 - 1.0;
            u * scale
        };
        let mk_f32 =
            |s: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| -> SynthTensor {
                let n: usize = dims.iter().map(|&d| d as usize).product();
                let mut data = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    data.extend_from_slice(&(bias + next_f(s, scale)).to_le_bytes());
                }
                SynthTensor {
                    name,
                    dims,
                    ggml_type: 0,
                    data,
                }
            };
        let mk_bf16 = |s: &mut u64, name: String, dims: Vec<u64>, scale: f32| -> SynthTensor {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n * 2);
            for _ in 0..n {
                data.extend_from_slice(&f32_to_bf16(next_f(s, scale)).to_le_bytes());
            }
            SynthTensor {
                name,
                dims,
                ggml_type: 30,
                data,
            }
        };

        let e = cfg.e_dim as u64;
        let f = cfg.f_dim as u64;
        let pp = cfg.patch_elems() as u64;
        let pg2 = (cfg.pos_grid * cfg.pos_grid) as u64;
        let m4 = 4 * e;
        let th = cfg.target_hidden as u64;

        let mut tensors = vec![
            mk_f32(
                &mut seed,
                "v.patch_embd.weight".into(),
                vec![pp, e],
                0.05,
                0.0,
            ),
            mk_f32(
                &mut seed,
                "v.patch_embd.weight.1".into(),
                vec![pp, e],
                0.05,
                0.0,
            ),
            mk_f32(&mut seed, "v.patch_embd.bias".into(), vec![e], 0.02, 0.0),
            mk_f32(
                &mut seed,
                "v.position_embd.weight".into(),
                vec![e, pg2],
                0.05,
                0.0,
            ),
        ];
        for l in 0..cfg.num_layers {
            let pfx = format!("v.blk.{l}.");
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ln1.weight"),
                vec![e],
                0.1,
                1.0,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ln1.bias"),
                vec![e],
                0.02,
                0.0,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}attn_qkv.weight"),
                vec![e, 3 * e],
                0.08,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}attn_qkv.bias"),
                vec![3 * e],
                0.02,
                0.0,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}attn_out.weight"),
                vec![e, e],
                0.08,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}attn_out.bias"),
                vec![e],
                0.02,
                0.0,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ln2.weight"),
                vec![e],
                0.1,
                1.0,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ln2.bias"),
                vec![e],
                0.02,
                0.0,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}ffn_up.weight"),
                vec![e, f],
                0.08,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ffn_up.bias"),
                vec![f],
                0.02,
                0.0,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{pfx}ffn_down.weight"),
                vec![f, e],
                0.08,
            ));
            tensors.push(mk_f32(
                &mut seed,
                format!("{pfx}ffn_down.bias"),
                vec![e],
                0.02,
                0.0,
            ));
        }
        tensors.push(mk_f32(
            &mut seed,
            "v.post_ln.weight".into(),
            vec![e],
            0.1,
            1.0,
        ));
        tensors.push(mk_f32(
            &mut seed,
            "v.post_ln.bias".into(),
            vec![e],
            0.02,
            0.0,
        ));
        tensors.push(mk_bf16(&mut seed, "mm.0.weight".into(), vec![m4, m4], 0.06));
        tensors.push(mk_f32(&mut seed, "mm.0.bias".into(), vec![m4], 0.02, 0.0));
        tensors.push(mk_bf16(&mut seed, "mm.2.weight".into(), vec![m4, th], 0.06));
        tensors.push(mk_f32(&mut seed, "mm.2.bias".into(), vec![th], 0.02, 0.0));

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&7u64.to_le_bytes());

        write_gguf_u32_kv(&mut out, "clip.vision.image_size", cfg.image_size as u32);
        write_gguf_u32_kv(&mut out, "clip.vision.patch_size", cfg.patch_size as u32);
        write_gguf_u32_kv(
            &mut out,
            "clip.vision.spatial_merge_size",
            cfg.merge_size as u32,
        );
        write_gguf_u32_kv(&mut out, "clip.vision.embedding_length", cfg.e_dim as u32);
        write_gguf_u32_kv(
            &mut out,
            "clip.vision.attention.head_count",
            cfg.heads as u32,
        );
        write_gguf_u32_kv(
            &mut out,
            "clip.vision.feed_forward_length",
            cfg.f_dim as u32,
        );
        write_gguf_f32_kv(
            &mut out,
            "clip.vision.attention.layer_norm_epsilon",
            cfg.eps,
        );

        let mut data_off = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for t in &tensors {
            data_off = align_up(data_off as usize, 32) as u64;
            offsets.push(data_off);
            data_off += t.data.len() as u64;
        }
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            write_gguf_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        let header_end = align_up(out.len(), 32);
        out.resize(header_end, 0);
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            let target = header_end + off as usize;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&t.data);
        }
        out
    }

    fn cpu_gelu_exact(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
    }

    fn cpu_layer_norm(
        x: &[f32],
        w: &[f32],
        b: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let xr = &x[r * cols..(r + 1) * cols];
            let yr = &mut out[r * cols..(r + 1) * cols];
            let mean = (xr.iter().map(|&v| v as f64).sum::<f64>() / cols as f64) as f32;
            let sq: f64 = xr.iter().map(|&v| ((v - mean) as f64).powi(2)).sum();
            let inv = 1.0f32 / ((sq / cols as f64) as f32 + eps).sqrt();
            for c in 0..cols {
                yr[c] = (xr[c] - mean) * inv * w[c] + b[c];
            }
        }
        out
    }

    fn cpu_mm_bf16(a: &[f32], w_bf16: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
        let a_q: Vec<f32> = a.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let w_q: Vec<f32> = w_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect();
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            let ar = &a_q[i * k..(i + 1) * k];
            for j in 0..n {
                let wr = &w_q[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += ar[kk] * wr[kk];
                }
                out[i * n + j] = acc;
            }
        }
        out
    }

    fn cpu_ref_encode_mmproj(
        mmproj_bytes: &[u8],
        cfg: Qwen4VisionConfig,
        img: &DecodedImage,
        plan: ImagePlan,
    ) -> Vec<f32> {
        let mut cur = Cursor::new(mmproj_bytes);
        let gf = GgufFile::read_from(&mut cur).unwrap();
        let read_f32 = |name: &str| -> Vec<f32> {
            let td = gf.tensors.get(name).unwrap();
            let raw =
                &mmproj_bytes[td.file_offset as usize..(td.file_offset + td.byte_len) as usize];
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        let read_bf16 = |name: &str| -> &[u8] {
            let td = gf.tensors.get(name).unwrap();
            &mmproj_bytes[td.file_offset as usize..(td.file_offset + td.byte_len) as usize]
        };

        let e_dim = cfg.e_dim;
        let heads = cfg.heads;
        let hd = cfg.hd;
        let f_dim = cfg.f_dim;
        let eps = cfg.eps;
        let pp = cfg.patch_elems();
        let pg = cfg.pos_grid;
        let patches = preprocess_qwen3vl_merge_patches(img, plan);
        let gx = plan.grid_x();
        let gy = plan.grid_y();
        let n = gx * gy;

        let w0 = read_f32("v.patch_embd.weight");
        let w1 = read_f32("v.patch_embd.weight.1");
        let bpatch = read_f32("v.patch_embd.bias");
        let pos_tbl = read_f32("v.position_embd.weight");

        let mut x = vec![0.0f32; n * e_dim];
        let half_gx = gx / 2;
        let bilinear_axis = |axis_out: usize, axis_in: usize, i: usize| -> (usize, usize, f32) {
            let sf = if axis_out > 1 && axis_in > 1 {
                (axis_out - 1) as f32 / (axis_in - 1) as f32
            } else {
                axis_out as f32 / axis_in as f32
            };
            let v = (i as f32) / sf;
            let a = (v.floor() as isize).clamp(0, (axis_in - 1) as isize) as usize;
            let b = (a + 1).min(axis_in - 1);
            let d = (v - a as f32).clamp(0.0, 1.0);
            (a, b, d)
        };
        for t in 0..n {
            let prow = &patches[t * pp..(t + 1) * pp];
            let g = t / 4;
            let r = t % 4;
            let py = (g / half_gx) * 2 + r / 2;
            let px = (g % half_gx) * 2 + r % 2;
            let (x0, x1, dx) = bilinear_axis(gx, pg, px);
            let (y0, y1, dy) = bilinear_axis(gy, pg, py);
            for c in 0..e_dim {
                let mut sum = bpatch[c];
                let w0r = &w0[c * pp..(c + 1) * pp];
                let w1r = &w1[c * pp..(c + 1) * pp];
                for k in 0..pp {
                    sum += prow[k] * (w0r[k] + w1r[k]);
                }
                let pa = pos_tbl[(y0 * pg + x0) * e_dim + c];
                let pb = pos_tbl[(y0 * pg + x1) * e_dim + c];
                let pc = pos_tbl[(y1 * pg + x0) * e_dim + c];
                let pd = pos_tbl[(y1 * pg + x1) * e_dim + c];
                let pe = pa * (1.0 - dx) * (1.0 - dy)
                    + pb * dx * (1.0 - dy)
                    + pc * (1.0 - dx) * dy
                    + pd * dx * dy;
                x[t * e_dim + c] = sum + pe;
            }
        }

        let half = hd / 2;
        let quarter = half / 2;
        let mut rc = vec![0.0f32; n * half];
        let mut rs = vec![0.0f32; n * half];
        let ts = 10000.0f32.powf(-2.0 / half as f32);
        for t in 0..n {
            let g = t / 4;
            let r = t % 4;
            let py = (g / half_gx) * 2 + r / 2;
            let px = (g % half_gx) * 2 + r % 2;
            let mut th = py as f32;
            for j in 0..half {
                if j == quarter {
                    th = px as f32;
                }
                rc[t * half + j] = th.cos();
                rs[t * half + j] = th.sin();
                th *= ts;
            }
        }

        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        for l in 0..cfg.num_layers {
            let pfx = format!("v.blk.{l}.");
            let h = cpu_layer_norm(
                &x,
                &read_f32(&format!("{pfx}ln1.weight")),
                &read_f32(&format!("{pfx}ln1.bias")),
                n,
                e_dim,
                eps,
            );
            let mut qkv = cpu_mm_bf16(
                &h,
                read_bf16(&format!("{pfx}attn_qkv.weight")),
                n,
                3 * e_dim,
                e_dim,
            );
            let bqkv = read_f32(&format!("{pfx}attn_qkv.bias"));
            for t in 0..n {
                let row = &mut qkv[t * 3 * e_dim..(t + 1) * 3 * e_dim];
                for i in 0..3 * e_dim {
                    row[i] += bqkv[i];
                }
                for part in 0..2 {
                    for head in 0..heads {
                        let base = part * e_dim + head * hd;
                        for j in 0..half {
                            let c = rc[t * half + j];
                            let s = rs[t * half + j];
                            let a = row[base + j];
                            let b = row[base + j + half];
                            row[base + j] = a * c - b * s;
                            row[base + j + half] = a * s + b * c;
                        }
                    }
                }
            }
            let mut att = vec![0.0f32; n * e_dim];
            let mut scores = vec![0.0f32; n];
            for head in 0..heads {
                let q_off = head * hd;
                let k_off = e_dim + head * hd;
                let v_off = 2 * e_dim + head * hd;
                for qi in 0..n {
                    let qr = &qkv[qi * 3 * e_dim + q_off..qi * 3 * e_dim + q_off + hd];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..n {
                        let kr = &qkv[ki * 3 * e_dim + k_off..ki * 3 * e_dim + k_off + hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qr[d] * kr[d];
                        }
                        let sc = dot * kq_scale;
                        scores[ki] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - mx).exp();
                        sum += *sc;
                    }
                    let inv = 1.0f32 / sum;
                    let dst = &mut att[qi * e_dim + q_off..qi * e_dim + q_off + hd];
                    for (ki, &p_unnorm) in scores.iter().enumerate() {
                        let p = p_unnorm * inv;
                        let vr = &qkv[ki * 3 * e_dim + v_off..ki * 3 * e_dim + v_off + hd];
                        for d in 0..hd {
                            dst[d] += p * vr[d];
                        }
                    }
                }
            }
            let o_proj = cpu_mm_bf16(
                &att,
                read_bf16(&format!("{pfx}attn_out.weight")),
                n,
                e_dim,
                e_dim,
            );
            let bo = read_f32(&format!("{pfx}attn_out.bias"));
            for t in 0..n {
                for c in 0..e_dim {
                    x[t * e_dim + c] += o_proj[t * e_dim + c] + bo[c];
                }
            }
            let h2 = cpu_layer_norm(
                &x,
                &read_f32(&format!("{pfx}ln2.weight")),
                &read_f32(&format!("{pfx}ln2.bias")),
                n,
                e_dim,
                eps,
            );
            let mut ffn = cpu_mm_bf16(
                &h2,
                read_bf16(&format!("{pfx}ffn_up.weight")),
                n,
                f_dim,
                e_dim,
            );
            let bup = read_f32(&format!("{pfx}ffn_up.bias"));
            for t in 0..n {
                let row = &mut ffn[t * f_dim..(t + 1) * f_dim];
                for c in 0..f_dim {
                    row[c] = cpu_gelu_exact(row[c] + bup[c]);
                }
            }
            let d_proj = cpu_mm_bf16(
                &ffn,
                read_bf16(&format!("{pfx}ffn_down.weight")),
                n,
                e_dim,
                f_dim,
            );
            let bdn = read_f32(&format!("{pfx}ffn_down.bias"));
            for t in 0..n {
                for c in 0..e_dim {
                    x[t * e_dim + c] += d_proj[t * e_dim + c] + bdn[c];
                }
            }
        }
        let post = cpu_layer_norm(
            &x,
            &read_f32("v.post_ln.weight"),
            &read_f32("v.post_ln.bias"),
            n,
            e_dim,
            eps,
        );
        let nm = n / 4;
        let mut mid = cpu_mm_bf16(&post, read_bf16("mm.0.weight"), nm, 4 * e_dim, 4 * e_dim);
        let bm0 = read_f32("mm.0.bias");
        for r in 0..nm {
            for c in 0..4 * e_dim {
                mid[r * 4 * e_dim + c] = cpu_gelu_exact(mid[r * 4 * e_dim + c] + bm0[c]);
            }
        }
        let mut out = cpu_mm_bf16(
            &mid,
            read_bf16("mm.2.weight"),
            nm,
            cfg.target_hidden,
            4 * e_dim,
        );
        let bm2 = read_f32("mm.2.bias");
        for r in 0..nm {
            for c in 0..cfg.target_hidden {
                out[r * cfg.target_hidden + c] += bm2[c];
            }
        }
        out
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn synthetic_image(w: usize, h: usize) -> DecodedImage {
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                rgb[idx] = ((x * 7 + y * 3) & 0xff) as u8;
                rgb[idx + 1] = ((x * 5 + y * 11 + 40) & 0xff) as u8;
                rgb[idx + 2] = ((x * 13 + y * 2 + 120) & 0xff) as u8;
            }
        }
        DecodedImage {
            width: w,
            height: h,
            rgb,
        }
    }

    #[test]
    fn qwen4_vision_gpu_parity_hd72_and_generic() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let gemm = NvrtcGemmBackend::new(&rt, None).unwrap();

        let cases = [
            (
                Qwen4VisionConfig {
                    image_size: 256,
                    patch_size: 16,
                    merge_size: 2,
                    e_dim: 144,
                    heads: 2,
                    hd: 72,
                    f_dim: 288,
                    eps: 1e-6,
                    pos_grid: 8,
                    num_layers: 3,
                    target_hidden: 192,
                },
                192usize,
                128usize,
            ),
            (
                Qwen4VisionConfig {
                    image_size: 256,
                    patch_size: 16,
                    merge_size: 2,
                    e_dim: 144,
                    heads: 2,
                    hd: 72,
                    f_dim: 288,
                    eps: 1e-6,
                    pos_grid: 8,
                    num_layers: 2,
                    target_hidden: 192,
                },
                192usize,
                192usize,
            ),
            (
                Qwen4VisionConfig {
                    image_size: 128,
                    patch_size: 8,
                    merge_size: 2,
                    e_dim: 64,
                    heads: 4,
                    hd: 16,
                    f_dim: 128,
                    eps: 1e-6,
                    pos_grid: 4,
                    num_layers: 2,
                    target_hidden: 96,
                },
                64usize,
                48usize,
            ),
        ];

        for (ci, (cfg, w, h)) in cases.into_iter().enumerate() {
            let mmproj = build_synthetic_mmproj(cfg);
            let mut enc =
                Qwen4VisionEncoder::from_mmproj_bytes(&rt, &mmproj, cfg.target_hidden, None)
                    .unwrap();
            if ci == 0 {
                for (name, regs, local, smem) in enc.kernel_resource_stats() {
                    assert_eq!(
                        local, 0,
                        "kernel {name} spilled {local}B local memory (regs={regs} smem={smem})"
                    );
                }
            }
            let img = synthetic_image(w, h);
            let plan = plan_image(
                img.width,
                img.height,
                cfg.image_size,
                cfg.patch_size,
                cfg.merge_size,
            )
            .unwrap();
            let gpu = enc.encode_decoded(&gemm, &img, plan, None).unwrap();
            let cpu = cpu_ref_encode_mmproj(&mmproj, cfg, &img, plan);
            assert_eq!(gpu.len(), cpu.len());
            let cos = cosine_sim(&gpu, &cpu);
            let max_abs = gpu
                .iter()
                .zip(cpu.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos > 0.9995,
                "case {ci} hd={} cos={cos:.6} max_abs={max_abs:.6}",
                cfg.hd
            );
            assert!(
                max_abs < 0.05,
                "case {ci} hd={} cos={cos:.6} max_abs={max_abs:.6}",
                cfg.hd
            );
        }
    }

    #[test]
    #[ignore]
    fn qwen4_vision_real_mmproj_bench() {
        use caldera_formats::BasaltFile;
        use std::time::Instant;

        let Ok(raw_path) = std::env::var("CALDERA_TEST_QWEN4_MODEL")
            .or_else(|_| std::env::var("CALDERA_QWEN4_BASALT"))
        else {
            return;
        };
        let path = Path::new(&raw_path);
        if !path.exists() {
            return;
        }
        let bf = BasaltFile::open(path).unwrap();
        let sec = bf.section("vision/mmproj").unwrap();
        let part_path = bf.part_paths[sec.part as usize].clone();
        let rt = CudaRuntime::new(0).unwrap();
        let gemm = NvrtcGemmBackend::new(&rt, None).unwrap();

        let t_load = Instant::now();
        let mut enc = Qwen4VisionEncoder::load_from_span(
            &rt,
            &part_path,
            sec.offset,
            sec.bytes as usize,
            2048,
            None,
        )
        .unwrap();
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let cfg = enc.config();
        let img = synthetic_image(768, 768);
        let plan = plan_image(
            img.width,
            img.height,
            cfg.image_size,
            cfg.patch_size,
            cfg.merge_size,
        )
        .unwrap();
        let ws_mib = enc.workspace_bytes_for_patches(plan.patch_count()) as f64 / (1024.0 * 1024.0);
        let _ = enc.encode_decoded(&gemm, &img, plan, None).unwrap();
        let t1 = Instant::now();
        let out = enc.encode_decoded(&gemm, &img, plan, None).unwrap();
        let enc_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out.len(), plan.merged_count() * 2048);
        assert!(out.iter().all(|v| v.is_finite()));
        println!(
            "qwen4 real mmproj: load={load_ms:.1}ms ws={ws_mib:.1}MiB patches={} encode_768x768={enc_ms:.1}ms",
            plan.patch_count()
        );
    }

    #[test]
    fn qwen4_vision_odd_grid_rejected_without_panic() {
        let img = synthetic_image(64, 64);
        let odd_gx_plan = ImagePlan {
            cols: 1,
            rows: 4,
            patch_size: 16,
            merge_size: 1,
        };
        let err = try_preprocess_qwen3vl_merge_patches(&img, odd_gx_plan).unwrap_err();
        assert!(matches!(err, ModelError::InvalidConfig(_)));

        let odd_gy_plan = ImagePlan {
            cols: 4,
            rows: 3,
            patch_size: 16,
            merge_size: 1,
        };
        let err2 = try_preprocess_qwen3vl_merge_patches(&img, odd_gy_plan).unwrap_err();
        assert!(matches!(err2, ModelError::InvalidConfig(_)));
    }

    #[test]
    fn qwen4_vision_spatial_grounding_and_bicubic_math() {
        let mut const_rgb = vec![0u8; 96 * 64 * 3];
        for px in const_rgb.as_chunks_mut::<3>().0 {
            px[0] = 200;
            px[1] = 100;
            px[2] = 50;
        }
        let const_img = DecodedImage {
            width: 96,
            height: 64,
            rgb: const_rgb,
        };
        let plan = ImagePlan {
            cols: 3,
            rows: 2,
            patch_size: 16,
            merge_size: 2,
        };
        let patches = try_preprocess_qwen3vl_merge_patches(&const_img, plan).unwrap();
        let pp = 3 * 16 * 16;
        assert_eq!(patches.len(), 24 * pp);
        for blk in patches.chunks_exact(pp) {
            for &r in &blk[0..256] {
                assert!((r - (200.0 - 127.5) / 127.5).abs() < 1e-6);
            }
            for &g in &blk[256..512] {
                assert!((g - (100.0 - 127.5) / 127.5).abs() < 1e-6);
            }
            for &b in &blk[512..768] {
                assert!((b - (50.0 - 127.5) / 127.5).abs() < 1e-6);
            }
        }

        let gx = plan.grid_x();
        let gy = plan.grid_y();
        assert_eq!((gx, gy), (6, 4));
        let mut seen = vec![false; gy * gx];
        let expected_coords = [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (0, 4),
            (0, 5),
            (1, 4),
            (1, 5),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
        ];
        let half_gx = gx / 2;
        for t in 0..(gx * gy) {
            let g = t / 4;
            let r = t % 4;
            let py = (g / half_gx) * 2 + (r / 2);
            let px = (g % half_gx) * 2 + (r % 2);
            if t < expected_coords.len() {
                assert_eq!((py, px), expected_coords[t]);
            }
            seen[py * gx + px] = true;
        }
        assert!(seen.into_iter().all(|v| v));

        let mut quadrant_rgb = vec![0u8; 64 * 64 * 3];
        for y in 0..64 {
            for x in 0..64 {
                let off = (y * 64 + x) * 3;
                quadrant_rgb[off] = if x >= 32 { 255 } else { 0 };
                quadrant_rgb[off + 1] = if y >= 32 { 255 } else { 0 };
                quadrant_rgb[off + 2] = 128;
            }
        }
        let quad_img = DecodedImage {
            width: 64,
            height: 64,
            rgb: quadrant_rgb,
        };
        let qplan = ImagePlan {
            cols: 2,
            rows: 2,
            patch_size: 16,
            merge_size: 2,
        };
        let qpatches = try_preprocess_qwen3vl_merge_patches(&quad_img, qplan).unwrap();
        assert!((qpatches[0] - (-1.0)).abs() < 1e-5);
        assert!((qpatches[256] - (-1.0)).abs() < 1e-5);
        assert!((qpatches[4 * pp] - 1.0).abs() < 1e-5);
        assert!((qpatches[4 * pp + 256] - (-1.0)).abs() < 1e-5);
        assert!((qpatches[8 * pp] - (-1.0)).abs() < 1e-5);
        assert!((qpatches[8 * pp + 256] - 1.0).abs() < 1e-5);
        assert!((qpatches[12 * pp] - 1.0).abs() < 1e-5);
        assert!((qpatches[12 * pp + 256] - 1.0).abs() < 1e-5);

        let cols = 3usize;
        let rows = 2usize;
        let n = cols * rows;
        let p0 = 5i32;
        let mut pos3 = Vec::with_capacity(n);
        for j in 0..n {
            pos3.push((p0, p0 + (j / cols) as i32, p0 + (j % cols) as i32));
        }
        assert_eq!(
            pos3,
            vec![
                (5, 5, 5),
                (5, 5, 6),
                (5, 5, 7),
                (5, 6, 5),
                (5, 6, 6),
                (5, 6, 7),
            ]
        );
        let delta = (cols.max(rows) as i32) - (n as i32);
        assert_eq!(delta, -3);
        let next_text_token_idx = 5 + (n as i32);
        assert_eq!(next_text_token_idx + delta, 8);
    }
}
