use crate::ModelError;
use crate::common::arena_host::{
    VramShortLease, borrow_arena_short_lease, lend_free_sbs_to_experts, release_arena_short_lease,
};
use crate::common::{SUPERBLOCK_BYTES, TENSOR_ALIGN, align_up};
use caldera_cpu::{bf16_to_f32, f16_to_f32};
use caldera_cuda::{
    ArenaOwnerId, BrokeredVmmArena, CuDevicePtr, CuStream, CudaError, CudaRuntime, CudaRuntimeRef,
    GemmOp, GpuBuffer, HostMmapBuffer, KernelArg, NvrtcGemmBackend, OwnedCuEvent, OwnedCuModule,
    OwnedKernelFn, PinnedHostMmap, TwoSidedSuperblockArena, VramBroker,
};
use caldera_formats::{GgufFile, GgufValue};
use caldera_hal::DType;
use caldera_kv::ExpertCacheBank;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const MAX_AUX_MICROBATCH_TOKENS: usize = 8192;
const AUX_STAGING_HOST_BYTES: usize = (16 << 20) + (256 << 10);
const AUX_CACHE_EXTRA_HEADROOM_BYTES: usize = 512 << 20;

pub trait NvrtcGemmRef {
    fn into_gemm_arc(self) -> Arc<NvrtcGemmBackend>;
}

impl NvrtcGemmRef for Arc<NvrtcGemmBackend> {
    fn into_gemm_arc(self) -> Arc<NvrtcGemmBackend> {
        self
    }
}

impl NvrtcGemmRef for &Arc<NvrtcGemmBackend> {
    fn into_gemm_arc(self) -> Arc<NvrtcGemmBackend> {
        Arc::clone(self)
    }
}

impl NvrtcGemmRef for &&Arc<NvrtcGemmBackend> {
    fn into_gemm_arc(self) -> Arc<NvrtcGemmBackend> {
        Arc::clone(self)
    }
}

impl NvrtcGemmRef for NvrtcGemmBackend {
    fn into_gemm_arc(self) -> Arc<NvrtcGemmBackend> {
        Arc::new(self)
    }
}

const AUX_QWEN3_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    return __uint_as_float(((u32)x) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16(float x) {
    u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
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

template <bool IS_BF16>
__device__ __forceinline__ float load_half(u16 v) {
    return IS_BF16 ? bf16_to_f32(v) : f16_to_f32(v);
}

template <bool IS_BF16>
__device__ __forceinline__ u16 store_half(float v) {
    return IS_BF16 ? f32_to_bf16(v) : f32_to_f16(v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* s_warp, u32 num_warps) {
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    v = warp_reduce_sum(v);
    if (lane == 0u) {
        s_warp[warp] = v;
    }
    __syncthreads();
    float acc = (tid < num_warps) ? s_warp[tid] : 0.0f;
    if (warp == 0u) {
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            s_warp[0] = acc;
        }
    }
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

template <bool IS_BF16>
__device__ __forceinline__ void rmsnorm_impl(
    const u16* __restrict__ x,
    const float* __restrict__ weight,
    u16* __restrict__ out,
    const u16* __restrict__ res_in,
    u16* __restrict__ res_out,
    u32 rows,
    u32 hidden_size,
    float eps
) {
    u32 row = blockIdx.x;
    if (row >= rows) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    const u16* x_row = x + (u64)row * hidden_size;
    u16* out_row = out + (u64)row * hidden_size;
    const u16* r_in = res_in ? (res_in + (u64)row * hidden_size) : 0;
    u16* r_out = res_out ? (res_out + (u64)row * hidden_size) : 0;

    if (hidden_size == 1024u) {
        u32 base = tid << 3;
        u32 i0 = base + 0u, i1 = base + 1u, i2 = base + 2u, i3 = base + 3u;
        u32 i4 = base + 4u, i5 = base + 5u, i6 = base + 6u, i7 = base + 7u;
        float h0 = load_half<IS_BF16>(x_row[i0]) + (r_in ? load_half<IS_BF16>(r_in[i0]) : 0.0f);
        float h1 = load_half<IS_BF16>(x_row[i1]) + (r_in ? load_half<IS_BF16>(r_in[i1]) : 0.0f);
        float h2 = load_half<IS_BF16>(x_row[i2]) + (r_in ? load_half<IS_BF16>(r_in[i2]) : 0.0f);
        float h3 = load_half<IS_BF16>(x_row[i3]) + (r_in ? load_half<IS_BF16>(r_in[i3]) : 0.0f);
        float h4 = load_half<IS_BF16>(x_row[i4]) + (r_in ? load_half<IS_BF16>(r_in[i4]) : 0.0f);
        float h5 = load_half<IS_BF16>(x_row[i5]) + (r_in ? load_half<IS_BF16>(r_in[i5]) : 0.0f);
        float h6 = load_half<IS_BF16>(x_row[i6]) + (r_in ? load_half<IS_BF16>(r_in[i6]) : 0.0f);
        float h7 = load_half<IS_BF16>(x_row[i7]) + (r_in ? load_half<IS_BF16>(r_in[i7]) : 0.0f);
        float sq = h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3 + h4 * h4 + h5 * h5 + h6 * h6 + h7 * h7;
        sq = block_reduce_sum(sq, s_warp, 4u);
        float inv = rsqrtf(sq * (1.0f / 1024.0f) + eps);
        if (r_out) {
            r_out[i0] = store_half<IS_BF16>(h0);
            r_out[i1] = store_half<IS_BF16>(h1);
            r_out[i2] = store_half<IS_BF16>(h2);
            r_out[i3] = store_half<IS_BF16>(h3);
            r_out[i4] = store_half<IS_BF16>(h4);
            r_out[i5] = store_half<IS_BF16>(h5);
            r_out[i6] = store_half<IS_BF16>(h6);
            r_out[i7] = store_half<IS_BF16>(h7);
        }
        out_row[i0] = store_half<IS_BF16>(h0 * inv * weight[i0]);
        out_row[i1] = store_half<IS_BF16>(h1 * inv * weight[i1]);
        out_row[i2] = store_half<IS_BF16>(h2 * inv * weight[i2]);
        out_row[i3] = store_half<IS_BF16>(h3 * inv * weight[i3]);
        out_row[i4] = store_half<IS_BF16>(h4 * inv * weight[i4]);
        out_row[i5] = store_half<IS_BF16>(h5 * inv * weight[i5]);
        out_row[i6] = store_half<IS_BF16>(h6 * inv * weight[i6]);
        out_row[i7] = store_half<IS_BF16>(h7 * inv * weight[i7]);
        return;
    }

    float sq = 0.0f;
    for (u32 i = tid; i < hidden_size; i += blockDim.x) {
        float h = load_half<IS_BF16>(x_row[i]) + (r_in ? load_half<IS_BF16>(r_in[i]) : 0.0f);
        sq += h * h;
    }
    sq = block_reduce_sum(sq, s_warp, blockDim.x >> 5);
    float inv = rsqrtf(sq / (float)hidden_size + eps);
    for (u32 i = tid; i < hidden_size; i += blockDim.x) {
        float h = load_half<IS_BF16>(x_row[i]) + (r_in ? load_half<IS_BF16>(r_in[i]) : 0.0f);
        if (r_out) r_out[i] = store_half<IS_BF16>(h);
        out_row[i] = store_half<IS_BF16>(h * inv * weight[i]);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void aux_qwen3_rmsnorm_f16(
    const u16* x, const float* weight, u16* out, const u16* res_in, u16* res_out,
    u32 rows, u32 hidden_size, float eps
) {
    rmsnorm_impl<false>(x, weight, out, res_in, res_out, rows, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(128, 4) void aux_qwen3_rmsnorm_bf16(
    const u16* x, const float* weight, u16* out, const u16* res_in, u16* res_out,
    u32 rows, u32 hidden_size, float eps
) {
    rmsnorm_impl<true>(x, weight, out, res_in, res_out, rows, hidden_size, eps);
}

__device__ __forceinline__ void fast_sincos(float angle, float& s, float& c) {
    const float inv_2pi = 0.15915494309189534f;
    const float two_pi_hi = 6.2831854820251465f;
    const float two_pi_lo = -1.7484555314695172e-7f;
    float k = rintf(angle * inv_2pi);
    float r = fmaf(-k, two_pi_lo, fmaf(-k, two_pi_hi, angle));
    asm("sin.approx.f32 %0, %1;" : "=f"(s) : "f"(r));
    asm("cos.approx.f32 %0, %1;" : "=f"(c) : "f"(r));
}

template <bool IS_BF16>
__device__ __forceinline__ void qknorm_rope_impl(
    u16* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    const u32* __restrict__ token_pos,
    u32 total_tokens,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 qkv_stride,
    float eps
) {
    u32 tok = blockIdx.x;
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 head_global = blockIdx.y * 4u + warp;
    u32 total_heads = num_q_heads + num_kv_heads;
    if (tok >= total_tokens || head_global >= total_heads) return;

    u32 is_k = (head_global >= num_q_heads) ? 1u : 0u;
    u32 local_head = is_k ? (head_global - num_q_heads) : head_global;
    u32 col_base = (is_k ? (num_q_heads * head_dim) : 0u) + local_head * head_dim;
    u16* vec = qkv + (u64)tok * qkv_stride + col_base;
    const float* norm_w = is_k ? k_norm : q_norm;
    float pos = (float)token_pos[tok];

    if (head_dim == 128u) {
        u32 i0 = lane;
        u32 i1 = lane + 64u;
        u32 j0 = lane + 32u;
        u32 j1 = lane + 96u;
        float x_i0 = load_half<IS_BF16>(vec[i0]);
        float x_i1 = load_half<IS_BF16>(vec[i1]);
        float x_j0 = load_half<IS_BF16>(vec[j0]);
        float x_j1 = load_half<IS_BF16>(vec[j1]);
        if (norm_w) {
            float sq = x_i0 * x_i0 + x_i1 * x_i1 + x_j0 * x_j0 + x_j1 * x_j1;
            sq = warp_reduce_sum(sq);
            float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
            x_i0 = x_i0 * inv * norm_w[i0];
            x_i1 = x_i1 * inv * norm_w[i1];
            x_j0 = x_j0 * inv * norm_w[j0];
            x_j1 = x_j1 * inv * norm_w[j1];
        }
        float s0, c0;
        fast_sincos(pos * inv_freq[i0], s0, c0);
        float s1, c1;
        fast_sincos(pos * inv_freq[j0], s1, c1);
        vec[i0] = store_half<IS_BF16>(x_i0 * c0 - x_i1 * s0);
        vec[i1] = store_half<IS_BF16>(x_i0 * s0 + x_i1 * c0);
        vec[j0] = store_half<IS_BF16>(x_j0 * c1 - x_j1 * s1);
        vec[j1] = store_half<IS_BF16>(x_j0 * s1 + x_j1 * c1);
        return;
    }

    u32 half = head_dim >> 1;
    float inv = 1.0f;
    if (norm_w) {
        float sq = 0.0f;
        for (u32 d = lane; d < head_dim; d += 32u) {
            float v = load_half<IS_BF16>(vec[d]);
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        inv = rsqrtf(sq / (float)head_dim + eps);
    }
    for (u32 i = lane; i < half; i += 32u) {
        float x0 = load_half<IS_BF16>(vec[i]);
        float x1 = load_half<IS_BF16>(vec[i + half]);
        if (norm_w) {
            x0 = x0 * inv * norm_w[i];
            x1 = x1 * inv * norm_w[i + half];
        }
        float s, c;
        fast_sincos(pos * inv_freq[i], s, c);
        vec[i] = store_half<IS_BF16>(x0 * c - x1 * s);
        vec[i + half] = store_half<IS_BF16>(x0 * s + x1 * c);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void aux_qwen3_qknorm_rope_f16(
    u16* qkv, const float* q_norm, const float* k_norm, const float* inv_freq, const u32* token_pos,
    u32 total_tokens, u32 num_q_heads, u32 num_kv_heads, u32 head_dim, u32 qkv_stride, float eps
) {
    qknorm_rope_impl<false>(
        qkv, q_norm, k_norm, inv_freq, token_pos, total_tokens, num_q_heads, num_kv_heads, head_dim, qkv_stride, eps
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void aux_qwen3_qknorm_rope_bf16(
    u16* qkv, const float* q_norm, const float* k_norm, const float* inv_freq, const u32* token_pos,
    u32 total_tokens, u32 num_q_heads, u32 num_kv_heads, u32 head_dim, u32 qkv_stride, float eps
) {
    qknorm_rope_impl<true>(
        qkv, q_norm, k_norm, inv_freq, token_pos, total_tokens, num_q_heads, num_kv_heads, head_dim, qkv_stride, eps
    );
}

template <bool IS_BF16>
__device__ __forceinline__ void flash_attn_impl(
    const u16* __restrict__ qkv,
    u16* __restrict__ out,
    const u32* __restrict__ seq_offsets,
    u32 num_seqs,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 head_dim,
    u32 qkv_stride,
    float scale,
    u32 causal,
    u32 prefix_len
) {
    u32 seq_idx = blockIdx.z;
    u32 q_head = blockIdx.y;
    u32 total_z = num_seqs + ((prefix_len > 0u) ? 1u : 0u);
    if (seq_idx >= total_z || q_head >= num_q_heads) return;

    bool is_prefix = (seq_idx == num_seqs);
    u32 s_start = is_prefix ? 0u : seq_offsets[seq_idx];
    u32 s_end = is_prefix ? prefix_len : seq_offsets[seq_idx + 1u];
    u32 s_len = s_end - s_start;
    u32 q_tile_base = blockIdx.x * 4u;
    if (q_tile_base >= s_len) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 gqa = num_q_heads / num_kv_heads;
    u32 kv_head = q_head / gqa;
    u32 q_dim = num_q_heads * head_dim;
    u32 kv_dim = num_kv_heads * head_dim;
    u32 q_col_off = q_head * head_dim;
    u32 k_col_off = q_dim + kv_head * head_dim;
    u32 v_col_off = q_dim + kv_dim + kv_head * head_dim;

    u32 q_pos = q_tile_base + warp;
    bool q_valid = (q_pos < s_len);
    u32 d0 = lane;
    u32 d1 = lane + 32u;
    u32 d2 = lane + 64u;
    u32 d3 = lane + 96u;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (q_valid) {
        const u16* q_ptr = qkv + (u64)(s_start + q_pos) * qkv_stride + q_col_off;
        if (d0 < head_dim) q0 = load_half<IS_BF16>(q_ptr[d0]);
        if (d1 < head_dim) q1 = load_half<IS_BF16>(q_ptr[d1]);
        if (d2 < head_dim) q2 = load_half<IS_BF16>(q_ptr[d2]);
        if (d3 < head_dim) q3 = load_half<IS_BF16>(q_ptr[d3]);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    __shared__ float sK[16u * 128u];
    __shared__ float sV[16u * 128u];
    if (head_dim == 0u || head_dim > 128u) return;

    u32 first_stage = (!is_prefix && prefix_len > 0u) ? 0u : 1u;
    for (u32 stage = first_stage; stage < 2u; ++stage) {
        u32 seg_start = (stage == 0u) ? 0u : s_start;
        u32 seg_limit = (stage == 0u)
            ? prefix_len
            : (causal ? ((q_tile_base + 4u < s_len) ? (q_tile_base + 4u) : s_len) : s_len);
        bool seg_causal = (stage == 1u) && (causal != 0u);
        for (u32 kv_base = 0u; kv_base < seg_limit; kv_base += 16u) {
            u32 tile_len = (seg_limit - kv_base < 16u) ? (seg_limit - kv_base) : 16u;
            u32 total_elems = tile_len * head_dim;
            for (u32 idx = tid; idx < total_elems; idx += 128u) {
                u32 j = idx / head_dim;
                u32 d = idx - j * head_dim;
                u64 row_off = (u64)(seg_start + kv_base + j) * qkv_stride;
                sK[j * 128u + d] = load_half<IS_BF16>(qkv[row_off + k_col_off + d]);
                sV[j * 128u + d] = load_half<IS_BF16>(qkv[row_off + v_col_off + d]);
            }
            __syncthreads();

            if (q_valid) {
                u32 j_end = tile_len;
                if (seg_causal) {
                    if (q_pos < kv_base) {
                        j_end = 0u;
                    } else {
                        u32 max_j = q_pos - kv_base + 1u;
                        if (max_j < j_end) j_end = max_j;
                    }
                }
                for (u32 j = 0u; j < j_end; ++j) {
                    const float* k_row = sK + j * 128u;
                    const float* v_row = sV + j * 128u;
                    float dot = 0.0f;
                    if (d0 < head_dim) dot = fmaf(q0, k_row[d0], dot);
                    if (d1 < head_dim) dot = fmaf(q1, k_row[d1], dot);
                    if (d2 < head_dim) dot = fmaf(q2, k_row[d2], dot);
                    if (d3 < head_dim) dot = fmaf(q3, k_row[d3], dot);
                    dot = warp_reduce_sum(dot) * scale;
                    float m_new = fmaxf(m_i, dot);
                    float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                    float p = expf(dot - m_new);
                    l_i = l_i * alpha + p;
                    if (d0 < head_dim) o0 = fmaf(p, v_row[d0], o0 * alpha);
                    if (d1 < head_dim) o1 = fmaf(p, v_row[d1], o1 * alpha);
                    if (d2 < head_dim) o2 = fmaf(p, v_row[d2], o2 * alpha);
                    if (d3 < head_dim) o3 = fmaf(p, v_row[d3], o3 * alpha);
                    m_i = m_new;
                }
            }
            __syncthreads();
        }
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        u16* out_ptr = out + (u64)(s_start + q_pos) * q_dim + q_col_off;
        if (d0 < head_dim) out_ptr[d0] = store_half<IS_BF16>(o0 * inv_l);
        if (d1 < head_dim) out_ptr[d1] = store_half<IS_BF16>(o1 * inv_l);
        if (d2 < head_dim) out_ptr[d2] = store_half<IS_BF16>(o2 * inv_l);
        if (d3 < head_dim) out_ptr[d3] = store_half<IS_BF16>(o3 * inv_l);
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void aux_qwen3_flash_attn_f16(
    const u16* qkv, u16* out, const u32* seq_offsets,
    u32 num_seqs, u32 num_q_heads, u32 num_kv_heads, u32 head_dim, u32 qkv_stride,
    float scale, u32 causal, u32 prefix_len
) {
    flash_attn_impl<false>(
        qkv, out, seq_offsets, num_seqs, num_q_heads, num_kv_heads, head_dim, qkv_stride, scale, causal, prefix_len
    );
}

extern "C" __global__ __launch_bounds__(128, 2) void aux_qwen3_flash_attn_bf16(
    const u16* qkv, u16* out, const u32* seq_offsets,
    u32 num_seqs, u32 num_q_heads, u32 num_kv_heads, u32 head_dim, u32 qkv_stride,
    float scale, u32 causal, u32 prefix_len
) {
    flash_attn_impl<true>(
        qkv, out, seq_offsets, num_seqs, num_q_heads, num_kv_heads, head_dim, qkv_stride, scale, causal, prefix_len
    );
}

template <bool IS_BF16>
__device__ __forceinline__ void swiglu_impl(
    const u16* __restrict__ gate_up,
    u16* __restrict__ out,
    u32 total_tokens,
    u32 inter
) {
    u32 tok = blockIdx.x;
    u32 col = blockIdx.y * blockDim.x + threadIdx.x;
    if (tok >= total_tokens || col >= inter) return;
    u64 gu_base = (u64)tok * (2ull * (u64)inter);
    float g = load_half<IS_BF16>(gate_up[gu_base + col]);
    float u = load_half<IS_BF16>(gate_up[gu_base + inter + col]);
    float s = g / (1.0f + expf(-g));
    out[(u64)tok * inter + col] = store_half<IS_BF16>(s * u);
}

extern "C" __global__ __launch_bounds__(256, 4) void aux_qwen3_swiglu_f16(
    const u16* gate_up, u16* out, u32 total_tokens, u32 inter
) {
    swiglu_impl<false>(gate_up, out, total_tokens, inter);
}

extern "C" __global__ __launch_bounds__(256, 4) void aux_qwen3_swiglu_bf16(
    const u16* gate_up, u16* out, u32 total_tokens, u32 inter
) {
    swiglu_impl<true>(gate_up, out, total_tokens, inter);
}

template <bool IS_BF16>
__device__ __forceinline__ void last_token_l2norm_impl(
    const u16* __restrict__ hidden,
    const u16* __restrict__ res_in,
    const float* __restrict__ output_norm,
    const u32* __restrict__ seq_offsets,
    float* __restrict__ out_embd,
    u32 num_seqs,
    u32 hidden_size,
    float eps,
    u32 do_l2_norm
) {
    u32 seq = blockIdx.x;
    if (seq >= num_seqs) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    u32 s_end = seq_offsets[seq + 1u];
    u32 s_start = seq_offsets[seq];
    if (s_end <= s_start) return;
    u32 tok = s_end - 1u;

    const u16* h_row = hidden + (u64)tok * hidden_size;
    const u16* r_row = res_in ? (res_in + (u64)tok * hidden_size) : 0;
    float* dst = out_embd + (u64)seq * hidden_size;

    float sq = 0.0f;
    for (u32 i = tid; i < hidden_size; i += blockDim.x) {
        float v = load_half<IS_BF16>(h_row[i]) + (r_row ? load_half<IS_BF16>(r_row[i]) : 0.0f);
        sq += v * v;
    }
    sq = block_reduce_sum(sq, s_warp, blockDim.x >> 5);
    float inv_rms = rsqrtf(sq / (float)hidden_size + eps);

    float l2_sq = 0.0f;
    for (u32 i = tid; i < hidden_size; i += blockDim.x) {
        float v = load_half<IS_BF16>(h_row[i]) + (r_row ? load_half<IS_BF16>(r_row[i]) : 0.0f);
        float y = v * inv_rms * output_norm[i];
        dst[i] = y;
        l2_sq += y * y;
    }
    if (do_l2_norm) {
        l2_sq = block_reduce_sum(l2_sq, s_warp, blockDim.x >> 5);
        float inv_l2 = (l2_sq > 0.0f) ? rsqrtf(l2_sq) : 0.0f;
        for (u32 i = tid; i < hidden_size; i += blockDim.x) {
            dst[i] *= inv_l2;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void aux_qwen3_last_token_l2norm_f16(
    const u16* hidden, const u16* res_in, const float* output_norm, const u32* seq_offsets,
    float* out_embd, u32 num_seqs, u32 hidden_size, float eps, u32 do_l2_norm
) {
    last_token_l2norm_impl<false>(
        hidden, res_in, output_norm, seq_offsets, out_embd, num_seqs, hidden_size, eps, do_l2_norm
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void aux_qwen3_last_token_l2norm_bf16(
    const u16* hidden, const u16* res_in, const float* output_norm, const u32* seq_offsets,
    float* out_embd, u32 num_seqs, u32 hidden_size, float eps, u32 do_l2_norm
) {
    last_token_l2norm_impl<true>(
        hidden, res_in, output_norm, seq_offsets, out_embd, num_seqs, hidden_size, eps, do_l2_norm
    );
}

template <bool IS_BF16>
__device__ __forceinline__ void last_token_rerank_impl(
    const u16* __restrict__ hidden,
    const u16* __restrict__ res_in,
    const float* __restrict__ output_norm,
    const u16* __restrict__ cls_weight,
    const u32* __restrict__ seq_offsets,
    float* __restrict__ out_scores,
    u32 num_seqs,
    u32 hidden_size,
    float eps
) {
    u32 seq = blockIdx.x;
    if (seq >= num_seqs) return;
    u32 tid = threadIdx.x;
    __shared__ float s_warp[8];
    u32 s_end = seq_offsets[seq + 1u];
    u32 s_start = seq_offsets[seq];
    if (s_end <= s_start) {
        if (tid == 0u) out_scores[seq] = 0.0f;
        return;
    }
    u32 tok = s_end - 1u;

    const u16* h_row = hidden + (u64)tok * hidden_size;
    const u16* r_row = res_in ? (res_in + (u64)tok * hidden_size) : 0;

    float sq = 0.0f;
    for (u32 i = tid; i < hidden_size; i += blockDim.x) {
        float v = load_half<IS_BF16>(h_row[i]) + (r_row ? load_half<IS_BF16>(r_row[i]) : 0.0f);
        sq += v * v;
    }
    sq = block_reduce_sum(sq, s_warp, blockDim.x >> 5);
    float inv_rms = rsqrtf(sq / (float)hidden_size + eps);

    float dot_yes = 0.0f;
    float dot_no = 0.0f;
    for (u32 i = tid; i < hidden_size; i += blockDim.x) {
        float v = load_half<IS_BF16>(h_row[i]) + (r_row ? load_half<IS_BF16>(r_row[i]) : 0.0f);
        float y = v * inv_rms * output_norm[i];
        dot_yes = fmaf(y, load_half<IS_BF16>(cls_weight[i]), dot_yes);
        dot_no = fmaf(y, load_half<IS_BF16>(cls_weight[(u64)hidden_size + i]), dot_no);
    }
    dot_yes = block_reduce_sum(dot_yes, s_warp, blockDim.x >> 5);
    dot_no = block_reduce_sum(dot_no, s_warp, blockDim.x >> 5);
    if (tid == 0u) {
        float diff = dot_yes - dot_no;
        float score = (diff >= 0.0f) ? (1.0f / (1.0f + expf(-diff))) : (expf(diff) / (1.0f + expf(diff)));
        out_scores[seq] = score;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void aux_qwen3_last_token_rerank_f16(
    const u16* hidden, const u16* res_in, const float* output_norm, const u16* cls_weight,
    const u32* seq_offsets, float* out_scores, u32 num_seqs, u32 hidden_size, float eps
) {
    last_token_rerank_impl<false>(
        hidden, res_in, output_norm, cls_weight, seq_offsets, out_scores, num_seqs, hidden_size, eps
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void aux_qwen3_last_token_rerank_bf16(
    const u16* hidden, const u16* res_in, const float* output_norm, const u16* cls_weight,
    const u32* seq_offsets, float* out_scores, u32 num_seqs, u32 hidden_size, float eps
) {
    last_token_rerank_impl<true>(
        hidden, res_in, output_norm, cls_weight, seq_offsets, out_scores, num_seqs, hidden_size, eps
    );
}
"#;

pub(crate) struct AuxQwen3Kernels {
    _module: Arc<OwnedCuModule>,
    rmsnorm_f16: OwnedKernelFn,
    rmsnorm_bf16: OwnedKernelFn,
    qknorm_rope_f16: OwnedKernelFn,
    qknorm_rope_bf16: OwnedKernelFn,
    flash_attn_f16: OwnedKernelFn,
    flash_attn_bf16: OwnedKernelFn,
    swiglu_f16: OwnedKernelFn,
    swiglu_bf16: OwnedKernelFn,
    last_l2norm_f16: OwnedKernelFn,
    last_l2norm_bf16: OwnedKernelFn,
    last_rerank_f16: OwnedKernelFn,
    last_rerank_bf16: OwnedKernelFn,
}

impl AuxQwen3Kernels {
    pub(crate) fn load(
        rt: impl CudaRuntimeRef,
        cache_dir: Option<&Path>,
    ) -> Result<Self, CudaError> {
        let rt = rt.into_runtime_arc();
        let arch_opt = format!("--gpu-architecture={}", rt.info.arch_accelerated());
        let module = OwnedCuModule::compile_and_load(
            &rt,
            "aux_qwen3_kernels",
            AUX_QWEN3_KERNELS_SRC,
            &[&arch_opt],
            cache_dir,
        )?;
        Ok(Self {
            rmsnorm_f16: module.get_function("aux_qwen3_rmsnorm_f16")?,
            rmsnorm_bf16: module.get_function("aux_qwen3_rmsnorm_bf16")?,
            qknorm_rope_f16: module.get_function("aux_qwen3_qknorm_rope_f16")?,
            qknorm_rope_bf16: module.get_function("aux_qwen3_qknorm_rope_bf16")?,
            flash_attn_f16: module.get_function("aux_qwen3_flash_attn_f16")?,
            flash_attn_bf16: module.get_function("aux_qwen3_flash_attn_bf16")?,
            swiglu_f16: module.get_function("aux_qwen3_swiglu_f16")?,
            swiglu_bf16: module.get_function("aux_qwen3_swiglu_bf16")?,
            last_l2norm_f16: module.get_function("aux_qwen3_last_token_l2norm_f16")?,
            last_l2norm_bf16: module.get_function("aux_qwen3_last_token_l2norm_bf16")?,
            last_rerank_f16: module.get_function("aux_qwen3_last_token_rerank_f16")?,
            last_rerank_bf16: module.get_function("aux_qwen3_last_token_rerank_bf16")?,
            _module: module,
        })
    }

    pub(crate) fn verify_zero_local_spills(&self) -> Result<Vec<(&'static str, i32)>, CudaError> {
        let funcs: [(&'static str, &OwnedKernelFn); 12] = [
            ("aux_qwen3_rmsnorm_f16", &self.rmsnorm_f16),
            ("aux_qwen3_rmsnorm_bf16", &self.rmsnorm_bf16),
            ("aux_qwen3_qknorm_rope_f16", &self.qknorm_rope_f16),
            ("aux_qwen3_qknorm_rope_bf16", &self.qknorm_rope_bf16),
            ("aux_qwen3_flash_attn_f16", &self.flash_attn_f16),
            ("aux_qwen3_flash_attn_bf16", &self.flash_attn_bf16),
            ("aux_qwen3_swiglu_f16", &self.swiglu_f16),
            ("aux_qwen3_swiglu_bf16", &self.swiglu_bf16),
            ("aux_qwen3_last_token_l2norm_f16", &self.last_l2norm_f16),
            ("aux_qwen3_last_token_l2norm_bf16", &self.last_l2norm_bf16),
            ("aux_qwen3_last_token_rerank_f16", &self.last_rerank_f16),
            ("aux_qwen3_last_token_rerank_bf16", &self.last_rerank_bf16),
        ];
        let mut out = Vec::with_capacity(funcs.len());
        for (name, f) in funcs {
            out.push((name, f.local_size_bytes()?));
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm(
        &self,
        stream: CuStream,
        dtype: DType,
        x: CuDevicePtr,
        weight: CuDevicePtr,
        out: CuDevicePtr,
        res_in: CuDevicePtr,
        res_out: CuDevicePtr,
        rows: u32,
        hidden_size: u32,
        eps: f32,
    ) -> Result<(), CudaError> {
        let f = match dtype {
            DType::F16 => &self.rmsnorm_f16,
            DType::Bf16 => &self.rmsnorm_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "aux rmsnorm unsupported dtype {other:?}"
                )));
            }
        };
        f.launch(
            stream,
            (rows, 1, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(x),
                KernelArg::Ptr(weight),
                KernelArg::Ptr(out),
                KernelArg::Ptr(res_in),
                KernelArg::Ptr(res_out),
                KernelArg::U32(rows),
                KernelArg::U32(hidden_size),
                KernelArg::F32(eps),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qknorm_rope(
        &self,
        stream: CuStream,
        dtype: DType,
        qkv: CuDevicePtr,
        q_norm: CuDevicePtr,
        k_norm: CuDevicePtr,
        inv_freq: CuDevicePtr,
        token_pos: CuDevicePtr,
        total_tokens: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        qkv_stride: u32,
        eps: f32,
    ) -> Result<(), CudaError> {
        let f = match dtype {
            DType::F16 => &self.qknorm_rope_f16,
            DType::Bf16 => &self.qknorm_rope_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "aux qknorm_rope unsupported dtype {other:?}"
                )));
            }
        };
        let grid_y = (num_q_heads + num_kv_heads).div_ceil(4);
        f.launch(
            stream,
            (total_tokens, grid_y, 1),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(qkv),
                KernelArg::Ptr(q_norm),
                KernelArg::Ptr(k_norm),
                KernelArg::Ptr(inv_freq),
                KernelArg::Ptr(token_pos),
                KernelArg::U32(total_tokens),
                KernelArg::U32(num_q_heads),
                KernelArg::U32(num_kv_heads),
                KernelArg::U32(head_dim),
                KernelArg::U32(qkv_stride),
                KernelArg::F32(eps),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flash_attn(
        &self,
        stream: CuStream,
        dtype: DType,
        qkv: CuDevicePtr,
        out: CuDevicePtr,
        seq_offsets: CuDevicePtr,
        num_seqs: u32,
        max_seq_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        qkv_stride: u32,
        scale: f32,
        causal: bool,
        prefix_len: u32,
    ) -> Result<(), CudaError> {
        let f = match dtype {
            DType::F16 => &self.flash_attn_f16,
            DType::Bf16 => &self.flash_attn_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "aux flash_attn unsupported dtype {other:?}"
                )));
            }
        };
        let grid_x = max_seq_len.div_ceil(4).max(1);
        let grid_z = num_seqs + u32::from(prefix_len > 0);
        f.launch(
            stream,
            (grid_x, num_q_heads, grid_z),
            (128, 1, 1),
            0,
            &[
                KernelArg::Ptr(qkv),
                KernelArg::Ptr(out),
                KernelArg::Ptr(seq_offsets),
                KernelArg::U32(num_seqs),
                KernelArg::U32(num_q_heads),
                KernelArg::U32(num_kv_heads),
                KernelArg::U32(head_dim),
                KernelArg::U32(qkv_stride),
                KernelArg::F32(scale),
                KernelArg::U32(u32::from(causal)),
                KernelArg::U32(prefix_len),
            ],
        )
    }

    pub(crate) fn swiglu(
        &self,
        stream: CuStream,
        dtype: DType,
        gate_up: CuDevicePtr,
        out: CuDevicePtr,
        total_tokens: u32,
        inter: u32,
    ) -> Result<(), CudaError> {
        let f = match dtype {
            DType::F16 => &self.swiglu_f16,
            DType::Bf16 => &self.swiglu_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "aux swiglu unsupported dtype {other:?}"
                )));
            }
        };
        let grid_y = inter.div_ceil(256);
        f.launch(
            stream,
            (total_tokens, grid_y, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(gate_up),
                KernelArg::Ptr(out),
                KernelArg::U32(total_tokens),
                KernelArg::U32(inter),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn last_token_l2norm(
        &self,
        stream: CuStream,
        dtype: DType,
        hidden: CuDevicePtr,
        res_in: CuDevicePtr,
        output_norm: CuDevicePtr,
        seq_offsets: CuDevicePtr,
        out_embd: CuDevicePtr,
        num_seqs: u32,
        hidden_size: u32,
        eps: f32,
        do_l2_norm: bool,
    ) -> Result<(), CudaError> {
        let f = match dtype {
            DType::F16 => &self.last_l2norm_f16,
            DType::Bf16 => &self.last_l2norm_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "aux last_token_l2norm unsupported dtype {other:?}"
                )));
            }
        };
        f.launch(
            stream,
            (num_seqs, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(hidden),
                KernelArg::Ptr(res_in),
                KernelArg::Ptr(output_norm),
                KernelArg::Ptr(seq_offsets),
                KernelArg::Ptr(out_embd),
                KernelArg::U32(num_seqs),
                KernelArg::U32(hidden_size),
                KernelArg::F32(eps),
                KernelArg::U32(u32::from(do_l2_norm)),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn last_token_rerank(
        &self,
        stream: CuStream,
        dtype: DType,
        hidden: CuDevicePtr,
        res_in: CuDevicePtr,
        output_norm: CuDevicePtr,
        cls_weight: CuDevicePtr,
        seq_offsets: CuDevicePtr,
        out_scores: CuDevicePtr,
        num_seqs: u32,
        hidden_size: u32,
        eps: f32,
    ) -> Result<(), CudaError> {
        let f = match dtype {
            DType::F16 => &self.last_rerank_f16,
            DType::Bf16 => &self.last_rerank_bf16,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "aux last_token_rerank unsupported dtype {other:?}"
                )));
            }
        };
        f.launch(
            stream,
            (num_seqs, 1, 1),
            (256, 1, 1),
            0,
            &[
                KernelArg::Ptr(hidden),
                KernelArg::Ptr(res_in),
                KernelArg::Ptr(output_norm),
                KernelArg::Ptr(cls_weight),
                KernelArg::Ptr(seq_offsets),
                KernelArg::Ptr(out_scores),
                KernelArg::U32(num_seqs),
                KernelArg::U32(hidden_size),
                KernelArg::F32(eps),
            ],
        )
    }
}

fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xa1u8..=0xacu8)
        .chain(0xaeu8..=0xffu8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        table[b as usize] = char::from_u32(c).expect("valid gpt2 unicode point");
    }
    table
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn match_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let c1 = b[1].to_ascii_lowercase();
    if b.len() >= 3 {
        let c2 = b[2].to_ascii_lowercase();
        if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

pub fn qwen2_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let len = text.len();
    while pos < len {
        let rest = &text[pos..];
        if let Some(m) = match_contraction(rest) {
            out.push(&rest[..m]);
            pos += m;
            continue;
        }
        let mut iter = rest.char_indices();
        let (_, c0) = iter.next().expect("pos < len");
        let c0_len = c0.len_utf8();

        if c0.is_alphabetic() {
            let mut end = c0_len;
            for (idx, c) in iter {
                if c.is_alphabetic() {
                    end = idx + c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            pos += end;
            continue;
        }

        if !is_newline(c0) && !c0.is_numeric() {
            let mut peek = rest[c0_len..].char_indices();
            if let Some((_, c1)) = peek.next()
                && c1.is_alphabetic()
            {
                let mut end = c0_len + c1.len_utf8();
                for (idx, c) in peek {
                    if c.is_alphabetic() {
                        end = c0_len + idx + c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&rest[..end]);
                pos += end;
                continue;
            }
        }

        if c0.is_numeric() {
            out.push(&rest[..c0_len]);
            pos += c0_len;
            continue;
        }

        let is_punct = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        let punct_start = if c0 == ' ' {
            let mut peek = rest[c0_len..].chars();
            if peek.next().is_some_and(is_punct) {
                Some(c0_len)
            } else {
                None
            }
        } else if is_punct(c0) {
            Some(0)
        } else {
            None
        };
        if let Some(p_start) = punct_start {
            let mut end = p_start;
            let mut after_punct = rest[p_start..].char_indices().peekable();
            while let Some(&(idx, c)) = after_punct.peek() {
                if is_punct(c) {
                    end = p_start + idx + c.len_utf8();
                    after_punct.next();
                } else {
                    break;
                }
            }
            while let Some(&(idx, c)) = after_punct.peek() {
                if is_newline(c) {
                    end = p_start + idx + c.len_utf8();
                    after_punct.next();
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            pos += end;
            continue;
        }

        if c0.is_whitespace() {
            let mut last_nl_end = if is_newline(c0) { Some(c0_len) } else { None };
            let mut ws_end = c0_len;
            let mut ws_count = 1usize;
            let mut last_ws_start = 0usize;
            let mut hit_non_ws = false;
            for (idx, c) in iter {
                if c.is_whitespace() {
                    last_ws_start = idx;
                    ws_end = idx + c.len_utf8();
                    ws_count += 1;
                    if is_newline(c) {
                        last_nl_end = Some(ws_end);
                    }
                } else {
                    hit_non_ws = true;
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                out.push(&rest[..nl_end]);
                pos += nl_end;
                continue;
            }
            if hit_non_ws && ws_count > 1 {
                out.push(&rest[..last_ws_start]);
                pos += last_ws_start;
                continue;
            }
            out.push(&rest[..ws_end]);
            pos += ws_end;
            continue;
        }

        out.push(&rest[..c0_len]);
        pos += c0_len;
    }
    out
}

pub struct GgufBpeTokenizer {
    vocab_size: usize,
    byte_to_token: [Option<u32>; 256],
    unk_token_id: Option<u32>,
    max_token_bytes: usize,
    merges: HashMap<(u32, u32), (u32, u32)>,
    special_tokens: Vec<(String, u32)>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    add_bos_token: bool,
    add_eos_token: bool,
    token_to_id: HashMap<String, u32>,
}

fn ceil_utf8_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

impl GgufBpeTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, ModelError> {
        let tokens_arr = gguf
            .meta("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| {
                ModelError::InvalidConfig("GGUF missing tokenizer.ggml.tokens".into())
            })?;
        let vocab_size = tokens_arr.values.len();
        let mut token_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab_size);
        let mut tokens: Vec<String> = Vec::with_capacity(vocab_size);
        let mut max_token_bytes = 16usize;
        for (idx, v) in tokens_arr.values.iter().enumerate() {
            let s = v.as_str().ok_or_else(|| {
                ModelError::InvalidConfig("non-string entry in tokenizer.ggml.tokens".into())
            })?;
            max_token_bytes = max_token_bytes.max(s.len()).max(s.chars().count());
            token_to_id.insert(s.to_string(), idx as u32);
            tokens.push(s.to_string());
        }

        let byte_chars = gpt2_byte_to_unicode();
        let mut byte_to_token = [None; 256];
        for b in 0..256usize {
            let mut s = String::with_capacity(4);
            s.push(byte_chars[b]);
            if let Some(&id) = token_to_id.get(&s) {
                byte_to_token[b] = Some(id);
            } else if let Some(&id) = token_to_id
                .get(&format!("<0x{b:02X}>"))
                .or_else(|| token_to_id.get(&format!("<0x{b:02x}>")))
            {
                byte_to_token[b] = Some(id);
            }
        }

        let unk_token_id = gguf
            .meta_u32("tokenizer.ggml.unknown_token_id")
            .filter(|&id| (id as usize) < vocab_size)
            .or_else(|| {
                token_to_id
                    .get("<unk>")
                    .or_else(|| token_to_id.get("<|unk|>"))
                    .copied()
            });

        let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        if let Some(merges_arr) = gguf
            .meta("tokenizer.ggml.merges")
            .and_then(GgufValue::as_array)
        {
            merges.reserve(merges_arr.values.len());
            let mut merged_buf = String::with_capacity(64);
            for (rank, v) in merges_arr.values.iter().enumerate() {
                let Some(line) = v.as_str() else { continue };
                let Some((a, b)) = line.split_once(' ') else {
                    continue;
                };
                if let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b)) {
                    merged_buf.clear();
                    merged_buf.push_str(a);
                    merged_buf.push_str(b);
                    if let Some(&merged_id) = token_to_id.get(&merged_buf) {
                        merges
                            .entry((id_a, id_b))
                            .or_insert((rank as u32, merged_id));
                    }
                }
            }
        }

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        if let Some(types_arr) = gguf
            .meta("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_array)
        {
            for (idx, v) in types_arr.values.iter().enumerate() {
                if let Some(t) = v.as_i32()
                    && (t == 3 || t == 4)
                    && idx < tokens.len()
                    && !tokens[idx].is_empty()
                {
                    special_tokens.push((tokens[idx].clone(), idx as u32));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let bos_token_id = gguf.meta_u32("tokenizer.ggml.bos_token_id");
        let eos_token_id = gguf.meta_u32("tokenizer.ggml.eos_token_id");
        let add_bos_token = gguf
            .meta_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(false);
        let add_eos_token = gguf
            .meta_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(false);

        Ok(Self {
            vocab_size,
            byte_to_token,
            unk_token_id,
            max_token_bytes,
            merges,
            special_tokens,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            add_eos_token,
            token_to_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub(crate) fn active_bos(&self) -> Option<u32> {
        if self.add_bos_token {
            self.bos_token_id
        } else {
            None
        }
    }

    pub(crate) fn active_eos(&self) -> Option<u32> {
        if self.add_eos_token {
            self.eos_token_id
        } else {
            None
        }
    }

    pub(crate) fn cap_text_for_budget<'a>(&self, text: &'a str, max_tokens: usize) -> &'a str {
        let cap_bytes = max_tokens
            .saturating_mul(self.max_token_bytes)
            .saturating_add(4096);
        if text.len() <= cap_bytes {
            text
        } else {
            &text[..ceil_utf8_boundary(text, cap_bytes)]
        }
    }

    fn run_bpe_heap(&self, init_ids: &[u32], out: &mut Vec<u32>) {
        let n = init_ids.len();
        if n == 0 {
            return;
        }
        if n == 1 || self.merges.is_empty() {
            out.extend_from_slice(init_ids);
            return;
        }
        if n <= 32 {
            let mut tok = [0u32; 32];
            let mut prev = [u8::MAX; 32];
            let mut next = [u8::MAX; 32];
            let mut pair_rank = [u32::MAX; 32];
            let mut pair_merged = [0u32; 32];
            tok[..n].copy_from_slice(init_ids);
            for i in 0..n {
                if i > 0 {
                    prev[i] = (i - 1) as u8;
                }
                if i + 1 < n {
                    next[i] = (i + 1) as u8;
                    if let Some(&(rank, mid)) = self.merges.get(&(tok[i], tok[i + 1])) {
                        pair_rank[i] = rank;
                        pair_merged[i] = mid;
                    }
                }
            }
            loop {
                let mut best_rank = u32::MAX;
                let mut best_left = usize::MAX;
                let mut cur = 0u8;
                while cur != u8::MAX {
                    let idx = cur as usize;
                    let r = pair_rank[idx];
                    if r < best_rank {
                        best_rank = r;
                        best_left = idx;
                    }
                    cur = next[idx];
                }
                if best_left == usize::MAX {
                    break;
                }
                let right = next[best_left] as usize;
                tok[best_left] = pair_merged[best_left];
                let nr = next[right];
                next[best_left] = nr;
                if nr != u8::MAX {
                    prev[nr as usize] = best_left as u8;
                    if let Some(&(r, mid)) = self.merges.get(&(tok[best_left], tok[nr as usize])) {
                        pair_rank[best_left] = r;
                        pair_merged[best_left] = mid;
                    } else {
                        pair_rank[best_left] = u32::MAX;
                    }
                } else {
                    pair_rank[best_left] = u32::MAX;
                }
                let pl = prev[best_left];
                if pl != u8::MAX {
                    let p = pl as usize;
                    if let Some(&(r, mid)) = self.merges.get(&(tok[p], tok[best_left])) {
                        pair_rank[p] = r;
                        pair_merged[p] = mid;
                    } else {
                        pair_rank[p] = u32::MAX;
                    }
                }
            }
            let mut cur = 0u8;
            while cur != u8::MAX {
                let idx = cur as usize;
                out.push(tok[idx]);
                cur = next[idx];
            }
            return;
        }
        let mut tok = init_ids.to_vec();
        let mut prev = vec![u32::MAX; n];
        let mut next = vec![u32::MAX; n];
        let mut ver = vec![0u32; n];
        for i in 0..n {
            if i > 0 {
                prev[i] = (i - 1) as u32;
            }
            if i + 1 < n {
                next[i] = (i + 1) as u32;
            }
        }
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let Some(&(rank, _)) = self.merges.get(&(tok[i], tok[i + 1])) {
                heap.push(Reverse((rank, i, 0, 0)));
            }
        }
        while let Some(Reverse((rank, left, lv, rv))) = heap.pop() {
            if ver[left] != lv {
                continue;
            }
            let right_u32 = next[left];
            if right_u32 == u32::MAX {
                continue;
            }
            let right = right_u32 as usize;
            if ver[right] != rv {
                continue;
            }
            let Some(&(cur_rank, merged_id)) = self.merges.get(&(tok[left], tok[right])) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }
            tok[left] = merged_id;
            ver[left] = ver[left].wrapping_add(1);
            ver[right] = u32::MAX;
            let nr = next[right];
            next[left] = nr;
            if nr != u32::MAX {
                prev[nr as usize] = left as u32;
            }
            let pl = prev[left];
            if pl != u32::MAX {
                let p = pl as usize;
                if let Some(&(prank, _)) = self.merges.get(&(tok[p], tok[left])) {
                    heap.push(Reverse((prank, p, ver[p], ver[left])));
                }
            }
            if nr != u32::MAX {
                let r = nr as usize;
                if let Some(&(nrank, _)) = self.merges.get(&(tok[left], tok[r])) {
                    heap.push(Reverse((nrank, left, ver[left], ver[r])));
                }
            }
        }
        let mut cur = 0u32;
        while cur != u32::MAX {
            let idx = cur as usize;
            out.push(tok[idx]);
            cur = next[idx];
        }
    }

    fn encode_piece_checked(&self, piece: &str, out: &mut Vec<u32>) -> Result<(), ModelError> {
        if piece.is_empty() {
            return Ok(());
        }
        let bytes = piece.as_bytes();
        if bytes.len() <= 32 {
            let mut stack_ids = [0u32; 32];
            for (i, &b) in bytes.iter().enumerate() {
                stack_ids[i] = self.byte_to_token[b as usize]
                    .or(self.unk_token_id)
                    .ok_or_else(|| {
                        ModelError::InvalidConfig(format!(
                            "tokenizer missing byte fallback for byte 0x{b:02x}"
                        ))
                    })?;
            }
            self.run_bpe_heap(&stack_ids[..bytes.len()], out);
            return Ok(());
        }
        let mut init_ids = Vec::with_capacity(bytes.len());
        for &b in bytes {
            let id = self.byte_to_token[b as usize]
                .or(self.unk_token_id)
                .ok_or_else(|| {
                    ModelError::InvalidConfig(format!(
                        "tokenizer missing byte fallback for byte 0x{b:02x}"
                    ))
                })?;
            init_ids.push(id);
        }
        self.run_bpe_heap(&init_ids, out);
        Ok(())
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let bytes = piece.as_bytes();
        if bytes.len() <= 32 {
            let mut stack_ids = [0u32; 32];
            let mut len = 0usize;
            for &b in bytes {
                if let Some(id) = self.byte_to_token[b as usize].or(self.unk_token_id) {
                    stack_ids[len] = id;
                    len += 1;
                }
            }
            self.run_bpe_heap(&stack_ids[..len], out);
            return;
        }
        let mut init_ids = Vec::with_capacity(bytes.len());
        for &b in bytes {
            if let Some(id) = self.byte_to_token[b as usize].or(self.unk_token_id) {
                init_ids.push(id);
            }
        }
        self.run_bpe_heap(&init_ids, out);
    }

    fn encode_plain_checked(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        max_tokens: Option<usize>,
    ) -> Result<(), ModelError> {
        let capped = match max_tokens {
            Some(budget) => self.cap_text_for_budget(text, budget),
            None => text,
        };
        let start_len = out.len();
        for piece in qwen2_pretokenize(capped) {
            self.encode_piece_checked(piece, out)?;
            if let Some(budget) = max_tokens
                && out.len() - start_len >= budget
            {
                out.truncate(start_len + budget);
                break;
            }
        }
        Ok(())
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for piece in qwen2_pretokenize(text) {
            self.encode_piece(piece, out);
        }
    }

    pub(crate) fn encode_segment_checked(
        &self,
        text: &str,
        parse_special: bool,
        max_tokens: Option<usize>,
    ) -> Result<Vec<u32>, ModelError> {
        if max_tokens == Some(0) || text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(
            max_tokens
                .map(|b| b.min(text.len() / 3 + 4))
                .unwrap_or(text.len() / 3 + 4),
        );
        if !parse_special || self.special_tokens.is_empty() {
            self.encode_plain_checked(text, &mut out, max_tokens)?;
        } else {
            let mut pos = 0usize;
            let mut plain_start = 0usize;
            while pos < text.len() {
                if let Some(budget) = max_tokens
                    && out.len() >= budget
                {
                    out.truncate(budget);
                    return Ok(out);
                }
                let rem = &text[pos..];
                let mut matched: Option<(usize, u32)> = None;
                for (tok_str, tok_id) in &self.special_tokens {
                    if rem.starts_with(tok_str.as_str()) {
                        matched = Some((tok_str.len(), *tok_id));
                        break;
                    }
                }
                if let Some((mlen, tid)) = matched {
                    if plain_start < pos {
                        let rem_budget = max_tokens.map(|b| b.saturating_sub(out.len()));
                        self.encode_plain_checked(&text[plain_start..pos], &mut out, rem_budget)?;
                    }
                    if max_tokens.is_none_or(|b| out.len() < b) {
                        out.push(tid);
                    }
                    pos += mlen;
                    plain_start = pos;
                } else {
                    let ch = rem.chars().next().expect("pos < text.len()");
                    pos += ch.len_utf8();
                }
            }
            if plain_start < text.len() && max_tokens.is_none_or(|b| out.len() < b) {
                let rem_budget = max_tokens.map(|b| b.saturating_sub(out.len()));
                self.encode_plain_checked(&text[plain_start..], &mut out, rem_budget)?;
            }
        }
        if let Some(budget) = max_tokens
            && out.len() > budget
        {
            out.truncate(budget);
        }
        Ok(out)
    }

    pub fn encode_checked(&self, text: &str, parse_special: bool) -> Result<Vec<u32>, ModelError> {
        let mut out = Vec::new();
        if let Some(bos) = self.active_bos() {
            out.push(bos);
        }
        let seg = self.encode_segment_checked(text, parse_special, None)?;
        out.extend_from_slice(&seg);
        if let Some(eos) = self.active_eos() {
            out.push(eos);
        }
        Ok(out)
    }

    pub fn tokenize_for_embed(&self, text: &str, max_ctx: usize) -> Result<Vec<u32>, ModelError> {
        let max_ctx = max_ctx.max(1);
        let bos = self.active_bos();
        let eos = self.active_eos();
        let fixed = usize::from(bos.is_some()) + usize::from(eos.is_some());
        if max_ctx < fixed {
            return Err(ModelError::InvalidConfig(format!(
                "max_context_len {max_ctx} smaller than BOS+EOS count {fixed}"
            )));
        }
        let body_budget = max_ctx - fixed;
        let body = self.encode_segment_checked(text, false, Some(body_budget))?;
        let mut ids = Vec::with_capacity(fixed + body.len());
        if let Some(b) = bos {
            ids.push(b);
        }
        ids.extend_from_slice(&body);
        if let Some(e) = eos {
            ids.push(e);
        }
        if ids.is_empty() {
            return Err(ModelError::InvalidConfig(
                "input text tokenized to 0 tokens".into(),
            ));
        }
        Ok(ids)
    }

    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if let Some(bos) = self.active_bos() {
            out.push(bos);
        }
        if !parse_special || self.special_tokens.is_empty() {
            self.encode_plain(text, &mut out);
        } else {
            let mut pos = 0usize;
            let mut plain_start = 0usize;
            while pos < text.len() {
                let rem = &text[pos..];
                let mut matched: Option<(usize, u32)> = None;
                for (tok_str, tok_id) in &self.special_tokens {
                    if rem.starts_with(tok_str.as_str()) {
                        matched = Some((tok_str.len(), *tok_id));
                        break;
                    }
                }
                if let Some((mlen, tid)) = matched {
                    if plain_start < pos {
                        self.encode_plain(&text[plain_start..pos], &mut out);
                    }
                    out.push(tid);
                    pos += mlen;
                    plain_start = pos;
                } else {
                    let ch = rem.chars().next().expect("pos < text.len()");
                    pos += ch.len_utf8();
                }
            }
            if plain_start < text.len() {
                self.encode_plain(&text[plain_start..], &mut out);
            }
        }
        if let Some(eos) = self.active_eos() {
            out.push(eos);
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct AuxQwen3Config {
    pub model_id: String,
    pub path: PathBuf,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_context_len: usize,
    pub weight_dtype: DType,
    pub qk_norm: bool,
    pub pooling_type: u32,
    pub causal: bool,
}

impl AuxQwen3Config {
    pub fn from_gguf(gguf: &GgufFile, path: &Path) -> Result<Self, ModelError> {
        Self::from_gguf_inner(gguf, path, false)
    }

    pub fn from_gguf_cpu(gguf: &GgufFile, path: &Path) -> Result<Self, ModelError> {
        Self::from_gguf_inner(gguf, path, true)
    }

    fn from_gguf_inner(
        gguf: &GgufFile,
        path: &Path,
        allow_cpu_formats: bool,
    ) -> Result<Self, ModelError> {
        let arch = gguf
            .architecture()
            .ok_or_else(|| ModelError::InvalidConfig("GGUF missing general.architecture".into()))?;
        let hf = gguf.to_hf_config()?;
        let q0_meta = gguf
            .tensor_meta("blk.0.attn_q.weight")
            .ok_or_else(|| ModelError::MissingTensor("blk.0.attn_q.weight".into()))?;
        let weight_dtype = if allow_cpu_formats {
            if !crate::cpu_backend::is_supported_cpu_weight_format(q0_meta.weight_format) {
                return Err(ModelError::InvalidConfig(format!(
                    "CPU aux Qwen3 unsupported weight format {:?}",
                    q0_meta.weight_format
                )));
            }
            q0_meta.dtype
        } else {
            match q0_meta.dtype {
                DType::F16 | DType::Bf16 => q0_meta.dtype,
                other => {
                    return Err(ModelError::InvalidConfig(format!(
                        "aux Qwen3 requires F16 or BF16 weights, got {other:?}"
                    )));
                }
            }
        };
        if hf.head_dim == 0 || hf.head_dim > 128 || !hf.head_dim.is_multiple_of(2) {
            return Err(ModelError::InvalidConfig(format!(
                "aux Qwen3 unsupported head_dim={} (must be even and in 2..=128)",
                hf.head_dim
            )));
        }
        let qk_norm = gguf.tensor("blk.0.attn_q_norm.weight").is_some()
            && gguf.tensor("blk.0.attn_k_norm.weight").is_some();
        let pooling_type = gguf.meta_u32(&format!("{arch}.pooling_type")).unwrap_or(3);
        if !matches!(pooling_type, 3 | 4) {
            return Err(ModelError::InvalidConfig(format!(
                "aux Qwen3 unsupported pooling_type={pooling_type} (expected 3=LAST or 4=RANK)"
            )));
        }
        let model_id = gguf
            .meta_str("general.name")
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("aux-model")
                    .to_string()
            });
        Ok(Self {
            model_id,
            path: path.to_path_buf(),
            vocab_size: hf.vocab_size,
            hidden_size: hf.hidden_size,
            intermediate_size: hf.intermediate_size,
            num_layers: hf.num_hidden_layers,
            num_q_heads: hf.num_attention_heads,
            num_kv_heads: hf.num_key_value_heads,
            head_dim: hf.head_dim,
            rms_norm_eps: hf.rms_norm_eps as f32,
            rope_theta: hf.rope_theta as f32,
            max_context_len: hf.max_position_embeddings.min(8192),
            weight_dtype,
            qk_norm,
            pooling_type,
            causal: true,
        })
    }

    pub fn q_dim(&self) -> usize {
        self.num_q_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn qkv_dim(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim()
    }

    pub(crate) fn validate_for_role(&self, want_cls_head: bool) -> Result<(), ModelError> {
        if !want_cls_head && self.pooling_type != 3 {
            return Err(ModelError::InvalidConfig(format!(
                "embedder requires LAST pooling_type=3, got {}",
                self.pooling_type
            )));
        }
        if want_cls_head && !matches!(self.pooling_type, 3 | 4) {
            return Err(ModelError::InvalidConfig(format!(
                "reranker requires pooling_type 3 or 4, got {}",
                self.pooling_type
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct LayerBlobLayout {
    pub(crate) qkv_off: usize,
    pub(crate) o_off: usize,
    pub(crate) gate_up_off: usize,
    pub(crate) down_off: usize,
    pub(crate) attn_norm_off: usize,
    pub(crate) ffn_norm_off: usize,
    pub(crate) q_norm_off: Option<usize>,
    pub(crate) k_norm_off: Option<usize>,
    pub(crate) total_bytes: usize,
}

impl LayerBlobLayout {
    pub(crate) fn for_config(cfg: &AuxQwen3Config) -> Self {
        let h = cfg.hidden_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let mut cursor = 0usize;
        let mut reserve = |bytes: usize| -> usize {
            let off = align_up(cursor, TENSOR_ALIGN);
            cursor = off + bytes.max(TENSOR_ALIGN);
            off
        };
        let qkv_off = reserve((qd + 2 * kvd) * h * 2);
        let o_off = reserve(h * qd * 2);
        let gate_up_off = reserve(2 * inter * h * 2);
        let down_off = reserve(h * inter * 2);
        let attn_norm_off = reserve(h * 4);
        let ffn_norm_off = reserve(h * 4);
        let (q_norm_off, k_norm_off) = if cfg.qk_norm {
            (
                Some(reserve(cfg.head_dim * 4)),
                Some(reserve(cfg.head_dim * 4)),
            )
        } else {
            (None, None)
        };
        let total_bytes = align_up(cursor, TENSOR_ALIGN);
        Self {
            qkv_off,
            o_off,
            gate_up_off,
            down_off,
            attn_norm_off,
            ffn_norm_off,
            q_norm_off,
            k_norm_off,
            total_bytes,
        }
    }
}

fn read_tensor_into(
    file: &mut File,
    gguf: &GgufFile,
    name: &str,
    expected_dtype: DType,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    let desc = gguf
        .tensor(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
    if desc.dtype != expected_dtype {
        return Err(ModelError::InvalidConfig(format!(
            "tensor {name} expected dtype {expected_dtype:?}, got {:?}",
            desc.dtype
        )));
    }
    if desc.byte_len as usize != dst.len() {
        return Err(ModelError::ShapeMismatch(format!(
            "tensor {name} byte_len {} != expected {}",
            desc.byte_len,
            dst.len()
        )));
    }
    file.seek(SeekFrom::Start(desc.file_offset))?;
    file.read_exact(dst)?;
    Ok(())
}

fn read_row_as_f32(
    file: &mut File,
    file_offset: u64,
    dtype: DType,
    row_idx: usize,
    cols: usize,
) -> Result<Vec<f32>, ModelError> {
    let elem_bytes = match dtype {
        DType::F32 => 4usize,
        DType::F16 | DType::Bf16 => 2usize,
        other => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported head fallback tensor dtype {other:?}"
            )));
        }
    };
    let row_bytes = cols * elem_bytes;
    let mut raw = vec![0u8; row_bytes];
    file.seek(SeekFrom::Start(file_offset + (row_idx * row_bytes) as u64))?;
    file.read_exact(&mut raw)?;
    let mut out = vec![0.0f32; cols];
    decode_embd_row(&raw, dtype, 0, cols, &mut out);
    Ok(out)
}

fn encode_f32_row_to_half_bytes(row: &[f32], wd: DType, dst: &mut [u8]) {
    match wd {
        DType::F16 => {
            for (i, &v) in row.iter().enumerate() {
                dst[i * 2..(i + 1) * 2].copy_from_slice(&caldera_cpu::f32_to_f16(v).to_le_bytes());
            }
        }
        DType::Bf16 => {
            for (i, &v) in row.iter().enumerate() {
                dst[i * 2..(i + 1) * 2].copy_from_slice(&caldera_cpu::f32_to_bf16(v).to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
}

fn read_norm_f32_into(
    file: &mut File,
    gguf: &GgufFile,
    name: &str,
    expected_elems: usize,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    let desc = gguf
        .tensor(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
    let elems: usize = desc.shape.iter().product();
    if elems != expected_elems || dst.len() != expected_elems * 4 {
        return Err(ModelError::ShapeMismatch(format!(
            "norm {name} elems {elems} != expected {expected_elems}"
        )));
    }
    file.seek(SeekFrom::Start(desc.file_offset))?;
    match desc.dtype {
        DType::F32 => {
            file.read_exact(dst)?;
        }
        DType::F16 => {
            let mut raw = vec![0u8; expected_elems * 2];
            file.read_exact(&mut raw)?;
            for (i, &c) in raw.as_chunks::<2>().0.iter().enumerate() {
                let f = f16_to_f32(u16::from_le_bytes(c));
                dst[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
            }
        }
        DType::Bf16 => {
            let mut raw = vec![0u8; expected_elems * 2];
            file.read_exact(&mut raw)?;
            for (i, &c) in raw.as_chunks::<2>().0.iter().enumerate() {
                let f = bf16_to_f32(u16::from_le_bytes(c));
                dst[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
            }
        }
        other => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported norm dtype {other:?} for {name}"
            )));
        }
    }
    Ok(())
}

pub(crate) struct AuxExecState {
    staging_host: PinnedHostMmap,
    copy_done_ev: [OwnedCuEvent; 2],
    comp_done_ev: [OwnedCuEvent; 2],
}

pub(crate) struct AuxVramWeightCache {
    arena: Option<BrokeredVmmArena>,
    broker: VramBroker,
    owner_id: ArenaOwnerId,
    mapped_bytes: usize,
    layers_ptr: CuDevicePtr,
    out_norm_ptr: CuDevicePtr,
    inv_freq_ptr: CuDevicePtr,
    cls_ptr: CuDevicePtr,
}

impl Drop for AuxVramWeightCache {
    fn drop(&mut self) {
        let _ = self.arena.take();
        self.broker.unregister_owner(self.owner_id);
    }
}

pub(crate) struct AuxQwen3HostWeights {
    pub(crate) rt: Arc<CudaRuntime>,
    pub(crate) gemm: Arc<NvrtcGemmBackend>,
    pub(crate) kernels: AuxQwen3Kernels,
    pub(crate) config: AuxQwen3Config,
    pub(crate) tokenizer: GgufBpeTokenizer,
    pub(crate) layout: LayerBlobLayout,
    pub(crate) token_embd: PinnedHostMmap,
    pub(crate) layers_blob: PinnedHostMmap,
    pub(crate) tail_off: usize,
    pub(crate) out_norm_off: usize,
    pub(crate) inv_freq_off: usize,
    pub(crate) cls_off: Option<usize>,
    pub(crate) tail_bytes: usize,
    pub(crate) resident_blob_bytes: usize,
    pub(crate) pinned_host_bytes: usize,
    pub(crate) exec_state: Mutex<AuxExecState>,
    pub(crate) vram_cache: Mutex<Option<AuxVramWeightCache>>,
    pub(crate) vram_cache_suppressed: std::sync::atomic::AtomicBool,
    pub(crate) layer_h2d_copies: AtomicU64,
}

impl AuxQwen3HostWeights {
    pub(crate) fn load_gguf(
        rt: Arc<CudaRuntime>,
        gemm: Arc<NvrtcGemmBackend>,
        path: &Path,
        want_cls_head: bool,
    ) -> Result<(Self, GgufFile), ModelError> {
        rt.bind_current_thread()?;
        let gguf = GgufFile::open(path)?;
        let config = AuxQwen3Config::from_gguf(&gguf, path)?;
        config.validate_for_role(want_cls_head)?;
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
        let kernels = AuxQwen3Kernels::load(&rt, None)?;
        let layout = LayerBlobLayout::for_config(&config);

        let h = config.hidden_size;
        let qd = config.q_dim();
        let kvd = config.kv_dim();
        let inter = config.intermediate_size;
        let wd = config.weight_dtype;

        let embd_bytes = config.vocab_size * h * 2;
        let layers_bytes = config.num_layers * layout.total_bytes;
        let tail_off = align_up(layers_bytes, TENSOR_ALIGN);
        let out_norm_off = tail_off;
        let out_norm_bytes = h * 4;
        let inv_freq_off = align_up(
            out_norm_off + out_norm_bytes.max(TENSOR_ALIGN),
            TENSOR_ALIGN,
        );
        let rope_half = config.head_dim / 2;
        let inv_freq_bytes = rope_half * 4;
        let mut blob_cursor = align_up(
            inv_freq_off + inv_freq_bytes.max(TENSOR_ALIGN),
            TENSOR_ALIGN,
        );
        let cls_off = if want_cls_head {
            let off = blob_cursor;
            let cls_bytes = 2 * h * 2;
            blob_cursor = align_up(off + cls_bytes.max(TENSOR_ALIGN), TENSOR_ALIGN);
            Some(off)
        } else {
            None
        };
        let resident_blob_bytes = align_up(blob_cursor, TENSOR_ALIGN);
        let tail_bytes = resident_blob_bytes - tail_off;
        let total_pin = embd_bytes + resident_blob_bytes + AUX_STAGING_HOST_BYTES;

        let mut embd_buf = HostMmapBuffer::alloc(embd_bytes.max(4096), total_pin)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        let mut layers_buf = HostMmapBuffer::alloc(
            resident_blob_bytes.max(4096),
            resident_blob_bytes + AUX_STAGING_HOST_BYTES,
        )
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;

        let mut file = File::open(path)?;
        read_tensor_into(
            &mut file,
            &gguf,
            "token_embd.weight",
            wd,
            &mut embd_buf.as_mut_slice()[..embd_bytes],
        )?;

        let q_bytes = qd * h * 2;
        let k_bytes = kvd * h * 2;
        let v_bytes = kvd * h * 2;
        let o_bytes = h * qd * 2;
        let gate_bytes = inter * h * 2;
        let up_bytes = inter * h * 2;
        let down_bytes = h * inter * 2;

        {
            let slice = layers_buf.as_mut_slice();
            for l in 0..config.num_layers {
                let base = l * layout.total_bytes;
                let lb = &mut slice[base..base + layout.total_bytes];
                read_tensor_into(
                    &mut file,
                    &gguf,
                    &format!("blk.{l}.attn_q.weight"),
                    wd,
                    &mut lb[layout.qkv_off..layout.qkv_off + q_bytes],
                )?;
                read_tensor_into(
                    &mut file,
                    &gguf,
                    &format!("blk.{l}.attn_k.weight"),
                    wd,
                    &mut lb[layout.qkv_off + q_bytes..layout.qkv_off + q_bytes + k_bytes],
                )?;
                read_tensor_into(
                    &mut file,
                    &gguf,
                    &format!("blk.{l}.attn_v.weight"),
                    wd,
                    &mut lb[layout.qkv_off + q_bytes + k_bytes
                        ..layout.qkv_off + q_bytes + k_bytes + v_bytes],
                )?;
                read_tensor_into(
                    &mut file,
                    &gguf,
                    &format!("blk.{l}.attn_output.weight"),
                    wd,
                    &mut lb[layout.o_off..layout.o_off + o_bytes],
                )?;
                read_tensor_into(
                    &mut file,
                    &gguf,
                    &format!("blk.{l}.ffn_gate.weight"),
                    wd,
                    &mut lb[layout.gate_up_off..layout.gate_up_off + gate_bytes],
                )?;
                read_tensor_into(
                    &mut file,
                    &gguf,
                    &format!("blk.{l}.ffn_up.weight"),
                    wd,
                    &mut lb[layout.gate_up_off + gate_bytes
                        ..layout.gate_up_off + gate_bytes + up_bytes],
                )?;
                read_tensor_into(
                    &mut file,
                    &gguf,
                    &format!("blk.{l}.ffn_down.weight"),
                    wd,
                    &mut lb[layout.down_off..layout.down_off + down_bytes],
                )?;
                read_norm_f32_into(
                    &mut file,
                    &gguf,
                    &format!("blk.{l}.attn_norm.weight"),
                    h,
                    &mut lb[layout.attn_norm_off..layout.attn_norm_off + h * 4],
                )?;
                read_norm_f32_into(
                    &mut file,
                    &gguf,
                    &format!("blk.{l}.ffn_norm.weight"),
                    h,
                    &mut lb[layout.ffn_norm_off..layout.ffn_norm_off + h * 4],
                )?;
                if let (Some(qno), Some(kno)) = (layout.q_norm_off, layout.k_norm_off) {
                    let hd_bytes = config.head_dim * 4;
                    read_norm_f32_into(
                        &mut file,
                        &gguf,
                        &format!("blk.{l}.attn_q_norm.weight"),
                        config.head_dim,
                        &mut lb[qno..qno + hd_bytes],
                    )?;
                    read_norm_f32_into(
                        &mut file,
                        &gguf,
                        &format!("blk.{l}.attn_k_norm.weight"),
                        config.head_dim,
                        &mut lb[kno..kno + hd_bytes],
                    )?;
                }
            }
        }

        let mut output_norm_bytes = vec![0u8; h * 4];
        read_norm_f32_into(
            &mut file,
            &gguf,
            "output_norm.weight",
            h,
            &mut output_norm_bytes,
        )?;

        let cls_output_raw = if want_cls_head {
            if let Some(desc) = gguf.tensor("cls.output.weight") {
                if desc.dtype != wd {
                    return Err(ModelError::InvalidConfig(format!(
                        "cls.output.weight dtype {:?} != model weight dtype {wd:?}",
                        desc.dtype
                    )));
                }
                let mut raw = vec![0u8; 2 * h * 2];
                read_tensor_into(&mut file, &gguf, "cls.output.weight", wd, &mut raw)?;
                Some(raw)
            } else {
                let yes_id = tokenizer.token_to_id("yes").ok_or_else(|| {
                    ModelError::MissingTensor("cls.output.weight and 'yes' token".into())
                })? as usize;
                let no_id = tokenizer.token_to_id("no").ok_or_else(|| {
                    ModelError::MissingTensor("cls.output.weight and 'no' token".into())
                })? as usize;
                if yes_id >= config.vocab_size || no_id >= config.vocab_size {
                    return Err(ModelError::InvalidConfig(
                        "yes/no token id out of vocab bounds".into(),
                    ));
                }
                let row_bytes = h * 2;
                let mut raw = vec![0u8; 2 * row_bytes];
                if let Some(out_desc) = gguf.tensor("output.weight") {
                    let out_elems: usize = out_desc.shape.iter().product();
                    if out_elems != config.vocab_size * h {
                        return Err(ModelError::ShapeMismatch(format!(
                            "output.weight elems {out_elems} != vocab_size * hidden_size ({})",
                            config.vocab_size * h
                        )));
                    }
                    if out_desc.dtype == wd {
                        file.seek(SeekFrom::Start(
                            out_desc.file_offset + (yes_id * row_bytes) as u64,
                        ))?;
                        file.read_exact(&mut raw[..row_bytes])?;
                        file.seek(SeekFrom::Start(
                            out_desc.file_offset + (no_id * row_bytes) as u64,
                        ))?;
                        file.read_exact(&mut raw[row_bytes..])?;
                    } else {
                        let yes_f32 = read_row_as_f32(
                            &mut file,
                            out_desc.file_offset,
                            out_desc.dtype,
                            yes_id,
                            h,
                        )?;
                        let no_f32 = read_row_as_f32(
                            &mut file,
                            out_desc.file_offset,
                            out_desc.dtype,
                            no_id,
                            h,
                        )?;
                        encode_f32_row_to_half_bytes(&yes_f32, wd, &mut raw[..row_bytes]);
                        encode_f32_row_to_half_bytes(&no_f32, wd, &mut raw[row_bytes..]);
                    }
                } else {
                    let emb = embd_buf.as_slice();
                    raw[..row_bytes]
                        .copy_from_slice(&emb[yes_id * row_bytes..(yes_id + 1) * row_bytes]);
                    raw[row_bytes..]
                        .copy_from_slice(&emb[no_id * row_bytes..(no_id + 1) * row_bytes]);
                }
                Some(raw)
            }
        } else {
            None
        };

        {
            let slice = layers_buf.as_mut_slice();
            slice[out_norm_off..out_norm_off + output_norm_bytes.len()]
                .copy_from_slice(&output_norm_bytes);
            for i in 0..rope_half {
                let freq = (config.rope_theta as f64)
                    .powf(-2.0 * (i as f64) / (config.head_dim as f64))
                    as f32;
                let dst_off = inv_freq_off + i * 4;
                slice[dst_off..dst_off + 4].copy_from_slice(&freq.to_le_bytes());
            }
            if let (Some(co), Some(ref cls_raw)) = (cls_off, cls_output_raw) {
                slice[co..co + cls_raw.len()].copy_from_slice(cls_raw);
            }
        }

        let token_embd = PinnedHostMmap::register_existing(&rt, embd_buf)?;
        let layers_blob = PinnedHostMmap::register_existing(&rt, layers_buf)?;
        let stage_bytes = if h >= 1024 {
            AUX_STAGING_HOST_BYTES
        } else {
            512 << 10
        };
        let staging_host = PinnedHostMmap::alloc_and_register(&rt, stage_bytes, stage_bytes)?;
        let copy_done_ev = [
            OwnedCuEvent::new_blocking(&rt)?,
            OwnedCuEvent::new_blocking(&rt)?,
        ];
        let comp_done_ev = [
            OwnedCuEvent::new_blocking(&rt)?,
            OwnedCuEvent::new_blocking(&rt)?,
        ];
        let pinned_host_bytes = token_embd.len() + layers_blob.len() + staging_host.len();

        let weights = Self {
            rt,
            gemm,
            kernels,
            config,
            tokenizer,
            layout,
            token_embd,
            layers_blob,
            tail_off,
            out_norm_off,
            inv_freq_off,
            cls_off,
            tail_bytes,
            resident_blob_bytes,
            pinned_host_bytes,
            exec_state: Mutex::new(AuxExecState {
                staging_host,
                copy_done_ev,
                comp_done_ev,
            }),
            vram_cache: Mutex::new(None),
            vram_cache_suppressed: std::sync::atomic::AtomicBool::new(false),
            layer_h2d_copies: AtomicU64::new(0),
        };
        Ok((weights, gguf))
    }

    pub(crate) fn evict_vram_cache(&self) -> usize {
        let taken = self
            .vram_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(cache) = taken {
            let freed = cache.mapped_bytes;
            let _ = self.rt.bind_current_thread();
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
            drop(cache);
            freed
        } else {
            0
        }
    }

    pub(crate) fn set_vram_cache_suppressed(&self, suppressed: bool) {
        self.vram_cache_suppressed
            .store(suppressed, Ordering::Release);
    }

    pub(crate) fn is_vram_cached(&self) -> bool {
        self.vram_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub(crate) fn vram_cache_bytes(&self) -> usize {
        self.vram_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |c| c.mapped_bytes)
    }

    pub(crate) fn layer_h2d_copy_count(&self) -> u64 {
        self.layer_h2d_copies.load(Ordering::Acquire)
    }

    fn try_populate_vram_cache(
        &self,
        broker: &VramBroker,
        cache_slot: &mut Option<AuxVramWeightCache>,
    ) {
        if cache_slot.is_some() || self.vram_cache_suppressed.load(Ordering::Acquire) {
            return;
        }
        let needed_bytes = self.resident_blob_bytes;
        let slab_bytes = broker.slab_bytes().max(1);
        let needed_slabs = needed_bytes.div_ceil(slab_bytes).max(1);
        let snap = broker.snapshot();
        let used_slabs = snap
            .total_leased_slabs()
            .saturating_add(snap.transient_slabs);
        let avail_slabs = broker.max_slabs().saturating_sub(used_slabs);
        if needed_slabs.saturating_add(1) > avail_slabs {
            return;
        }
        let Ok((free_driver_bytes, _)) = self.rt.free_vram() else {
            return;
        };
        let min_free = needed_bytes
            .saturating_add(snap.headroom_bytes)
            .saturating_add(AUX_CACHE_EXTRA_HEADROOM_BYTES);
        if free_driver_bytes < min_free {
            return;
        }
        let owner_name = format!("aux-vram-cache:{}", self.config.model_id);
        let owner_id = broker.register_owner(&owner_name);
        let arena_bytes = needed_slabs.saturating_mul(slab_bytes);
        let mut arena = match broker.create_arena(owner_id, arena_bytes) {
            Ok(a) => a,
            Err(_) => {
                broker.unregister_owner(owner_id);
                return;
            }
        };
        if arena.map_range(0, needed_slabs).is_err() {
            drop(arena);
            broker.unregister_owner(owner_id);
            return;
        }
        let base_ptr = arena.base_ptr();
        let copy_res = self
            .rt
            .copy_htod_pinned_async(
                base_ptr,
                &self.layers_blob,
                0,
                needed_bytes,
                self.rt.copy_stream,
            )
            .and_then(|()| self.rt.blocking_sync_copy());
        if copy_res.is_err() {
            let _ = self.rt.blocking_sync_copy();
            drop(arena);
            broker.unregister_owner(owner_id);
            return;
        }
        self.layer_h2d_copies
            .fetch_add(self.config.num_layers as u64, Ordering::Relaxed);
        let mapped_bytes = arena.mapped_bytes();
        *cache_slot = Some(AuxVramWeightCache {
            arena: Some(arena),
            broker: broker.clone(),
            owner_id,
            mapped_bytes,
            layers_ptr: base_ptr,
            out_norm_ptr: base_ptr + self.out_norm_off as u64,
            inv_freq_ptr: base_ptr + self.inv_freq_off as u64,
            cls_ptr: self.cls_off.map(|o| base_ptr + o as u64).unwrap_or(0),
        });
    }

    pub(crate) fn fixed_vram_bytes(&self) -> usize {
        let mut cursor = 0usize;
        cursor = align_up(cursor, TENSOR_ALIGN) + self.layout.total_bytes;
        cursor = align_up(cursor, TENSOR_ALIGN) + self.layout.total_bytes;
        cursor = align_up(cursor, TENSOR_ALIGN) + self.tail_bytes.max(TENSOR_ALIGN);
        align_up(cursor, TENSOR_ALIGN)
    }

    pub(crate) fn slab_bytes_for_batch(
        &self,
        total_tokens: usize,
        num_seqs: usize,
        out_floats_per_seq: usize,
        weights_resident: bool,
    ) -> usize {
        let h = self.config.hidden_size;
        let qd = self.config.q_dim();
        let qkv_d = self.config.qkv_dim();
        let inter = self.config.intermediate_size;
        let mut cursor = if weights_resident {
            0usize
        } else {
            self.fixed_vram_bytes()
        };
        let mut reserve = |bytes: usize| {
            cursor = align_up(cursor, TENSOR_ALIGN) + bytes.max(TENSOR_ALIGN);
        };
        reserve(total_tokens * h * 2);
        reserve(total_tokens * h * 2);
        reserve(total_tokens * h * 2);
        let attn_union = align_up(total_tokens * qkv_d * 2, TENSOR_ALIGN)
            + align_up(total_tokens * qd * 2, TENSOR_ALIGN);
        let mlp_union = align_up(total_tokens * 2 * inter * 2, TENSOR_ALIGN)
            + align_up(total_tokens * inter * 2, TENSOR_ALIGN);
        reserve(attn_union.max(mlp_union));
        reserve((num_seqs + 1) * 4);
        reserve(total_tokens * 4);
        reserve(num_seqs * out_floats_per_seq * 4);
        align_up(cursor, TENSOR_ALIGN)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_microbatch_in_slab(
        &self,
        slab_ptr: CuDevicePtr,
        slab_cap: usize,
        sequences: &[&[u32]],
        is_rerank: bool,
        do_l2_norm: bool,
        resident: Option<&AuxVramWeightCache>,
    ) -> Result<Vec<f32>, ModelError> {
        self.rt.bind_current_thread()?;
        let num_seqs = sequences.len();
        if num_seqs == 0 {
            return Ok(Vec::new());
        }
        if sequences.iter().any(|s| s.is_empty()) {
            return Err(ModelError::InvalidConfig(
                "empty token sequence in aux batch".into(),
            ));
        }
        let raw_total_tokens: usize = sequences.iter().map(|s| s.len()).sum();
        if raw_total_tokens == 0 {
            return Err(ModelError::InvalidConfig(
                "aux batch has total_tokens == 0".into(),
            ));
        }
        let prefix_len = if self.config.causal && num_seqs >= 2 {
            let min_len = sequences.iter().map(|s| s.len()).min().unwrap_or(0);
            let max_prefix = min_len.saturating_sub(1);
            let first = sequences[0];
            let rest = &sequences[1..];
            let mut common = 0usize;
            while common < max_prefix {
                let tok = first[common];
                if !rest.iter().all(|s| s[common] == tok) {
                    break;
                }
                common += 1;
            }
            (common / 16) * 16
        } else {
            0
        };
        let total_tokens: usize = if prefix_len > 0 {
            prefix_len
                + sequences
                    .iter()
                    .map(|s| s.len() - prefix_len)
                    .sum::<usize>()
        } else {
            raw_total_tokens
        };
        let h = self.config.hidden_size;
        let qd = self.config.q_dim();
        let qkv_d = self.config.qkv_dim();
        let inter = self.config.intermediate_size;
        let out_floats = if is_rerank { 1 } else { h };
        let needed =
            self.slab_bytes_for_batch(total_tokens, num_seqs, out_floats, resident.is_some());
        if needed > slab_cap {
            return Err(ModelError::InvalidConfig(format!(
                "aux vram slab {slab_cap} < needed {needed} for {total_tokens} tokens"
            )));
        }

        let mut cursor = 0usize;
        let mut alloc = |bytes: usize| -> CuDevicePtr {
            let off = align_up(cursor, TENSOR_ALIGN);
            cursor = off + bytes.max(TENSOR_ALIGN);
            slab_ptr + off as u64
        };
        let (w_slots, d_tail_opt, d_out_norm, d_inv_freq, d_cls) = if let Some(cache) = resident {
            (
                None,
                None,
                cache.out_norm_ptr,
                cache.inv_freq_ptr,
                cache.cls_ptr,
            )
        } else {
            let ws = [
                alloc(self.layout.total_bytes),
                alloc(self.layout.total_bytes),
            ];
            let d_tail = alloc(self.tail_bytes);
            let d_on = d_tail + (self.out_norm_off - self.tail_off) as u64;
            let d_if = d_tail + (self.inv_freq_off - self.tail_off) as u64;
            let d_c = self
                .cls_off
                .map(|o| d_tail + (o - self.tail_off) as u64)
                .unwrap_or(0);
            (Some(ws), Some(d_tail), d_on, d_if, d_c)
        };
        let d_hidden = alloc(total_tokens * h * 2);
        let d_norm_x = alloc(total_tokens * h * 2);
        let d_proj_out = alloc(total_tokens * h * 2);

        let attn_qkv_bytes = align_up(total_tokens * qkv_d * 2, TENSOR_ALIGN);
        let attn_out_bytes = align_up(total_tokens * qd * 2, TENSOR_ALIGN);
        let mlp_gu_bytes = align_up(total_tokens * 2 * inter * 2, TENSOR_ALIGN);
        let mlp_sw_bytes = align_up(total_tokens * inter * 2, TENSOR_ALIGN);
        let d_union = alloc((attn_qkv_bytes + attn_out_bytes).max(mlp_gu_bytes + mlp_sw_bytes));
        let d_qkv = d_union;
        let d_attn_out = d_union + attn_qkv_bytes as u64;
        let d_gate_up = d_union;
        let d_swiglu = d_union + mlp_gu_bytes as u64;

        let d_seq_offsets = alloc((num_seqs + 1) * 4);
        let d_token_pos = alloc(total_tokens * 4);
        let d_out = alloc(num_seqs * out_floats * 4);

        let mut exec = self.exec_state.lock().unwrap_or_else(|e| e.into_inner());
        let row_bytes = h * 2;
        let embd_in_bytes = total_tokens * row_bytes;
        let seq_bytes = (num_seqs + 1) * 4;
        let pos_bytes = total_tokens * 4;
        let seq_off = align_up(embd_in_bytes, 16);
        let pos_off = align_up(seq_off + seq_bytes, 16);
        let total_stage_bytes = pos_off + pos_bytes;
        let embd_src_bytes = self.token_embd.as_bytes();
        let vocab_size = self.config.vocab_size;

        let run_res = (|| -> Result<Vec<f32>, ModelError> {
            let mut max_seq_len = prefix_len;
            if total_stage_bytes <= exec.staging_host.len() {
                {
                    let dst_bytes = exec.staging_host.as_bytes_mut();
                    let mut t_idx = 0usize;
                    for (pos, &tok) in sequences[0][..prefix_len].iter().enumerate() {
                        let dst_row = &mut dst_bytes[t_idx * row_bytes..(t_idx + 1) * row_bytes];
                        let t = tok as usize;
                        if t < vocab_size {
                            let src_off = t * row_bytes;
                            dst_row.copy_from_slice(&embd_src_bytes[src_off..src_off + row_bytes]);
                        } else {
                            dst_row.fill(0);
                        }
                        let p_dst = pos_off + t_idx * 4;
                        dst_bytes[p_dst..p_dst + 4].copy_from_slice(&(pos as u32).to_le_bytes());
                        t_idx += 1;
                    }
                    let mut cur_off = prefix_len as u32;
                    dst_bytes[seq_off..seq_off + 4].copy_from_slice(&cur_off.to_le_bytes());
                    for (s_idx, seq) in sequences.iter().enumerate() {
                        let suf = &seq[prefix_len..];
                        max_seq_len = max_seq_len.max(suf.len());
                        for (j, &tok) in suf.iter().enumerate() {
                            let pos = prefix_len + j;
                            let dst_row =
                                &mut dst_bytes[t_idx * row_bytes..(t_idx + 1) * row_bytes];
                            let t = tok as usize;
                            if t < vocab_size {
                                let src_off = t * row_bytes;
                                dst_row
                                    .copy_from_slice(&embd_src_bytes[src_off..src_off + row_bytes]);
                            } else {
                                dst_row.fill(0);
                            }
                            let p_dst = pos_off + t_idx * 4;
                            dst_bytes[p_dst..p_dst + 4]
                                .copy_from_slice(&(pos as u32).to_le_bytes());
                            t_idx += 1;
                        }
                        cur_off += suf.len() as u32;
                        let s_dst = seq_off + (s_idx + 1) * 4;
                        dst_bytes[s_dst..s_dst + 4].copy_from_slice(&cur_off.to_le_bytes());
                    }
                }
                self.rt.copy_htod_pinned_async(
                    d_hidden,
                    &exec.staging_host,
                    0,
                    embd_in_bytes,
                    self.rt.compute_stream,
                )?;
                self.rt.copy_htod_pinned_async(
                    d_seq_offsets,
                    &exec.staging_host,
                    seq_off,
                    seq_bytes,
                    self.rt.compute_stream,
                )?;
                self.rt.copy_htod_pinned_async(
                    d_token_pos,
                    &exec.staging_host,
                    pos_off,
                    pos_bytes,
                    self.rt.compute_stream,
                )?;
            } else {
                let mut tmp = vec![0u8; embd_in_bytes];
                let mut seq_offsets = Vec::with_capacity(num_seqs + 1);
                let mut token_pos = Vec::with_capacity(total_tokens);
                let mut t_idx = 0usize;
                for (pos, &tok) in sequences[0][..prefix_len].iter().enumerate() {
                    let t = tok as usize;
                    if t < vocab_size {
                        let src_off = t * row_bytes;
                        tmp[t_idx * row_bytes..(t_idx + 1) * row_bytes]
                            .copy_from_slice(&embd_src_bytes[src_off..src_off + row_bytes]);
                    }
                    token_pos.push(pos as u32);
                    t_idx += 1;
                }
                let mut cur_off = prefix_len as u32;
                seq_offsets.push(cur_off);
                for seq in sequences {
                    let suf = &seq[prefix_len..];
                    max_seq_len = max_seq_len.max(suf.len());
                    for (j, &tok) in suf.iter().enumerate() {
                        let pos = prefix_len + j;
                        let t = tok as usize;
                        if t < vocab_size {
                            let src_off = t * row_bytes;
                            tmp[t_idx * row_bytes..(t_idx + 1) * row_bytes]
                                .copy_from_slice(&embd_src_bytes[src_off..src_off + row_bytes]);
                        }
                        token_pos.push(pos as u32);
                        t_idx += 1;
                    }
                    cur_off += suf.len() as u32;
                    seq_offsets.push(cur_off);
                }
                self.rt.copy_htod_sync(d_hidden, &tmp)?;
                let meta_pos_off = align_up(seq_bytes, 16);
                let meta_total = meta_pos_off + pos_bytes;
                if meta_total <= exec.staging_host.len() {
                    {
                        let dst_bytes = exec.staging_host.as_bytes_mut();
                        for (i, &v) in seq_offsets.iter().enumerate() {
                            dst_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                        }
                        for (i, &v) in token_pos.iter().enumerate() {
                            let p = meta_pos_off + i * 4;
                            dst_bytes[p..p + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    self.rt.copy_htod_pinned_async(
                        d_seq_offsets,
                        &exec.staging_host,
                        0,
                        seq_bytes,
                        self.rt.compute_stream,
                    )?;
                    self.rt.copy_htod_pinned_async(
                        d_token_pos,
                        &exec.staging_host,
                        meta_pos_off,
                        pos_bytes,
                        self.rt.compute_stream,
                    )?;
                } else {
                    self.rt.copy_htod_sync(d_seq_offsets, &seq_offsets)?;
                    self.rt.copy_htod_sync(d_token_pos, &token_pos)?;
                }
            }

            if let Some(d_tail) = d_tail_opt {
                self.rt.copy_htod_pinned_async(
                    d_tail,
                    &self.layers_blob,
                    self.tail_off,
                    self.tail_bytes,
                    self.rt.compute_stream,
                )?;
            }

            let layer_bytes = self.layout.total_bytes;
            let num_layers = self.config.num_layers;
            let dtype = self.config.weight_dtype;
            let eps = self.config.rms_norm_eps;
            let scale = 1.0f32 / (self.config.head_dim as f32).sqrt();

            if let Some(w_slots) = w_slots
                && num_layers > 0
            {
                self.rt.copy_htod_pinned_async(
                    w_slots[0],
                    &self.layers_blob,
                    0,
                    layer_bytes,
                    self.rt.copy_stream,
                )?;
                exec.copy_done_ev[0].record(self.rt.copy_stream)?;
                self.layer_h2d_copies.fetch_add(1, Ordering::Relaxed);
            }

            for l in 0..num_layers {
                let wb = if let Some(cache) = resident {
                    cache.layers_ptr + (l * layer_bytes) as u64
                } else {
                    let w_slots = w_slots.expect("streaming mode allocates w_slots");
                    let cur = l & 1;
                    let next = cur ^ 1;
                    exec.copy_done_ev[cur].stream_wait(self.rt.compute_stream)?;

                    if l + 1 < num_layers {
                        if l >= 1 {
                            exec.comp_done_ev[next].stream_wait(self.rt.copy_stream)?;
                        }
                        self.rt.copy_htod_pinned_async(
                            w_slots[next],
                            &self.layers_blob,
                            (l + 1) * layer_bytes,
                            layer_bytes,
                            self.rt.copy_stream,
                        )?;
                        exec.copy_done_ev[next].record(self.rt.copy_stream)?;
                        self.layer_h2d_copies.fetch_add(1, Ordering::Relaxed);
                    }
                    w_slots[cur]
                };

                let w_qkv = wb + self.layout.qkv_off as u64;
                let w_o = wb + self.layout.o_off as u64;
                let w_gu = wb + self.layout.gate_up_off as u64;
                let w_down = wb + self.layout.down_off as u64;
                let w_an = wb + self.layout.attn_norm_off as u64;
                let w_fn = wb + self.layout.ffn_norm_off as u64;
                let w_qn = self.layout.q_norm_off.map(|o| wb + o as u64).unwrap_or(0);
                let w_kn = self.layout.k_norm_off.map(|o| wb + o as u64).unwrap_or(0);

                let (res_in, res_out) = if l == 0 {
                    (0u64, 0u64)
                } else {
                    (d_proj_out, d_hidden)
                };
                self.kernels.rmsnorm(
                    self.rt.compute_stream,
                    dtype,
                    d_hidden,
                    w_an,
                    d_norm_x,
                    res_in,
                    res_out,
                    total_tokens as u32,
                    h as u32,
                    eps,
                )?;

                self.gemm.matmul_nt(
                    self.rt.compute_stream,
                    GemmOp {
                        m: total_tokens,
                        n: qkv_d,
                        k: h,
                        a: d_norm_x,
                        b: w_qkv,
                        c: d_qkv,
                        dtype,
                    },
                )?;

                self.kernels.qknorm_rope(
                    self.rt.compute_stream,
                    dtype,
                    d_qkv,
                    w_qn,
                    w_kn,
                    d_inv_freq,
                    d_token_pos,
                    total_tokens as u32,
                    self.config.num_q_heads as u32,
                    self.config.num_kv_heads as u32,
                    self.config.head_dim as u32,
                    qkv_d as u32,
                    eps,
                )?;

                self.kernels.flash_attn(
                    self.rt.compute_stream,
                    dtype,
                    d_qkv,
                    d_attn_out,
                    d_seq_offsets,
                    num_seqs as u32,
                    max_seq_len as u32,
                    self.config.num_q_heads as u32,
                    self.config.num_kv_heads as u32,
                    self.config.head_dim as u32,
                    qkv_d as u32,
                    scale,
                    self.config.causal,
                    prefix_len as u32,
                )?;

                self.gemm.matmul_nt(
                    self.rt.compute_stream,
                    GemmOp {
                        m: total_tokens,
                        n: h,
                        k: qd,
                        a: d_attn_out,
                        b: w_o,
                        c: d_proj_out,
                        dtype,
                    },
                )?;

                self.kernels.rmsnorm(
                    self.rt.compute_stream,
                    dtype,
                    d_hidden,
                    w_fn,
                    d_norm_x,
                    d_proj_out,
                    d_hidden,
                    total_tokens as u32,
                    h as u32,
                    eps,
                )?;

                self.gemm.matmul_nt(
                    self.rt.compute_stream,
                    GemmOp {
                        m: total_tokens,
                        n: 2 * inter,
                        k: h,
                        a: d_norm_x,
                        b: w_gu,
                        c: d_gate_up,
                        dtype,
                    },
                )?;

                self.kernels.swiglu(
                    self.rt.compute_stream,
                    dtype,
                    d_gate_up,
                    d_swiglu,
                    total_tokens as u32,
                    inter as u32,
                )?;

                self.gemm.matmul_nt(
                    self.rt.compute_stream,
                    GemmOp {
                        m: total_tokens,
                        n: h,
                        k: inter,
                        a: d_swiglu,
                        b: w_down,
                        c: d_proj_out,
                        dtype,
                    },
                )?;

                if w_slots.is_some() {
                    let cur = l & 1;
                    exec.comp_done_ev[cur].record(self.rt.compute_stream)?;
                }
            }

            let final_res = if num_layers > 0 { d_proj_out } else { 0 };
            if is_rerank {
                self.kernels.last_token_rerank(
                    self.rt.compute_stream,
                    dtype,
                    d_hidden,
                    final_res,
                    d_out_norm,
                    d_cls,
                    d_seq_offsets,
                    d_out,
                    num_seqs as u32,
                    h as u32,
                    eps,
                )?;
            } else {
                self.kernels.last_token_l2norm(
                    self.rt.compute_stream,
                    dtype,
                    d_hidden,
                    final_res,
                    d_out_norm,
                    d_seq_offsets,
                    d_out,
                    num_seqs as u32,
                    h as u32,
                    eps,
                    do_l2_norm,
                )?;
            }

            let mut out_host = vec![0.0f32; num_seqs * out_floats];
            self.rt.copy_dtoh_sync(&mut out_host, d_out)?;
            if w_slots.is_some() {
                self.rt.blocking_sync_copy()?;
            }
            Ok(out_host)
        })();
        if run_res.is_err() {
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
        }
        drop(exec);
        run_res
    }

    fn max_tokens_for_slab_budget(
        &self,
        total_tokens: usize,
        num_seqs: usize,
        out_floats: usize,
        weights_resident: bool,
        budget_bytes: usize,
        max_single: usize,
    ) -> usize {
        let hi_max = total_tokens.clamp(1, MAX_AUX_MICROBATCH_TOKENS);
        if self.slab_bytes_for_batch(hi_max, num_seqs.min(hi_max), out_floats, weights_resident)
            <= budget_bytes
        {
            return hi_max.max(max_single);
        }
        let mut lo = 64usize.min(hi_max);
        let mut hi = hi_max;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if self.slab_bytes_for_batch(mid, num_seqs.min(mid), out_floats, weights_resident)
                <= budget_bytes
            {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo.max(max_single)
    }

    pub(crate) fn run_batched_standalone(
        &self,
        sequences: &[Vec<u32>],
        is_rerank: bool,
        do_l2_norm: bool,
    ) -> Result<(Vec<f32>, f64, f64, usize), ModelError> {
        if sequences.is_empty() {
            return Ok((Vec::new(), 0.0, 0.0, 0));
        }
        if sequences.iter().any(|s| s.is_empty()) {
            return Err(ModelError::InvalidConfig(
                "empty token sequence in aux standalone batch".into(),
            ));
        }
        let max_ctx = self.config.max_context_len.max(1);
        let clamped: Vec<&[u32]> = sequences
            .iter()
            .map(|s| &s[..s.len().min(max_ctx)])
            .collect();
        let total_tokens: usize = clamped.iter().map(|s| s.len()).sum();
        if total_tokens == 0 {
            return Err(ModelError::InvalidConfig(
                "aux standalone batch has total_tokens == 0".into(),
            ));
        }
        let out_floats = if is_rerank {
            1
        } else {
            self.config.hidden_size
        };

        self.rt.bind_current_thread()?;
        let (free_vram, _) = self.rt.free_vram()?;
        let usable_vram = if free_vram > (64 << 20) {
            free_vram - (64 << 20)
        } else {
            free_vram / 2
        };
        let max_single = clamped.iter().map(|s| s.len()).max().unwrap_or(1);
        let token_cap = self.max_tokens_for_slab_budget(
            total_tokens,
            clamped.len(),
            out_floats,
            false,
            usable_vram,
            max_single,
        );

        let chunks = partition_microbatches(&clamped, token_cap);
        let peak_tokens = chunks
            .iter()
            .map(|c| c.iter().map(|s| s.len()).sum::<usize>())
            .max()
            .unwrap_or(1);
        let peak_seqs = chunks.iter().map(|c| c.len()).max().unwrap_or(1);
        let slab_bytes = self.slab_bytes_for_batch(peak_tokens, peak_seqs, out_floats, false);

        let t_borrow = Instant::now();
        let slab = GpuBuffer::alloc(&self.rt, slab_bytes)?;
        let borrow_ms = t_borrow.elapsed().as_secs_f64() * 1000.0;

        let t_comp = Instant::now();
        let mut all_out = Vec::with_capacity(sequences.len() * out_floats);
        let res = (|| -> Result<(), ModelError> {
            for chunk in &chunks {
                let part = self.run_microbatch_in_slab(
                    slab.dev_ptr(),
                    slab_bytes,
                    chunk,
                    is_rerank,
                    do_l2_norm,
                    None,
                )?;
                all_out.extend_from_slice(&part);
            }
            Ok(())
        })();
        let comp_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
        if res.is_err() {
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
        }
        drop(slab);
        res?;
        Ok((all_out, borrow_ms, comp_ms, slab_bytes))
    }

    pub(crate) fn run_batched_with_broker(
        &self,
        broker: &VramBroker,
        sequences: &[Vec<u32>],
        is_rerank: bool,
        do_l2_norm: bool,
    ) -> Result<(Vec<f32>, f64, f64, usize), ModelError> {
        if sequences.is_empty() {
            return Ok((Vec::new(), 0.0, 0.0, 0));
        }
        if sequences.iter().any(|s| s.is_empty()) {
            return Err(ModelError::InvalidConfig(
                "empty token sequence in aux broker batch".into(),
            ));
        }
        let max_ctx = self.config.max_context_len.max(1);
        let clamped: Vec<&[u32]> = sequences
            .iter()
            .map(|s| &s[..s.len().min(max_ctx)])
            .collect();
        let total_tokens: usize = clamped.iter().map(|s| s.len()).sum();
        if total_tokens == 0 {
            return Err(ModelError::InvalidConfig(
                "aux broker batch has total_tokens == 0".into(),
            ));
        }
        let out_floats = if is_rerank {
            1
        } else {
            self.config.hidden_size
        };

        let slab_bytes = broker.slab_bytes().max(1);
        let max_single = clamped.iter().map(|s| s.len()).max().unwrap_or(1);

        let t_borrow = Instant::now();
        self.rt.bind_current_thread()?;
        let mut cache_guard = self.vram_cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache_guard.is_none() {
            self.try_populate_vram_cache(broker, &mut cache_guard);
        }

        let plan_chunks = |weights_resident: bool| -> (Vec<Vec<&[u32]>>, usize) {
            let token_cap = self.max_tokens_for_slab_budget(
                total_tokens,
                clamped.len(),
                out_floats,
                weights_resident,
                slab_bytes,
                max_single,
            );
            let chunks = partition_microbatches(&clamped, token_cap);
            let peak_tokens = chunks
                .iter()
                .map(|c| c.iter().map(|s| s.len()).sum::<usize>())
                .max()
                .unwrap_or(1);
            let peak_seqs = chunks.iter().map(|c| c.len()).max().unwrap_or(1);
            let needed_bytes =
                self.slab_bytes_for_batch(peak_tokens, peak_seqs, out_floats, weights_resident);
            let n_slabs = needed_bytes.div_ceil(slab_bytes).max(1);
            (chunks, n_slabs)
        };

        let (mut chunks, mut n_slabs) = plan_chunks(cache_guard.is_some());
        let pre_free = broker.snapshot().free_physical_slabs;
        let lease = match broker.borrow_transient(n_slabs) {
            Ok(l) => l,
            Err(CudaError::OutOfArena) if cache_guard.is_some() => {
                let _ = cache_guard.take();
                let post_evict_free = broker.snapshot().free_physical_slabs;
                if post_evict_free > pre_free {
                    let _ = broker.reclaim_free_slabs(post_evict_free - pre_free);
                }
                let (next_chunks, next_slabs) = plan_chunks(false);
                chunks = next_chunks;
                n_slabs = next_slabs;
                match broker.borrow_transient(n_slabs) {
                    Ok(l) => l,
                    Err(CudaError::OutOfArena) => {
                        drop(cache_guard);
                        return self.run_batched_standalone(sequences, is_rerank, do_l2_norm);
                    }
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            }
            Err(CudaError::OutOfArena) => {
                drop(cache_guard);
                return self.run_batched_standalone(sequences, is_rerank, do_l2_norm);
            }
            Err(e) => return Err(ModelError::Cuda(e)),
        };
        let borrow_ms = t_borrow.elapsed().as_secs_f64() * 1000.0;

        let leased_bytes = lease.byte_len();
        let t_comp = Instant::now();
        let mut all_out = Vec::with_capacity(sequences.len() * out_floats);
        let res = (|| -> Result<(), ModelError> {
            for chunk in &chunks {
                let part = self.run_microbatch_in_slab(
                    lease.dev_ptr(),
                    leased_bytes,
                    chunk,
                    is_rerank,
                    do_l2_norm,
                    cache_guard.as_ref(),
                )?;
                all_out.extend_from_slice(&part);
            }
            Ok(())
        })();
        let comp_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
        if res.is_err() {
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
        }
        drop(lease);
        drop(cache_guard);
        let post_free = broker.snapshot().free_physical_slabs;
        if post_free > pre_free {
            let _ = broker.reclaim_free_slabs(post_free - pre_free);
        }
        res?;
        Ok((all_out, borrow_ms, comp_ms, leased_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_batched_with_arena(
        &self,
        sequences: &[Vec<u32>],
        is_rerank: bool,
        do_l2_norm: bool,
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        max_shrink_sbs: usize,
        allow_relend: bool,
        slot_weights: &[u32],
    ) -> Result<(Vec<f32>, f64, f64, usize, bool), ModelError> {
        if sequences.is_empty() {
            return Ok((Vec::new(), 0.0, 0.0, 0, false));
        }
        if sequences.iter().any(|s| s.is_empty()) {
            return Err(ModelError::InvalidConfig(
                "empty token sequence in aux arena batch".into(),
            ));
        }
        let max_ctx = self.config.max_context_len.max(1);
        let clamped: Vec<&[u32]> = sequences
            .iter()
            .map(|s| &s[..s.len().min(max_ctx)])
            .collect();
        let total_tokens: usize = clamped.iter().map(|s| s.len()).sum();
        if total_tokens == 0 {
            return Err(ModelError::InvalidConfig(
                "aux arena batch has total_tokens == 0".into(),
            ));
        }
        let out_floats = if is_rerank {
            1
        } else {
            self.config.hidden_size
        };

        let avail_sbs = arena.free_blocks() + max_shrink_sbs.min(arena.expert_hi);
        let max_avail_bytes = avail_sbs * SUPERBLOCK_BYTES;
        let max_single = clamped.iter().map(|s| s.len()).max().unwrap_or(1);
        let token_cap = self.max_tokens_for_slab_budget(
            total_tokens,
            clamped.len(),
            out_floats,
            false,
            max_avail_bytes,
            max_single,
        );

        let chunks = partition_microbatches(&clamped, token_cap);
        let peak_tokens = chunks
            .iter()
            .map(|c| c.iter().map(|s| s.len()).sum::<usize>())
            .max()
            .unwrap_or(1);
        let peak_seqs = chunks.iter().map(|c| c.len()).max().unwrap_or(1);
        let needed_bytes = self.slab_bytes_for_batch(peak_tokens, peak_seqs, out_floats, false);
        let needed_sbs = needed_bytes.div_ceil(SUPERBLOCK_BYTES).max(1);

        let t_borrow = Instant::now();
        self.rt.bind_current_thread()?;
        let lease_opt: Option<VramShortLease> = borrow_arena_short_lease(
            arena,
            expert_cache,
            needed_sbs,
            max_shrink_sbs > 0,
            max_shrink_sbs,
        )?;
        let borrow_ms = t_borrow.elapsed().as_secs_f64() * 1000.0;

        let Some(lease) = lease_opt else {
            let (out, b_ms, c_ms, bytes) =
                self.run_batched_standalone(sequences, is_rerank, do_l2_norm)?;
            return Ok((out, borrow_ms + b_ms, c_ms, bytes, false));
        };

        let leased_bytes = lease.block_count * SUPERBLOCK_BYTES;
        let t_comp = Instant::now();
        let mut all_out = Vec::with_capacity(sequences.len() * out_floats);
        let res = (|| -> Result<(), ModelError> {
            for chunk in &chunks {
                let part = self.run_microbatch_in_slab(
                    lease.base_ptr,
                    leased_bytes,
                    chunk,
                    is_rerank,
                    do_l2_norm,
                    None,
                )?;
                all_out.extend_from_slice(&part);
            }
            Ok(())
        })();
        let comp_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
        if res.is_err() {
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
        }
        let shrunk = lease.shrunk_experts;
        release_arena_short_lease(arena, lease);
        if shrunk && allow_relend && !slot_weights.is_empty() {
            let _ = lend_free_sbs_to_experts(arena, expert_cache, 0, true, slot_weights);
        }
        res?;
        Ok((all_out, borrow_ms, comp_ms, leased_bytes, shrunk))
    }
}

fn partition_microbatches<'a>(seqs: &[&'a [u32]], token_cap: usize) -> Vec<Vec<&'a [u32]>> {
    let mut chunks: Vec<Vec<&'a [u32]>> = Vec::new();
    let mut cur: Vec<&'a [u32]> = Vec::new();
    let mut cur_tokens = 0usize;
    for &s in seqs {
        if !cur.is_empty() && cur_tokens + s.len() > token_cap {
            chunks.push(cur);
            cur = Vec::new();
            cur_tokens = 0;
        }
        cur.push(s);
        cur_tokens += s.len();
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

#[derive(Debug, Clone)]
pub struct EmbedBatchResult {
    pub embeddings: Vec<Vec<f32>>,
    pub total_tokens: usize,
    pub borrow_ms: f64,
    pub h2d_compute_ms: f64,
    pub total_ms: f64,
    pub borrowed_bytes: usize,
}

pub struct EmbedderModel {
    pub(crate) backbone: AuxQwen3HostWeights,
}

impl EmbedderModel {
    pub fn open(
        rt: impl CudaRuntimeRef,
        gemm: impl NvrtcGemmRef,
        gguf_path: impl AsRef<Path>,
    ) -> Result<Self, ModelError> {
        let (model, _) = Self::open_with_role(rt, gemm, gguf_path.as_ref(), false)?;
        Ok(model)
    }

    pub(crate) fn open_with_role(
        rt: impl CudaRuntimeRef,
        gemm: impl NvrtcGemmRef,
        gguf_path: &Path,
        want_cls_head: bool,
    ) -> Result<(Self, GgufFile), ModelError> {
        let rt = rt.into_runtime_arc();
        let gemm = gemm.into_gemm_arc();
        let (backbone, gguf) = AuxQwen3HostWeights::load_gguf(rt, gemm, gguf_path, want_cls_head)?;
        Ok((Self { backbone }, gguf))
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.backbone.rt
    }

    pub fn gemm(&self) -> &Arc<NvrtcGemmBackend> {
        &self.backbone.gemm
    }

    pub fn config(&self) -> &AuxQwen3Config {
        &self.backbone.config
    }

    pub fn tokenizer(&self) -> &GgufBpeTokenizer {
        &self.backbone.tokenizer
    }

    pub fn pinned_host_bytes(&self) -> usize {
        self.backbone.pinned_host_bytes
    }

    pub fn evict_vram_cache(&self) -> usize {
        self.backbone.evict_vram_cache()
    }

    pub fn set_vram_cache_suppressed(&self, suppressed: bool) {
        self.backbone.set_vram_cache_suppressed(suppressed);
    }

    pub fn is_vram_cached(&self) -> bool {
        self.backbone.is_vram_cached()
    }

    pub fn vram_cache_bytes(&self) -> usize {
        self.backbone.vram_cache_bytes()
    }

    pub fn layer_h2d_copy_count(&self) -> u64 {
        self.backbone.layer_h2d_copy_count()
    }

    pub fn verify_zero_local_spills(&self) -> Result<Vec<(&'static str, i32)>, CudaError> {
        self.backbone.kernels.verify_zero_local_spills()
    }

    pub fn tokenize_texts(&self, texts: &[&str]) -> Result<Vec<Vec<u32>>, ModelError> {
        let max_ctx = self.backbone.config.max_context_len.max(1);
        let pool = caldera_cpu::CpuComputePool::global();
        if texts.len() >= 4 && pool.num_threads() > 1 {
            let results = pool.parallel_map(texts.len(), |i| {
                self.backbone
                    .tokenizer
                    .tokenize_for_embed(texts[i], max_ctx)
            });
            let mut seqs = Vec::with_capacity(results.len());
            for r in results {
                seqs.push(r?);
            }
            return Ok(seqs);
        }
        let mut seqs = Vec::with_capacity(texts.len());
        for &text in texts {
            let ids = self.backbone.tokenizer.tokenize_for_embed(text, max_ctx)?;
            seqs.push(ids);
        }
        Ok(seqs)
    }

    pub fn embed_token_batches(
        &self,
        sequences: &[Vec<u32>],
        normalize: bool,
    ) -> Result<EmbedBatchResult, ModelError> {
        let t0 = Instant::now();
        let total_tokens: usize = sequences.iter().map(Vec::len).sum();
        let (flat, borrow_ms, h2d_compute_ms, borrowed_bytes) = self
            .backbone
            .run_batched_standalone(sequences, false, normalize)?;
        let h = self.backbone.config.hidden_size;
        let embeddings = flat.chunks_exact(h).map(|c| c.to_vec()).collect();
        Ok(EmbedBatchResult {
            embeddings,
            total_tokens,
            borrow_ms,
            h2d_compute_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            borrowed_bytes,
        })
    }

    pub fn embed_texts(&self, texts: &[&str]) -> Result<EmbedBatchResult, ModelError> {
        let seqs = self.tokenize_texts(texts)?;
        self.embed_token_batches(&seqs, true)
    }

    pub fn embed_token_batches_with_broker(
        &self,
        broker: &VramBroker,
        sequences: &[Vec<u32>],
        normalize: bool,
    ) -> Result<EmbedBatchResult, ModelError> {
        let t0 = Instant::now();
        let total_tokens: usize = sequences.iter().map(Vec::len).sum();
        let (flat, borrow_ms, h2d_compute_ms, borrowed_bytes) = self
            .backbone
            .run_batched_with_broker(broker, sequences, false, normalize)?;
        let h = self.backbone.config.hidden_size;
        let embeddings = flat.chunks_exact(h).map(|c| c.to_vec()).collect();
        Ok(EmbedBatchResult {
            embeddings,
            total_tokens,
            borrow_ms,
            h2d_compute_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            borrowed_bytes,
        })
    }

    pub fn embed_texts_with_broker(
        &self,
        broker: &VramBroker,
        texts: &[&str],
    ) -> Result<EmbedBatchResult, ModelError> {
        let seqs = self.tokenize_texts(texts)?;
        self.embed_token_batches_with_broker(broker, &seqs, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_token_batches_with_arena(
        &self,
        sequences: &[Vec<u32>],
        normalize: bool,
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        max_shrink_sbs: usize,
        allow_relend: bool,
        slot_weights: &[u32],
    ) -> Result<EmbedBatchResult, ModelError> {
        let t0 = Instant::now();
        let total_tokens: usize = sequences.iter().map(Vec::len).sum();
        let (flat, borrow_ms, h2d_compute_ms, borrowed_bytes, _) =
            self.backbone.run_batched_with_arena(
                sequences,
                false,
                normalize,
                arena,
                expert_cache,
                max_shrink_sbs,
                allow_relend,
                slot_weights,
            )?;
        let h = self.backbone.config.hidden_size;
        let embeddings = flat.chunks_exact(h).map(|c| c.to_vec()).collect();
        Ok(EmbedBatchResult {
            embeddings,
            total_tokens,
            borrow_ms,
            h2d_compute_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            borrowed_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_texts_with_arena(
        &self,
        texts: &[&str],
        arena: &mut TwoSidedSuperblockArena,
        expert_cache: &mut ExpertCacheBank,
        max_shrink_sbs: usize,
        allow_relend: bool,
        slot_weights: &[u32],
    ) -> Result<EmbedBatchResult, ModelError> {
        let seqs = self.tokenize_texts(texts)?;
        self.embed_token_batches_with_arena(
            &seqs,
            true,
            arena,
            expert_cache,
            max_shrink_sbs,
            allow_relend,
            slot_weights,
        )
    }
}

fn read_gguf_tensor_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, ModelError> {
    let desc = gguf
        .tensor(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
    let raw = gguf.read_tensor_bytes(name)?;
    match desc.dtype {
        DType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        DType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
            .collect()),
        DType::Bf16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect()),
        other => Err(ModelError::InvalidConfig(format!(
            "CPU aux ref unsupported dtype {other:?} for {name}"
        ))),
    }
}

fn matvec_f32_parallel(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    if rows * cols < 65_536 {
        for (r, slot) in out.iter_mut().enumerate().take(rows) {
            let row = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += row[c] * x[c];
            }
            *slot = acc;
        }
        return;
    }
    let threads = thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4)
        .min(rows);
    let chunk_rows = rows.div_ceil(threads);
    thread::scope(|s| {
        for (ti, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let r_start = ti * chunk_rows;
            let w_slice = &w[r_start * cols..(r_start + out_chunk.len()) * cols];
            s.spawn(move || {
                for (r, slot) in out_chunk.iter_mut().enumerate() {
                    let row = &w_slice[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += row[c] * x[c];
                    }
                    *slot = acc;
                }
            });
        }
    });
}

fn rmsnorm_f32_cpu(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0f32 / (sq / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] * inv) * w[i];
    }
}

fn rope_neox_f32_cpu(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_theta: f64,
) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = rope_theta.powf(-2.0 * (i as f64) / (head_dim as f64));
            let angle = (pos as f64) * freq;
            let c = angle.cos() as f32;
            let s = angle.sin() as f32;
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + i + half] = x0 * s + x1 * c;
        }
    }
}

struct CpuAuxLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

pub(crate) struct CpuAuxQwen3Ref {
    pub(crate) config: AuxQwen3Config,
    pub(crate) tokenizer: GgufBpeTokenizer,
    token_embd_raw: Vec<u8>,
    token_embd_dtype: DType,
    output_norm: Vec<f32>,
    pub(crate) cls_output: Option<Vec<f32>>,
    layers: Vec<CpuAuxLayer>,
}

impl CpuAuxQwen3Ref {
    pub(crate) fn open(path: &Path, want_cls_head: bool) -> Result<(Self, GgufFile), ModelError> {
        let gguf = GgufFile::open(path)?;
        let config = AuxQwen3Config::from_gguf(&gguf, path)?;
        config.validate_for_role(want_cls_head)?;
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
        let emb_desc = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;
        let token_embd_dtype = emb_desc.dtype;
        let token_embd_raw = gguf.read_tensor_bytes("token_embd.weight")?;
        let output_norm = read_gguf_tensor_f32(&gguf, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            layers.push(CpuAuxLayer {
                attn_norm: read_gguf_tensor_f32(&gguf, &format!("blk.{l}.attn_norm.weight"))?,
                ffn_norm: read_gguf_tensor_f32(&gguf, &format!("blk.{l}.ffn_norm.weight"))?,
                q_norm: if config.qk_norm {
                    Some(read_gguf_tensor_f32(
                        &gguf,
                        &format!("blk.{l}.attn_q_norm.weight"),
                    )?)
                } else {
                    None
                },
                k_norm: if config.qk_norm {
                    Some(read_gguf_tensor_f32(
                        &gguf,
                        &format!("blk.{l}.attn_k_norm.weight"),
                    )?)
                } else {
                    None
                },
                q_proj: read_gguf_tensor_f32(&gguf, &format!("blk.{l}.attn_q.weight"))?,
                k_proj: read_gguf_tensor_f32(&gguf, &format!("blk.{l}.attn_k.weight"))?,
                v_proj: read_gguf_tensor_f32(&gguf, &format!("blk.{l}.attn_v.weight"))?,
                o_proj: read_gguf_tensor_f32(&gguf, &format!("blk.{l}.attn_output.weight"))?,
                gate_proj: read_gguf_tensor_f32(&gguf, &format!("blk.{l}.ffn_gate.weight"))?,
                up_proj: read_gguf_tensor_f32(&gguf, &format!("blk.{l}.ffn_up.weight"))?,
                down_proj: read_gguf_tensor_f32(&gguf, &format!("blk.{l}.ffn_down.weight"))?,
            });
        }

        let cls_output = if want_cls_head {
            if gguf.tensor("cls.output.weight").is_some() {
                Some(read_gguf_tensor_f32(&gguf, "cls.output.weight")?)
            } else {
                let yes_id = tokenizer.token_to_id("yes").ok_or_else(|| {
                    ModelError::MissingTensor("cls.output.weight and 'yes' token".into())
                })? as usize;
                let no_id = tokenizer.token_to_id("no").ok_or_else(|| {
                    ModelError::MissingTensor("cls.output.weight and 'no' token".into())
                })? as usize;
                if yes_id >= config.vocab_size || no_id >= config.vocab_size {
                    return Err(ModelError::InvalidConfig(
                        "yes/no token id out of vocab bounds".into(),
                    ));
                }
                let mut cls = vec![0.0f32; 2 * config.hidden_size];
                if let Some(out_desc) = gguf.tensor("output.weight") {
                    let mut f = File::open(path)?;
                    let yes_f32 = read_row_as_f32(
                        &mut f,
                        out_desc.file_offset,
                        out_desc.dtype,
                        yes_id,
                        config.hidden_size,
                    )?;
                    let no_f32 = read_row_as_f32(
                        &mut f,
                        out_desc.file_offset,
                        out_desc.dtype,
                        no_id,
                        config.hidden_size,
                    )?;
                    cls[..config.hidden_size].copy_from_slice(&yes_f32);
                    cls[config.hidden_size..].copy_from_slice(&no_f32);
                } else {
                    decode_embd_row(
                        &token_embd_raw,
                        token_embd_dtype,
                        yes_id,
                        config.hidden_size,
                        &mut cls[..config.hidden_size],
                    );
                    decode_embd_row(
                        &token_embd_raw,
                        token_embd_dtype,
                        no_id,
                        config.hidden_size,
                        &mut cls[config.hidden_size..],
                    );
                }
                Some(cls)
            }
        } else {
            None
        };

        Ok((
            Self {
                config,
                tokenizer,
                token_embd_raw,
                token_embd_dtype,
                output_norm,
                cls_output,
                layers,
            },
            gguf,
        ))
    }

    pub(crate) fn forward_last_hidden_normed(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.config.hidden_size;
        if tokens.is_empty() {
            return vec![0.0f32; h];
        }
        let qd = self.config.q_dim();
        let kvd = self.config.kv_dim();
        let inter = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps;
        let hd = self.config.head_dim;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let gqa = self.config.num_q_heads / self.config.num_kv_heads;
        let rope_theta = self.config.rope_theta as f64;
        let seq_len = tokens.len();

        let mut hidden = vec![vec![0.0f32; h]; seq_len];
        for (t, &tok) in tokens.iter().enumerate() {
            if (tok as usize) < self.config.vocab_size {
                decode_embd_row(
                    &self.token_embd_raw,
                    self.token_embd_dtype,
                    tok as usize,
                    h,
                    &mut hidden[t],
                );
            }
        }

        let mut norm_x = vec![0.0f32; h];
        let mut qs = vec![vec![0.0f32; qd]; seq_len];
        let mut ks = vec![vec![0.0f32; kvd]; seq_len];
        let mut vs = vec![vec![0.0f32; kvd]; seq_len];
        let mut attn_out = vec![0.0f32; qd];
        let mut attn_proj = vec![0.0f32; h];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let mut mlp_out = vec![0.0f32; h];
        let mut tmp_hd = vec![0.0f32; hd];

        for layer in &self.layers {
            for t in 0..seq_len {
                rmsnorm_f32_cpu(&hidden[t], &layer.attn_norm, eps, &mut norm_x);
                matvec_f32_parallel(&layer.q_proj, &norm_x, &mut qs[t], qd, h);
                matvec_f32_parallel(&layer.k_proj, &norm_x, &mut ks[t], kvd, h);
                matvec_f32_parallel(&layer.v_proj, &norm_x, &mut vs[t], kvd, h);
                if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                    for head in 0..self.config.num_q_heads {
                        let s = head * hd;
                        rmsnorm_f32_cpu(&qs[t][s..s + hd], qn, eps, &mut tmp_hd);
                        qs[t][s..s + hd].copy_from_slice(&tmp_hd);
                    }
                    for head in 0..self.config.num_kv_heads {
                        let s = head * hd;
                        rmsnorm_f32_cpu(&ks[t][s..s + hd], kn, eps, &mut tmp_hd);
                        ks[t][s..s + hd].copy_from_slice(&tmp_hd);
                    }
                }
                rope_neox_f32_cpu(&mut qs[t], self.config.num_q_heads, hd, t, rope_theta);
                rope_neox_f32_cpu(&mut ks[t], self.config.num_kv_heads, hd, t, rope_theta);
            }

            for t in 0..seq_len {
                let kv_end = if self.config.causal { t + 1 } else { seq_len };
                for qh in 0..self.config.num_q_heads {
                    let kvh = qh / gqa;
                    let q_sl = &qs[t][qh * hd..(qh + 1) * hd];
                    let mut scores = Vec::with_capacity(kv_end);
                    let mut max_s = f32::NEG_INFINITY;
                    for k_row in ks.iter().take(kv_end) {
                        let k_sl = &k_row[kvh * hd..(kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_sl[d] * k_sl[d];
                        }
                        let s = dot * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores.push(s);
                    }
                    let mut sum_p = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_p += *s;
                    }
                    let out_sl = &mut attn_out[qh * hd..(qh + 1) * hd];
                    out_sl.fill(0.0);
                    for (kv_t, &p) in scores.iter().enumerate() {
                        let w = p / sum_p;
                        let v_sl = &vs[kv_t][kvh * hd..(kvh + 1) * hd];
                        for d in 0..hd {
                            out_sl[d] += w * v_sl[d];
                        }
                    }
                }
                matvec_f32_parallel(&layer.o_proj, &attn_out, &mut attn_proj, h, qd);
                for i in 0..h {
                    hidden[t][i] += attn_proj[i];
                }
                rmsnorm_f32_cpu(&hidden[t], &layer.ffn_norm, eps, &mut norm_x);
                matvec_f32_parallel(&layer.gate_proj, &norm_x, &mut gate, inter, h);
                matvec_f32_parallel(&layer.up_proj, &norm_x, &mut up, inter, h);
                for i in 0..inter {
                    let g = gate[i];
                    gate[i] = (g / (1.0f32 + (-g).exp())) * up[i];
                }
                matvec_f32_parallel(&layer.down_proj, &gate, &mut mlp_out, h, inter);
                for i in 0..h {
                    hidden[t][i] += mlp_out[i];
                }
            }
        }

        let mut normed = vec![0.0f32; h];
        rmsnorm_f32_cpu(&hidden[seq_len - 1], &self.output_norm, eps, &mut normed);
        normed
    }
}

fn decode_embd_row(raw: &[u8], dtype: DType, row: usize, cols: usize, out: &mut [f32]) {
    match dtype {
        DType::F16 => {
            let base = row * cols * 2;
            for c in 0..cols {
                let u = u16::from_le_bytes([raw[base + c * 2], raw[base + c * 2 + 1]]);
                out[c] = f16_to_f32(u);
            }
        }
        DType::Bf16 => {
            let base = row * cols * 2;
            for c in 0..cols {
                let u = u16::from_le_bytes([raw[base + c * 2], raw[base + c * 2 + 1]]);
                out[c] = bf16_to_f32(u);
            }
        }
        DType::F32 => {
            let base = row * cols * 4;
            for c in 0..cols {
                out[c] = f32::from_le_bytes([
                    raw[base + c * 4],
                    raw[base + c * 4 + 1],
                    raw[base + c * 4 + 2],
                    raw[base + c * 4 + 3],
                ]);
            }
        }
        _ => out.fill(0.0),
    }
}

pub fn l2_normalize_f32(v: &mut [f32]) {
    let mut sq = 0.0f64;
    for &x in v.iter() {
        sq += (x as f64) * (x as f64);
    }
    if sq > 0.0 {
        let inv = (1.0f64 / sq.sqrt()) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

pub struct CpuEmbedderRef {
    inner: CpuAuxQwen3Ref,
}

impl CpuEmbedderRef {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let (inner, _) = CpuAuxQwen3Ref::open(path.as_ref(), false)?;
        Ok(Self { inner })
    }

    pub fn tokenizer(&self) -> &GgufBpeTokenizer {
        &self.inner.tokenizer
    }

    pub fn embed_tokens(&self, tokens: &[u32], normalize: bool) -> Vec<f32> {
        let mut v = self.inner.forward_last_hidden_normed(tokens);
        if normalize {
            l2_normalize_f32(&mut v);
        }
        v
    }

    pub fn embed_texts(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        let max_ctx = self.inner.config.max_context_len.max(1);
        texts
            .iter()
            .map(|t| {
                let ids = self
                    .inner
                    .tokenizer
                    .tokenize_for_embed(t, max_ctx)
                    .unwrap_or_else(|_| {
                        let mut fallback = self.inner.tokenizer.encode(t, false);
                        if fallback.len() > max_ctx {
                            fallback.truncate(max_ctx);
                        }
                        fallback
                    });
                self.embed_tokens(&ids, true)
            })
            .collect()
    }
}
