pub mod cpu_ref;
pub mod decode;
pub mod dflash2;
pub mod loader;
pub mod prefill;
pub(crate) mod tree_kernels;
pub mod vision;

pub use cpu_ref::{
    CpuMuseGlimmerRef, MuseGlimmerConfig, MuseGlimmerDFlashConfig, MuseGlimmerDraftOutput,
    MuseGlimmerForwardOutput, MuseGlimmerVisionConfig, NvFp4MatCpu, SyntheticMuseGlimmerDFlash,
    SyntheticMuseGlimmerDFlashLayer, SyntheticMuseGlimmerLayer, SyntheticMuseGlimmerWeights,
    bf16_linear_f32, bf16_round_f32, e4m3_to_f32_cpu, f32_to_bf16_bits_rn,
    make_synthetic_muse_glimmer, make_synthetic_nvfp4_mat, nvfp4_dequant_row_f32, nvfp4_linear_f32,
    write_synthetic_muse_glimmer_basalt,
};
pub use decode::DecodeSegmentResult;
pub use loader::{MuseGlimmerLoadOptions, MuseGlimmerModel, MuseGlimmerPhaseProfile};
pub use prefill::{PrefillOutput, find_glimmer_patch_runs};

use crate::ModelError;
use crate::common::check_cu;
use caldera_cuda::{
    CuDevicePtr, CuEvent, CuFunction, CuModule, CuStream, CudaError, CudaRuntime, KernelLibrary,
    NvFp4DecodeGemvParams, NvFp4Epilogue, NvrtcApi, PdlLaunchConfig,
};
use caldera_hal::DType;
use std::ffi::{CString, c_int, c_void};
use std::path::Path;

pub const GLIMMER_MAX_BATCH: usize = 2;
pub const GLIMMER_MAX_VERIFY_ROWS: usize = 32;
pub const GLIMMER_PREFILL_CHUNK: usize = 512;
pub const GLIMMER_DEFAULT_NEAR_KV_CELLS: usize = 131_072;
pub const GLIMMER_DEFAULT_FARKV_CHUNK_CELLS: usize = 32_768;
pub const GLIMMER_ABL4_SLOT_BYTES: usize = 8 << 20;
pub const GLIMMER_LOGPROB_CHUNK: usize = 1024;
pub const GLIMMER_MAX_LOGPROB_CHUNKS: usize = 256;
pub const GLIMMER_DFLASH_TOP_K_CAP: usize = 16;

pub(crate) const CU_FUNC_ATTR_SHARED_BYTES: c_int = 1;
pub(crate) const CU_FUNC_ATTR_LOCAL_BYTES: c_int = 3;
pub(crate) const CU_FUNC_ATTR_NUM_REGS: c_int = 4;

const GLIMMER_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;
#define NEG_INF (-__uint_as_float(0x7f800000u))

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

__device__ __forceinline__ float e4m3_to_f32(u8 b) {
    u16 pair = (u16)b;
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return f16_to_f32((u16)(h2 & 0xffffu));
}

__device__ __forceinline__ void e2m1x2_to_f32x2(u8 cb, float& lo, float& hi) {
    u16 c = (u16)cb;
    u32 h2;
    asm("{ .reg .b8 t, pad; mov.b16 {t, pad}, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(h2) : "h"(c));
    lo = f16_to_f32((u16)(h2 & 0xffffu));
    hi = f16_to_f32((u16)(h2 >> 16));
}

__device__ __forceinline__ u64 nvfp4_scale_off(u32 row, u32 k64, u32 n_k64) {
    return (((u64)(row >> 7) * (u64)n_k64 + (u64)k64) << 9)
         + (u64)((row & 31u) << 4)
         + (u64)(((row >> 5) & 3u) << 2);
}

__device__ __forceinline__ float gl_powf_pos(float base, float exp_val) {
    u32 bits = __float_as_uint(base);
    i32 kx = ((i32)(bits - 0x3f3504f3u)) >> 23;
    float mx = __uint_as_float((u32)((i32)bits - (kx << 23)));
    double md = (double)mx;
    double u = (md - 1.0) / (md + 1.0);
    double u2 = u * u;
    double ln_base = (double)kx * 0.6931471805599453
        + 2.0 * u * (1.0 + u2 * (0.3333333333333333 + u2 * (0.2 + u2 * (0.14285714285714285 + u2 * 0.1111111111111111))));
    double y_ln = ln_base * (double)exp_val;
    double kd;
    asm("cvt.rni.f64.f64 %0, %1;" : "=d"(kd) : "d"(y_ln * 1.4426950408889634));
    double z = y_ln - kd * 0.6931471805599453;
    float zf = (float)z;
    float p = 1.0f + zf * (1.0f + zf * (0.5f + zf * (0.16666667f + zf * (0.041666668f + zf * (0.008333334f + zf * 0.0013888889f)))));
    i64 ki;
    asm("cvt.rzi.s64.f64 %0, %1;" : "=l"(ki) : "d"(kd));
    if (ki < -126) return 0.0f;
    if (ki > 127) ki = 127;
    return p * __uint_as_float(((u32)(ki + 127)) << 23);
}

__device__ __forceinline__ void gl_sincos_f64(double a, float& sn, float& cs) {
    double qd;
    asm("cvt.rni.f64.f64 %0, %1;" : "=d"(qd) : "d"(a * 0.6366197723675814));
    i64 qi;
    asm("cvt.rzi.s64.f64 %0, %1;" : "=l"(qi) : "d"(qd));
    i32 quad = (i32)qi & 3;
    double rd = (a - qd * 1.5707963267948966) - qd * 6.123233995736766e-17;
    float r = (float)rd;
    float r2 = r * r;
    float s_r = fmaf(fmaf(fmaf(-1.95152959e-4f, r2, 8.33216087e-3f), r2, -1.66666546e-1f), r2 * r, r);
    float c_r = fmaf(fmaf(fmaf(2.44331571e-5f, r2, -1.38873163e-3f), r2, 4.16666457e-2f), r2 * r2, fmaf(-0.5f, r2, 1.0f));
    float s0 = (quad & 1) ? c_r : s_r;
    float c0 = (quad & 1) ? s_r : c_r;
    sn = (quad & 2) ? -s0 : s0;
    cs = ((quad + 1) & 2) ? -c0 : c0;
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
    float tot = 0.0f;
#pragma unroll
    for (u32 w = 0u; w < 8u; ++w) tot += red[w];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ void block_best_256(float& bv, u32& bi, float* sv, u32* si) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    if (lane == 0u) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? sv[lane] : NEG_INF;
        u32 wi = (lane < 8u) ? si[lane] : 0xffffffffu;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0u) {
            sv[0] = wv;
            si[0] = wi;
        }
    }
    __syncthreads();
    bv = sv[0];
    bi = si[0];
    __syncthreads();
}

__device__ __forceinline__ void gl_pdl_wait(u32 enable_pdl) {
    if (enable_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
}

__device__ __forceinline__ void gl_pdl_launch_dependents(u32 enable_pdl) {
    if (enable_pdl) {
        asm volatile("griddepcontrol.launch_dependents;" :::);
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_embed_lookup(
    const u8* __restrict__ embed_planes,
    float embed_scale,
    const u32* __restrict__ token_ids,
    const u8* __restrict__ skip_mask,
    float* __restrict__ out_x,
    u32 rows,
    u32 vocab_rows,
    u32 hidden_size,
    float rms_eps
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    __shared__ float red[8];
    u32 r = blockIdx.x;
    if (r >= rows) return;
    if (skip_mask && skip_mask[r] != 0u) return;

    u32 tok = token_ids[r];
    if (tok >= vocab_rows) tok = 0u;
    u32 half_k = hidden_size >> 1;
    u32 n_k64 = hidden_size >> 6;
    const u8* codes = embed_planes + (u64)tok * (u64)half_k;
    const u8* sc_base = embed_planes + (u64)vocab_rows * (u64)half_k;

    float sq = 0.0f;
    for (u32 j = threadIdx.x; j < half_k; j += 256u) {
        float lo, hi;
        e2m1x2_to_f32x2(codes[j], lo, hi);
        u32 g16 = j >> 3;
        float s = e4m3_to_f32(sc_base[nvfp4_scale_off(tok, g16 >> 2, n_k64) + (u64)(g16 & 3u)]) * embed_scale;
        float v0 = lo * s;
        float v1 = hi * s;
        sq = fmaf(v0, v0, fmaf(v1, v1, sq));
        out_x[(u64)r * (u64)hidden_size + (u64)(j << 1)] = v0;
        out_x[(u64)r * (u64)hidden_size + (u64)(j << 1) + 1ull] = v1;
    }
    float inv = rsqrtf(block_sum_256(sq, red) / (float)hidden_size + rms_eps);
    for (u32 c = threadIdx.x; c < hidden_size; c += 256u) {
        out_x[(u64)r * (u64)hidden_size + (u64)c] *= inv;
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_rms_norm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    void* __restrict__ out,
    u16* __restrict__ out_bf16_aux,
    u32 rows,
    u32 hidden_size,
    float eps,
    u32 out_bf16
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    __shared__ float red[8];
    u32 r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (u64)r * (u64)hidden_size;
    float sq = 0.0f;
    for (u32 c = threadIdx.x; c < hidden_size; c += 256u) {
        float v = xr[c];
        sq = fmaf(v, v, sq);
    }
    float inv = rsqrtf(block_sum_256(sq, red) / (float)hidden_size + eps);
    if (out_bf16) {
        u16* yr = (u16*)out + (u64)r * (u64)hidden_size;
        for (u32 c = threadIdx.x; c < hidden_size; c += 256u) {
            float wv = w ? w[c] : 1.0f;
            yr[c] = f32_to_bf16(xr[c] * inv * wv);
        }
    } else {
        float* yr = (float*)out + (u64)r * (u64)hidden_size;
        u16* ya = out_bf16_aux ? (out_bf16_aux + (u64)r * (u64)hidden_size) : nullptr;
        for (u32 c = threadIdx.x; c < hidden_size; c += 256u) {
            float wv = w ? w[c] : 1.0f;
            float val = xr[c] * inv * wv;
            yr[c] = val;
            if (ya) {
                ya[c] = f32_to_bf16(val);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_post_norm_add_next(
    float* __restrict__ x,
    const float* __restrict__ sub,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    void* __restrict__ next_out,
    u32 rows,
    u32 hidden_size,
    float post_eps,
    float next_eps,
    u32 next_bf16
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    __shared__ float red[8];
    u32 r = blockIdx.x;
    if (r >= rows) return;
    float* xr = x + (u64)r * (u64)hidden_size;
    const float* sr = sub + (u64)r * (u64)hidden_size;

    float sq_sub = 0.0f;
    for (u32 c = threadIdx.x; c < hidden_size; c += 256u) {
        float v = sr[c];
        sq_sub = fmaf(v, v, sq_sub);
    }
    float inv_post = rsqrtf(block_sum_256(sq_sub, red) / (float)hidden_size + post_eps);

    float sq_x = 0.0f;
    for (u32 c = threadIdx.x; c < hidden_size; c += 256u) {
        float xv = xr[c] + sr[c] * inv_post * post_w[c];
        xr[c] = xv;
        sq_x = fmaf(xv, xv, sq_x);
    }

    if (next_w && next_out) {
        float inv_next = rsqrtf(block_sum_256(sq_x, red) / (float)hidden_size + next_eps);
        if (next_bf16) {
            u16* nr = (u16*)next_out + (u64)r * (u64)hidden_size;
            for (u32 c = threadIdx.x; c < hidden_size; c += 256u) {
                nr[c] = f32_to_bf16(xr[c] * inv_next * next_w[c]);
            }
        } else {
            float* nr = (float*)next_out + (u64)r * (u64)hidden_size;
            for (u32 c = threadIdx.x; c < hidden_size; c += 256u) {
                nr[c] = xr[c] * inv_next * next_w[c];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_qk_prep(
    const float* __restrict__ qgkv,
    const u32* __restrict__ positions,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    u32 rows,
    u32 n_head,
    u32 n_kv,
    u32 qg_stride,
    u32 rotary_dim,
    float rms_eps,
    float rope_theta
) {
    __shared__ float s_sn[64];
    __shared__ float s_cs[64];
    __shared__ float s_xs[8][128];

    u32 r = blockIdx.x;
    if (r >= rows) {
        gl_pdl_wait(1u);
        gl_pdl_launch_dependents(1u);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 half = rotary_dim >> 1;

    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    if (tid < half && tid < 64u) {
        u32 pos = positions[r];
        float freq = gl_powf_pos(rope_theta, -2.0f * (float)tid / (float)rotary_dim);
        float sn, cs;
        gl_sincos_f64((double)pos * (double)freq, sn, cs);
        s_sn[tid] = sn;
        s_cs[tid] = cs;
    }
    __syncthreads();

    u32 qd = n_head * 128u;
    u32 kd = n_kv * 128u;
    u32 total_h = n_head + n_kv;
    const float* src_row = qgkv + (u64)r * (u64)qg_stride;

    for (u32 j = warp; j < total_h; j += 8u) {
        bool is_q = (j < n_head);
        u32 h = is_q ? j : (j - n_head);
        const float* h_src = is_q ? (src_row + h * 128u) : (src_row + 2u * qd + h * 128u);
        if (!is_q) {
            const float4* v_src4 = (const float4*)(src_row + 2u * qd + kd + h * 128u);
            float4* v_dst4 = (float4*)(v_out + (u64)r * (u64)kd + (u64)h * 128ull);
            v_dst4[lane] = v_src4[lane];
        }
        float v0 = h_src[lane];
        float v1 = h_src[32u + lane];
        float v2 = h_src[64u + lane];
        float v3 = h_src[96u + lane];

        float s0 = v0 * v0;
        float s1 = v1 * v1;
        float s2 = v2 * v2;
        float s3 = v3 * v3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
            s2 += __shfl_xor_sync(0xffffffffu, s2, o);
            s3 += __shfl_xor_sync(0xffffffffu, s3, o);
        }
        float tot = ((s0 + s1) + s2) + s3;
        float inv = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);

        s_xs[warp][lane] = v0 * inv;
        s_xs[warp][32u + lane] = v1 * inv;
        s_xs[warp][64u + lane] = v2 * inv;
        s_xs[warp][96u + lane] = v3 * inv;
        __syncwarp();

        float* dst_h = is_q
            ? (q_out + (u64)r * (u64)qd + (u64)h * 128ull)
            : (k_out + (u64)r * (u64)kd + (u64)h * 128ull);
#pragma unroll
        for (u32 q_i = 0u; q_i < 4u; ++q_i) {
            u32 d = q_i * 32u + lane;
            float y = s_xs[warp][d];
            if (d < rotary_dim) {
                if (d < half) {
                    y = y * s_cs[d] - s_xs[warp][d + half] * s_sn[d];
                } else {
                    u32 i = d - half;
                    y = y * s_cs[i] + s_xs[warp][i] * s_sn[i];
                }
            }
            dst_h[d] = y;
        }
        __syncwarp();
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    u64 count
) {
    u64 idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (idx < count) {
        float g = gate[idx];
        out[idx] = (g / (1.0f + expf(-g))) * up[idx];
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    u64 count
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    u64 idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (idx < count) {
        dst[idx] += src[idx];
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_f32_to_bf16(
    const float* __restrict__ src,
    u16* __restrict__ dst,
    u64 count
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    u64 idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (idx < count) {
        dst[idx] = f32_to_bf16(src[idx]);
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_softcap_rows(
    const float* __restrict__ hraw,
    float* __restrict__ logits,
    u32 rows,
    u32 vocab_size,
    u32 ld_hraw,
    float mult,
    float softcap
) {
    u32 v = blockIdx.x * 256u + threadIdx.x;
    u32 r = blockIdx.y;
    if (r < rows && v < vocab_size) {
        float raw = hraw[(u64)r * (u64)ld_hraw + (u64)v] * mult;
        logits[(u64)r * (u64)vocab_size + (u64)v] =
            (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_greedy_chunk(
    const float* __restrict__ hraw,
    const u32* __restrict__ banned,
    u32 banned_meta,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    u32* __restrict__ part_id,
    u32 rows,
    u32 vocab_size,
    u32 ld_hraw,
    u32 num_chunks,
    float mult,
    float softcap
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    __shared__ float sv[8];
    __shared__ u32 si[8];
    __shared__ float sred[8];

    u32 c = blockIdx.x;
    u32 r = blockIdx.y;
    if (r >= rows || c >= num_chunks) return;

    u32 nb0 = banned_meta & 0xffu;
    u32 nb1 = (banned_meta >> 8) & 0xffu;
    u32 seg0_rows = banned_meta >> 16;
    const u32* row_banned = (r < seg0_rows) ? banned : (banned + 16u);
    u32 num_banned = (r < seg0_rows) ? nb0 : nb1;

    u32 base = c * 1024u;
    u32 tid = threadIdx.x;
    const float* row = hraw + (u64)r * (u64)ld_hraw;

    auto read_logit = [&](u32 idx) -> float {
        if (idx >= vocab_size) return NEG_INF;
        for (u32 b = 0u; b < num_banned; ++b) {
            if (row_banned[b] == idx) return NEG_INF;
        }
        float raw = row[idx] * mult;
        return (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
    };

    u32 i0 = base + tid;
    u32 i1 = base + tid + 256u;
    u32 i2 = base + tid + 512u;
    u32 i3 = base + tid + 768u;
    float v0 = read_logit(i0);
    float v1 = read_logit(i1);
    float v2 = read_logit(i2);
    float v3 = read_logit(i3);

    float bv = v0;
    u32 bi = (i0 < vocab_size) ? i0 : 0xffffffffu;
    if (i1 < vocab_size && (v1 > bv || (v1 == bv && i1 < bi))) { bv = v1; bi = i1; }
    if (i2 < vocab_size && (v2 > bv || (v2 == bv && i2 < bi))) { bv = v2; bi = i2; }
    if (i3 < vocab_size && (v3 > bv || (v3 == bv && i3 < bi))) { bv = v3; bi = i3; }

    block_best_256(bv, bi, sv, si);
    float mx = bv;
    float es = 0.0f;
    if (mx > NEG_INF) {
        if (v0 > NEG_INF) es += expf(v0 - mx);
        if (v1 > NEG_INF) es += expf(v1 - mx);
        if (v2 > NEG_INF) es += expf(v2 - mx);
        if (v3 > NEG_INF) es += expf(v3 - mx);
    }
    float tot = block_sum_256(es, sred);
    if (tid == 0u) {
        u64 out_i = (u64)r * (u64)num_chunks + (u64)c;
        part_max[out_i] = mx;
        part_sum[out_i] = tot;
        part_id[out_i] = bi;
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_greedy_merge(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const u32* __restrict__ part_id,
    u32* __restrict__ out_ids,
    float* __restrict__ out_pmax,
    u32 rows,
    u32 num_chunks
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    __shared__ float sv[8];
    __shared__ u32 si[8];
    __shared__ float sred[8];

    u32 r = blockIdx.x;
    if (r >= rows) return;
    u32 tid = threadIdx.x;
    const float* pm = part_max + (u64)r * (u64)num_chunks;
    const float* ps = part_sum + (u64)r * (u64)num_chunks;
    const u32* pi = part_id + (u64)r * (u64)num_chunks;

    float bv = NEG_INF;
    u32 bi = 0xffffffffu;
    for (u32 c = tid; c < num_chunks; c += 256u) {
        float cv = pm[c];
        u32 ci = pi[c];
        if (ci != 0xffffffffu && (cv > bv || (cv == bv && ci < bi))) {
            bv = cv;
            bi = ci;
        }
    }
    block_best_256(bv, bi, sv, si);
    float mx = bv;
    float es = 0.0f;
    if (mx > NEG_INF) {
        for (u32 c = tid; c < num_chunks; c += 256u) {
            float cv = pm[c];
            if (cv > NEG_INF) {
                es += ps[c] * expf(cv - mx);
            }
        }
    }
    float tot = block_sum_256(es, sred);
    if (tid == 0u) {
        out_ids[r] = (bi == 0xffffffffu) ? 0u : bi;
        out_pmax[r] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_dflash_top16_chunk(
    const float* __restrict__ hraw,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    u32* __restrict__ part_ids,
    float* __restrict__ part_vals,
    u32 rows,
    u32 vocab_size,
    u32 ld_hraw,
    u32 num_chunks,
    u32 top_k
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    __shared__ float sv[8];
    __shared__ u32 si[8];
    __shared__ float sred[8];

    u32 c = blockIdx.x;
    u32 r = blockIdx.y;
    if (r >= rows || c >= num_chunks) return;

    u32 base = c * 1024u;
    u32 tid = threadIdx.x;
    const float* row = hraw + (u64)r * (u64)ld_hraw;

    float rv[4];
    float local_mx = NEG_INF;
#pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {
        u32 loc = tid + k * 256u;
        u32 gid = base + loc;
        float v = (gid < vocab_size) ? row[gid] : NEG_INF;
        rv[k] = v;
        local_mx = fmaxf(local_mx, v);
    }
    u32 dummy_i = tid;
    block_best_256(local_mx, dummy_i, sv, si);
    float mx = local_mx;

    float es = 0.0f;
    if (mx > NEG_INF) {
#pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            if (rv[k] > NEG_INF) es += expf(rv[k] - mx);
        }
    }
    float tot = block_sum_256(es, sred);
    u64 c_idx = (u64)r * (u64)num_chunks + (u64)c;
    if (tid == 0u) {
        part_max[c_idx] = mx;
        part_sum[c_idx] = tot;
    }

    u32 eff_k = (top_k > 16u) ? 16u : top_k;
    for (u32 j = 0u; j < eff_k; ++j) {
        float bv = NEG_INF;
        u32 bloc = 0xffffffffu;
#pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            u32 loc = tid + k * 256u;
            float v = rv[k];
            if (v > NEG_INF && (v > bv || (v == bv && loc < bloc))) {
                bv = v;
                bloc = loc;
            }
        }
        block_best_256(bv, bloc, sv, si);
        if (tid == 0u) {
            if (bloc < 1024u && (base + bloc) < vocab_size) {
                part_ids[c_idx * 16ull + (u64)j] = base + bloc;
                part_vals[c_idx * 16ull + (u64)j] = bv;
            } else {
                part_ids[c_idx * 16ull + (u64)j] = 0xffffffffu;
                part_vals[c_idx * 16ull + (u64)j] = NEG_INF;
            }
        }
#pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            if (tid + k * 256u == bloc) {
                rv[k] = NEG_INF;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_dflash_top16_merge(
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    const u32* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    u32* __restrict__ out_ids,
    float* __restrict__ out_lps,
    u32 rows,
    u32 num_chunks,
    u32 top_k
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    __shared__ u32 s_cur[256];
    __shared__ float sv[8];
    __shared__ u32 si[8];
    __shared__ float sred[8];

    u32 r = blockIdx.x;
    if (r >= rows) return;
    u32 tid = threadIdx.x;
    s_cur[tid] = 0u;

    const float* pm = part_max + (u64)r * (u64)num_chunks;
    const float* ps = part_sum + (u64)r * (u64)num_chunks;
    float bv = NEG_INF;
    for (u32 c = tid; c < num_chunks; c += 256u) {
        bv = fmaxf(bv, pm[c]);
    }
    u32 dummy = tid;
    block_best_256(bv, dummy, sv, si);
    float mx = bv;
    float es = 0.0f;
    if (mx > NEG_INF) {
        for (u32 c = tid; c < num_chunks; c += 256u) {
            if (pm[c] > NEG_INF) {
                es += ps[c] * expf(pm[c] - mx);
            }
        }
    }
    float tot = block_sum_256(es, sred);
    float lse = (mx > NEG_INF && tot > 0.0f) ? (mx + logf(tot)) : 0.0f;

    u32 eff_k = (top_k > 16u) ? 16u : top_k;
    for (u32 j = 0u; j < eff_k; ++j) {
        float cv = NEG_INF;
        u32 cid = 0xffffffffu;
        if (tid < num_chunks) {
            u32 cur = s_cur[tid];
            if (cur < eff_k) {
                u64 idx = ((u64)r * (u64)num_chunks + (u64)tid) * 16ull + (u64)cur;
                cid = part_ids[idx];
                cv = part_vals[idx];
            }
        }
        float win_v = cv;
        u32 win_id = cid;
        block_best_256(win_v, win_id, sv, si);
        if (tid == 0u) {
            out_ids[(u64)r * 16ull + (u64)j] = win_id;
            out_lps[(u64)r * 16ull + (u64)j] = (win_id != 0xffffffffu) ? (win_v - lse) : NEG_INF;
            if (win_id != 0xffffffffu) {
                u32 win_chunk = win_id >> 10;
                if (win_chunk < 256u) {
                    s_cur[win_chunk] += 1u;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(64) void glimmer_dflash_selector_walk(
    const u32* __restrict__ top_ids,
    const float* __restrict__ top_lps,
    const float* __restrict__ sel_h,
    const u16* __restrict__ pred,
    const u16* __restrict__ succ,
    const u32* __restrict__ anchor_tokens,
    const u32* __restrict__ pos0_dev,
    u32* __restrict__ out_draft_ids,
    float* __restrict__ out_draft_confs,
    u32* __restrict__ out_verify_tokens,
    u32* __restrict__ out_verify_positions,
    u32 num_segments,
    u32 rows_per_seg,
    u32 depth,
    u32 top_k,
    u32 rank,
    u32 vocab_size
) {
    gl_pdl_wait(1u);
    gl_pdl_launch_dependents(1u);
    __shared__ float s_scores[16];
    __shared__ u32 s_prev;

    u32 seg = blockIdx.x;
    if (seg >= num_segments) return;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 eff_k = (top_k > 16u) ? 16u : top_k;
    u32 eff_depth = (depth > rows_per_seg) ? rows_per_seg : depth;

    if (tid == 0u) {
        u32 anc = anchor_tokens[seg];
        s_prev = anc;
        if (out_verify_tokens) {
            out_verify_tokens[(u64)seg * (u64)(eff_depth + 1u)] = anc;
        }
        if (out_verify_positions && pos0_dev) {
            u32 p0 = pos0_dev[seg];
            for (u32 t = 0u; t <= eff_depth; ++t) {
                out_verify_positions[(u64)seg * (u64)(eff_depth + 1u) + (u64)t] = p0 + t;
            }
        }
    }
    __syncthreads();

    for (u32 p = 0u; p < eff_depth; ++p) {
        u32 row = seg * rows_per_seg + p;
        u32 prev = s_prev;
        for (u32 k = warp; k < eff_k; k += 2u) {
            u32 cand = top_ids[(u64)row * 16ull + (u64)k];
            float dot = 0.0f;
            if (cand < vocab_size && prev < vocab_size) {
                const u16* pr = pred + (u64)prev * (u64)rank;
                const u16* sr = succ + (u64)cand * (u64)rank;
                const float* hr = sel_h + (u64)row * (u64)rank;
                for (u32 i = lane; i < rank; i += 32u) {
                    float ph = __fmul_rn(bf16_to_f32(pr[i]), hr[i]);
                    dot = __fmaf_rn(ph, bf16_to_f32(sr[i]), dot);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, o);
                }
            }
            if (lane == 0u) {
                float lp = top_lps[(u64)row * 16ull + (u64)k];
                s_scores[k] = (cand < vocab_size) ? (lp + dot) : NEG_INF;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            u32 best_k = 0u;
            float best_s = NEG_INF;
            for (u32 k = 0u; k < eff_k; ++k) {
                float sc = s_scores[k];
                if (sc > best_s) {
                    best_s = sc;
                    best_k = k;
                }
            }
            float z = 0.0f;
            if (best_s > NEG_INF) {
                for (u32 k = 0u; k < eff_k; ++k) {
                    if (s_scores[k] > NEG_INF) {
                        z += expf(s_scores[k] - best_s);
                    }
                }
            }
            u32 picked = top_ids[(u64)row * 16ull + (u64)best_k];
            if (picked >= vocab_size) picked = 0u;
            out_draft_ids[(u64)seg * (u64)rows_per_seg + (u64)p] = picked;
            out_draft_confs[(u64)seg * (u64)rows_per_seg + (u64)p] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            if (out_verify_tokens) {
                out_verify_tokens[(u64)seg * (u64)(eff_depth + 1u) + 1ull + (u64)p] = picked;
            }
            s_prev = picked;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float gelu_erf_dev(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ void vis_ln_stats_256(
    const float* xr,
    u32 w_dim,
    float eps,
    float& mean,
    float& inv,
    float* red
) {
    float s = 0.0f;
    for (u32 c = threadIdx.x; c < w_dim; c += 256u) s += xr[c];
    mean = block_sum_256(s, red) / (float)w_dim;
    float q = 0.0f;
    for (u32 c = threadIdx.x; c < w_dim; c += 256u) {
        float d = xr[c] - mean;
        q = fmaf(d, d, q);
    }
    inv = rsqrtf(block_sum_256(q, red) / (float)w_dim + eps);
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_patch_rows(
    const u8* __restrict__ rgb_a,
    const u8* __restrict__ rgb_b,
    u32 gw,
    float* __restrict__ out_rows
) {
    u32 r = blockIdx.x;
    u32 py = r / gw;
    u32 px = r % gw;
    u32 w_px = gw * 14u;
    for (u32 i = threadIdx.x; i < 1176u; i += 256u) {
        u32 t = i / 588u;
        u32 rem = i - t * 588u;
        u32 c = rem / 196u;
        u32 rem2 = rem - c * 196u;
        u32 y = rem2 / 14u;
        u32 x = rem2 - y * 14u;
        const u8* f = (t != 0u && rgb_b != 0) ? rgb_b : rgb_a;
        float v = (float)f[((u64)(py * 14u + y) * (u64)w_px + (u64)(px * 14u + x)) * 3ull + (u64)c];
        out_rows[(u64)r * 1176ull + (u64)i] = (v - 127.5f) * (1.0f / 127.5f);
    }
}

__device__ __forceinline__ void vis_taps(i32 i, i32 size, i32 side, i32& t0, i32& t1, float& w0, float& w1) {
    float src = ((float)i + 0.5f) * (float)side / (float)size - 0.5f;
    float fl = floorf(src);
    i32 r0 = (i32)fl;
    i32 r1 = r0 + 1;
    float d0 = fabsf(src - fl);
    float d1 = fabsf(src - fl - 1.0f);
    w0 = fmaxf(1.0f - d0, 0.0f) * ((r0 >= 0 && r0 < side) ? 1.0f : 0.0f);
    w1 = fmaxf(1.0f - d1, 0.0f) * ((r1 >= 0 && r1 < side) ? 1.0f : 0.0f);
    t0 = min(max(r0, 0), side - 1);
    t1 = min(max(r1, 0), side - 1);
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_pos_ln_pre(
    const float* __restrict__ emb,
    const u32* __restrict__ order,
    const float* __restrict__ pos_table,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ out_x,
    u32 grid,
    u32 w_dim,
    u32 gh,
    u32 gw,
    float eps
) {
    __shared__ float red[8];
    u32 i = blockIdx.x;
    u32 r = order[i];
    i32 ta0, ta1, tb0, tb1;
    float wa0, wa1, wb0, wb1;
    vis_taps((i32)(r / gh), (i32)gw, (i32)grid, ta0, ta1, wa0, wa1);
    vis_taps((i32)(r % gh), (i32)gh, (i32)grid, tb0, tb1, wb0, wb1);

    float* dst = out_x + (u64)i * (u64)w_dim;
    for (u32 c = threadIdx.x; c < w_dim; c += 256u) {
        float p = pos_table[((u64)ta0 * (u64)grid + (u64)tb0) * (u64)w_dim + (u64)c] * (wa0 * wb0)
                + pos_table[((u64)ta0 * (u64)grid + (u64)tb1) * (u64)w_dim + (u64)c] * (wa0 * wb1)
                + pos_table[((u64)ta1 * (u64)grid + (u64)tb0) * (u64)w_dim + (u64)c] * (wa1 * wb0)
                + pos_table[((u64)ta1 * (u64)grid + (u64)tb1) * (u64)w_dim + (u64)c] * (wa1 * wb1);
        dst[c] = emb[(u64)r * (u64)w_dim + (u64)c] + p;
    }
    __syncthreads();
    float mean, inv;
    vis_ln_stats_256(dst, w_dim, eps, mean, inv, red);
    for (u32 c = threadIdx.x; c < w_dim; c += 256u) {
        dst[c] = (dst[c] - mean) * inv * ln_w[c] + ln_b[c];
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_bias_res_ln_bf16(
    float* __restrict__ x,
    const float* __restrict__ g,
    const float* __restrict__ res_bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    u16* __restrict__ out_bf16,
    u32 w_dim,
    float eps
) {
    __shared__ float red[8];
    u32 r = blockIdx.x;
    float* xr = x + (u64)r * (u64)w_dim;
    const float* gr = g + (u64)r * (u64)w_dim;
    u16* yr = out_bf16 + (u64)r * (u64)w_dim;
    for (u32 c = threadIdx.x; c < w_dim; c += 256u) {
        xr[c] = __fadd_rn(xr[c], __fadd_rn(gr[c], res_bias[c]));
    }
    __syncthreads();
    float mean, inv;
    vis_ln_stats_256(xr, w_dim, eps, mean, inv, red);
    for (u32 c = threadIdx.x; c < w_dim; c += 256u) {
        yr[c] = f32_to_bf16((xr[c] - mean) * inv * ln_w[c] + ln_b[c]);
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_ln_bf16(
    const float* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    u16* __restrict__ out_bf16,
    u32 w_dim,
    float eps
) {
    __shared__ float red[8];
    u32 r = blockIdx.x;
    const float* xr = x + (u64)r * (u64)w_dim;
    u16* yr = out_bf16 + (u64)r * (u64)w_dim;
    float mean, inv;
    vis_ln_stats_256(xr, w_dim, eps, mean, inv, red);
    for (u32 c = threadIdx.x; c < w_dim; c += 256u) {
        yr[c] = f32_to_bf16((xr[c] - mean) * inv * ln_w[c] + ln_b[c]);
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_mxfp8_to_bf16(
    const u8* __restrict__ src_mx8,
    u16* __restrict__ dst_bf16,
    u32 rows,
    u32 cols
) {
    u64 total = (u64)rows * (u64)cols;
    u64 idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (idx >= total) return;
    u32 r = (u32)(idx / (u64)cols);
    u32 c = (u32)(idx - (u64)r * (u64)cols);
    u32 n_chunks = cols >> 7;
    u32 ch = c >> 7;
    u32 in_ch = c & 127u;
    const u8* blk = src_mx8 + ((u64)r * (u64)n_chunks + (u64)ch) * 132ull;
    u8 sb = blk[in_ch >> 5];
    float sc = (sb == 0u) ? 0.0f : __uint_as_float((u32)sb << 23);
    float val = e4m3_to_f32(blk[4u + in_ch]) * sc;
    dst_bf16[idx] = f32_to_bf16(val);
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_nvfp4_to_bf16(
    const u8* __restrict__ planes,
    u16* __restrict__ dst_bf16,
    u32 rows,
    u32 cols
) {
    if ((cols & 63u) == 0u && ((((u64)planes) | ((u64)dst_bf16)) & 15ull) == 0ull) {
        u32 groups_per_row = cols >> 4;
        u64 total_groups = (u64)rows * (u64)groups_per_row;
        u64 g_idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
        if (g_idx >= total_groups) return;
        u32 r = (u32)(g_idx / (u64)groups_per_row);
        u32 g16 = (u32)(g_idx - (u64)r * (u64)groups_per_row);
        u32 n_k64 = cols >> 6;
        const u8* sc_base = planes + (((u64)rows * (u64)cols) >> 1);
        float s = e4m3_to_f32(sc_base[nvfp4_scale_off(r, g16 >> 2, n_k64) + (u64)(g16 & 3u)]);
        uint2 raw = *(const uint2*)(planes + (g_idx << 3));
        u32 raw_arr[2] = { raw.x, raw.y };
        u32 out_u32[8];
#pragma unroll
        for (u32 w = 0u; w < 2u; ++w) {
            u32 word = raw_arr[w];
#pragma unroll
            for (u32 b = 0u; b < 4u; ++b) {
                u8 byte_v = (u8)((word >> (b * 8u)) & 0xffu);
                float lo, hi;
                e2m1x2_to_f32x2(byte_v, lo, hi);
                u32 packed;
                float p0 = __fmul_rn(lo, s);
                float p1 = __fmul_rn(hi, s);
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(p1), "f"(p0));
                out_u32[w * 4u + b] = packed;
            }
        }
        uint4* dst4 = (uint4*)(dst_bf16 + (g_idx << 4));
        dst4[0] = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
        dst4[1] = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
        return;
    }
    u64 total_pairs = ((u64)rows * (u64)cols) >> 1;
    u64 j = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (j >= total_pairs) return;
    u32 half_k = cols >> 1;
    u32 r = (u32)(j / (u64)half_k);
    u32 pair = (u32)(j - (u64)r * (u64)half_k);
    u32 g16 = pair >> 3;
    u32 n_k64 = cols >> 6;
    const u8* sc_base = planes + (u64)rows * (u64)half_k;
    float s = e4m3_to_f32(sc_base[nvfp4_scale_off(r, g16 >> 2, n_k64) + (u64)(g16 & 3u)]);
    float lo, hi;
    e2m1x2_to_f32x2(planes[j], lo, hi);
    dst_bf16[j << 1] = f32_to_bf16(lo * s);
    dst_bf16[(j << 1) + 1ull] = f32_to_bf16(hi * s);
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_qkv_rope2d(
    const float* __restrict__ qkv,
    const float* __restrict__ bias,
    const u32* __restrict__ order,
    const float* __restrict__ inv_freq,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    u32 gw,
    u32 r0,
    u32 n_total,
    u32 heads
) {
    u32 t = blockIdx.x;
    u32 i = r0 + t;
    u32 w_dim = heads * 96u;
    u32 r = order[i];
    u32 prow = r / gw;
    u32 pcol = r % gw;
    const float* xr = qkv + (u64)t * 3ull * (u64)w_dim;

    for (u32 j = threadIdx.x; j < 2u * heads * 48u; j += 256u) {
        u32 part = j / (heads * 48u);
        u32 rem = j - part * (heads * 48u);
        u32 h = rem / 48u;
        u32 p = rem - h * 48u;
        u32 base = part * w_dim + h * 96u;
        float a = xr[base + p] + bias[base + p];
        float bb = xr[base + p + 48u] + bias[base + p + 48u];
        float coord = (p < 24u) ? (float)(pcol + 1u) : (float)(prow + 1u);
        float ang = coord * inv_freq[p % 24u];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float* dst = ((part == 0u) ? q_out : k_out) + ((u64)h * (u64)n_total + (u64)i) * 96ull;
        dst[p] = a * cs - bb * sn;
        dst[p + 48u] = bb * cs + a * sn;
    }
    for (u32 j = threadIdx.x; j < w_dim; j += 256u) {
        u32 h = j / 96u;
        u32 d = j - h * 96u;
        v_out[((u64)h * (u64)n_total + (u64)i) * 96ull + (u64)d] = xr[2u * w_dim + j] + bias[2u * w_dim + j];
    }
}

extern "C" __global__ __launch_bounds__(96) void glimmer_vis_attn_hd96(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const u32* __restrict__ block_tab,
    u16* __restrict__ out_bf16,
    u32 n_total,
    u32 heads,
    float scale
) {
    __shared__ float s_q[96];
    __shared__ float s_k[16][96];
    __shared__ float s_v[16][96];
    __shared__ float s_scores[16];
    __shared__ float s_red[3];

    u32 blk = blockIdx.x;
    u32 h = blockIdx.y;
    u32 d = threadIdx.x;
    if (h >= heads || d >= 96u) return;

    u32 q0 = block_tab[blk * 4u];
    u32 q1 = block_tab[blk * 4u + 1u];
    u32 k0 = block_tab[blk * 4u + 2u];
    u32 k1 = block_tab[blk * 4u + 3u];

    const float* qh = q_all + (u64)h * (u64)n_total * 96ull;
    const float* kh = k_all + (u64)h * (u64)n_total * 96ull;
    const float* vh = v_all + (u64)h * (u64)n_total * 96ull;
    u32 w_dim = heads * 96u;
    u32 warp = d >> 5;
    u32 lane = d & 31u;

    for (u32 qr = q0; qr < q1; ++qr) {
        s_q[d] = qh[(u64)qr * 96ull + (u64)d];
        __syncthreads();
        float m = NEG_INF;
        float l = 0.0f;
        float acc = 0.0f;

        for (u32 kb = k0; kb < k1; kb += 16u) {
            u32 cnt = min(16u, k1 - kb);
            for (u32 kj = 0u; kj < cnt; ++kj) {
                s_k[kj][d] = kh[(u64)(kb + kj) * 96ull + (u64)d];
                s_v[kj][d] = vh[(u64)(kb + kj) * 96ull + (u64)d];
            }
            __syncthreads();

            float blk_mx = m;
            for (u32 kj = 0u; kj < cnt; ++kj) {
                float prod = s_q[d] * s_k[kj][d];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, o);
                if (lane == 0u) s_red[warp] = prod;
                __syncthreads();
                if (d == 0u) {
                    s_scores[kj] = (s_red[0] + s_red[1] + s_red[2]) * scale;
                }
                __syncthreads();
                blk_mx = fmaxf(blk_mx, s_scores[kj]);
            }

            float alpha = (m > NEG_INF) ? expf(m - blk_mx) : 0.0f;
            acc *= alpha;
            l *= alpha;
            for (u32 kj = 0u; kj < cnt; ++kj) {
                float p = expf(s_scores[kj] - blk_mx);
                l += p;
                acc = fmaf(p, s_v[kj][d], acc);
            }
            m = blk_mx;
            __syncthreads();
        }

        float out_v = (l > 0.0f) ? (acc / l) : 0.0f;
        out_bf16[(u64)qr * (u64)w_dim + (u64)h * 96ull + (u64)d] = f32_to_bf16(out_v);
        __syncthreads();
    }
}

__device__ __forceinline__ u32 gl_vis_smem_u32(const void* ptr) {
    return (u32)__cvta_generic_to_shared(ptr);
}

__device__ __forceinline__ float gl_vis_f16_to_f32(u16 x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(x));
    return out;
}

__device__ __forceinline__ u16 gl_vis_f32_to_f16(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ u32 gl_vis_f32x2_to_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ u32 gl_vis_f32x2_to_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ void gl_vis_ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void gl_vis_ldmatrix_x2(u32& r0, u32& r1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void gl_vis_ldmatrix_x2_trans(u32& r0, u32& r1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void gl_vis_mma_f16_16816(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gl_vis_mma_bf16_16816(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ u32 gl_vis_sw64_byte(u32 row, u32 col_byte) {
    return (row << 6) | (col_byte ^ (((row >> 1) & 3u) << 4));
}

__device__ __forceinline__ float gl_vis_ex2_ftz(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float gl_vis_gelu_erf_fast(float x) {
    float u = x * 0.7071067811865475f;
    float au = fminf(fabsf(u), 4.0f);
    float t = 1.0f / (1.0f + 0.3275911f * au);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float e2 = gl_vis_ex2_ftz(-au * au * 1.4426950408889634f);
    float erf_abs = 1.0f - poly * e2;
    float erf_v = (u >= 0.0f) ? erf_abs : -erf_abs;
    return 0.5f * x * (1.0f + erf_v);
}

__device__ __forceinline__ void gl_vis_cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(gl_vis_smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void gl_vis_cp_async16_zero(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(gl_vis_smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void gl_vis_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void gl_vis_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ u16 gl_vis_f32x2_to_e4m3x2(float lo, float hi) {
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ void gl_vis_e4m3x2_to_f32x2(u16 pair, float& f0, float& f1) {
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    u16 h0 = (u16)(h2 & 0xffffu);
    u16 h1 = (u16)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
}

__device__ __forceinline__ u8 gl_vis_block_scale_e4m3(float amax, float& sc, float& inv) {
    u8 sb = 0u;
    sc = 0.0f;
    inv = 0.0f;
    if (amax > 0.0f) {
        float ratio = amax * (1.0f / 448.0f);
        u32 bits = __float_as_uint(ratio);
        i32 e = (i32)((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (u8)(e + 127);
        sc = (sb == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float((u32)sb << 23);
        inv = (sb == 0u) ? __uint_as_float(0x7f000000u) : __uint_as_float((u32)(254u - (u32)sb) << 23);
    }
    return sb;
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_bf16_up_gelu_mx8(
    const u16* __restrict__ A,
    const u16* __restrict__ B,
    const float* __restrict__ up_b,
    u8* __restrict__ out_codes,
    u8* __restrict__ out_scales,
    u32 M,
    u32 N,
    u32 K,
    u32 pad_cols,
    float alpha
) {
    constexpr u32 BM = 128u;
    constexpr u32 BN = 128u;
    constexpr u32 BK = 32u;
    constexpr u32 NS = 3u;
    __shared__ __align__(128) u8 smem[NS * (BM * BK * 2u + BN * BK * 2u)];
    u8* sA_base = smem;
    u8* sB_base = smem + NS * BM * BK * 2u;

    u32 m_tiles = (M + BM - 1u) >> 7;
    u32 n_tiles = N >> 7;
    u32 grp_span = 8u * n_tiles;
    u32 grp = blockIdx.x / grp_span;
    u32 m0_t = grp * 8u;
    u32 gm_t = (m_tiles - m0_t < 8u) ? (m_tiles - m0_t) : 8u;
    u32 in_g = blockIdx.x - grp * grp_span;
    u32 m0 = (m0_t + (in_g % gm_t)) << 7;
    u32 n0 = (in_g / gm_t) << 7;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wm = warp >> 1;
    u32 wn = warp & 1u;

    u32 a_row_off = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 a_col_byte = ((lane >> 4) & 1u) << 4;
    u32 b_row_off = lane & 7u;
    u32 b_col_byte = ((lane >> 3) & 1u) << 4;

    float acc[2][8][4];
#pragma unroll
    for (u32 i = 0u; i < 2u; ++i) {
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            acc[i][j][0] = 0.0f;
            acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f;
            acc[i][j][3] = 0.0f;
        }
    }

    u32 nkt = K >> 5;

    auto load_stage = [&](u32 st, u32 kt) {
        u8* sA = sA_base + st * (BM * BK * 2u);
        u8* sB = sB_base + st * (BN * BK * 2u);
        u32 k0 = kt << 5;
#pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 idx = tid + step * 256u;
            u32 r = idx >> 2;
            u32 seg = idx & 3u;
            u32 gm = m0 + r;
            u32 gn = n0 + r;
            u32 gk = k0 + (seg << 3);
            u8* da = sA + gl_vis_sw64_byte(r, seg << 4);
            u8* db = sB + gl_vis_sw64_byte(r, seg << 4);
            if (gm < M) {
                gl_vis_cp_async16(da, A + (u64)gm * (u64)K + (u64)gk);
            } else {
                gl_vis_cp_async16_zero(da, A);
            }
            gl_vis_cp_async16(db, B + (u64)gn * (u64)K + (u64)gk);
        }
        gl_vis_cp_commit();
    };

    if (nkt > 0u) load_stage(0u, 0u);
    if (nkt > 1u) load_stage(1u, 1u);

    for (u32 kt = 0u; kt < nkt; ++kt) {
        u32 st = kt % NS;
        if (kt + 1u < nkt) {
            gl_vis_cp_wait<1>();
        } else {
            gl_vis_cp_wait<0>();
        }
        __syncthreads();
        if (kt + 2u < nkt) load_stage((kt + 2u) % NS, kt + 2u);

        const u8* sA = sA_base + st * (BM * BK * 2u);
        const u8* sB = sB_base + st * (BN * BK * 2u);

        u32 af[2][2][4];
        u32 bf[2][8][2];
        auto ld_k = [&](u32 ks, u32 (&a_f)[2][4], u32 (&b_f)[8][2]) {
            u32 kb = ks << 5;
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
                u32 rr = wm * 32u + mi * 16u + a_row_off;
                gl_vis_ldmatrix_x4(
                    a_f[mi][0], a_f[mi][1], a_f[mi][2], a_f[mi][3],
                    gl_vis_smem_u32(sA + gl_vis_sw64_byte(rr, kb + a_col_byte))
                );
            }
#pragma unroll
            for (u32 ni = 0u; ni < 8u; ++ni) {
                u32 rr = wn * 64u + ni * 8u + b_row_off;
                gl_vis_ldmatrix_x2(
                    b_f[ni][0], b_f[ni][1],
                    gl_vis_smem_u32(sB + gl_vis_sw64_byte(rr, kb + b_col_byte))
                );
            }
        };

        ld_k(0u, af[0], bf[0]);
#pragma unroll
        for (u32 ks = 0u; ks < 2u; ++ks) {
            if (ks == 0u) ld_k(1u, af[1], bf[1]);
#pragma unroll
            for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (u32 ni = 0u; ni < 8u; ++ni) {
                    gl_vis_mma_bf16_16816(acc[mi][ni], af[ks][mi], bf[ks][ni][0], bf[ks][ni][1]);
                }
            }
        }
    }

    u32 g = lane >> 2;
    u32 q = lane & 3u;
#pragma unroll
    for (u32 mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (u32 h = 0u; h < 2u; ++h) {
            u32 row = m0 + wm * 32u + mi * 16u + g + h * 8u;
            if (row >= M) continue;
#pragma unroll
            for (u32 hb = 0u; hb < 2u; ++hb) {
                u32 ni0 = hb * 4u;
                u32 col_blk = n0 + wn * 64u + hb * 32u;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (u32 ri = 0u; ri < 4u; ++ri) {
                    u32 col = col_blk + ri * 8u + (q << 1);
                    float2 b2 = *(const float2*)(up_b + col);
                    float g0 = gl_vis_gelu_erf_fast(__fadd_rn(__fmul_rn(alpha, acc[mi][ni0 + ri][2u * h]), b2.x));
                    float g1 = gl_vis_gelu_erf_fast(__fadd_rn(__fmul_rn(alpha, acc[mi][ni0 + ri][2u * h + 1u]), b2.y));
                    v[2u * ri] = g0;
                    v[2u * ri + 1u] = g1;
                    amax = fmaxf(amax, fmaxf(fabsf(g0), fabsf(g1)));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                float sc, inv_s;
                u8 sb = gl_vis_block_scale_e4m3(amax, sc, inv_s);
                u32 pp[4];
#pragma unroll
                for (u32 ri = 0u; ri < 4u; ++ri) {
                    pp[ri] = (u32)gl_vis_f32x2_to_e4m3x2(v[2u * ri] * inv_s, v[2u * ri + 1u] * inv_s);
                }
                u32 odd_q = q & 1u;
                u32 y01 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[0] : pp[1], 1);
                u32 r01 = odd_q ? (y01 | (pp[1] << 16)) : (pp[0] | (y01 << 16));
                u32 y23 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[2] : pp[3], 1);
                u32 r23 = odd_q ? (y23 | (pp[3] << 16)) : (pp[2] | (y23 << 16));
                bool hi_q = (q & 2u) != 0u;
                u32 got = __shfl_xor_sync(0xffffffffu, hi_q ? r01 : r23, 2);
                uint2 packed = hi_q ? make_uint2(got, r23) : make_uint2(r01, got);
                *(uint2*)(out_codes + (u64)row * (u64)pad_cols + (u64)(col_blk + q * 8u)) = packed;
                if (q == 0u) {
                    out_scales[(u64)row * (u64)(pad_cols >> 5) + (u64)(col_blk >> 5)] = sb;
                }
            }
        }
    }

    if (pad_cols > N && n0 + 128u == N) {
        u32 pad_len = pad_cols - N;
        u32 pad_u4 = pad_len >> 4;
        for (u32 idx = tid; idx < 128u * pad_u4; idx += 256u) {
            u32 rr = m0 + idx / pad_u4;
            u32 cc = N + ((idx % pad_u4) << 4);
            if (rr < M) {
                *(uint4*)(out_codes + (u64)rr * (u64)pad_cols + (u64)cc) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        u32 sc_n = N >> 5;
        u32 sc_pad = pad_len >> 5;
        for (u32 idx = tid; idx < 128u * sc_pad; idx += 256u) {
            u32 rr = m0 + idx / sc_pad;
            u32 ss = sc_n + (idx % sc_pad);
            if (rr < M) {
                out_scales[(u64)rr * (u64)(pad_cols >> 5) + (u64)ss] = 0u;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_lanczos_h(
    const u8* __restrict__ src,
    u8* __restrict__ dst,
    const u32* __restrict__ start,
    const u32* __restrict__ cnt,
    const i32* __restrict__ weights,
    u32 sw,
    u32 sh,
    u32 ow,
    u32 taps,
    u32 precision
) {
    u32 x = blockIdx.x * 256u + threadIdx.x;
    u32 y = blockIdx.y;
    if (x >= ow || y >= sh) return;
    i64 init = (precision > 0u) ? (1ll << (precision - 1u)) : 0ll;
    u32 x0 = start[x];
    u32 n = cnt[x];
    const i32* w_row = weights + (u64)x * (u64)taps;
    const u8* src_row = src + (u64)y * (u64)sw * 3ull;
    i64 s0 = init;
    i64 s1 = init;
    i64 s2 = init;
    for (u32 k = 0u; k < n; ++k) {
        i64 wk = (i64)w_row[k];
        const u8* p = src_row + (u64)(x0 + k) * 3ull;
        s0 += (i64)p[0] * wk;
        s1 += (i64)p[1] * wk;
        s2 += (i64)p[2] * wk;
    }
    i64 v0 = s0 >> precision;
    i64 v1 = s1 >> precision;
    i64 v2 = s2 >> precision;
    u8* d = dst + ((u64)y * (u64)ow + (u64)x) * 3ull;
    d[0] = (u8)(v0 < 0ll ? 0ll : (v0 > 255ll ? 255ll : v0));
    d[1] = (u8)(v1 < 0ll ? 0ll : (v1 > 255ll ? 255ll : v1));
    d[2] = (u8)(v2 < 0ll ? 0ll : (v2 > 255ll ? 255ll : v2));
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_lanczos_v(
    const u8* __restrict__ src,
    u8* __restrict__ dst,
    const u32* __restrict__ start,
    const u32* __restrict__ cnt,
    const i32* __restrict__ weights,
    u32 row_stride,
    u32 oh,
    u32 taps,
    u32 precision
) {
    u32 col = blockIdx.x * 256u + threadIdx.x;
    u32 y = blockIdx.y;
    if (col >= row_stride || y >= oh) return;
    i64 acc = (precision > 0u) ? (1ll << (precision - 1u)) : 0ll;
    u32 y0 = start[y];
    u32 n = cnt[y];
    const i32* w_row = weights + (u64)y * (u64)taps;
    for (u32 k = 0u; k < n; ++k) {
        acc += (i64)src[(u64)(y0 + k) * (u64)row_stride + (u64)col] * (i64)w_row[k];
    }
    i64 v = acc >> precision;
    dst[(u64)y * (u64)row_stride + (u64)col] = (u8)(v < 0ll ? 0ll : (v > 255ll ? 255ll : v));
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_ln_mx8(
    const float* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    u8* __restrict__ codes,
    u8* __restrict__ scales,
    u32 w_dim,
    float eps
) {
    __shared__ float red[8];
    u32 r = blockIdx.x;
    const float* xr = x + (u64)r * (u64)w_dim;
    float mean, inv;
    vis_ln_stats_256(xr, w_dim, eps, mean, inv, red);

    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 gpr = w_dim >> 7;
    for (u32 g = warp; g < gpr; g += 8u) {
        u32 col = (g << 7) + (lane << 2);
        float4 x4 = *(const float4*)(xr + col);
        float4 w4 = *(const float4*)(ln_w + col);
        float4 b4 = *(const float4*)(ln_b + col);
        float4 v = make_float4(
            (x4.x - mean) * inv * w4.x + b4.x,
            (x4.y - mean) * inv * w4.y + b4.y,
            (x4.z - mean) * inv * w4.z + b4.z,
            (x4.w - mean) * inv * w4.w + b4.w
        );
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (i32 m = 4; m >= 1; m >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        }
        float sc, inv_s;
        u8 sb = gl_vis_block_scale_e4m3(amax, sc, inv_s);
        u16 p0 = gl_vis_f32x2_to_e4m3x2(v.x * inv_s, v.y * inv_s);
        u16 p1 = gl_vis_f32x2_to_e4m3x2(v.z * inv_s, v.w * inv_s);
        *(u32*)(codes + (u64)r * (u64)w_dim + (u64)col) = (u32)p0 | ((u32)p1 << 16);
        u32 s0 = __shfl_sync(0xffffffffu, (u32)sb, 0);
        u32 s1 = __shfl_sync(0xffffffffu, (u32)sb, 8);
        u32 s2 = __shfl_sync(0xffffffffu, (u32)sb, 16);
        u32 s3 = __shfl_sync(0xffffffffu, (u32)sb, 24);
        if (lane == 0u) {
            *(u32*)(scales + (u64)r * (u64)(w_dim >> 5) + (u64)(g << 2)) =
                s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_quant_mx8_1term(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    u8* __restrict__ codes,
    u8* __restrict__ scales,
    u32 rows,
    u32 valid_cols,
    u32 pad_cols,
    u32 apply_gelu
) {
    u32 gpr = pad_cols >> 7;
    u32 g = blockIdx.x * 8u + (threadIdx.x >> 5);
    u32 r = blockIdx.y;
    if (r >= rows || g >= gpr) return;
    u32 lane = threadIdx.x & 31u;
    u32 col = (g << 7) + (lane << 2);

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col < valid_cols) {
        v = *(const float4*)(x + (u64)r * (u64)valid_cols + (u64)col);
        if (bias != nullptr) {
            float4 b4 = *(const float4*)(bias + col);
            v.x += b4.x;
            v.y += b4.y;
            v.z += b4.z;
            v.w += b4.w;
        }
        if (apply_gelu != 0u) {
            v.x = gl_vis_gelu_erf_fast(v.x);
            v.y = gl_vis_gelu_erf_fast(v.y);
            v.z = gl_vis_gelu_erf_fast(v.z);
            v.w = gl_vis_gelu_erf_fast(v.w);
        }
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (i32 m = 4; m >= 1; m >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }
    float sc, inv_s;
    u8 sb = gl_vis_block_scale_e4m3(amax, sc, inv_s);
    u16 p0 = gl_vis_f32x2_to_e4m3x2(v.x * inv_s, v.y * inv_s);
    u16 p1 = gl_vis_f32x2_to_e4m3x2(v.z * inv_s, v.w * inv_s);
    *(u32*)(codes + (u64)r * (u64)pad_cols + (u64)col) = (u32)p0 | ((u32)p1 << 16);
    u32 s0 = __shfl_sync(0xffffffffu, (u32)sb, 0);
    u32 s1 = __shfl_sync(0xffffffffu, (u32)sb, 8);
    u32 s2 = __shfl_sync(0xffffffffu, (u32)sb, 16);
    u32 s3 = __shfl_sync(0xffffffffu, (u32)sb, 24);
    if (lane == 0u) {
        *(u32*)(scales + (u64)r * (u64)(pad_cols >> 5) + (u64)(g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_qkv_rope2d_bf16(
    const float* __restrict__ qkv,
    const float* __restrict__ bias,
    const u32* __restrict__ order,
    const float* __restrict__ inv_freq,
    u16* __restrict__ q_out,
    u16* __restrict__ k_out,
    u16* __restrict__ v_out,
    u32 gw,
    u32 r0,
    u32 n_total,
    u32 heads
) {
    u32 t = blockIdx.x;
    u32 i = r0 + t;
    u32 w_dim = heads * 96u;
    u32 r = order[i];
    u32 prow = r / gw;
    u32 pcol = r % gw;
    const float* xr = qkv + (u64)t * 3ull * (u64)w_dim;

    for (u32 j = threadIdx.x; j < 2u * heads * 48u; j += 256u) {
        u32 part = j / (heads * 48u);
        u32 rem = j - part * (heads * 48u);
        u32 h = rem / 48u;
        u32 p = rem - h * 48u;
        u32 base = part * w_dim + h * 96u;
        float a = xr[base + p] + bias[base + p];
        float bb = xr[base + p + 48u] + bias[base + p + 48u];
        float coord = (p < 24u) ? (float)(pcol + 1u) : (float)(prow + 1u);
        float ang = coord * inv_freq[p % 24u];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        u16* dst = ((part == 0u) ? q_out : k_out) + ((u64)h * (u64)n_total + (u64)i) * 96ull;
        dst[p] = gl_vis_f32_to_f16(a * cs - bb * sn);
        dst[p + 48u] = gl_vis_f32_to_f16(bb * cs + a * sn);
    }
    for (u32 j = threadIdx.x; j < w_dim; j += 256u) {
        u32 h = j / 96u;
        u32 d = j - h * 96u;
        u32 vidx = 2u * w_dim + j;
        v_out[((u64)h * (u64)n_total + (u64)i) * 96ull + (u64)d] =
            gl_vis_f32_to_f16(xr[vidx] + bias[vidx]);
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void glimmer_vis_attn_hd96_tc(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u32* __restrict__ block_tab,
    float* __restrict__ O,
    u32 n_total,
    u32 heads,
    float scale
) {
    constexpr u32 BC = 64u;
    constexpr u32 HD = 96u;
    constexpr u32 STRIDE = 104u;
    __shared__ __align__(128) u16 sBuf[2u * BC * STRIDE];

    u32 blk = blockIdx.x;
    u32 head = blockIdx.y;
    if (head >= heads) return;

    u32 q0 = block_tab[blk * 4u];
    u32 q1 = block_tab[blk * 4u + 1u];
    u32 k0 = block_tab[blk * 4u + 2u];
    u32 k1 = block_tab[blk * 4u + 3u];
    if (q0 >= q1 || k0 >= k1) return;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 ql = lane & 3u;

    u32 width = heads * HD;
    u64 head_off = (u64)head * (u64)n_total * (u64)HD;
    const u16* qh = Q + head_off;
    const u16* kh = K + head_off;
    const u16* vh = V + head_off;

    u32 wm_row = warp * 16u;
    u32 a_row_off = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 a_col_off = ((lane >> 4) & 1u) << 3;
    u32 b_row_off = lane & 7u;
    u32 b_col_off = ((lane >> 3) & 1u) << 3;
    u32 vt_row_off = lane & 15u;

#pragma unroll
    for (u32 step = 0u; step < 6u; ++step) {
        u32 idx = tid + step * 128u;
        u32 r = idx / 12u;
        u32 seg = idx - r * 12u;
        u32 gr = q0 + r;
        u16* dq = sBuf + r * STRIDE + (seg << 3);
        if (gr < q1) {
            gl_vis_cp_async16(dq, qh + (u64)gr * (u64)HD + (seg << 3));
        } else {
            gl_vis_cp_async16_zero(dq, qh);
        }
    }
    gl_vis_cp_commit();
    gl_vis_cp_wait<0>();
    __syncthreads();

    u32 qa[6][4];
#pragma unroll
    for (u32 ks = 0u; ks < 6u; ++ks) {
        gl_vis_ldmatrix_x4(
            qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
            gl_vis_smem_u32(sBuf + (wm_row + a_row_off) * STRIDE + ks * 16u + a_col_off)
        );
    }
    __syncthreads();

    u16* sK = sBuf;
    u16* sV = sBuf + BC * STRIDE;

    auto stage_tile = [&](const u16* src_h, u16* dst_s, u32 kv_base) {
#pragma unroll
        for (u32 step = 0u; step < 6u; ++step) {
            u32 idx = tid + step * 128u;
            u32 r = idx / 12u;
            u32 seg = idx - r * 12u;
            u32 gr = kv_base + r;
            u16* d = dst_s + r * STRIDE + (seg << 3);
            if (gr < k1) {
                gl_vis_cp_async16(d, src_h + (u64)gr * (u64)HD + (seg << 3));
            } else {
                gl_vis_cp_async16_zero(d, src_h);
            }
        }
        gl_vis_cp_commit();
    };

    float acc_o[12][4];
#pragma unroll
    for (u32 d = 0u; d < 12u; ++d) {
#pragma unroll
        for (u32 l = 0u; l < 4u; ++l) {
            acc_o[d][l] = 0.0f;
        }
    }
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float scale_log2 = scale * 1.4426950408889634f;

    stage_tile(kh, sK, k0);

    for (u32 kv0 = k0; kv0 < k1; kv0 += BC) {
        stage_tile(vh, sV, kv0);
        gl_vis_cp_wait<1>();
        __syncthreads();

        float acc_s[8][4];
#pragma unroll
        for (u32 tj = 0u; tj < 8u; ++tj) {
            acc_s[tj][0] = 0.0f;
            acc_s[tj][1] = 0.0f;
            acc_s[tj][2] = 0.0f;
            acc_s[tj][3] = 0.0f;
        }

#pragma unroll
        for (u32 ks = 0u; ks < 6u; ++ks) {
            u32 kd = ks * 16u;
#pragma unroll
            for (u32 tj = 0u; tj < 8u; ++tj) {
                u32 kb0, kb1;
                gl_vis_ldmatrix_x2(
                    kb0, kb1,
                    gl_vis_smem_u32(sK + (tj * 8u + b_row_off) * STRIDE + kd + b_col_off)
                );
                gl_vis_mma_f16_16816(acc_s[tj], qa[ks], kb0, kb1);
            }
        }

        float rm0 = -1e30f;
        float rm1 = -1e30f;
#pragma unroll
        for (u32 tj = 0u; tj < 8u; ++tj) {
            u32 c0 = kv0 + tj * 8u + (ql << 1);
            u32 c1 = c0 + 1u;
            acc_s[tj][0] = (c0 < k1) ? (acc_s[tj][0] * scale_log2) : -1e30f;
            acc_s[tj][1] = (c1 < k1) ? (acc_s[tj][1] * scale_log2) : -1e30f;
            acc_s[tj][2] = (c0 < k1) ? (acc_s[tj][2] * scale_log2) : -1e30f;
            acc_s[tj][3] = (c1 < k1) ? (acc_s[tj][3] * scale_log2) : -1e30f;
            rm0 = fmaxf(rm0, fmaxf(acc_s[tj][0], acc_s[tj][1]));
            rm1 = fmaxf(rm1, fmaxf(acc_s[tj][2], acc_s[tj][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        float m0_new = fmaxf(m0, rm0);
        float m1_new = fmaxf(m1, rm1);
        float a0 = (m0 > -1e29f) ? gl_vis_ex2_ftz(m0 - m0_new) : 0.0f;
        float a1 = (m1 > -1e29f) ? gl_vis_ex2_ftz(m1 - m1_new) : 0.0f;
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (u32 d = 0u; d < 12u; ++d) {
            acc_o[d][0] *= a0;
            acc_o[d][1] *= a0;
            acc_o[d][2] *= a1;
            acc_o[d][3] *= a1;
        }

        __syncthreads();
        if (kv0 + BC < k1) {
            stage_tile(kh, sK, kv0 + BC);
            gl_vis_cp_wait<1>();
        } else {
            gl_vis_cp_wait<0>();
        }
        __syncthreads();

        float ps0 = 0.0f;
        float ps1 = 0.0f;
#pragma unroll
        for (u32 kt = 0u; kt < 4u; ++kt) {
            u32 t0 = kt * 2u;
            u32 t1 = t0 + 1u;
            u32 c00 = kv0 + t0 * 8u + (ql << 1);
            u32 c01 = c00 + 1u;
            u32 c10 = kv0 + t1 * 8u + (ql << 1);
            u32 c11 = c10 + 1u;

            float p00 = (c00 < k1) ? gl_vis_ex2_ftz(acc_s[t0][0] - m0_new) : 0.0f;
            float p01 = (c01 < k1) ? gl_vis_ex2_ftz(acc_s[t0][1] - m0_new) : 0.0f;
            float p02 = (c00 < k1) ? gl_vis_ex2_ftz(acc_s[t0][2] - m1_new) : 0.0f;
            float p03 = (c01 < k1) ? gl_vis_ex2_ftz(acc_s[t0][3] - m1_new) : 0.0f;

            float p10 = (c10 < k1) ? gl_vis_ex2_ftz(acc_s[t1][0] - m0_new) : 0.0f;
            float p11 = (c11 < k1) ? gl_vis_ex2_ftz(acc_s[t1][1] - m0_new) : 0.0f;
            float p12 = (c10 < k1) ? gl_vis_ex2_ftz(acc_s[t1][2] - m1_new) : 0.0f;
            float p13 = (c11 < k1) ? gl_vis_ex2_ftz(acc_s[t1][3] - m1_new) : 0.0f;

            ps0 += (p00 + p01) + (p10 + p11);
            ps1 += (p02 + p03) + (p12 + p13);

            u32 ap[4] = {
                gl_vis_f32x2_to_f16x2(p00, p01),
                gl_vis_f32x2_to_f16x2(p02, p03),
                gl_vis_f32x2_to_f16x2(p10, p11),
                gl_vis_f32x2_to_f16x2(p12, p13)
            };
            u32 v_row = kt * 16u + vt_row_off;
#pragma unroll
            for (u32 dt = 0u; dt < 12u; ++dt) {
                u32 vb0, vb1;
                gl_vis_ldmatrix_x2_trans(
                    vb0, vb1,
                    gl_vis_smem_u32(sV + v_row * STRIDE + dt * 8u)
                );
                gl_vis_mma_f16_16816(acc_o[dt], ap, vb0, vb1);
            }
        }
        __syncthreads();
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 += ps0;
        l1 += ps1;
        m0 = m0_new;
        m1 = m1_new;
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    u32 row0 = q0 + wm_row + g;
    u32 row1 = row0 + 8u;
    if (row0 < q1) {
        float* dst0 = O + (u64)row0 * (u64)width + (u64)head * (u64)HD;
#pragma unroll
        for (u32 dt = 0u; dt < 12u; ++dt) {
            *(float2*)(dst0 + dt * 8u + (ql << 1)) =
                make_float2(acc_o[dt][0] * inv0, acc_o[dt][1] * inv0);
        }
    }
    if (row1 < q1) {
        float* dst1 = O + (u64)row1 * (u64)width + (u64)head * (u64)HD;
#pragma unroll
        for (u32 dt = 0u; dt < 12u; ++dt) {
            *(float2*)(dst1 + dt * 8u + (ql << 1)) =
                make_float2(acc_o[dt][2] * inv1, acc_o[dt][3] * inv1);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_bias_res(
    float* __restrict__ x,
    const float* __restrict__ g,
    const float* __restrict__ bias,
    u64 total,
    u32 cols
) {
    u64 idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (idx < total) {
        u32 c = (u32)(idx % (u64)cols);
        x[idx] += g[idx] + bias[c];
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_bias_gelu_bf16(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    u16* __restrict__ out_bf16,
    u64 total,
    u32 cols
) {
    u64 idx = (u64)blockIdx.x * 256ull + (u64)threadIdx.x;
    if (idx < total) {
        float v = x[idx];
        if (bias) {
            v += bias[(u32)(idx % (u64)cols)];
        }
        out_bf16[idx] = f32_to_bf16(gelu_erf_dev(v));
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_post_shuffle(
    const float* __restrict__ x,
    const u32* __restrict__ at_place,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    u16* __restrict__ out_bf16,
    u32 w_dim,
    u32 gw,
    float eps
) {
    __shared__ float red[8];
    u32 r_idx = blockIdx.x;
    u32 pr = r_idx / gw;
    u32 pc = r_idx % gw;
    u32 m = (pr >> 1) * (gw >> 1) + (pc >> 1);
    u32 q = ((pr & 1u) << 1) | (pc & 1u);
    const float* xr = x + (u64)at_place[r_idx] * (u64)w_dim;
    float mean, inv;
    vis_ln_stats_256(xr, w_dim, eps, mean, inv, red);
    for (u32 c = threadIdx.x; c < w_dim; c += 256u) {
        float v = (xr[c] - mean) * inv * ln_w[c] + ln_b[c];
        out_bf16[(u64)m * 4ull * (u64)w_dim + (u64)c * 4ull + (u64)q] = f32_to_bf16(v);
    }
}

extern "C" __global__ __launch_bounds__(256) void glimmer_vis_rms_inplace(
    float* __restrict__ x,
    u32 cols,
    float eps
) {
    __shared__ float red[8];
    float* xr = x + (u64)blockIdx.x * (u64)cols;
    float sq = 0.0f;
    for (u32 c = threadIdx.x; c < cols; c += 256u) {
        float v = xr[c];
        sq = fmaf(v, v, sq);
    }
    float inv = rsqrtf(block_sum_256(sq, red) / (float)cols + eps);
    for (u32 c = threadIdx.x; c < cols; c += 256u) {
        xr[c] *= inv;
    }
}

__device__ __forceinline__ u16 gl_f32x2_to_e4m3x2(float lo, float hi) {
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ u8 gl_f32_to_e4m3(float x) {
    return (u8)(gl_f32x2_to_e4m3x2(x, 0.0f) & 0xffu);
}

__device__ __forceinline__ u8 gl_f32x2_to_e2m1x2(float lo, float hi) {
    u16 c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c) : "f"(lo), "f"(hi));
    return (u8)(c & 0xffu);
}

__device__ __forceinline__ float gl_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ uint4 gl_ld_nc16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ u32 gl_ld_nc_u32(const void* p) {
    u32 v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void gl_quad_transpose(u32 (&w)[4], i32 q) {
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

__device__ __forceinline__ void gl_mma_nvf4_16864(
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

extern "C" __global__ __launch_bounds__(256) void gl_nvfp4_quantize_act_decode(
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
    gl_pdl_wait(pdl);
    __shared__ float warp_max[8];
    __shared__ float row_g0;
    u32 row = blockIdx.x;
    if (row >= m) {
        gl_pdl_launch_dependents(pdl);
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
    u32 qmask = 0xfu << (lane & 28u);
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
                sb = gl_f32_to_e4m3(m_sub * ig * (1.0f / 6.0f));
                sd = e4m3_to_f32(sb) * gt;
                float raw_inv = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
                inv = isfinite(raw_inv) ? raw_inv : 0.0f;
            }
            u32 w0 = 0u;
            u32 w1 = 0u;
#pragma unroll
            for (i32 j = 0; j < 4; ++j) {
                u8 c0 = gl_f32x2_to_e2m1x2(r[2 * j] * inv, r[2 * j + 1] * inv);
                u8 c1 = gl_f32x2_to_e2m1x2(r[8 + 2 * j] * inv, r[8 + 2 * j + 1] * inv);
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
            sp |= __shfl_xor_sync(qmask, sp, 1);
            sp |= __shfl_xor_sync(qmask, sp, 2);
            if (q == 0u) {
                out_scales[slot * (u64)n_k64 + (u64)k64] = sp;
            }
            gt *= 0.25f;
        }
    }
    gl_pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 4) void gl_nvfp4_decode_gemv_m1_fused(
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
    gl_pdl_wait(pdl);
    gl_pdl_launch_dependents(pdl);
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
    u32 qmask = 0xfu << (lane & 28u);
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
                sb = gl_f32_to_e4m3(m_sub * ig * (1.0f / 6.0f));
                sd = e4m3_to_f32(sb) * gt;
                float raw_inv = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
                inv = isfinite(raw_inv) ? raw_inv : 0.0f;
            }
            u32 w0_c = 0u, w1_c = 0u;
#pragma unroll
            for (i32 j = 0; j < 4; ++j) {
                u8 c0 = gl_f32x2_to_e2m1x2(r[2 * j] * inv, r[2 * j + 1] * inv);
                u8 c1 = gl_f32x2_to_e2m1x2(r[8 + 2 * j] * inv, r[8 + 2 * j + 1] * inv);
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
            sp |= __shfl_xor_sync(qmask, sp, 1);
            sp |= __shfl_xor_sync(qmask, sp, 2);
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
                wv_next = gl_ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)warp << 5) + ld_off16);
            }
            if (sfa_valid) {
                sfa_next = gl_ld_nc_u32(w_scales + nvfp4_scale_off(sfa_row_cl, warp, n_k64));
            }
        }

        for (u32 ch = warp; ch < n_k64; ch += 8u) {
            uint4 wv = wv_next;
            u32 sfa = sfa_next;
            u32 ch_next = ch + 8u;
            if (ch_next < n_k64) {
                if (ld_valid) {
                    wv_next = gl_ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)ch_next << 5) + ld_off16);
                }
                if (sfa_valid) {
                    sfa_next = gl_ld_nc_u32(w_scales + nvfp4_scale_off(sfa_row_cl, ch_next, n_k64));
                }
            }
            u32 wf[4] = {wv.x, wv.y, wv.z, wv.w};
            gl_quad_transpose(wf, (i32)tid);
            u32 af[4] = {wf[0], wf[2], wf[1], wf[3]};

            u32 b0 = 0u, b1 = 0u, sfb = 0u;
            if (group < num_terms) {
                const u8* qc = s_codes + (u64)group * row_code_bytes + ((u64)ch << 5);
                b0 = *(const u32*)(qc + (tid << 2));
                b1 = *(const u32*)(qc + 16u + (tid << 2));
                sfb = s_scales[(u64)group * (u64)n_k64 + (u64)ch];
            }
            gl_mma_nvf4_16864(acc, af, b0, b1, sfa, sfb);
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

extern "C" __global__ __launch_bounds__(256, 4) void gl_nvfp4_decode_gemv_m1_splitk(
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
    gl_pdl_wait(pdl);
    gl_pdl_launch_dependents(pdl);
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
            wv_next = gl_ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)ch_init << 5) + ld_off16);
        }
        if (sfa_valid) {
            sfa_next = gl_ld_nc_u32(w_scales + nvfp4_scale_off(sfa_row_cl, ch_init, n_k64));
        }
    }

    for (u32 ch = ch_init; ch < ch1; ch += 8u) {
        uint4 wv = wv_next;
        u32 sfa = sfa_next;
        u32 ch_next = ch + 8u;
        if (ch_next < ch1) {
            if (ld_valid) {
                wv_next = gl_ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)ch_next << 5) + ld_off16);
            }
            if (sfa_valid) {
                sfa_next = gl_ld_nc_u32(w_scales + nvfp4_scale_off(sfa_row_cl, ch_next, n_k64));
            }
        }
        u32 wf[4] = {wv.x, wv.y, wv.z, wv.w};
        gl_quad_transpose(wf, (i32)tid);
        u32 af[4] = {wf[0], wf[2], wf[1], wf[3]};

        u32 b0 = 0u, b1 = 0u, sfb = 0u;
        if (group < num_terms) {
            const u8* qc = q_codes + (u64)group * row_code_bytes + ((u64)ch << 5);
            b0 = gl_ld_nc_u32(qc + (tid << 2));
            b1 = gl_ld_nc_u32(qc + 16u + (tid << 2));
            sfb = gl_ld_nc_u32(q_scales + (u64)group * (u64)n_k64 + (u64)ch);
        }
        gl_mma_nvf4_16864(acc, af, b0, b1, sfa, sfb);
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

extern "C" __global__ __launch_bounds__(256) void gl_nvfp4_decode_m1_splitk_reduce(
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
    gl_pdl_wait(pdl);
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (epi_mode == 3u) {
            float g = 0.0f;
            float u = 0.0f;
            for (u32 sk = 0u; sk < split_k; ++sk) {
                g += part_y[(u64)sk * (u64)n + (u64)idx];
                u += part_y[(u64)(split_k + sk) * (u64)n + (u64)idx];
            }
            float h = gl_silu_f32(g) * u;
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
    gl_pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void gl_nvfp4_decode_gemv_kernel(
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
    gl_pdl_wait(pdl);
    (void)num_terms;
    __shared__ float smem_part[2][3][16][33];
    u32 warp = threadIdx.x >> 5;
    u32 r_tile = warp >> 2;
    u32 k_warp = warp & 3u;
    u32 lane = threadIdx.x & 31u;
    u32 group = lane >> 2;
    u32 tid = lane & 3u;

    u32 mat_id = (epi_mode == 3u) ? blockIdx.y : 0u;
    const u8* w = (mat_id == 1u) ? w1 : w0;
    u32 cta_n_base = blockIdx.x * 32u;
    if (cta_n_base >= n) {
        gl_pdl_launch_dependents(pdl);
        return;
    }
    u32 n_base = cta_n_base + (r_tile << 4);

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

    u32 total_cols = m << 1;
    u32 n_btiles = (total_cols + 7u) >> 3;

    float acc[8][4];
#pragma unroll
    for (i32 bt = 0; bt < 8; ++bt) {
#pragma unroll
        for (i32 j = 0; j < 4; ++j) acc[bt][j] = 0.0f;
    }

    uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
    u32 sfa_next = 0u;
    if (k_warp < n_k64) {
        if (ld_valid) {
            wv_next = gl_ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)k_warp << 5) + ld_off16);
        }
        if (sfa_valid) {
            sfa_next = gl_ld_nc_u32(w_scales + nvfp4_scale_off(sfa_row_cl, k_warp, n_k64));
        }
    }

    for (u32 ch = k_warp; ch < n_k64; ch += 4u) {
        uint4 wv = wv_next;
        u32 sfa = sfa_next;
        u32 ch_next = ch + 4u;
        if (ch_next < n_k64) {
            if (ld_valid) {
                wv_next = gl_ld_nc16(w + (u64)ld_row_cl * row_code_bytes + ((u64)ch_next << 5) + ld_off16);
            }
            if (sfa_valid) {
                sfa_next = gl_ld_nc_u32(w_scales + nvfp4_scale_off(sfa_row_cl, ch_next, n_k64));
            }
        }
        u32 wf[4] = {wv.x, wv.y, wv.z, wv.w};
        gl_quad_transpose(wf, (i32)tid);
        u32 af[4] = {wf[0], wf[2], wf[1], wf[3]};

#pragma unroll
        for (u32 bt = 0u; bt < 8u; ++bt) {
            if (bt >= n_btiles) break;
            u32 col = (bt << 3) + group;
            u32 b0 = 0u;
            u32 b1 = 0u;
            u32 sfb = 0u;
            if (col < total_cols) {
                u32 mi = col >> 1;
                u32 tm = col & 1u;
                u64 slot = (u64)tm * (u64)m + (u64)mi;
                const u8* qc = q_codes + slot * row_code_bytes + ((u64)ch << 5);
                b0 = gl_ld_nc_u32(qc + (tid << 2));
                b1 = gl_ld_nc_u32(qc + 16u + (tid << 2));
                sfb = gl_ld_nc_u32(q_scales + slot * (u64)n_k64 + (u64)ch);
            }
            gl_mma_nvf4_16864(acc[bt], af, b0, b1, sfa, sfb);
        }
    }

    if (k_warp > 0u) {
#pragma unroll
        for (u32 bt = 0u; bt < 8u; ++bt) {
            if (bt >= n_btiles) break;
            u32 mi = (bt << 2) + tid;
            if (mi < m) {
                smem_part[r_tile][k_warp - 1u][group][mi] = acc[bt][0] + 0.25f * acc[bt][1];
                smem_part[r_tile][k_warp - 1u][group + 8u][mi] = acc[bt][2] + 0.25f * acc[bt][3];
            }
        }
    }
    __syncthreads();

    if (k_warp == 0u) {
        float ws = (mat_id == 1u)
            ? (w1_scale_val * (w1_scale_ptr ? *w1_scale_ptr : 1.0f))
            : (w0_scale_val * (w0_scale_ptr ? *w0_scale_ptr : 1.0f));
        u32 rg0 = n_base + group;
        u32 rg1 = rg0 + 8u;
#pragma unroll
        for (u32 bt = 0u; bt < 8u; ++bt) {
            if (bt >= n_btiles) break;
            u32 mi = (bt << 2) + tid;
            if (mi < m) {
                float sc = q_gs[mi] * ws;
                if (rg0 < n) {
                    float s0 = (acc[bt][0] + 0.25f * acc[bt][1])
                        + smem_part[r_tile][0][group][mi]
                        + smem_part[r_tile][1][group][mi]
                        + smem_part[r_tile][2][group][mi];
                    float val0 = s0 * sc;
                    if (epi_mode == 3u) {
                        ((float*)y)[((u64)mat_id * (u64)m + (u64)mi) * (u64)n + (u64)rg0] = val0;
                    } else {
                        u64 out_idx = (u64)mi * (u64)n + (u64)rg0;
                        if (epi_mode == 1u && residual) {
                            float rv = res_bf16
                                ? bf16_to_f32(((const u16*)residual)[out_idx])
                                : ((const float*)residual)[out_idx];
                            val0 += rv;
                        }
                        if (out_bf16) {
                            ((u16*)y)[out_idx] = f32_to_bf16(val0);
                        } else {
                            ((float*)y)[out_idx] = val0;
                        }
                    }
                }
                if (rg1 < n) {
                    float s1 = (acc[bt][2] + 0.25f * acc[bt][3])
                        + smem_part[r_tile][0][group + 8u][mi]
                        + smem_part[r_tile][1][group + 8u][mi]
                        + smem_part[r_tile][2][group + 8u][mi];
                    float val1 = s1 * sc;
                    if (epi_mode == 3u) {
                        ((float*)y)[((u64)mat_id * (u64)m + (u64)mi) * (u64)n + (u64)rg1] = val1;
                    } else {
                        u64 out_idx = (u64)mi * (u64)n + (u64)rg1;
                        if (epi_mode == 1u && residual) {
                            float rv = res_bf16
                                ? bf16_to_f32(((const u16*)residual)[out_idx])
                                : ((const float*)residual)[out_idx];
                            val1 += rv;
                        }
                        if (out_bf16) {
                            ((u16*)y)[out_idx] = f32_to_bf16(val1);
                        } else {
                            ((float*)y)[out_idx] = val1;
                        }
                    }
                }
            }
        }
    }
    gl_pdl_launch_dependents(pdl);
}

extern "C" __global__ void gl_nvfp4_swiglu_finish(
    const float* __restrict__ gu,
    void* __restrict__ y,
    u32 m,
    u32 n,
    u32 out_bf16,
    u32 pdl
) {
    gl_pdl_wait(pdl);
    u64 total = (u64)m * (u64)n;
    u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (idx < total) {
        float g = gu[idx];
        float u = gu[total + idx];
        float h = gl_silu_f32(g) * u;
        if (out_bf16) {
            ((u16*)y)[idx] = f32_to_bf16(h);
        } else {
            ((float*)y)[idx] = h;
        }
    }
    gl_pdl_launch_dependents(pdl);
}

struct GlAbl4HeaderDev {
    u32 hidden_size;
    u32 num_layers;
    u32 max_rank;
    float scale;
};

extern "C" __global__ __launch_bounds__(256) void gl_nvfp4_abl4_residual_epilogue(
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
    gl_pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= rows) {
        gl_pdl_launch_dependents(pdl);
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
        const GlAbl4HeaderDev* hdr = (const GlAbl4HeaderDev*)abl_slot;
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
    gl_pdl_launch_dependents(pdl);
}
"#;

pub struct GlimmerKernels<'a> {
    rt: &'a CudaRuntime,
    module: CuModule,
    embed_lookup: CuFunction,
    rms_norm: CuFunction,
    post_norm_add_next: CuFunction,
    qk_prep: CuFunction,
    swiglu_f32: CuFunction,
    add_f32: CuFunction,
    f32_to_bf16: CuFunction,
    softcap_rows: CuFunction,
    greedy_chunk: CuFunction,
    greedy_merge: CuFunction,
    dflash_top16_chunk: CuFunction,
    dflash_top16_merge: CuFunction,
    dflash_selector_walk: CuFunction,
    pub(crate) vis_patch_rows: CuFunction,
    pub(crate) vis_lanczos_h: CuFunction,
    pub(crate) vis_lanczos_v: CuFunction,
    pub(crate) vis_pos_ln_pre: CuFunction,
    pub(crate) vis_ln_bf16: CuFunction,
    pub(crate) vis_bias_res_ln_bf16: CuFunction,
    pub(crate) vis_ln_mx8: CuFunction,
    pub(crate) vis_mxfp8_to_bf16: CuFunction,
    pub(crate) vis_nvfp4_to_bf16: CuFunction,
    pub(crate) vis_bf16_up_gelu_mx8: CuFunction,
    pub(crate) vis_qkv_rope2d: CuFunction,
    pub(crate) vis_qkv_rope2d_bf16: CuFunction,
    pub(crate) vis_attn_hd96: CuFunction,
    pub(crate) vis_attn_hd96_tc: CuFunction,
    pub(crate) vis_bias_res: CuFunction,
    pub(crate) vis_bias_gelu_bf16: CuFunction,
    pub(crate) vis_quant_mx8_1term: CuFunction,
    pub(crate) vis_post_shuffle: CuFunction,
    pub(crate) vis_rms_inplace: CuFunction,
    nvfp4_quantize_act_decode: CuFunction,
    nvfp4_decode_gemv_m1_fused: CuFunction,
    nvfp4_decode_gemv_m1_splitk: CuFunction,
    nvfp4_decode_m1_splitk_reduce: CuFunction,
    nvfp4_decode_gemv_kernel: CuFunction,
    nvfp4_swiglu_finish: CuFunction,
    nvfp4_abl4_residual_epilogue: CuFunction,
    pub(crate) tree: tree_kernels::GlimmerTreeFuncs,
    pub(crate) d_wgemm_tickets: CuDevicePtr,
    pub(crate) farkv_copy_done: [CuEvent; 2],
    pub(crate) farkv_stage_free: [CuEvent; 2],
}

unsafe impl Send for GlimmerKernels<'_> {}
unsafe impl Sync for GlimmerKernels<'_> {}

pub(crate) fn load_glimmer_fn(
    rt: &CudaRuntime,
    module: CuModule,
    name: &'static str,
) -> Result<CuFunction, ModelError> {
    let cname = CString::new(name).unwrap();
    let mut f: CuFunction = std::ptr::null_mut();
    unsafe {
        check_cu((rt.api.cu_module_get_function)(
            &mut f,
            module,
            cname.as_ptr(),
        ))?;
        let mut local = 0i32;
        check_cu((rt.api.cu_func_get_attribute)(
            &mut local,
            CU_FUNC_ATTR_LOCAL_BYTES,
            f,
        ))?;
        if local != 0 {
            return Err(ModelError::InvalidConfig(format!(
                "kernel {name} spilled {local}B local memory"
            )));
        }
    }
    Ok(f)
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
impl<'a> GlimmerKernels<'a> {
    pub fn load(rt: &'a CudaRuntime, cache_dir: Option<&Path>) -> Result<Self, ModelError> {
        let nvrtc = NvrtcApi::load()?;
        let arch = if rt.info.cc_major == 12 && rt.info.cc_minor == 0 {
            "sm_120a".to_string()
        } else {
            format!("compute_{}{}", rt.info.cc_major, rt.info.cc_minor)
        };
        let full_src = format!(
            "{GLIMMER_KERNELS_SRC}\n{}",
            tree_kernels::GLIMMER_WGEMM_TREE_SRC
        );
        let prog = nvrtc.compile_cached_with_driver(
            &full_src,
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
        let d_wgemm_tickets = match rt.alloc_bytes(16_384) {
            Ok(ptr) => {
                if let Err(e) = rt.memset_async(ptr, 0, 16_384, rt.compute_stream) {
                    let _ = rt.free_bytes(ptr);
                    unsafe {
                        let _ = (rt.api.cu_module_unload)(module);
                    }
                    return Err(ModelError::Cuda(e));
                }
                ptr
            }
            Err(e) => {
                unsafe {
                    let _ = (rt.api.cu_module_unload)(module);
                }
                return Err(ModelError::Cuda(e));
            }
        };
        let mut farkv_evs: [CuEvent; 4] = [std::ptr::null_mut(); 4];
        for slot in &mut farkv_evs {
            match rt.create_event_disable_timing() {
                Ok(ev) => *slot = ev,
                Err(e) => {
                    for &prev in &farkv_evs {
                        if !prev.is_null() {
                            let _ = rt.destroy_event(prev);
                        }
                    }
                    let _ = rt.free_bytes(d_wgemm_tickets);
                    unsafe {
                        let _ = (rt.api.cu_module_unload)(module);
                    }
                    return Err(ModelError::Cuda(e));
                }
            }
        }
        let res = (|| -> Result<Self, ModelError> {
            let tree = tree_kernels::GlimmerTreeFuncs::load(rt, module)?;
            Ok(Self {
                rt,
                module,
                embed_lookup: load_glimmer_fn(rt, module, "glimmer_embed_lookup")?,
                rms_norm: load_glimmer_fn(rt, module, "glimmer_rms_norm")?,
                post_norm_add_next: load_glimmer_fn(rt, module, "glimmer_post_norm_add_next")?,
                qk_prep: load_glimmer_fn(rt, module, "glimmer_qk_prep")?,
                swiglu_f32: load_glimmer_fn(rt, module, "glimmer_swiglu_f32")?,
                add_f32: load_glimmer_fn(rt, module, "glimmer_add_f32")?,
                f32_to_bf16: load_glimmer_fn(rt, module, "glimmer_f32_to_bf16")?,
                softcap_rows: load_glimmer_fn(rt, module, "glimmer_softcap_rows")?,
                greedy_chunk: load_glimmer_fn(rt, module, "glimmer_greedy_chunk")?,
                greedy_merge: load_glimmer_fn(rt, module, "glimmer_greedy_merge")?,
                dflash_top16_chunk: load_glimmer_fn(rt, module, "glimmer_dflash_top16_chunk")?,
                dflash_top16_merge: load_glimmer_fn(rt, module, "glimmer_dflash_top16_merge")?,
                dflash_selector_walk: load_glimmer_fn(rt, module, "glimmer_dflash_selector_walk")?,
                vis_patch_rows: load_glimmer_fn(rt, module, "glimmer_vis_patch_rows")?,
                vis_lanczos_h: load_glimmer_fn(rt, module, "glimmer_vis_lanczos_h")?,
                vis_lanczos_v: load_glimmer_fn(rt, module, "glimmer_vis_lanczos_v")?,
                vis_pos_ln_pre: load_glimmer_fn(rt, module, "glimmer_vis_pos_ln_pre")?,
                vis_ln_bf16: load_glimmer_fn(rt, module, "glimmer_vis_ln_bf16")?,
                vis_bias_res_ln_bf16: load_glimmer_fn(rt, module, "glimmer_vis_bias_res_ln_bf16")?,
                vis_ln_mx8: load_glimmer_fn(rt, module, "glimmer_vis_ln_mx8")?,
                vis_mxfp8_to_bf16: load_glimmer_fn(rt, module, "glimmer_vis_mxfp8_to_bf16")?,
                vis_nvfp4_to_bf16: load_glimmer_fn(rt, module, "glimmer_vis_nvfp4_to_bf16")?,
                vis_bf16_up_gelu_mx8: load_glimmer_fn(rt, module, "glimmer_vis_bf16_up_gelu_mx8")?,
                vis_qkv_rope2d: load_glimmer_fn(rt, module, "glimmer_vis_qkv_rope2d")?,
                vis_qkv_rope2d_bf16: load_glimmer_fn(rt, module, "glimmer_vis_qkv_rope2d_bf16")?,
                vis_attn_hd96: load_glimmer_fn(rt, module, "glimmer_vis_attn_hd96")?,
                vis_attn_hd96_tc: load_glimmer_fn(rt, module, "glimmer_vis_attn_hd96_tc")?,
                vis_bias_res: load_glimmer_fn(rt, module, "glimmer_vis_bias_res")?,
                vis_bias_gelu_bf16: load_glimmer_fn(rt, module, "glimmer_vis_bias_gelu_bf16")?,
                vis_quant_mx8_1term: load_glimmer_fn(rt, module, "glimmer_vis_quant_mx8_1term")?,
                vis_post_shuffle: load_glimmer_fn(rt, module, "glimmer_vis_post_shuffle")?,
                vis_rms_inplace: load_glimmer_fn(rt, module, "glimmer_vis_rms_inplace")?,
                nvfp4_quantize_act_decode: load_glimmer_fn(
                    rt,
                    module,
                    "gl_nvfp4_quantize_act_decode",
                )?,
                nvfp4_decode_gemv_m1_fused: {
                    let f = load_glimmer_fn(rt, module, "gl_nvfp4_decode_gemv_m1_fused")?;
                    rt.set_func_max_dynamic_smem(f, 36_864)?;
                    f
                },
                nvfp4_decode_gemv_m1_splitk: load_glimmer_fn(
                    rt,
                    module,
                    "gl_nvfp4_decode_gemv_m1_splitk",
                )?,
                nvfp4_decode_m1_splitk_reduce: load_glimmer_fn(
                    rt,
                    module,
                    "gl_nvfp4_decode_m1_splitk_reduce",
                )?,
                nvfp4_decode_gemv_kernel: load_glimmer_fn(
                    rt,
                    module,
                    "gl_nvfp4_decode_gemv_kernel",
                )?,
                nvfp4_swiglu_finish: load_glimmer_fn(rt, module, "gl_nvfp4_swiglu_finish")?,
                nvfp4_abl4_residual_epilogue: load_glimmer_fn(
                    rt,
                    module,
                    "gl_nvfp4_abl4_residual_epilogue",
                )?,
                tree,
                d_wgemm_tickets,
                farkv_copy_done: [farkv_evs[0], farkv_evs[1]],
                farkv_stage_free: [farkv_evs[2], farkv_evs[3]],
            })
        })();
        if res.is_err() {
            for &ev in &farkv_evs {
                if !ev.is_null() {
                    let _ = rt.destroy_event(ev);
                }
            }
            let _ = rt.free_bytes(d_wgemm_tickets);
            unsafe {
                let _ = (rt.api.cu_module_unload)(module);
            }
        }
        res
    }

    pub fn kernel_resource_usage(&self) -> Vec<(&'static str, i32, i32, i32)> {
        let funcs: &[(&'static str, CuFunction)] = &[
            ("glimmer_embed_lookup", self.embed_lookup),
            ("glimmer_rms_norm", self.rms_norm),
            ("glimmer_post_norm_add_next", self.post_norm_add_next),
            ("glimmer_qk_prep", self.qk_prep),
            ("glimmer_swiglu_f32", self.swiglu_f32),
            ("glimmer_add_f32", self.add_f32),
            ("glimmer_f32_to_bf16", self.f32_to_bf16),
            ("glimmer_softcap_rows", self.softcap_rows),
            ("glimmer_greedy_chunk", self.greedy_chunk),
            ("glimmer_greedy_merge", self.greedy_merge),
            ("glimmer_dflash_top16_chunk", self.dflash_top16_chunk),
            ("glimmer_dflash_top16_merge", self.dflash_top16_merge),
            ("glimmer_dflash_selector_walk", self.dflash_selector_walk),
            ("glimmer_vis_patch_rows", self.vis_patch_rows),
            ("glimmer_vis_lanczos_h", self.vis_lanczos_h),
            ("glimmer_vis_lanczos_v", self.vis_lanczos_v),
            ("glimmer_vis_pos_ln_pre", self.vis_pos_ln_pre),
            ("glimmer_vis_ln_bf16", self.vis_ln_bf16),
            ("glimmer_vis_bias_res_ln_bf16", self.vis_bias_res_ln_bf16),
            ("glimmer_vis_ln_mx8", self.vis_ln_mx8),
            ("glimmer_vis_mxfp8_to_bf16", self.vis_mxfp8_to_bf16),
            ("glimmer_vis_nvfp4_to_bf16", self.vis_nvfp4_to_bf16),
            ("glimmer_vis_bf16_up_gelu_mx8", self.vis_bf16_up_gelu_mx8),
            ("glimmer_vis_qkv_rope2d", self.vis_qkv_rope2d),
            ("glimmer_vis_qkv_rope2d_bf16", self.vis_qkv_rope2d_bf16),
            ("glimmer_vis_attn_hd96", self.vis_attn_hd96),
            ("glimmer_vis_attn_hd96_tc", self.vis_attn_hd96_tc),
            ("glimmer_vis_bias_res", self.vis_bias_res),
            ("glimmer_vis_bias_gelu_bf16", self.vis_bias_gelu_bf16),
            ("glimmer_vis_quant_mx8_1term", self.vis_quant_mx8_1term),
            ("glimmer_vis_post_shuffle", self.vis_post_shuffle),
            ("glimmer_vis_rms_inplace", self.vis_rms_inplace),
            (
                "gl_nvfp4_quantize_act_decode",
                self.nvfp4_quantize_act_decode,
            ),
            (
                "gl_nvfp4_decode_gemv_m1_fused",
                self.nvfp4_decode_gemv_m1_fused,
            ),
            (
                "gl_nvfp4_decode_gemv_m1_splitk",
                self.nvfp4_decode_gemv_m1_splitk,
            ),
            (
                "gl_nvfp4_decode_m1_splitk_reduce",
                self.nvfp4_decode_m1_splitk_reduce,
            ),
            ("gl_nvfp4_decode_gemv_kernel", self.nvfp4_decode_gemv_kernel),
            ("gl_nvfp4_swiglu_finish", self.nvfp4_swiglu_finish),
            (
                "gl_nvfp4_abl4_residual_epilogue",
                self.nvfp4_abl4_residual_epilogue,
            ),
        ];
        let mut out = Vec::with_capacity(funcs.len());
        for &(name, f) in funcs {
            let mut regs = 0i32;
            let mut local = 0i32;
            let mut smem = 0i32;
            unsafe {
                let _ = (self.rt.api.cu_func_get_attribute)(&mut regs, CU_FUNC_ATTR_NUM_REGS, f);
                let _ =
                    (self.rt.api.cu_func_get_attribute)(&mut local, CU_FUNC_ATTR_LOCAL_BYTES, f);
                let _ =
                    (self.rt.api.cu_func_get_attribute)(&mut smem, CU_FUNC_ATTR_SHARED_BYTES, f);
            }
            out.push((name, regs, local, smem));
        }
        self.tree.push_resource_usage(self.rt, &mut out);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_embed_lookup(
        &self,
        stream: CuStream,
        mut embed_planes: CuDevicePtr,
        mut embed_scale: f32,
        mut token_ids: CuDevicePtr,
        mut skip_mask: CuDevicePtr,
        mut out_x: CuDevicePtr,
        mut rows: u32,
        mut vocab_rows: u32,
        mut hidden_size: u32,
        mut rms_eps: f32,
    ) -> Result<(), CudaError> {
        if rows == 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 9] = [
            &mut embed_planes as *mut CuDevicePtr as *mut c_void,
            &mut embed_scale as *mut f32 as *mut c_void,
            &mut token_ids as *mut CuDevicePtr as *mut c_void,
            &mut skip_mask as *mut CuDevicePtr as *mut c_void,
            &mut out_x as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut vocab_rows as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
            &mut rms_eps as *mut f32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, true);
        unsafe { cfg.launch(self.rt, self.embed_lookup, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rms_norm(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut out: CuDevicePtr,
        mut rows: u32,
        mut hidden_size: u32,
        mut eps: f32,
        out_bf16: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 {
            return Ok(());
        }
        let mut aux: CuDevicePtr = 0;
        let mut ob = u32::from(out_bf16);
        let mut args: [*mut c_void; 8] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut aux as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut ob as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, true);
        unsafe { cfg.launch(self.rt, self.rms_norm, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rms_norm_dual(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut w: CuDevicePtr,
        mut out_f32: CuDevicePtr,
        mut out_bf16_aux: CuDevicePtr,
        mut rows: u32,
        mut hidden_size: u32,
        mut eps: f32,
    ) -> Result<(), CudaError> {
        if rows == 0 {
            return Ok(());
        }
        let mut ob = 0u32;
        let mut args: [*mut c_void; 8] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut w as *mut CuDevicePtr as *mut c_void,
            &mut out_f32 as *mut CuDevicePtr as *mut c_void,
            &mut out_bf16_aux as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut ob as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, true);
        unsafe { cfg.launch(self.rt, self.rms_norm, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_post_norm_add_next(
        &self,
        stream: CuStream,
        mut x: CuDevicePtr,
        mut sub: CuDevicePtr,
        mut post_w: CuDevicePtr,
        mut next_w: CuDevicePtr,
        mut next_out: CuDevicePtr,
        mut rows: u32,
        mut hidden_size: u32,
        mut post_eps: f32,
        mut next_eps: f32,
        next_bf16: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 {
            return Ok(());
        }
        let mut nb = u32::from(next_bf16);
        let mut args: [*mut c_void; 10] = [
            &mut x as *mut CuDevicePtr as *mut c_void,
            &mut sub as *mut CuDevicePtr as *mut c_void,
            &mut post_w as *mut CuDevicePtr as *mut c_void,
            &mut next_w as *mut CuDevicePtr as *mut c_void,
            &mut next_out as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut hidden_size as *mut u32 as *mut c_void,
            &mut post_eps as *mut f32 as *mut c_void,
            &mut next_eps as *mut f32 as *mut c_void,
            &mut nb as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, true);
        unsafe { cfg.launch(self.rt, self.post_norm_add_next, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_qk_prep(
        &self,
        stream: CuStream,
        mut qgkv: CuDevicePtr,
        mut positions: CuDevicePtr,
        mut q_out: CuDevicePtr,
        mut k_out: CuDevicePtr,
        mut v_out: CuDevicePtr,
        mut rows: u32,
        mut n_head: u32,
        mut n_kv: u32,
        mut qg_stride: u32,
        mut rotary_dim: u32,
        mut rms_eps: f32,
        mut rope_theta: f32,
    ) -> Result<(), CudaError> {
        if rows == 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 12] = [
            &mut qgkv as *mut CuDevicePtr as *mut c_void,
            &mut positions as *mut CuDevicePtr as *mut c_void,
            &mut q_out as *mut CuDevicePtr as *mut c_void,
            &mut k_out as *mut CuDevicePtr as *mut c_void,
            &mut v_out as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut n_head as *mut u32 as *mut c_void,
            &mut n_kv as *mut u32 as *mut c_void,
            &mut qg_stride as *mut u32 as *mut c_void,
            &mut rotary_dim as *mut u32 as *mut c_void,
            &mut rms_eps as *mut f32 as *mut c_void,
            &mut rope_theta as *mut f32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, true);
        unsafe { cfg.launch(self.rt, self.qk_prep, stream, &mut args) }
    }

    pub fn launch_swiglu_f32(
        &self,
        stream: CuStream,
        mut gate: CuDevicePtr,
        mut up: CuDevicePtr,
        mut out: CuDevicePtr,
        mut count: u64,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let grid = count.div_ceil(256) as u32;
        let mut args: [*mut c_void; 4] = [
            &mut gate as *mut CuDevicePtr as *mut c_void,
            &mut up as *mut CuDevicePtr as *mut c_void,
            &mut out as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u64 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.swiglu_f32,
                grid,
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

    pub fn launch_add_f32(
        &self,
        stream: CuStream,
        mut dst: CuDevicePtr,
        mut src: CuDevicePtr,
        mut count: u64,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let grid = count.div_ceil(256) as u32;
        let mut args: [*mut c_void; 3] = [
            &mut dst as *mut CuDevicePtr as *mut c_void,
            &mut src as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u64 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid, 1, 1], [256, 1, 1], 0, true);
        unsafe { cfg.launch(self.rt, self.add_f32, stream, &mut args) }
    }

    pub fn launch_f32_to_bf16(
        &self,
        stream: CuStream,
        mut src: CuDevicePtr,
        mut dst: CuDevicePtr,
        mut count: u64,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        let grid = count.div_ceil(256) as u32;
        let mut args: [*mut c_void; 3] = [
            &mut src as *mut CuDevicePtr as *mut c_void,
            &mut dst as *mut CuDevicePtr as *mut c_void,
            &mut count as *mut u64 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([grid, 1, 1], [256, 1, 1], 0, true);
        unsafe { cfg.launch(self.rt, self.f32_to_bf16, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_softcap_rows(
        &self,
        stream: CuStream,
        mut hraw: CuDevicePtr,
        mut logits: CuDevicePtr,
        mut rows: u32,
        mut vocab_size: u32,
        mut ld_hraw: u32,
        mut mult: f32,
        mut softcap: f32,
    ) -> Result<(), CudaError> {
        if rows == 0 || vocab_size == 0 {
            return Ok(());
        }
        let grid_x = vocab_size.div_ceil(256);
        let mut args: [*mut c_void; 7] = [
            &mut hraw as *mut CuDevicePtr as *mut c_void,
            &mut logits as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut vocab_size as *mut u32 as *mut c_void,
            &mut ld_hraw as *mut u32 as *mut c_void,
            &mut mult as *mut f32 as *mut c_void,
            &mut softcap as *mut f32 as *mut c_void,
        ];
        unsafe {
            check_cu((self.rt.api.cu_launch_kernel)(
                self.softcap_rows,
                grid_x,
                rows,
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
    pub fn launch_greedy_rows(
        &self,
        stream: CuStream,
        hraw: CuDevicePtr,
        banned: CuDevicePtr,
        num_banned: u32,
        part_max: CuDevicePtr,
        part_sum: CuDevicePtr,
        part_id: CuDevicePtr,
        out_ids: CuDevicePtr,
        out_pmax: CuDevicePtr,
        rows: u32,
        vocab_size: u32,
        ld_hraw: u32,
        mult: f32,
        softcap: f32,
    ) -> Result<(), CudaError> {
        self.launch_greedy_rows_per_seg(
            stream, hraw, banned, num_banned, 0, rows, part_max, part_sum, part_id, out_ids,
            out_pmax, rows, vocab_size, ld_hraw, mult, softcap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_greedy_rows_per_seg(
        &self,
        stream: CuStream,
        mut hraw: CuDevicePtr,
        mut banned: CuDevicePtr,
        num_banned0: u32,
        num_banned1: u32,
        seg0_rows: u32,
        mut part_max: CuDevicePtr,
        mut part_sum: CuDevicePtr,
        mut part_id: CuDevicePtr,
        mut out_ids: CuDevicePtr,
        mut out_pmax: CuDevicePtr,
        mut rows: u32,
        mut vocab_size: u32,
        mut ld_hraw: u32,
        mut mult: f32,
        mut softcap: f32,
    ) -> Result<(), CudaError> {
        if rows == 0 || vocab_size == 0 {
            return Ok(());
        }
        let chunks_usize = (vocab_size as usize).div_ceil(GLIMMER_LOGPROB_CHUNK);
        if chunks_usize > GLIMMER_MAX_LOGPROB_CHUNKS {
            return Err(CudaError::InvalidArg(format!(
                "vocab_size {vocab_size} requires {chunks_usize} chunks > max {}",
                GLIMMER_MAX_LOGPROB_CHUNKS
            )));
        }
        let mut num_chunks = chunks_usize as u32;
        let mut banned_meta =
            (num_banned0.min(16) & 0xff) | ((num_banned1.min(16) & 0xff) << 8) | (seg0_rows << 16);
        let mut c_args: [*mut c_void; 12] = [
            &mut hraw as *mut CuDevicePtr as *mut c_void,
            &mut banned as *mut CuDevicePtr as *mut c_void,
            &mut banned_meta as *mut u32 as *mut c_void,
            &mut part_max as *mut CuDevicePtr as *mut c_void,
            &mut part_sum as *mut CuDevicePtr as *mut c_void,
            &mut part_id as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut vocab_size as *mut u32 as *mut c_void,
            &mut ld_hraw as *mut u32 as *mut c_void,
            &mut num_chunks as *mut u32 as *mut c_void,
            &mut mult as *mut f32 as *mut c_void,
            &mut softcap as *mut f32 as *mut c_void,
        ];
        let c_cfg = PdlLaunchConfig::new([num_chunks, rows, 1], [256, 1, 1], 0, true);
        unsafe {
            c_cfg.launch(self.rt, self.greedy_chunk, stream, &mut c_args)?;
        }
        let mut m_args: [*mut c_void; 7] = [
            &mut part_max as *mut CuDevicePtr as *mut c_void,
            &mut part_sum as *mut CuDevicePtr as *mut c_void,
            &mut part_id as *mut CuDevicePtr as *mut c_void,
            &mut out_ids as *mut CuDevicePtr as *mut c_void,
            &mut out_pmax as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut num_chunks as *mut u32 as *mut c_void,
        ];
        let m_cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, true);
        unsafe { m_cfg.launch(self.rt, self.greedy_merge, stream, &mut m_args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash_top16(
        &self,
        stream: CuStream,
        mut hraw: CuDevicePtr,
        mut part_max: CuDevicePtr,
        mut part_sum: CuDevicePtr,
        mut part_ids: CuDevicePtr,
        mut part_vals: CuDevicePtr,
        mut out_ids: CuDevicePtr,
        mut out_lps: CuDevicePtr,
        mut rows: u32,
        mut vocab_size: u32,
        mut ld_hraw: u32,
        mut top_k: u32,
    ) -> Result<(), CudaError> {
        if rows == 0 || vocab_size == 0 {
            return Ok(());
        }
        let chunks_usize = (vocab_size as usize).div_ceil(GLIMMER_LOGPROB_CHUNK);
        if chunks_usize > GLIMMER_MAX_LOGPROB_CHUNKS {
            return Err(CudaError::InvalidArg(format!(
                "dflash vocab_size {vocab_size} requires {chunks_usize} chunks > max {}",
                GLIMMER_MAX_LOGPROB_CHUNKS
            )));
        }
        let mut num_chunks = chunks_usize as u32;
        let mut c_args: [*mut c_void; 10] = [
            &mut hraw as *mut CuDevicePtr as *mut c_void,
            &mut part_max as *mut CuDevicePtr as *mut c_void,
            &mut part_sum as *mut CuDevicePtr as *mut c_void,
            &mut part_ids as *mut CuDevicePtr as *mut c_void,
            &mut part_vals as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut vocab_size as *mut u32 as *mut c_void,
            &mut ld_hraw as *mut u32 as *mut c_void,
            &mut num_chunks as *mut u32 as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
        ];
        let c_cfg = PdlLaunchConfig::new([num_chunks, rows, 1], [256, 1, 1], 0, true);
        unsafe {
            c_cfg.launch(self.rt, self.dflash_top16_chunk, stream, &mut c_args)?;
        }
        let mut m_args: [*mut c_void; 9] = [
            &mut part_max as *mut CuDevicePtr as *mut c_void,
            &mut part_sum as *mut CuDevicePtr as *mut c_void,
            &mut part_ids as *mut CuDevicePtr as *mut c_void,
            &mut part_vals as *mut CuDevicePtr as *mut c_void,
            &mut out_ids as *mut CuDevicePtr as *mut c_void,
            &mut out_lps as *mut CuDevicePtr as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut num_chunks as *mut u32 as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
        ];
        let m_cfg = PdlLaunchConfig::new([rows, 1, 1], [256, 1, 1], 0, true);
        unsafe { m_cfg.launch(self.rt, self.dflash_top16_merge, stream, &mut m_args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash_selector_walk(
        &self,
        stream: CuStream,
        mut top_ids: CuDevicePtr,
        mut top_lps: CuDevicePtr,
        mut sel_h: CuDevicePtr,
        mut pred: CuDevicePtr,
        mut succ: CuDevicePtr,
        mut anchor_tokens: CuDevicePtr,
        mut pos0_dev: CuDevicePtr,
        mut out_draft_ids: CuDevicePtr,
        mut out_draft_confs: CuDevicePtr,
        mut out_verify_tokens: CuDevicePtr,
        mut out_verify_positions: CuDevicePtr,
        mut num_segments: u32,
        mut rows_per_seg: u32,
        mut depth: u32,
        mut top_k: u32,
        mut rank: u32,
        mut vocab_size: u32,
    ) -> Result<(), CudaError> {
        if num_segments == 0 || depth == 0 {
            return Ok(());
        }
        let mut args: [*mut c_void; 17] = [
            &mut top_ids as *mut CuDevicePtr as *mut c_void,
            &mut top_lps as *mut CuDevicePtr as *mut c_void,
            &mut sel_h as *mut CuDevicePtr as *mut c_void,
            &mut pred as *mut CuDevicePtr as *mut c_void,
            &mut succ as *mut CuDevicePtr as *mut c_void,
            &mut anchor_tokens as *mut CuDevicePtr as *mut c_void,
            &mut pos0_dev as *mut CuDevicePtr as *mut c_void,
            &mut out_draft_ids as *mut CuDevicePtr as *mut c_void,
            &mut out_draft_confs as *mut CuDevicePtr as *mut c_void,
            &mut out_verify_tokens as *mut CuDevicePtr as *mut c_void,
            &mut out_verify_positions as *mut CuDevicePtr as *mut c_void,
            &mut num_segments as *mut u32 as *mut c_void,
            &mut rows_per_seg as *mut u32 as *mut c_void,
            &mut depth as *mut u32 as *mut c_void,
            &mut top_k as *mut u32 as *mut c_void,
            &mut rank as *mut u32 as *mut c_void,
            &mut vocab_size as *mut u32 as *mut c_void,
        ];
        let cfg = PdlLaunchConfig::new([num_segments, 1, 1], [64, 1, 1], 0, true);
        unsafe { cfg.launch(self.rt, self.dflash_selector_walk, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nvfp4_wgemm_multi(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        x_dtype: DType,
        mats: &[tree_kernels::WgemmMatrixSpec],
        m: u32,
        k: u32,
        y_dtype: DType,
        scratch: CuDevicePtr,
        scratch_bytes: usize,
        enable_pdl: bool,
    ) -> Result<(), CudaError> {
        if m == 0 || k == 0 || mats.is_empty() {
            return Ok(());
        }
        let out_bf16 = match y_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "nvfp4_wgemm_multi unsupported y_dtype {other:?}"
                )));
            }
        };
        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let (act_bf16, act_bytes) = match x_dtype {
            DType::Bf16 => (x, 0usize),
            DType::F32 => {
                let need = align256((m as usize) * (k as usize) * 2);
                if scratch == 0 || scratch_bytes < need {
                    return Err(CudaError::InvalidArg(format!(
                        "nvfp4_wgemm_multi scratch {} < {need}",
                        scratch_bytes
                    )));
                }
                self.launch_f32_to_bf16(stream, x, scratch, (m as u64) * (k as u64))?;
                (scratch, need)
            }
            other => {
                return Err(CudaError::Unsupported(format!(
                    "nvfp4_wgemm_multi unsupported x_dtype {other:?}"
                )));
            }
        };
        let can_tma = self.rt.api.cu_tensor_map_encode_tiled.is_some()
            && mats.len() <= 3
            && k.is_multiple_of(256)
            && mats
                .iter()
                .all(|ms| ms.rows.is_multiple_of(128) && (ms.w_ptr & 15) == 0);
        if can_tma {
            let partial_ptr = scratch + act_bytes as u64;
            let partial_bytes = scratch_bytes.saturating_sub(act_bytes);
            self.tree.launch_wgemm_tma(
                self.rt,
                stream,
                act_bf16,
                mats,
                false,
                0,
                m,
                k,
                0,
                0,
                out_bf16,
                partial_ptr,
                partial_bytes,
                self.d_wgemm_tickets,
                enable_pdl,
            )
        } else {
            let mut pdl = u32::from(enable_pdl);
            let mut zero_ptr: CuDevicePtr = 0;
            let mut one_f = 1.0f32;
            let mut epi = 0u32;
            let mut rb = 0u32;
            let mut ob = out_bf16;
            let mut mm = m;
            let mut kk = k;
            for ms in mats {
                let mut w0 = ms.w_ptr;
                let mut sp0 = ms.scale_ptr;
                let mut sv0 = ms.scale_val;
                let mut y0 = ms.y_ptr;
                let mut nn = ms.rows;
                let mut act_arg = act_bf16;
                let mut args: [*mut c_void; 16] = [
                    &mut act_arg as *mut CuDevicePtr as *mut c_void,
                    &mut w0 as *mut CuDevicePtr as *mut c_void,
                    &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                    &mut sp0 as *mut CuDevicePtr as *mut c_void,
                    &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                    &mut sv0 as *mut f32 as *mut c_void,
                    &mut one_f as *mut f32 as *mut c_void,
                    &mut zero_ptr as *mut CuDevicePtr as *mut c_void,
                    &mut y0 as *mut CuDevicePtr as *mut c_void,
                    &mut mm as *mut u32 as *mut c_void,
                    &mut nn as *mut u32 as *mut c_void,
                    &mut kk as *mut u32 as *mut c_void,
                    &mut epi as *mut u32 as *mut c_void,
                    &mut rb as *mut u32 as *mut c_void,
                    &mut ob as *mut u32 as *mut c_void,
                    &mut pdl as *mut u32 as *mut c_void,
                ];
                let cfg = PdlLaunchConfig::new([nn.div_ceil(64), 1, 1], [128, 1, 1], 0, enable_pdl);
                unsafe {
                    cfg.launch(self.rt, self.tree.wgemm_fallback, stream, &mut args)?;
                }
            }
            Ok(())
        }
    }

    pub fn nvfp4_decode_gemv(
        &self,
        _kernels: &KernelLibrary<'_>,
        stream: CuStream,
        mut p: NvFp4DecodeGemvParams,
    ) -> Result<(), CudaError> {
        if p.m == 0 || p.n == 0 || p.k == 0 {
            return Ok(());
        }
        if p.m > 32 || !p.k.is_multiple_of(64) {
            return Err(CudaError::InvalidArg(format!(
                "nvfp4_decode_gemv expects m in 1..=32 and k%64==0, got m={} k={}",
                p.m, p.k
            )));
        }
        let out_bf16 = match p.y_dtype {
            DType::Bf16 => 1u32,
            DType::F32 => 0u32,
            other => {
                return Err(CudaError::Unsupported(format!(
                    "nvfp4_decode_gemv unsupported y_dtype {other:?}"
                )));
            }
        };

        let (
            epi_mode,
            mut residual_ptr,
            mut res_bf16,
            mut w1_ptr,
            mut w1_scale_ptr,
            mut w1_scale_val,
        ) = match p.epilogue {
            NvFp4Epilogue::Plain => (0u32, 0u64, 0u32, 0u64, 0u64, 1.0f32),
            NvFp4Epilogue::ResidualAdd {
                residual,
                residual_dtype,
            } => {
                let rb = match residual_dtype {
                    DType::Bf16 => 1u32,
                    DType::F32 => 0u32,
                    other => {
                        return Err(CudaError::Unsupported(format!(
                            "nvfp4_decode_gemv unsupported residual_dtype {other:?}"
                        )));
                    }
                };
                (1u32, residual, rb, 0u64, 0u64, 1.0f32)
            }
            NvFp4Epilogue::Abl4 { residual_dtype, .. } => {
                let rb = match residual_dtype {
                    DType::Bf16 => 1u32,
                    DType::F32 => 0u32,
                    other => {
                        return Err(CudaError::Unsupported(format!(
                            "nvfp4_decode_gemv unsupported residual_dtype {other:?}"
                        )));
                    }
                };
                (2u32, 0u64, rb, 0u64, 0u64, 1.0f32)
            }
            NvFp4Epilogue::SwiGlu {
                w_up,
                w_up_scale_ptr,
                w_up_scale,
            } => (3u32, 0u64, 0u32, w_up, w_up_scale_ptr, w_up_scale),
        };

        let align256 = |v: usize| -> usize { (v + 255) & !255 };
        let act_bytes = match p.x_dtype {
            DType::Bf16 => 0usize,
            DType::F32 => align256((p.m as usize) * (p.k as usize) * 2),
            other => {
                return Err(CudaError::Unsupported(format!(
                    "nvfp4_decode_gemv unsupported x_dtype {other:?}"
                )));
            }
        };
        let is_abl4 = epi_mode == 2;
        let is_swiglu = epi_mode == 3;
        let tmp_y_bytes = if is_abl4 {
            align256((p.m as usize) * (p.n as usize) * 4)
        } else {
            0usize
        };
        let abl4_part_bytes = if is_abl4 {
            align256((p.n.div_ceil(256) as usize).max(1) * 32 * 64 * 4)
        } else {
            0usize
        };
        let base_need = act_bytes + tmp_y_bytes + abl4_part_bytes;
        if base_need > 0 && (p.scratch == 0 || p.scratch_bytes < base_need) {
            return Err(CudaError::InvalidArg(format!(
                "nvfp4_decode_gemv scratch {} < required {}",
                p.scratch_bytes, base_need
            )));
        }

        let mut act_bf16 = if p.x_dtype == DType::Bf16 {
            p.x
        } else {
            self.launch_f32_to_bf16(stream, p.x, p.scratch, (p.m as u64) * (p.k as u64))?;
            p.scratch
        };
        let mut gemm_out_ptr = if is_abl4 {
            p.scratch + act_bytes as u64
        } else {
            p.y
        };
        let abl4_part_ptr = p.scratch + (act_bytes + tmp_y_bytes) as u64;
        let partial_ptr = p.scratch + base_need as u64;
        let partial_bytes = p.scratch_bytes.saturating_sub(base_need);
        let mut gemm_out_bf16 = if is_abl4 { 0u32 } else { out_bf16 };
        let mut gemm_epi = if is_abl4 { 0u32 } else { epi_mode };

        let can_tma = self.rt.api.cu_tensor_map_encode_tiled.is_some()
            && p.n.is_multiple_of(128)
            && p.k.is_multiple_of(256)
            && (p.w & 15) == 0
            && (!is_swiglu || (w1_ptr & 15) == 0);

        if can_tma {
            if is_swiglu {
                let mats = [
                    tree_kernels::WgemmMatrixSpec {
                        w_ptr: p.w,
                        scale_ptr: p.w_scale_ptr,
                        scale_val: p.w_scale,
                        rows: p.n,
                        y_ptr: gemm_out_ptr,
                        ld_y: p.n,
                        residual_ptr: 0,
                    },
                    tree_kernels::WgemmMatrixSpec {
                        w_ptr: w1_ptr,
                        scale_ptr: w1_scale_ptr,
                        scale_val: w1_scale_val,
                        rows: p.n,
                        y_ptr: 0,
                        ld_y: p.n,
                        residual_ptr: 0,
                    },
                ];
                self.tree.launch_wgemm_tma(
                    self.rt,
                    stream,
                    act_bf16,
                    &mats,
                    true,
                    0,
                    p.m,
                    p.k,
                    3,
                    0,
                    gemm_out_bf16,
                    partial_ptr,
                    partial_bytes,
                    self.d_wgemm_tickets,
                    p.enable_pdl,
                )?;
            } else {
                let mats = [tree_kernels::WgemmMatrixSpec {
                    w_ptr: p.w,
                    scale_ptr: p.w_scale_ptr,
                    scale_val: p.w_scale,
                    rows: p.n,
                    y_ptr: gemm_out_ptr,
                    ld_y: p.n,
                    residual_ptr,
                }];
                self.tree.launch_wgemm_tma(
                    self.rt,
                    stream,
                    act_bf16,
                    &mats,
                    false,
                    0,
                    p.m,
                    p.k,
                    gemm_epi,
                    res_bf16,
                    gemm_out_bf16,
                    partial_ptr,
                    partial_bytes,
                    self.d_wgemm_tickets,
                    p.enable_pdl,
                )?;
            }
        } else {
            let mut pdl = u32::from(p.enable_pdl);
            let mut args: [*mut c_void; 16] = [
                &mut act_bf16 as *mut CuDevicePtr as *mut c_void,
                &mut p.w as *mut CuDevicePtr as *mut c_void,
                &mut w1_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale_ptr as *mut CuDevicePtr as *mut c_void,
                &mut w1_scale_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.w_scale as *mut f32 as *mut c_void,
                &mut w1_scale_val as *mut f32 as *mut c_void,
                &mut residual_ptr as *mut CuDevicePtr as *mut c_void,
                &mut gemm_out_ptr as *mut CuDevicePtr as *mut c_void,
                &mut p.m as *mut u32 as *mut c_void,
                &mut p.n as *mut u32 as *mut c_void,
                &mut p.k as *mut u32 as *mut c_void,
                &mut gemm_epi as *mut u32 as *mut c_void,
                &mut res_bf16 as *mut u32 as *mut c_void,
                &mut gemm_out_bf16 as *mut u32 as *mut c_void,
                &mut pdl as *mut u32 as *mut c_void,
            ];
            let cfg = PdlLaunchConfig::new([p.n.div_ceil(64), 1, 1], [128, 1, 1], 0, p.enable_pdl);
            unsafe {
                cfg.launch(self.rt, self.tree.wgemm_fallback, stream, &mut args)?;
            }
        }

        if let NvFp4Epilogue::Abl4 {
            abl_slot,
            layer_index,
            site,
            scale_override,
            residual,
            ..
        } = p.epilogue
        {
            self.tree.launch_batched_abl4(
                self.rt,
                stream,
                gemm_out_ptr,
                residual,
                abl_slot,
                abl4_part_ptr,
                p.y,
                layer_index,
                site,
                p.m,
                p.n,
                scale_override,
                res_bf16,
                out_bf16,
                p.enable_pdl,
            )?;
        }
        Ok(())
    }
}

impl Drop for GlimmerKernels<'_> {
    fn drop(&mut self) {
        for ev in self.farkv_copy_done {
            if !ev.is_null() {
                let _ = self.rt.destroy_event(ev);
            }
        }
        for ev in self.farkv_stage_free {
            if !ev.is_null() {
                let _ = self.rt.destroy_event(ev);
            }
        }
        if self.d_wgemm_tickets != 0 {
            let _ = self.rt.free_bytes(self.d_wgemm_tickets);
        }
        if !self.module.is_null() {
            unsafe {
                let _ = (self.rt.api.cu_module_unload)(self.module);
            }
        }
    }
}
