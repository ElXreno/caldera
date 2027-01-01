pub const SM120_DFLASH2_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;
#define INFINITY (__uint_as_float(0x7f800000u))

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

__device__ __forceinline__ float e4m3_to_f32(u8 b) {
    u16 pair = (u16)b;
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    u16 h0 = (u16)(h2 & 0xffffu);
    return f16_to_f32(h0);
}

__device__ __forceinline__ void e2m1x2_to_f32x2(u8 code_byte, float& lo, float& hi) {
    u32 h2;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    u16 c = (u16)code_byte;
    asm("{ .reg .b8 t, pad; mov.b16 {t, pad}, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(h2) : "h"(c));
#else
    u32 c = (u32)code_byte;
    u32 sel = (c & 7u) | ((c & 0x70u));
    u32 hb = __byte_perm(0x3e3c3800u, 0x46444240u, sel);
    hb |= ((c & 8u) << 4) | ((c & 0x80u) << 8);
    h2 = __byte_perm(hb, 0u, 0x1404u);
#endif
    lo = f16_to_f32((u16)(h2 & 0xffffu));
    hi = f16_to_f32((u16)(h2 >> 16));
}

__device__ __forceinline__ u64 df2_nvfp4_plane_scale_off(u32 row, u32 k64, u32 n_k64) {
    return (((u64)(row >> 7) * (u64)n_k64 + (u64)k64) << 9)
         + (u64)((row & 31u) << 4)
         + (u64)(((row >> 5) & 3u) << 2);
}

__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma16816_f16(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

__device__ __forceinline__ float ld_elem(const void* p, u64 idx, u32 is_bf16) {
    return is_bf16 ? bf16_to_f32(((const u16*)p)[idx]) : ((const float*)p)[idx];
}

__device__ __forceinline__ void st_elem(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16) {
        ((u16*)p)[idx] = f32_to_bf16(v);
    } else {
        ((float*)p)[idx] = v;
    }
}

extern "C" __global__ __launch_bounds__(256) void dflash2_dyn_conv2(
    const void* __restrict__ x,
    const void* __restrict__ prev_x,
    const float* __restrict__ base,
    const void* __restrict__ dyn_w,
    const void* residual,
    void* out,
    u32 total_rows,
    u32 block_len,
    u32 hidden_size,
    u32 conv_group,
    u32 ld_x,
    u32 ld_dyn,
    u32 ld_res,
    u32 ld_out,
    u32 base_offset,
    u32 dyn_col_offset,
    u32 add_residual,
    u32 x_bf16,
    u32 dyn_bf16,
    u32 res_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    u32 row = blockIdx.y;
    if (row >= total_rows) {
        return;
    }
    u32 bw = block_len ? block_len : total_rows;
    u32 seg = row / bw;
    u32 t_in_block = row - seg * bw;
    u32 groups = hidden_size / conv_group;

    u64 sx = ld_x ? (u64)ld_x : (u64)hidden_size;
    u64 sd = ld_dyn ? (u64)ld_dyn : (u64)(2u * groups);
    u64 sr = ld_res ? (u64)ld_res : (u64)hidden_size;
    u64 so = ld_out ? (u64)ld_out : (u64)hidden_size;

    const float* b0_ptr = base + (u64)base_offset;
    const float* b1_ptr = b0_ptr + (u64)hidden_size;
    const void* res_src = residual ? residual : out;

    u32 c = blockIdx.x * 256u + threadIdx.x;
    if (c < hidden_size) {
        u32 g = c / conv_group;
        float d0 = ld_elem(dyn_w, (u64)row * sd + (u64)dyn_col_offset + (u64)g, dyn_bf16);
        float w0 = b0_ptr[c] + d0;
        float x_cur = ld_elem(x, (u64)row * sx + (u64)c, x_bf16);
        float acc = w0 * x_cur;
        if (t_in_block > 0u) {
            float d1 = ld_elem(dyn_w, (u64)row * sd + (u64)dyn_col_offset + (u64)groups + (u64)g, dyn_bf16);
            float w1 = b1_ptr[c] + d1;
            float x_prev = ld_elem(x, (u64)(row - 1u) * sx + (u64)c, x_bf16);
            acc = fmaf(w1, x_prev, acc);
        } else if (prev_x) {
            float d1 = ld_elem(dyn_w, (u64)row * sd + (u64)dyn_col_offset + (u64)groups + (u64)g, dyn_bf16);
            float w1 = b1_ptr[c] + d1;
            float x_prev = ld_elem(prev_x, (u64)seg * (u64)hidden_size + (u64)c, x_bf16);
            acc = fmaf(w1, x_prev, acc);
        }
        if (add_residual && res_src) {
            acc += ld_elem(res_src, (u64)row * sr + (u64)c, res_bf16);
        }
        st_elem(out, (u64)row * so + (u64)c, acc, out_bf16);
    }
}

extern "C" __global__ __launch_bounds__(256) void dflash2_window_gather(
    const void* __restrict__ src,
    const u32* __restrict__ row_indices,
    const float* __restrict__ norm_weight,
    void* dst,
    u32 num_rows,
    u32 hidden_size,
    u32 src_row_offset,
    u32 src_stride,
    u32 dst_col_offset,
    u32 dst_stride,
    float eps,
    u32 apply_norm,
    u32 accum_mode,
    u32 src_bf16,
    u32 dst_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    __shared__ float wsum[8];
    __shared__ float s_inv;

    u32 r = blockIdx.x;
    if (r >= num_rows) {
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;

    u32 src_r = row_indices ? row_indices[r] : (src_row_offset + r);
    u64 ss = src_stride ? (u64)src_stride : (u64)hidden_size;
    u64 ds = dst_stride ? (u64)dst_stride : (u64)hidden_size;

    float inv = 1.0f;
    if (apply_norm) {
        float sq = 0.0f;
        for (u32 c = tid; c < hidden_size; c += 256u) {
            float v = ld_elem(src, (u64)src_r * ss + (u64)c, src_bf16);
            if (accum_mode == 1u) {
                v += ld_elem(dst, (u64)r * ds + (u64)dst_col_offset + (u64)c, dst_bf16);
            }
            sq = fmaf(v, v, sq);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0u) wsum[warp] = sq;
        __syncthreads();
        if (tid == 0u) {
            float tot = wsum[0];
#pragma unroll
            for (u32 w = 1u; w < 8u; ++w) tot += wsum[w];
            s_inv = rsqrtf(tot / (float)hidden_size + eps);
        }
        __syncthreads();
        inv = s_inv;
    }

    for (u32 c = tid; c < hidden_size; c += 256u) {
        float v = ld_elem(src, (u64)src_r * ss + (u64)c, src_bf16);
        u64 doff = (u64)r * ds + (u64)dst_col_offset + (u64)c;
        if (accum_mode == 1u) {
            v += ld_elem(dst, doff, dst_bf16);
        }
        if (apply_norm) {
            float nw = norm_weight ? norm_weight[c] : 1.0f;
            v = v * inv * nw;
        }
        st_elem(dst, doff, v, dst_bf16);
    }
}

extern "C" __global__ __launch_bounds__(256) void dflash2_prepare_block_inputs(
    const void* __restrict__ embed_table,
    const float* __restrict__ embed_scale_ptr,
    float embed_scale_val,
    const void* __restrict__ mask_embed,
    const u32* __restrict__ anchor_tokens_dev,
    const u32* __restrict__ pos0_dev,
    const float* __restrict__ anchor_norm_weight,
    void* __restrict__ out_x,
    u32* __restrict__ out_positions,
    u32 num_segments,
    u32 block_len,
    u32 hidden_size,
    u32 vocab_size,
    u32 default_anchor_token,
    u32 default_pos0,
    float eps,
    u32 embed_format,
    u32 mask_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    __shared__ float wsum[8];
    __shared__ float s_inv;

    u32 row = blockIdx.x;
    u32 total_rows = num_segments * block_len;
    if (row >= total_rows) {
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;

    u32 seg = row / block_len;
    u32 t = row - seg * block_len;
    if (tid == 0u && out_positions) {
        u32 p0 = pos0_dev ? pos0_dev[seg] : (default_pos0 + seg * block_len);
        out_positions[row] = p0 + t;
    }

    if (t > 0u) {
        for (u32 c = tid; c < hidden_size; c += 256u) {
            float mv = ld_elem(mask_embed, (u64)c, mask_bf16);
            st_elem(out_x, (u64)row * (u64)hidden_size + (u64)c, mv, out_bf16);
        }
        return;
    }

    u32 tok = anchor_tokens_dev ? anchor_tokens_dev[seg] : default_anchor_token;
    if (vocab_size > 0u && tok >= vocab_size) tok = 0u;
    float escale = embed_scale_val * (embed_scale_ptr ? *embed_scale_ptr : 1.0f);
    u32 n_k64 = hidden_size >> 6;
    const u8* emb_u8 = (const u8*)embed_table;
    const u8* emb_sc = emb_u8 + (u64)vocab_size * (u64)(hidden_size >> 1);

    auto read_anchor_elem = [&](u32 c) -> float {
        if (embed_format == 2u) {
            u8 cb = emb_u8[(u64)tok * (u64)(hidden_size >> 1) + (u64)(c >> 1)];
            float lo, hi;
            e2m1x2_to_f32x2(cb, lo, hi);
            float code_v = (c & 1u) ? hi : lo;
            u32 g16 = c >> 4;
            u8 sb = emb_sc[df2_nvfp4_plane_scale_off(tok, g16 >> 2, n_k64) + (u64)(g16 & 3u)];
            return code_v * e4m3_to_f32(sb) * escale;
        }
        return ld_elem(embed_table, (u64)tok * (u64)hidden_size + (u64)c, embed_format == 1u ? 1u : 0u);
    };

    float inv = 1.0f;
    if (anchor_norm_weight) {
        float sq = 0.0f;
        for (u32 c = tid; c < hidden_size; c += 256u) {
            float v = read_anchor_elem(c);
            sq = fmaf(v, v, sq);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0u) wsum[warp] = sq;
        __syncthreads();
        if (tid == 0u) {
            float tot = wsum[0];
#pragma unroll
            for (u32 w = 1u; w < 8u; ++w) tot += wsum[w];
            s_inv = rsqrtf(tot / (float)hidden_size + eps);
        }
        __syncthreads();
        inv = s_inv;
    }

    for (u32 c = tid; c < hidden_size; c += 256u) {
        float v = read_anchor_elem(c);
        if (anchor_norm_weight) {
            v = v * inv * anchor_norm_weight[c];
        }
        st_elem(out_x, (u64)row * (u64)hidden_size + (u64)c, v, out_bf16);
    }
}

extern "C" __global__ __launch_bounds__(256) void dflash2_gather_draft_rows(
    const void* __restrict__ block_hidden,
    const float* __restrict__ norm_weight,
    void* __restrict__ out_draft,
    u32 num_segments,
    u32 block_len,
    u32 skip_anchor,
    u32 hidden_size,
    float eps,
    u32 in_bf16,
    u32 out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    __shared__ float wsum[8];
    __shared__ float s_inv;

    u32 rows_per_seg = block_len - skip_anchor;
    u32 out_row = blockIdx.x;
    if (rows_per_seg == 0u || out_row >= num_segments * rows_per_seg) {
        return;
    }
    u32 seg = out_row / rows_per_seg;
    u32 t = (out_row - seg * rows_per_seg) + skip_anchor;
    u32 src_row = seg * block_len + t;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;

    float inv = 1.0f;
    if (norm_weight) {
        float sq = 0.0f;
        for (u32 c = tid; c < hidden_size; c += 256u) {
            float v = ld_elem(block_hidden, (u64)src_row * (u64)hidden_size + (u64)c, in_bf16);
            sq = fmaf(v, v, sq);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0u) wsum[warp] = sq;
        __syncthreads();
        if (tid == 0u) {
            float tot = wsum[0];
#pragma unroll
            for (u32 w = 1u; w < 8u; ++w) tot += wsum[w];
            s_inv = rsqrtf(tot / (float)hidden_size + eps);
        }
        __syncthreads();
        inv = s_inv;
    }

    for (u32 c = tid; c < hidden_size; c += 256u) {
        float v = ld_elem(block_hidden, (u64)src_row * (u64)hidden_size + (u64)c, in_bf16);
        if (norm_weight) {
            v = v * inv * norm_weight[c];
        }
        st_elem(out_draft, (u64)out_row * (u64)hidden_size + (u64)c, v, out_bf16);
    }
}

__device__ __forceinline__ float df2_powf_pos(float base, float exp_val) {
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
    float scale2 = __uint_as_float(((u32)(ki + 127)) << 23);
    return p * scale2;
}

__device__ __forceinline__ void df2_sincos_f64(double a, float& sn, float& cs) {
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

extern "C" __global__ __launch_bounds__(256) void dflash2_qk_prep(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const void* __restrict__ k_add,
    const void* __restrict__ v_add,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    const u32* __restrict__ pos0_dev,
    const u32* __restrict__ positions,
    void* __restrict__ q_out,
    u16* __restrict__ k_cache,
    u16* __restrict__ v_cache,
    u32 num_segments,
    u32 block_len,
    u32 n_head,
    u32 n_kv,
    u32 hd,
    u32 rotary_dim,
    u32 q_in_stride,
    u32 k_in_stride,
    u32 v_in_stride,
    u32 ring_cap,
    u64 seg_kv_cell_stride,
    u32 default_pos0,
    float eps,
    float rope_theta,
    float mscale,
    u32 q_in_bf16,
    u32 kv_in_bf16,
    u32 kv_add_bf16,
    u32 q_out_bf16,
    u32 pdl
) {
    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    __shared__ float wsum[8];
    __shared__ float xs[256];
    __shared__ float s_sn[128];
    __shared__ float s_cs[128];
    __shared__ float s_inv;

    u32 row = blockIdx.x;
    u32 j = blockIdx.y;
    u32 total_rows = num_segments * block_len;
    if (row >= total_rows || j >= (n_head + n_kv) || threadIdx.x >= hd) {
        return;
    }

    u32 d = threadIdx.x;
    u32 warp = d >> 5;
    u32 lane = d & 31u;
    bool is_q = (j < n_head);
    u32 head = is_q ? j : (j - n_head);

    u32 seg = row / block_len;
    u32 t = row - seg * block_len;
    u32 pos = positions ? positions[row] : ((pos0_dev ? pos0_dev[seg] : (default_pos0 + seg * block_len)) + t);

    u64 qs = q_in_stride ? (u64)q_in_stride : (u64)(n_head * hd);
    u64 ks = k_in_stride ? (u64)k_in_stride : (u64)(n_kv * hd);
    u64 vs = v_in_stride ? (u64)v_in_stride : (u64)(n_kv * hd);

    float x = is_q
        ? ld_elem(q_in, (u64)row * qs + (u64)head * (u64)hd + (u64)d, q_in_bf16)
        : (ld_elem(k_in, (u64)row * ks + (u64)head * (u64)hd + (u64)d, kv_in_bf16)
           + (k_add ? ld_elem(k_add, (u64)row * (u64)(n_kv * hd) + (u64)head * (u64)hd + (u64)d, kv_add_bf16) : 0.0f));

    float y = x;
    const float* nw_ptr = is_q ? q_norm : k_norm;
    if (nw_ptr) {
        float sq = x * x;
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0u) wsum[warp] = sq;
        __syncthreads();
        if (d == 0u) {
            float tot = 0.0f;
            u32 nw = hd >> 5;
            for (u32 w = 0u; w < nw; ++w) tot += wsum[w];
            s_inv = rsqrtf(tot / (float)hd + eps);
        }
        __syncthreads();
        y = x * s_inv * nw_ptr[d];
    }

    u32 half = rotary_dim >> 1;
    if (d < half && d < 128u) {
        float freq = inv_freq ? inv_freq[d] : df2_powf_pos(rope_theta, -2.0f * (float)d / (float)rotary_dim);
        float ang = (float)pos * freq;
        float sn, cs;
        df2_sincos_f64((double)ang, sn, cs);
        if (mscale != 1.0f) {
            sn *= mscale;
            cs *= mscale;
        }
        s_sn[d] = sn;
        s_cs[d] = cs;
    }
    xs[d] = y;
    __syncthreads();

    if (d < rotary_dim && half <= 128u) {
        u32 i = (d < half) ? d : (d - half);
        y = (d < half) ? (y * s_cs[i] - xs[d + half] * s_sn[i]) : (y * s_cs[i] + xs[d - half] * s_sn[i]);
    }

    if (is_q) {
        st_elem(q_out, ((u64)row * (u64)n_head + (u64)head) * (u64)hd + (u64)d, y, q_out_bf16);
    } else {
        float vv = ld_elem(v_in, (u64)row * vs + (u64)head * (u64)hd + (u64)d, kv_in_bf16)
                 + (v_add ? ld_elem(v_add, (u64)row * (u64)(n_kv * hd) + (u64)head * (u64)hd + (u64)d, kv_add_bf16) : 0.0f);
        u64 cell = (ring_cap > 0u) ? (u64)(pos % ring_cap) : (u64)pos;
        u64 seg_cells = seg_kv_cell_stride ? seg_kv_cell_stride : (u64)ring_cap;
        u64 kv_off = ((u64)seg * seg_cells + cell) * (u64)(n_kv * hd) + (u64)head * (u64)hd + (u64)d;
        k_cache[kv_off] = f32_to_f16(y);
        v_cache[kv_off] = f32_to_f16(vv);
    }
}

__device__ __forceinline__ bool df2_key_visible(
    u32 key,
    u32 b0,
    u32 block_len,
    u32 t_in_block,
    u32 row_lo,
    u32 mask_mode,
    u32 mask_bits
) {
    if (key < row_lo || key >= b0 + block_len) return false;
    if (key < b0) return true;
    u32 kt = key - b0;
    if (mask_mode == 0u) return true;
    if (mask_mode == 1u) return kt <= t_in_block;
    return ((mask_bits >> kt) & 1u) != 0u;
}

extern "C" __global__ __launch_bounds__(128, 2) void dflash2_block_attn_128(
    const void* __restrict__ q,
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
    const u32* __restrict__ pos0_dev,
    const u32* __restrict__ min_pos_dev,
    const u32* __restrict__ intra_mask_dev,
    const void* __restrict__ gate,
    void* __restrict__ out,
    u32 num_segments,
    u32 block_len,
    u32 n_head,
    u32 n_kv,
    u32 q_stride,
    u32 gate_stride,
    u32 ring_cap,
    u64 seg_kv_cell_stride,
    u32 window,
    u32 default_pos0,
    u32 default_min_pos,
    float scale,
    u32 mask_mode,
    u32 mask_per_segment,
    u32 shared_block_window,
    u32 q_bf16,
    u32 gate_bf16,
    u32 out_bf16,
    u32 pdl
) {
    __shared__ __align__(16) u16 kv_stage[2][2][16][136];

    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    u32 kvh = blockIdx.y;
    u32 seg = blockIdx.z;
    u32 G = n_head / n_kv;
    u32 total_qrows = block_len * G;
    u32 block_qr0 = blockIdx.x * 64u;
    if (seg >= num_segments || kvh >= n_kv || block_qr0 >= total_qrows) {
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;

    u32 b0 = pos0_dev ? pos0_dev[seg] : (default_pos0 + seg * block_len);
    u32 seg_min = min_pos_dev ? min_pos_dev[seg] : default_min_pos;
    u32 b_end = b0 + block_len;

    u32 r_t[2];
    u32 r_head[2];
    u32 r_lo[2];
    u32 r_mask[2];
    bool r_ok[2];

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        u32 qr = block_qr0 + warp * 16u + g + ((u32)e << 3);
        r_ok[e] = (qr < total_qrows);
        u32 ti = r_ok[e] ? (qr / G) : 0u;
        u32 gh = r_ok[e] ? (qr - ti * G) : 0u;
        r_t[e] = ti;
        r_head[e] = kvh * G + gh;
        u32 pos = b0 + ti;
        u32 w_ref = shared_block_window ? b_end : (pos + 1u);
        u32 w_lo = (window > 0u && w_ref > window) ? (w_ref - window) : 0u;
        r_lo[e] = (w_lo > seg_min) ? w_lo : seg_min;
        r_mask[e] = (mask_mode == 2u && intra_mask_dev)
            ? intra_mask_dev[(mask_per_segment ? (seg * block_len) : 0u) + ti]
            : 0xffffffffu;
    }

    __shared__ u32 s_bmin;
    if (tid == 0u) s_bmin = 0xffffffffu;
    __syncthreads();
    if (t == 0u) {
        for (i32 e = 0; e < 2; ++e) {
            if (r_ok[e] && r_lo[e] < b_end) {
                atomicMin(&s_bmin, r_lo[e]);
            }
        }
    }
    __syncthreads();
    u32 cta_lo = s_bmin;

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
                u64 q_row = (u64)seg * (u64)block_len + (u64)r_t[e];
                u64 q_off = q_row * (u64)q_row_stride + (u64)r_head[e] * 128ull + (u64)d;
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
    u64 seg_cells = seg_kv_cell_stride ? seg_kv_cell_stride : (u64)ring_cap;

    auto load_kv_tile = [&](u32 tile_idx, i32 stage) {
        for (u32 idx = tid; idx < 256u; idx += 128u) {
            u32 j = idx >> 4;
            u32 c8 = idx & 15u;
            u32 key = (tile_idx << 4) + j;
            bool ok = (key >= cta_lo && key < b_end);
            uint4 kw = make_uint4(0u, 0u, 0u, 0u);
            uint4 vw = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                u64 cell = (ring_cap > 0u) ? (u64)(key % ring_cap) : (u64)key;
                u64 base = ((u64)seg * seg_cells + cell) * (u64)(n_kv * 128u) + (u64)kvh * 128ull + (c8 << 3);
                kw = *(const uint4*)(k_cache + base);
                vw = *(const uint4*)(v_cache + base);
            }
            *(uint4*)(&kv_stage[stage][0][j][c8 << 3]) = kw;
            *(uint4*)(&kv_stage[stage][1][j][c8 << 3]) = vw;
        }
    };

    if (cta_lo < b_end) {
        u32 t0 = cta_lo >> 4;
        u32 t1 = (b_end - 1u) >> 4;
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
                u32 b0_r, b1_r, b2_r, b3_r;
                u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
                u32 k_col = (u32)(ks * 16) + (((lane >> 3) & 1u) << 3);
                ldsm_x4(b0_r, b1_r, b2_r, b3_r, &kv_stage[st][0][k_row][k_col]);
                mma16816_f16(s[0], qf[ks], b0_r, b1_r);
                mma16816_f16(s[1], qf[ks], b2_r, b3_r);
                mma16816_f16(s[0], ql[ks], b0_r, b1_r);
                mma16816_f16(s[1], ql[ks], b2_r, b3_r);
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
                        bool ok = r_ok[e] && df2_key_visible(key, b0, block_len, r_t[e], r_lo[e], mask_mode, r_mask[e]);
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
                u32 b0_r, b1_r, b2_r, b3_r;
                ldsm_x4_t(b0_r, b1_r, b2_r, b3_r, &kv_stage[st][1][v_row][(u32)(dt * 8) + v_col_off]);
                mma16816_f16(o[dt], pa, b0_r, b1_r);
                mma16816_f16(o[dt + 1], pa, b2_r, b3_r);
            }
            __syncthreads();
        }
    }

    u32 gs = gate_stride ? gate_stride : (n_head * 128u);
#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L = quad_sum(l_st[e]);
        if (!r_ok[e]) continue;
        float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
        u64 row_idx = (u64)seg * (u64)block_len + (u64)r_t[e];
        u64 qh = row_idx * (u64)n_head + (u64)r_head[e];
#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            u32 d = (u32)(dt * 8) + (t << 1);
            float f0 = o[dt][2 * e] * inv_l;
            float f1 = o[dt][2 * e + 1] * inv_l;
            if (gate) {
                u64 goff = row_idx * (u64)gs + (u64)r_head[e] * 128ull + (u64)d;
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

extern "C" __global__ __launch_bounds__(128, 1) void dflash2_block_attn_256(
    const void* __restrict__ q,
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
    const u32* __restrict__ pos0_dev,
    const u32* __restrict__ min_pos_dev,
    const u32* __restrict__ intra_mask_dev,
    const void* __restrict__ gate,
    void* __restrict__ out,
    u32 num_segments,
    u32 block_len,
    u32 n_head,
    u32 n_kv,
    u32 q_stride,
    u32 gate_stride,
    u32 ring_cap,
    u64 seg_kv_cell_stride,
    u32 window,
    u32 default_pos0,
    u32 default_min_pos,
    float scale,
    u32 mask_mode,
    u32 mask_per_segment,
    u32 shared_block_window,
    u32 q_bf16,
    u32 gate_bf16,
    u32 out_bf16,
    u32 pdl
) {
    __shared__ __align__(16) u16 kv_stage[2][2][16][264];
    __shared__ float s_qk[2][2][32][8];

    pdl_wait(pdl);
    pdl_launch_dependents(pdl);
    u32 kvh = blockIdx.y;
    u32 seg = blockIdx.z;
    u32 G = n_head / n_kv;
    u32 total_qrows = block_len * G;
    u32 block_qr0 = blockIdx.x * 32u;
    if (seg >= num_segments || kvh >= n_kv || block_qr0 >= total_qrows) {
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

    u32 b0 = pos0_dev ? pos0_dev[seg] : (default_pos0 + seg * block_len);
    u32 seg_min = min_pos_dev ? min_pos_dev[seg] : default_min_pos;
    u32 b_end = b0 + block_len;

    u32 r_t[2];
    u32 r_head[2];
    u32 r_lo[2];
    u32 r_mask[2];
    bool r_ok[2];

#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        u32 qr = block_qr0 + warp_rg * 16u + g + ((u32)e << 3);
        r_ok[e] = (qr < total_qrows);
        u32 ti = r_ok[e] ? (qr / G) : 0u;
        u32 gh = r_ok[e] ? (qr - ti * G) : 0u;
        r_t[e] = ti;
        r_head[e] = kvh * G + gh;
        u32 pos = b0 + ti;
        u32 w_ref = shared_block_window ? b_end : (pos + 1u);
        u32 w_lo = (window > 0u && w_ref > window) ? (w_ref - window) : 0u;
        r_lo[e] = (w_lo > seg_min) ? w_lo : seg_min;
        r_mask[e] = (mask_mode == 2u && intra_mask_dev)
            ? intra_mask_dev[(mask_per_segment ? (seg * block_len) : 0u) + ti]
            : 0xffffffffu;
    }

    __shared__ u32 s_bmin;
    if (tid == 0u) s_bmin = 0xffffffffu;
    __syncthreads();
    if (d_half == 0u && t == 0u) {
        for (i32 e = 0; e < 2; ++e) {
            if (r_ok[e] && r_lo[e] < b_end) {
                atomicMin(&s_bmin, r_lo[e]);
            }
        }
    }
    __syncthreads();
    u32 cta_lo = s_bmin;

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
                u64 q_row = (u64)seg * (u64)block_len + (u64)r_t[e];
                u64 q_off = q_row * (u64)q_row_stride + (u64)r_head[e] * 256ull + (u64)d;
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
    u64 seg_cells = seg_kv_cell_stride ? seg_kv_cell_stride : (u64)ring_cap;

    auto load_kv_tile = [&](u32 tile_idx, i32 stage) {
        for (u32 idx = tid; idx < 512u; idx += 128u) {
            u32 j = idx >> 5;
            u32 c8 = idx & 31u;
            u32 key = (tile_idx << 4) + j;
            bool ok = (key >= cta_lo && key < b_end);
            uint4 kw = make_uint4(0u, 0u, 0u, 0u);
            uint4 vw = make_uint4(0u, 0u, 0u, 0u);
            if (ok) {
                u64 cell = (ring_cap > 0u) ? (u64)(key % ring_cap) : (u64)key;
                u64 base = ((u64)seg * seg_cells + cell) * (u64)(n_kv * 256u) + (u64)kvh * 256ull + (c8 << 3);
                kw = *(const uint4*)(k_cache + base);
                vw = *(const uint4*)(v_cache + base);
            }
            *(uint4*)(&kv_stage[stage][0][j][c8 << 3]) = kw;
            *(uint4*)(&kv_stage[stage][1][j][c8 << 3]) = vw;
        }
    };

    if (cta_lo < b_end) {
        u32 t0 = cta_lo >> 4;
        u32 t1 = (b_end - 1u) >> 4;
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
                u32 b0_r, b1_r, b2_r, b3_r;
                u32 k_row = (lane & 7u) + ((lane >> 4) << 3);
                u32 k_col = d_base + (u32)(ks * 16) + (((lane >> 3) & 1u) << 3);
                ldsm_x4(b0_r, b1_r, b2_r, b3_r, &kv_stage[st][0][k_row][k_col]);
                mma16816_f16(s_part[0], qf[ks], b0_r, b1_r);
                mma16816_f16(s_part[1], qf[ks], b2_r, b3_r);
                mma16816_f16(s_part[0], ql[ks], b0_r, b1_r);
                mma16816_f16(s_part[1], ql[ks], b2_r, b3_r);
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
                        bool ok = r_ok[e] && df2_key_visible(key, b0, block_len, r_t[e], r_lo[e], mask_mode, r_mask[e]);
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
                u32 b0_r, b1_r, b2_r, b3_r;
                ldsm_x4_t(b0_r, b1_r, b2_r, b3_r, &kv_stage[st][1][v_row][d_base + (u32)(dt * 8) + v_col_off]);
                mma16816_f16(o[dt], pa, b0_r, b1_r);
                mma16816_f16(o[dt + 1], pa, b2_r, b3_r);
            }
            __syncthreads();
        }
    }

    u32 gs = gate_stride ? gate_stride : (n_head * 256u);
#pragma unroll
    for (i32 e = 0; e < 2; ++e) {
        float L = quad_sum(l_st[e]);
        if (!r_ok[e]) continue;
        float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
        u64 row_idx = (u64)seg * (u64)block_len + (u64)r_t[e];
        u64 qh = row_idx * (u64)n_head + (u64)r_head[e];
#pragma unroll
        for (i32 dt = 0; dt < 16; ++dt) {
            u32 d = d_base + (u32)(dt * 8) + (t << 1);
            float f0 = o[dt][2 * e] * inv_l;
            float f1 = o[dt][2 * e + 1] * inv_l;
            if (gate) {
                u64 goff = row_idx * (u64)gs + (u64)r_head[e] * 256ull + (u64)d;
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
    pdl_launch_dependents(pdl);
}
"#;
