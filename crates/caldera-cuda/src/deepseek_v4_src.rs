pub const DEEPSEEK_V4_KERNELS_SRC: &str = r#"#include <caldera/ptx_common.cuh>
#include <caldera/fp_cvt.cuh>
#include <caldera/reduce.cuh>

#define DS41_HAD128_SCALE 0.08838834764831845f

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
__device__ __forceinline__ void ds41_exl3_gemv_body(
    const u32* __restrict__ trellis,
    const float* __restrict__ x,
    const u16* __restrict__ suh,
    const u16* __restrict__ svh,
    float* __restrict__ y,
    u32 k_dim,
    u32 n_dim,
    u32 tok_base,
    u32 nc,
    u16* sm_xb,
    float* sm_out
) {
    constexpr u32 W = 4u * (u32)K2;
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 ld = n_dim >> 4;
    u32 tc0 = blockIdx.x * 8u;
    u64 sstride = (u64)ld * (u64)W;
    const u32* tile_base = trellis + (u64)(tc0 + warp) * (u64)W;
    u32 nq = k_dim >> 7;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 q = 0u; q < nq; ++q) {
        u16* xq = sm_xb + (q & 1u) * (8u * 128u);
        if (warp < nc) {
            u32 k_base = q * 128u + lane * 4u;
            const float* xf = x + (u64)(tok_base + warp) * (u64)k_dim + (u64)k_base;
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

        u32 wc[8];
        bool ok = (W == 32u) || (lane < W);
        u64 q_off = (u64)(q * 8u) * sstride;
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
        float v[4];
        v[0] = red[0];
        v[1] = red[1];
        v[2] = red[2];
        v[3] = red[3];
        ds41_had128_warp(v, lane);
        u32 out_col = blockIdx.x * 128u + lane * 4u;
        const u16* vp = svh + out_col;
        float* dst = y + (u64)(tok_base + warp) * (u64)n_dim + (u64)out_col;
        dst[0] = v[0] * f16_to_f32(vp[0]);
        dst[1] = v[1] * f16_to_f32(vp[1]);
        dst[2] = v[2] * f16_to_f32(vp[2]);
        dst[3] = v[3] * f16_to_f32(vp[3]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void ds41_exl3_mul1_gemv(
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

    if (k2 == 4u) {
        ds41_exl3_gemv_body<4>(trellis, x, suh, svh, y, k_dim, n_dim, tok_base, nc, sm_xb, sm_out);
    } else if (k2 == 5u) {
        ds41_exl3_gemv_body<5>(trellis, x, suh, svh, y, k_dim, n_dim, tok_base, nc, sm_xb, sm_out);
    } else if (k2 == 6u) {
        ds41_exl3_gemv_body<6>(trellis, x, suh, svh, y, k_dim, n_dim, tok_base, nc, sm_xb, sm_out);
    } else if (k2 == 8u) {
        ds41_exl3_gemv_body<8>(trellis, x, suh, svh, y, k_dim, n_dim, tok_base, nc, sm_xb, sm_out);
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

    if (threadIdx.x == 0u) {
        const float* m = mixes + (u64)tok * 24ull;
        float sc0 = hc_scale[0];
        float sc1 = hc_scale[1];
        float sc2 = hc_scale[2];

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float vp = m[s] * sc0 + hc_base[s];
            s_pre[s] = (1.0f / (1.0f + expf(-vp))) + hc_eps;
            float vq = m[4 + s] * sc1 + hc_base[4 + s];
            s_post[s] = 2.0f * (1.0f / (1.0f + expf(-vq)));
        }

        for (int src = 0; src < 4; ++src) {
            float mx = -3.402823466e+38f;
            for (int dst = 0; dst < 4; ++dst) {
                int idx = 8 + src * 4 + dst;
                float val = m[idx] * sc2 + hc_base[idx];
                s_cb[src * 4 + dst] = val;
                mx = fmaxf(mx, val);
            }
            float den = 0.0f;
            for (int dst = 0; dst < 4; ++dst) {
                float e = expf(s_cb[src * 4 + dst] - mx);
                s_cb[src * 4 + dst] = e;
                den += e;
            }
            for (int dst = 0; dst < 4; ++dst) {
                s_cb[src * 4 + dst] = (s_cb[src * 4 + dst] / den) + hc_eps;
            }
        }

        for (int dst = 0; dst < 4; ++dst) {
            float col_sum = hc_eps;
            for (int src = 0; src < 4; ++src) {
                col_sum += s_cb[src * 4 + dst];
            }
            for (int src = 0; src < 4; ++src) {
                s_cb[src * 4 + dst] /= col_sum;
            }
        }

        for (u32 it = 1u; it < hc_iters; ++it) {
            for (int src = 0; src < 4; ++src) {
                float row_sum = hc_eps;
                for (int dst = 0; dst < 4; ++dst) {
                    row_sum += s_cb[src * 4 + dst];
                }
                for (int dst = 0; dst < 4; ++dst) {
                    s_cb[src * 4 + dst] /= row_sum;
                }
            }
            for (int dst = 0; dst < 4; ++dst) {
                float col_sum = hc_eps;
                for (int src = 0; src < 4; ++src) {
                    col_sum += s_cb[src * 4 + dst];
                }
                for (int src = 0; src < 4; ++src) {
                    s_cb[src * 4 + dst] /= col_sum;
                }
            }
        }

        if (blockIdx.x == 0u) {
            if (hc_pre_out != nullptr) {
                for (int s = 0; s < 4; ++s) {
                    hc_pre_out[(u64)tok * 4ull + (u64)s] = s_pre[s];
                }
            }
            if (hc_post_out != nullptr) {
                for (int s = 0; s < 4; ++s) {
                    hc_post_out[(u64)tok * 4ull + (u64)s] = s_post[s];
                }
            }
            if (hc_comb_out != nullptr) {
                for (int i = 0; i < 16; ++i) {
                    hc_comb_out[(u64)tok * 16ull + (u64)i] = s_cb[i];
                }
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
        float s_val;
        float c_val;
        __sincosf(theta_red, &s_val, &c_val);
        c_val *= mscale;
        s_val *= mscale;
        if (inverse != 0u) {
            s_val = -s_val;
        }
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
    if (idx >= n) {
        return;
    }
    float xi = src[idx];
    float amax = warp_reduce_max(fabsf(xi));
    amax = fmaxf(amax, 1e-4f);
    float t = amax / 448.0f;
    u32 tbits = __float_as_uint(t);
    float s = ((tbits & 0x007fffffu) == 0u)
        ? t
        : __uint_as_float((tbits & 0xff800000u) + 0x00800000u);
    float v = fminf(fmaxf(xi / s, -448.0f), 448.0f);
    u8 q8 = f32_to_fp8_e4m3(v);
    float q = fp8_e4m3_to_f32(q8);
    dst[idx] = q * s;
}

extern "C" __global__ void ds41_kv_compress_pool2_f32(
    float* __restrict__ st_kv,
    float* __restrict__ st_sc,
    const float* __restrict__ cur_kv,
    const float* __restrict__ cur_sc,
    float* __restrict__ latent_out,
    u32 num_tokens,
    u32 d_head,
    i32 pos0
) {
    u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= d_head || num_tokens == 0u) {
        return;
    }
    float ring_kv0 = st_kv[(u64)d];
    float ring_kv1 = st_kv[(u64)d_head + (u64)d];
    float ring_sc0 = st_sc[(u64)d];
    float ring_sc1 = st_sc[(u64)d_head + (u64)d];

    i64 p_start = (i64)pos0;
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
        m_acc = (attn_sinks != nullptr) ? attn_sinks[h] : -3.402823466e+38f;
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
        u32 u = __float_as_uint(sel);
        u32 ord = isnan(sel) ? 0xffffffffu : ~((u & 0x80000000u) ? ~u : (u | 0x80000000u));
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
"#;
