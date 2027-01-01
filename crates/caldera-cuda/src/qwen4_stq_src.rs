pub const SM120_QWEN4_STQ_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef short i16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;

#define QWEN4_INF (__uint_as_float(0x7f800000u))

__device__ __forceinline__ void pdl_wait(u32 enable_pdl) {
    if (enable_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
}

__device__ __forceinline__ void pdl_launch_dependents(u32 enable_pdl) {
    if (enable_pdl) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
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

__device__ __forceinline__ void f16x2_to_f32x2(u32 h2, float& lo, float& hi) {
    lo = f16_to_f32((u16)(h2 & 0xffffu));
    hi = f16_to_f32((u16)(h2 >> 16));
}

__device__ __forceinline__ float e4m3_to_f32(u8 b) {
    u16 pair = (u16)b;
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return f16_to_f32((u16)(h2 & 0xffffu));
}

__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 pair) {
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return h2;
}

__device__ __forceinline__ i32 f32_to_s8_rni(float x) {
    i32 r;
    float c = fminf(fmaxf(x, -127.0f), 127.0f);
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(c));
    return r;
}

__device__ __forceinline__ float ld_act(const void* p, u64 idx, u32 is_bf16) {
    return is_bf16 ? bf16_to_f32(((const u16*)p)[idx]) : ((const float*)p)[idx];
}

__device__ __forceinline__ void st_act(void* p, u64 idx, float v, u32 is_bf16) {
    if (is_bf16) {
        ((u16*)p)[idx] = f32_to_bf16(v);
    } else {
        ((float*)p)[idx] = v;
    }
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ uint4 ld_nc_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_u32(smem_ptr)), "l"(glob_ptr));
#else
    (void)smem_ptr;
    (void)glob_ptr;
#endif
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* glob_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(smem_ptr)), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x2(u32& r0, u32& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma16816_f32(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16816_bf16(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16816_f16_acc(u32 (&d)[2], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16832_s8(i32 (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ i32 dp4a_s8(u32 a, u32 b, i32 c) {
    i32 d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float q4_powf_pos(float base, float exp_val) {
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

__device__ __forceinline__ void q4_sincos_f64(double a, float& sn, float& cs) {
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

__device__ __forceinline__ u32 pair_bits_n64(u32 cw) {
    const u32 mult = 0xE2C7FC0Du;
    const u32 mask0 = 0x8F408FA0u;
    const u32 mask1_rot3 = 0x8FC98F11u;
    const u32 product = cw * mult;
    const u32 h0 = product & mask0;
    const u32 h1 = __funnelshift_l(product, product, 3) & mask1_rot3;
    const u32 lo = __byte_perm(h0, h1, 0x5410u);
    const u32 hi = __byte_perm(h0, h1, 0x7632u);
    const u32 scale = 0x6c006c00u;
    u32 sum, out;
    asm("add.f16x2 %0, %1, %2;" : "=r"(sum) : "r"(lo), "r"(hi));
    asm("mul.f16x2 %0, %1, %2;" : "=r"(out) : "r"(sum), "r"(scale));
    return out;
}

__device__ __forceinline__ void decode_pair1_n64_frag(const u32* tile_words, i32 lane, u32 (&af)[4]) {
    i32 m1 = (lane == 0) ? 31 : (lane - 1);
    u32 w0 = tile_words[lane];
    u32 w1 = tile_words[m1];
    u32 v0 = __funnelshift_r(w0, w1, 16);
    u32 v1 = w0;
    u32 st1 = __byte_perm(v0, 0u, 0x4421u);
    u32 st3 = v0 & 0xffffu;
    u32 st5 = __byte_perm(v1, 0u, 0x4421u);
    u32 st7 = v1 & 0xffffu;
    af[0] = pair_bits_n64(st1);
    af[1] = pair_bits_n64(st5);
    af[2] = pair_bits_n64(st3);
    af[3] = pair_bits_n64(st7);
}

__device__ __forceinline__ float fwht128(float v, float* sm, i32 i) {
#pragma unroll
    for (i32 len = 1; len < 32; len <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, len);
        v = (i & len) ? (o - v) : (v + o);
    }
#pragma unroll
    for (i32 len = 32; len < 128; len <<= 1) {
        sm[i] = v;
        __syncthreads();
        float o = sm[i ^ len];
        v = (i & len) ? (o - v) : (v + o);
        __syncthreads();
    }
    return v * 0.08838834764831845f;
}

__device__ __forceinline__ i32 stq_frag_pos16(i32 r) {
    i32 t = (r & 7) >> 1;
    i32 j = (r & 1) + ((r >> 3) << 1);
    return 4 * t + j;
}

__device__ __forceinline__ void stq_split128_hi_slice(
    float v,
    float* smax,
    u16* hi_base,
    float* inv_base,
    i32 t_idx,
    i32 max_t,
    i32 blk,
    u32 tx
) {
    u32 warp = tx >> 5;
    u32 lane = tx & 31u;
    float mx = fabsf(v);
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    if (lane == 0u) smax[warp] = mx;
    __syncthreads();
    float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    bool live = amax >= 0x1p-100f;
    i32 ex = live ? ((i32)((__float_as_uint(amax) >> 23) & 0xffu) - 126) : 0;
    float s = live ? __uint_as_float((u32)(127 + 6 - ex) << 23) : 0.0f;
    u64 kt = (u64)blk * 8ull + (u64)(tx >> 4);
    u64 p = (kt * (u64)max_t + (u64)t_idx) * 16ull + (u64)stq_frag_pos16((i32)(tx & 15u));
    hi_base[p] = f32_to_f16(v * s);
    if (tx == 0u) {
        inv_base[(u64)blk * (u64)max_t + (u64)t_idx] =
            live ? __uint_as_float((u32)(127 + ex - 6) << 23) : 0.0f;
    }
    __syncthreads();
}

__device__ __forceinline__ void stq_fold_f16_pair(
    float (&rh0)[4],
    float (&rh1)[4],
    const u32 (&dh0)[2],
    const u32 (&dh1)[2],
    float s0,
    float s1
) {
    float p0ax, p0ay, p0bx, p0by, p1ax, p1ay, p1bx, p1by;
    f16x2_to_f32x2(dh0[0], p0ax, p0ay);
    f16x2_to_f32x2(dh0[1], p0bx, p0by);
    f16x2_to_f32x2(dh1[0], p1ax, p1ay);
    f16x2_to_f32x2(dh1[1], p1bx, p1by);
    rh0[0] = fmaf(p0ax, s0, rh0[0]);
    rh0[1] = fmaf(p0ay, s1, rh0[1]);
    rh0[2] = fmaf(p0bx, s0, rh0[2]);
    rh0[3] = fmaf(p0by, s1, rh0[3]);
    rh1[0] = fmaf(p1ax, s0, rh1[0]);
    rh1[1] = fmaf(p1ay, s1, rh1[1]);
    rh1[2] = fmaf(p1bx, s0, rh1[2]);
    rh1[3] = fmaf(p1by, s1, rh1[3]);
}

__device__ __forceinline__ void stq_fold_f16_single(
    float (&acc)[4],
    const u32 (&dh)[2],
    float s0,
    float s1
) {
    float pax, pay, pbx, pby;
    f16x2_to_f32x2(dh[0], pax, pay);
    f16x2_to_f32x2(dh[1], pbx, pby);
    acc[0] = fmaf(pax, s0, acc[0]);
    acc[1] = fmaf(pay, s1, acc[1]);
    acc[2] = fmaf(pbx, s0, acc[2]);
    acc[3] = fmaf(pby, s1, acc[3]);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_moe_router_top8(
    const void* __restrict__ x,
    u32 x_bf16,
    const u16* __restrict__ router_w,
    const u16* __restrict__ shexp_gate_w,
    u32* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shexp_scale,
    u32 num_tokens,
    u32 hidden_size,
    u32 num_experts,
    u32 top_k,
    u32 renorm,
    u32 pdl
) {
    __shared__ float s_x[4096];
    __shared__ float s_probs[256];
    __shared__ float s_wred[8];
    __shared__ float s_scalar;

    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;

    for (u32 c = tid; c < hidden_size; c += 256u) {
        s_x[c] = ld_act(x, (u64)tok * (u64)hidden_size + (u64)c, x_bf16);
    }
    __syncthreads();

    if (shexp_gate_w && out_shexp_scale) {
        float sh_acc = 0.0f;
        for (u32 c = tid; c < hidden_size; c += 256u) {
            sh_acc = fmaf(s_x[c], bf16_to_f32(shexp_gate_w[c]), sh_acc);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) {
            sh_acc += __shfl_xor_sync(0xffffffffu, sh_acc, o);
        }
        if (lane == 0u) s_wred[warp] = sh_acc;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
            out_shexp_scale[tok] = sigmoid_f(tot);
        }
        __syncthreads();
    }

    float logit = -QWEN4_INF;
    if (tid < num_experts) {
        const uint4* rw4 = (const uint4*)(router_w + (u64)tid * (u64)hidden_size);
        u32 n8 = hidden_size >> 3;
        float acc = 0.0f;
        for (u32 j = 0u; j < n8; ++j) {
            uint4 wv = __ldg(rw4 + j);
            u32 c0 = j << 3;
            acc = fmaf(bf16_to_f32((u16)(wv.x & 0xffffu)), s_x[c0 + 0u], acc);
            acc = fmaf(bf16_to_f32((u16)(wv.x >> 16)), s_x[c0 + 1u], acc);
            acc = fmaf(bf16_to_f32((u16)(wv.y & 0xffffu)), s_x[c0 + 2u], acc);
            acc = fmaf(bf16_to_f32((u16)(wv.y >> 16)), s_x[c0 + 3u], acc);
            acc = fmaf(bf16_to_f32((u16)(wv.z & 0xffffu)), s_x[c0 + 4u], acc);
            acc = fmaf(bf16_to_f32((u16)(wv.z >> 16)), s_x[c0 + 5u], acc);
            acc = fmaf(bf16_to_f32((u16)(wv.w & 0xffffu)), s_x[c0 + 6u], acc);
            acc = fmaf(bf16_to_f32((u16)(wv.w >> 16)), s_x[c0 + 7u], acc);
        }
        logit = acc;
    }

    float mx = logit;
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0u) s_wred[warp] = mx;
    __syncthreads();
    if (tid == 0u) {
        float gmx = s_wred[0];
#pragma unroll
        for (u32 w = 1u; w < 8u; ++w) gmx = fmaxf(gmx, s_wred[w]);
        s_scalar = gmx;
    }
    __syncthreads();
    float gmx = s_scalar;

    float ev = (tid < num_experts) ? expf(logit - gmx) : 0.0f;
    float es = ev;
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) es += __shfl_xor_sync(0xffffffffu, es, o);
    if (lane == 0u) s_wred[warp] = es;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
        s_scalar = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();
    s_probs[tid] = ev * s_scalar;
    __syncthreads();

    if (tid == 0u) {
        float sum_top = 0.0f;
        for (u32 k = 0u; k < top_k; ++k) {
            u32 best_i = 0u;
            float best_v = -1.0f;
            for (u32 e = 0u; e < num_experts; ++e) {
                float pv = s_probs[e];
                if (pv > best_v) {
                    best_v = pv;
                    best_i = e;
                }
            }
            out_ids[(u64)tok * (u64)top_k + (u64)k] = best_i;
            out_weights[(u64)tok * (u64)top_k + (u64)k] = best_v;
            sum_top += best_v;
            s_probs[best_i] = -2.0f;
        }
        if (renorm && sum_top > 0.0f) {
            float inv = 1.0f / sum_top;
            for (u32 k = 0u; k < top_k; ++k) {
                out_weights[(u64)tok * (u64)top_k + (u64)k] *= inv;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_moe_router_softmax_top8(
    const void* __restrict__ x,
    u32 x_bf16,
    const float* __restrict__ logits_in,
    const u16* __restrict__ shexp_gate_w,
    u32* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shexp_scale,
    u32 num_tokens,
    u32 hidden_size,
    u32 num_experts,
    u32 top_k,
    u32 renorm,
    u32 pdl
) {
    __shared__ float s_wred[8];
    __shared__ u32 s_wi[8];
    __shared__ float s_scalar;
    __shared__ u32 s_picked;

    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;

    if (shexp_gate_w && out_shexp_scale) {
        float sh_acc = 0.0f;
        u64 x_base = (u64)tok * (u64)hidden_size;
        for (u32 c = tid; c < hidden_size; c += 256u) {
            sh_acc = fmaf(ld_act(x, x_base + (u64)c, x_bf16), bf16_to_f32(shexp_gate_w[c]), sh_acc);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) {
            sh_acc += __shfl_xor_sync(0xffffffffu, sh_acc, o);
        }
        if (lane == 0u) s_wred[warp] = sh_acc;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
            out_shexp_scale[tok] = sigmoid_f(tot);
        }
        __syncthreads();
    }

    float logit = (tid < num_experts) ? logits_in[(u64)tok * (u64)num_experts + (u64)tid] : -QWEN4_INF;
    float mx = logit;
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0u) s_wred[warp] = mx;
    __syncthreads();
    if (tid == 0u) {
        float gmx = s_wred[0];
#pragma unroll
        for (u32 w = 1u; w < 8u; ++w) gmx = fmaxf(gmx, s_wred[w]);
        s_scalar = gmx;
    }
    __syncthreads();
    float gmx = s_scalar;

    float ev = (tid < num_experts) ? expf(logit - gmx) : 0.0f;
    float es = ev;
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) es += __shfl_xor_sync(0xffffffffu, es, o);
    if (lane == 0u) s_wred[warp] = es;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
        s_scalar = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();

    float my_p = (tid < num_experts) ? (ev * s_scalar) : -2.0f;
    u32 my_i = tid;
    float sum_top = 0.0f;

    for (u32 k = 0u; k < top_k; ++k) {
        float bv = my_p;
        u32 bi = my_i;
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wred[warp] = bv;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float best_v = s_wred[0];
            u32 best_i = s_wi[0];
#pragma unroll
            for (u32 w = 1u; w < 8u; ++w) {
                float cv = s_wred[w];
                u32 ci = s_wi[w];
                if (cv > best_v || (cv == best_v && ci < best_i)) {
                    best_v = cv;
                    best_i = ci;
                }
            }
            out_ids[(u64)tok * (u64)top_k + (u64)k] = best_i;
            out_weights[(u64)tok * (u64)top_k + (u64)k] = best_v;
            sum_top += best_v;
            s_picked = best_i;
        }
        __syncthreads();
        if (my_i == s_picked) {
            my_p = -2.0f;
        }
    }

    if (tid == 0u && renorm && sum_top > 0.0f) {
        float inv = 1.0f / sum_top;
        for (u32 k = 0u; k < top_k; ++k) {
            out_weights[(u64)tok * (u64)top_k + (u64)k] *= inv;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_moe_group_decode(
    const u32* __restrict__ expert_ids,
    u32* __restrict__ slice_eids,
    u32* __restrict__ slice_counts,
    u32* __restrict__ slice_tids,
    u32* __restrict__ out_num_slices,
    u32 total_tasks,
    u32 max_slices,
    u32 num_experts,
    u32 pdl
) {
    __shared__ u32 s_cnt[256];
    __shared__ u32 s_tids[256][16];
    __shared__ u32 s_nslices;

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    if (tid < 256u) {
        s_cnt[tid] = 0u;
    }
    if (tid == 0u) {
        s_nslices = 0u;
    }
    __syncthreads();

    if (tid == 0u) {
        for (u32 t = 0u; t < total_tasks; ++t) {
            u32 eid = expert_ids[t];
            if (eid < num_experts && eid < 256u) {
                u32 c = s_cnt[eid];
                if (c < 16u) {
                    s_tids[eid][c] = t;
                    s_cnt[eid] = c + 1u;
                }
            }
        }
        u32 ns = 0u;
        for (u32 e = 0u; e < num_experts && e < 256u; ++e) {
            u32 c = s_cnt[e];
            u32 pos = 0u;
            while (pos < c && ns < max_slices) {
                u32 take = (c - pos > 8u) ? 8u : (c - pos);
                slice_eids[ns] = e;
                slice_counts[ns] = take;
                for (u32 j = 0u; j < 8u; ++j) {
                    slice_tids[ns * 8u + j] = (j < take) ? s_tids[e][pos + j] : 0u;
                }
                pos += take;
                ns += 1u;
            }
        }
        s_nslices = ns;
        *out_num_slices = ns;
    }
    __syncthreads();
    u32 ns = s_nslices;
    for (u32 s = ns + tid; s < max_slices; s += 256u) {
        slice_counts[s] = 0u;
        slice_eids[s] = 0u;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128) void qwen4_stq_moe_prep_gu(
    const void* __restrict__ x,
    u32 x_bf16,
    const u8* __restrict__ experts_base,
    const u32* __restrict__ slice_eids,
    const u32* __restrict__ slice_counts,
    const u32* __restrict__ slice_tids,
    const u32* __restrict__ num_slices_dev,
    u16* __restrict__ hi_out,
    float* __restrict__ inv_out,
    u32 max_slices,
    u32 top_k,
    u32 hidden_size,
    u32 ff_size,
    u64 expert_blob_bytes,
    u32 pdl
) {
    __shared__ float sm[128];
    __shared__ float smax[4];

    pdl_wait(pdl);
    u32 nb = hidden_size >> 7;
    u32 per_slice = 2u * nb;
    u32 bx = blockIdx.x;
    u32 sl = bx / per_slice;
    u32 ns = num_slices_dev ? *num_slices_dev : max_slices;
    if (sl >= ns || sl >= max_slices) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 cnt = slice_counts[sl];
    if (cnt == 0u) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 rem = bx - sl * per_slice;
    u32 m = rem / nb;
    u32 blk = rem - m * nb;
    u32 tx = threadIdx.x;
    u32 col = blk * 128u + tx;

    u32 eid = slice_eids[sl];
    u64 tail_bytes = (u64)(6u * (hidden_size + ff_size));
    const u8* vec = experts_base + (u64)eid * expert_blob_bytes + (expert_blob_bytes - tail_bytes);
    const u16* suh = (m == 0u)
        ? (const u16*)vec
        : (const u16*)(vec + 2ull * (u64)(hidden_size + ff_size));
    float sv = f16_to_f32(suh[col]);

    u64 hi_slice_stride = 2ull * (u64)hidden_size * 8ull;
    u64 inv_slice_stride = 2ull * (u64)nb * 8ull;
    u16* hi_base = hi_out + (u64)sl * hi_slice_stride + (u64)m * (u64)hidden_size * 8ull;
    float* inv_base = inv_out + (u64)sl * inv_slice_stride + (u64)m * (u64)nb * 8ull;

    for (u32 c = 0u; c < cnt; ++c) {
        u32 task_id = slice_tids[sl * 8u + c];
        u32 tok = task_id / top_k;
        float xv = ld_act(x, (u64)tok * (u64)hidden_size + (u64)col, x_bf16);
        float v = fwht128(xv * sv, sm, (i32)tx);
        stq_split128_hi_slice(v, smax, hi_base, inv_base, (i32)c, 8, (i32)blk, tx);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 6) void qwen4_stq_moe_gu_t8(
    const u8* __restrict__ experts_base,
    const u32* __restrict__ slice_eids,
    const u32* __restrict__ slice_counts,
    const u32* __restrict__ num_slices_dev,
    const u16* __restrict__ hi_in,
    const float* __restrict__ inv_in,
    float* __restrict__ u_out,
    u32 max_slices,
    u32 hidden_size,
    u32 ff_size,
    u64 expert_blob_bytes,
    u32 pdl
) {
    __shared__ float part[2][4][8][16];
    __shared__ __align__(16) u32 wsmem[4][2][256];

    pdl_wait(pdl);
    u32 pbands = ff_size >> 5;
    u32 per_slice = 2u * pbands;
    u32 bx = blockIdx.x;
    u32 sl = bx / per_slice;
    u32 ns = num_slices_dev ? *num_slices_dev : max_slices;
    if (sl >= ns || sl >= max_slices) {
        pdl_launch_dependents(pdl);
        return;
    }
    i32 T = (i32)slice_counts[sl];
    if (T <= 0) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 rem = bx - sl * per_slice;
    u32 m = rem / pbands;
    u32 pb = rem - m * pbands;
    i32 warp = (i32)(threadIdx.x >> 5);
    i32 lane = (i32)(threadIdx.x & 31u);

    u32 eid = slice_eids[sl];
    u64 gu_mat_bytes = ((u64)ff_size >> 4) * ((u64)hidden_size >> 4) * 128ull;
    const u32* w_base = (const u32*)(experts_base + (u64)eid * expert_blob_bytes + (u64)m * gu_mat_bytes);
    i32 kt_n = (i32)(hidden_size >> 4);
    i32 nb = (i32)(hidden_size >> 7);
    const u32* pair_tiles = w_base + (u64)pb * (u64)kt_n * 64ull;

    i32 b0 = (warp * nb) >> 2;
    i32 b1 = ((warp + 1) * nb) >> 2;

    auto issue_half = [&](i32 stage, i32 hidx) {
        const uint4* src4 = (const uint4*)(pair_tiles + (u64)(4 * hidx) * 64ull);
        uint4* dst4 = (uint4*)(&wsmem[warp][stage][0]);
        cp_async_cg_16(dst4 + lane, src4 + lane);
        cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        cp_async_commit();
    };

    if (b0 < b1) {
        issue_half(0, 2 * b0);
    }

    i32 gid = lane >> 2;
    i32 tig = lane & 3;
    i32 eb = gid;
    i32 ec0 = 2 * tig;
    i32 ec1 = ec0 + 1;
    i32 t_act = (eb < T) ? eb : (T - 1);
    i32 c0 = (ec0 < T) ? ec0 : (T - 1);
    i32 c1 = (ec1 < T) ? ec1 : (T - 1);

    u64 hi_slice_stride = 2ull * (u64)hidden_size * 8ull;
    u64 inv_slice_stride = 2ull * (u64)nb * 8ull;
    const u16* hi_m = hi_in + (u64)sl * hi_slice_stride + (u64)m * (u64)hidden_size * 8ull;
    const uint2* xh = (const uint2*)hi_m + (u64)t_act * 4ull + (u64)tig;
    const float* inv_m = inv_in + (u64)sl * inv_slice_stride + (u64)m * (u64)nb * 8ull;
    const i32 kt_stride = 32;

    float rh0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float rh1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (b0 < b1) {
        i32 stage = 0;
#pragma unroll 1
        for (i32 b = b0; b < b1; ++b) {
            u32 dh0[2] = {0u, 0u};
            u32 dh1[2] = {0u, 0u};
#pragma unroll 1
            for (i32 half = 0; half < 2; ++half) {
                bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) {
                    issue_half(stage ^ 1, 2 * b + half + 1);
                }
                const uint2* xh_h = xh + (u64)(8 * b + 4 * half) * (u64)kt_stride;
                uint2 h0 = __ldg(xh_h + 0 * kt_stride);
                uint2 h1 = __ldg(xh_h + 1 * kt_stride);
                uint2 h2 = __ldg(xh_h + 2 * kt_stride);
                uint2 h3 = __ldg(xh_h + 3 * kt_stride);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const u32* cur = &wsmem[warp][stage][0];
                u32 af[4];

                decode_pair1_n64_frag(cur + 0 * 64, lane, af);
                mma16816_f16_acc(dh0, af, h0.x, h0.y);
                decode_pair1_n64_frag(cur + 0 * 64 + 32, lane, af);
                mma16816_f16_acc(dh1, af, h0.x, h0.y);

                decode_pair1_n64_frag(cur + 1 * 64, lane, af);
                mma16816_f16_acc(dh0, af, h1.x, h1.y);
                decode_pair1_n64_frag(cur + 1 * 64 + 32, lane, af);
                mma16816_f16_acc(dh1, af, h1.x, h1.y);

                decode_pair1_n64_frag(cur + 2 * 64, lane, af);
                mma16816_f16_acc(dh0, af, h2.x, h2.y);
                decode_pair1_n64_frag(cur + 2 * 64 + 32, lane, af);
                mma16816_f16_acc(dh1, af, h2.x, h2.y);

                decode_pair1_n64_frag(cur + 3 * 64, lane, af);
                mma16816_f16_acc(dh0, af, h3.x, h3.y);
                decode_pair1_n64_frag(cur + 3 * 64 + 32, lane, af);
                mma16816_f16_acc(dh1, af, h3.x, h3.y);

                __syncwarp();
                stage ^= 1;
            }
            const float* inv_b = inv_m + (u64)b * 8ull;
            stq_fold_f16_pair(rh0, rh1, dh0, dh1, __ldg(inv_b + c0), __ldg(inv_b + c1));
        }
    }

    if (ec0 < T) {
        part[0][warp][ec0][gid] = rh0[0];
        part[0][warp][ec0][gid + 8] = rh0[2];
        part[1][warp][ec0][gid] = rh1[0];
        part[1][warp][ec0][gid + 8] = rh1[2];
    }
    if (ec1 < T) {
        part[0][warp][ec1][gid] = rh0[1];
        part[0][warp][ec1][gid + 8] = rh0[3];
        part[1][warp][ec1][gid] = rh1[1];
        part[1][warp][ec1][gid + 8] = rh1[3];
    }
    __syncthreads();

    u64 u_slice_stride = 2ull * 8ull * (u64)ff_size;
    float* om = u_out + (u64)sl * u_slice_stride + (u64)m * 8ull * (u64)ff_size;
    i32 total_out = 32 * T;
    for (i32 idx = (i32)threadIdx.x; idx < total_out; idx += 128) {
        i32 c = idx >> 5;
        i32 o = idx & 31;
        i32 s2 = o >> 4;
        i32 o16 = o & 15;
        float v = part[s2][0][c][o16] + part[s2][1][c][o16] + part[s2][2][c][o16] + part[s2][3][c][o16];
        om[(u64)c * (u64)ff_size + (u64)(32u * pb + (u32)o)] = v;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128) void qwen4_stq_moe_swiglu_prep_down(
    const u8* __restrict__ experts_base,
    const u32* __restrict__ slice_eids,
    const u32* __restrict__ slice_counts,
    const u32* __restrict__ num_slices_dev,
    const float* __restrict__ u_gu,
    u16* __restrict__ hi_down,
    float* __restrict__ inv_down,
    u32 max_slices,
    u32 hidden_size,
    u32 ff_size,
    u64 expert_blob_bytes,
    u32 pdl
) {
    __shared__ float sm[128];
    __shared__ float smax[4];

    pdl_wait(pdl);
    u32 nb_ff = ff_size >> 7;
    u32 bx = blockIdx.x;
    u32 sl = bx / nb_ff;
    u32 ns = num_slices_dev ? *num_slices_dev : max_slices;
    if (sl >= ns || sl >= max_slices) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 cnt = slice_counts[sl];
    if (cnt == 0u) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 blk = bx - sl * nb_ff;
    u32 tx = threadIdx.x;
    u32 col = blk * 128u + tx;

    u32 eid = slice_eids[sl];
    u64 tail_bytes = (u64)(6u * (hidden_size + ff_size));
    const u8* vec = experts_base + (u64)eid * expert_blob_bytes + (expert_blob_bytes - tail_bytes);
    const u16* svh_g = (const u16*)(vec + 2ull * (u64)hidden_size);
    const u16* svh_u = (const u16*)(vec + 2ull * (u64)(2u * hidden_size + ff_size));
    const u16* suh_d = (const u16*)(vec + 4ull * (u64)(hidden_size + ff_size));

    float svg = f16_to_f32(svh_g[col]);
    float svu = f16_to_f32(svh_u[col]);
    float sud = f16_to_f32(suh_d[col]);

    u64 u_slice_stride = 2ull * 8ull * (u64)ff_size;
    const float* ug_base = u_gu + (u64)sl * u_slice_stride;
    const float* uu_base = ug_base + 8ull * (u64)ff_size;

    u16* hi_base = hi_down + (u64)sl * (u64)ff_size * 8ull;
    float* inv_base = inv_down + (u64)sl * (u64)nb_ff * 8ull;

    for (u32 c = 0u; c < cnt; ++c) {
        float g_val = fwht128(ug_base[(u64)c * (u64)ff_size + (u64)col], sm, (i32)tx) * svg;
        float u_val = fwht128(uu_base[(u64)c * (u64)ff_size + (u64)col], sm, (i32)tx) * svu;
        float h = silu_f(g_val) * u_val;
        float hd = fwht128(h * sud, sm, (i32)tx);
        stq_split128_hi_slice(hd, smax, hi_base, inv_base, (i32)c, 8, (i32)blk, tx);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 6) void qwen4_stq_moe_down_t8(
    const u8* __restrict__ experts_base,
    const u32* __restrict__ slice_eids,
    const u32* __restrict__ slice_counts,
    const u32* __restrict__ num_slices_dev,
    const u16* __restrict__ hi_down,
    const float* __restrict__ inv_down,
    float* __restrict__ u_down,
    u32 max_slices,
    u32 hidden_size,
    u32 ff_size,
    u64 expert_blob_bytes,
    u32 pdl
) {
    __shared__ float part[2][4][8][16];
    __shared__ __align__(16) u32 wsmem[4][2][256];

    pdl_wait(pdl);
    u32 pbands = hidden_size >> 5;
    u32 bx = blockIdx.x;
    u32 sl = bx / pbands;
    u32 ns = num_slices_dev ? *num_slices_dev : max_slices;
    if (sl >= ns || sl >= max_slices) {
        pdl_launch_dependents(pdl);
        return;
    }
    i32 T = (i32)slice_counts[sl];
    if (T <= 0) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 pb = bx - sl * pbands;
    i32 warp = (i32)(threadIdx.x >> 5);
    i32 lane = (i32)(threadIdx.x & 31u);

    u32 eid = slice_eids[sl];
    u64 gu_mat_bytes = ((u64)ff_size >> 4) * ((u64)hidden_size >> 4) * 128ull;
    const u32* w_base = (const u32*)(experts_base + (u64)eid * expert_blob_bytes + 2ull * gu_mat_bytes);
    i32 kt_n = (i32)(ff_size >> 4);
    i32 nb = (i32)(ff_size >> 7);
    const u32* pair_tiles = w_base + (u64)pb * (u64)kt_n * 64ull;

    i32 b0 = (warp * nb) >> 2;
    i32 b1 = ((warp + 1) * nb) >> 2;

    auto issue_half = [&](i32 stage, i32 hidx) {
        const uint4* src4 = (const uint4*)(pair_tiles + (u64)(4 * hidx) * 64ull);
        uint4* dst4 = (uint4*)(&wsmem[warp][stage][0]);
        cp_async_cg_16(dst4 + lane, src4 + lane);
        cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        cp_async_commit();
    };

    if (b0 < b1) {
        issue_half(0, 2 * b0);
    }

    i32 gid = lane >> 2;
    i32 tig = lane & 3;
    i32 eb = gid;
    i32 ec0 = 2 * tig;
    i32 ec1 = ec0 + 1;
    i32 t_act = (eb < T) ? eb : (T - 1);
    i32 c0 = (ec0 < T) ? ec0 : (T - 1);
    i32 c1 = (ec1 < T) ? ec1 : (T - 1);

    const u16* hi_m = hi_down + (u64)sl * (u64)ff_size * 8ull;
    const uint2* xh = (const uint2*)hi_m + (u64)t_act * 4ull + (u64)tig;
    const float* inv_m = inv_down + (u64)sl * (u64)nb * 8ull;
    const i32 kt_stride = 32;

    float rh0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float rh1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (b0 < b1) {
        i32 stage = 0;
#pragma unroll 1
        for (i32 b = b0; b < b1; ++b) {
            u32 dh0[2] = {0u, 0u};
            u32 dh1[2] = {0u, 0u};
#pragma unroll 1
            for (i32 half = 0; half < 2; ++half) {
                bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) {
                    issue_half(stage ^ 1, 2 * b + half + 1);
                }
                const uint2* xh_h = xh + (u64)(8 * b + 4 * half) * (u64)kt_stride;
                uint2 h0 = __ldg(xh_h + 0 * kt_stride);
                uint2 h1 = __ldg(xh_h + 1 * kt_stride);
                uint2 h2 = __ldg(xh_h + 2 * kt_stride);
                uint2 h3 = __ldg(xh_h + 3 * kt_stride);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const u32* cur = &wsmem[warp][stage][0];
                u32 af[4];

                decode_pair1_n64_frag(cur + 0 * 64, lane, af);
                mma16816_f16_acc(dh0, af, h0.x, h0.y);
                decode_pair1_n64_frag(cur + 0 * 64 + 32, lane, af);
                mma16816_f16_acc(dh1, af, h0.x, h0.y);

                decode_pair1_n64_frag(cur + 1 * 64, lane, af);
                mma16816_f16_acc(dh0, af, h1.x, h1.y);
                decode_pair1_n64_frag(cur + 1 * 64 + 32, lane, af);
                mma16816_f16_acc(dh1, af, h1.x, h1.y);

                decode_pair1_n64_frag(cur + 2 * 64, lane, af);
                mma16816_f16_acc(dh0, af, h2.x, h2.y);
                decode_pair1_n64_frag(cur + 2 * 64 + 32, lane, af);
                mma16816_f16_acc(dh1, af, h2.x, h2.y);

                decode_pair1_n64_frag(cur + 3 * 64, lane, af);
                mma16816_f16_acc(dh0, af, h3.x, h3.y);
                decode_pair1_n64_frag(cur + 3 * 64 + 32, lane, af);
                mma16816_f16_acc(dh1, af, h3.x, h3.y);

                __syncwarp();
                stage ^= 1;
            }
            const float* inv_b = inv_m + (u64)b * 8ull;
            stq_fold_f16_pair(rh0, rh1, dh0, dh1, __ldg(inv_b + c0), __ldg(inv_b + c1));
        }
    }

    if (ec0 < T) {
        part[0][warp][ec0][gid] = rh0[0];
        part[0][warp][ec0][gid + 8] = rh0[2];
        part[1][warp][ec0][gid] = rh1[0];
        part[1][warp][ec0][gid + 8] = rh1[2];
    }
    if (ec1 < T) {
        part[0][warp][ec1][gid] = rh0[1];
        part[0][warp][ec1][gid + 8] = rh0[3];
        part[1][warp][ec1][gid] = rh1[1];
        part[1][warp][ec1][gid + 8] = rh1[3];
    }
    __syncthreads();

    float* om = u_down + (u64)sl * 8ull * (u64)hidden_size;
    i32 total_out = 32 * T;
    for (i32 idx = (i32)threadIdx.x; idx < total_out; idx += 128) {
        i32 c = idx >> 5;
        i32 o = idx & 31;
        i32 s2 = o >> 4;
        i32 o16 = o & 15;
        float v = part[s2][0][c][o16] + part[s2][1][c][o16] + part[s2][2][c][o16] + part[s2][3][c][o16];
        om[(u64)c * (u64)hidden_size + (u64)(32u * pb + (u32)o)] = v;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128) void qwen4_stq_moe_down_out(
    const u8* __restrict__ experts_base,
    const u32* __restrict__ slice_eids,
    const u32* __restrict__ slice_counts,
    const u32* __restrict__ slice_tids,
    const u32* __restrict__ num_slices_dev,
    const float* __restrict__ u_down,
    float* __restrict__ parts_out,
    u32 max_slices,
    u32 hidden_size,
    u32 ff_size,
    u64 expert_blob_bytes,
    u32 pdl
) {
    __shared__ float sm[128];

    pdl_wait(pdl);
    u32 nb = hidden_size >> 7;
    u32 bx = blockIdx.x;
    u32 sl = bx / nb;
    u32 ns = num_slices_dev ? *num_slices_dev : max_slices;
    if (sl >= ns || sl >= max_slices) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 cnt = slice_counts[sl];
    if (cnt == 0u) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 blk = bx - sl * nb;
    u32 tx = threadIdx.x;
    u32 col = blk * 128u + tx;

    u32 eid = slice_eids[sl];
    u64 tail_bytes = (u64)(6u * (hidden_size + ff_size));
    const u8* vec = experts_base + (u64)eid * expert_blob_bytes + (expert_blob_bytes - tail_bytes);
    const u16* svh_d = (const u16*)(vec + 4ull * (u64)(hidden_size + ff_size) + 2ull * (u64)ff_size);
    float svd = f16_to_f32(svh_d[col]);

    const float* ud_base = u_down + (u64)sl * 8ull * (u64)hidden_size;
    for (u32 c = 0u; c < cnt; ++c) {
        u32 task_id = slice_tids[sl * 8u + c];
        float v = fwht128(ud_base[(u64)c * (u64)hidden_size + (u64)col], sm, (i32)tx) * svd;
        parts_out[(u64)task_id * (u64)hidden_size + (u64)col] = v;
    }
    pdl_launch_dependents(pdl);
}

struct Qwen4AblSlotHeader {
    u32 hidden_size;
    u32 num_layers;
    u32 max_rank;
    float scale;
};

__device__ __forceinline__ u32 resolve_abl4_header(
    const void* abl_slot,
    u32 abl_layer,
    u32 abl_site,
    float abl_scale_override,
    u32& out_h,
    u32& out_rmax,
    float& out_gscale,
    const float*& out_m_mat,
    const float*& out_basis
) {
    if (!abl_slot) return 0u;
    const Qwen4AblSlotHeader* hdr = (const Qwen4AblSlotHeader*)abl_slot;
    u32 h = hdr->hidden_size;
    u32 nl = hdr->num_layers;
    u32 rmax = hdr->max_rank;
    float gscale = (abl_scale_override >= 0.0f) ? (hdr->scale * abl_scale_override) : hdr->scale;
    if (h == 0u || rmax == 0u || abl_layer >= nl || abl_site >= 2u || gscale == 0.0f) return 0u;

    u64 layer_stride = 4ull + (2ull * (u64)rmax * (u64)rmax + (u64)h * (u64)rmax) * 4ull;
    const u8* lbase = (const u8*)abl_slot + 16ull + (u64)abl_layer * layer_stride;
    u32 rank = *(const u32*)lbase;
    if (rank == 0u || rank > 64u || rank > rmax) return 0u;

    const float* mats = (const float*)(lbase + 4ull);
    out_h = h;
    out_rmax = rmax;
    out_gscale = gscale;
    out_m_mat = mats + (u64)abl_site * (u64)rmax * (u64)rmax;
    out_basis = mats + 2ull * (u64)rmax * (u64)rmax;
    return rank;
}

__device__ __forceinline__ void apply_abl4_inplace_2048(
    float (&vals)[8],
    const void* abl_slot,
    u32 abl_layer,
    u32 abl_site,
    float abl_scale_override,
    float* s_wred,
    float* s_dots,
    float* s_proj,
    u32 vec4_layout
) {
    u32 h = 0u;
    u32 rmax = 0u;
    float gscale = 0.0f;
    const float* m_mat = nullptr;
    const float* basis = nullptr;
    u32 rank = resolve_abl4_header(
        abl_slot, abl_layer, abl_site, abl_scale_override, h, rmax, gscale, m_mat, basis
    );
    if (rank == 0u) return;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;

    for (u32 r = 0u; r < rank; ++r) {
        float d = 0.0f;
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 col = vec4_layout ? (((j < 4u) ? 0u : 1024u) + tid * 4u + (j & 3u)) : (tid + j * 256u);
            if (col < h) {
                d = fmaf(vals[j], basis[(u64)col * (u64)rmax + (u64)r], d);
            }
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (lane == 0u) s_wred[warp] = d;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
            s_dots[r] = tot;
        }
        __syncthreads();
    }

    if (tid < rank) {
        float acc = 0.0f;
        for (u32 j = 0u; j < rank; ++j) {
            acc = fmaf(m_mat[(u64)tid * (u64)rmax + (u64)j], s_dots[j], acc);
        }
        s_proj[tid] = gscale * acc;
    }
    __syncthreads();

    for (u32 r = 0u; r < rank; ++r) {
        float pr = s_proj[r];
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 col = vec4_layout ? (((j < 4u) ? 0u : 1024u) + tid * 4u + (j & 3u)) : (tid + j * 256u);
            if (col < h) {
                vals[j] -= pr * basis[(u64)col * (u64)rmax + (u64)r];
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float qwen4_moe_combine_scalar_elem(
    const float* p_tok,
    const float* rw_tok,
    const float* sh_tok,
    float g_sh,
    u32 top_k,
    u32 hidden_size,
    u32 col
) {
    float acc = 0.0f;
#pragma unroll 1
    for (u32 e = 0u; e < top_k; ++e) {
        acc = fmaf(rw_tok[e], p_tok[(u64)e * (u64)hidden_size + (u64)col], acc);
    }
    if (sh_tok) {
        acc = fmaf(sh_tok[col], g_sh, acc);
    }
    return acc;
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_moe_combine_abl_grwrite(
    const float* __restrict__ parts,
    const float* __restrict__ router_weights,
    const float* __restrict__ shared_raw,
    const float* __restrict__ shexp_scale,
    const void* __restrict__ abl_slot,
    u32 abl_layer,
    u32 abl_site,
    float abl_scale_override,
    const float* __restrict__ inject_scale,
    float* __restrict__ r_streams,
    float* __restrict__ block_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 top_k,
    u32 hc_count,
    u32 pdl
) {
    __shared__ float s_wred[8];
    __shared__ float s_dots[64];
    __shared__ float s_proj[64];

    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    float g_sh = shexp_scale ? shexp_scale[tok] : 1.0f;

    if ((hidden_size & 3u) == 0u && hidden_size <= 2048u) {
        u32 c0 = tid * 4u;
        u32 c1 = c0 + 1024u;
        float vals[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float* rw_tok = router_weights + (u64)tok * (u64)top_k;
        const float* p_tok = parts + (u64)tok * (u64)top_k * (u64)hidden_size;

        for (u32 e = 0u; e < top_k; ++e) {
            float w = rw_tok[e];
            const float* pe = p_tok + (u64)e * (u64)hidden_size;
            if (c0 < hidden_size) {
                float4 p0 = __ldg((const float4*)(pe + c0));
                vals[0] = fmaf(w, p0.x, vals[0]);
                vals[1] = fmaf(w, p0.y, vals[1]);
                vals[2] = fmaf(w, p0.z, vals[2]);
                vals[3] = fmaf(w, p0.w, vals[3]);
            }
            if (c1 < hidden_size) {
                float4 p1 = __ldg((const float4*)(pe + c1));
                vals[4] = fmaf(w, p1.x, vals[4]);
                vals[5] = fmaf(w, p1.y, vals[5]);
                vals[6] = fmaf(w, p1.z, vals[6]);
                vals[7] = fmaf(w, p1.w, vals[7]);
            }
        }
        if (shared_raw) {
            const float* sh_tok = shared_raw + (u64)tok * (u64)hidden_size;
            if (c0 < hidden_size) {
                float4 s0 = __ldg((const float4*)(sh_tok + c0));
                vals[0] = fmaf(s0.x, g_sh, vals[0]);
                vals[1] = fmaf(s0.y, g_sh, vals[1]);
                vals[2] = fmaf(s0.z, g_sh, vals[2]);
                vals[3] = fmaf(s0.w, g_sh, vals[3]);
            }
            if (c1 < hidden_size) {
                float4 s1 = __ldg((const float4*)(sh_tok + c1));
                vals[4] = fmaf(s1.x, g_sh, vals[4]);
                vals[5] = fmaf(s1.y, g_sh, vals[5]);
                vals[6] = fmaf(s1.z, g_sh, vals[6]);
                vals[7] = fmaf(s1.w, g_sh, vals[7]);
            }
        }

        if (abl_slot) {
            apply_abl4_inplace_2048(vals, abl_slot, abl_layer, abl_site, abl_scale_override, s_wred, s_dots, s_proj, 1u);
        }

        if (block_out) {
            float* bo = block_out + (u64)tok * (u64)hidden_size;
            if (c0 < hidden_size) {
                *(float4*)(bo + c0) = make_float4(vals[0], vals[1], vals[2], vals[3]);
            }
            if (c1 < hidden_size) {
                *(float4*)(bo + c1) = make_float4(vals[4], vals[5], vals[6], vals[7]);
            }
        }

        if (r_streams && inject_scale) {
            u64 hc_dim = (u64)hc_count * (u64)hidden_size;
            float* r_tok = r_streams + (u64)tok * hc_dim;
            for (u32 c = 0u; c < hc_count; ++c) {
                float isc = inject_scale[(u64)tok * (u64)hc_count + (u64)c];
                float* rc = r_tok + (u64)c * (u64)hidden_size;
                if (c0 < hidden_size) {
                    float4 r0 = *(const float4*)(rc + c0);
                    *(float4*)(rc + c0) = make_float4(
                        fmaf(vals[0], isc, r0.x),
                        fmaf(vals[1], isc, r0.y),
                        fmaf(vals[2], isc, r0.z),
                        fmaf(vals[3], isc, r0.w)
                    );
                }
                if (c1 < hidden_size) {
                    float4 r1 = *(const float4*)(rc + c1);
                    *(float4*)(rc + c1) = make_float4(
                        fmaf(vals[4], isc, r1.x),
                        fmaf(vals[5], isc, r1.y),
                        fmaf(vals[6], isc, r1.z),
                        fmaf(vals[7], isc, r1.w)
                    );
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    if (hidden_size <= 2048u) {
        float vals[8];
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 col = tid + j * 256u;
            float acc = 0.0f;
            if (col < hidden_size) {
#pragma unroll 1
                for (u32 e = 0u; e < top_k; ++e) {
                    float w = router_weights[(u64)tok * (u64)top_k + (u64)e];
                    float p = parts[((u64)tok * (u64)top_k + (u64)e) * (u64)hidden_size + (u64)col];
                    acc = fmaf(w, p, acc);
                }
                if (shared_raw) {
                    acc = fmaf(shared_raw[(u64)tok * (u64)hidden_size + (u64)col], g_sh, acc);
                }
            }
            vals[j] = acc;
        }

        if (abl_slot) {
            apply_abl4_inplace_2048(vals, abl_slot, abl_layer, abl_site, abl_scale_override, s_wred, s_dots, s_proj, 0u);
        }

        if (block_out) {
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 col = tid + j * 256u;
                if (col < hidden_size) {
                    block_out[(u64)tok * (u64)hidden_size + (u64)col] = vals[j];
                }
            }
        }

        if (r_streams && inject_scale) {
            u64 hc_dim = (u64)hc_count * (u64)hidden_size;
            float* r_tok = r_streams + (u64)tok * hc_dim;
            for (u32 c = 0u; c < hc_count; ++c) {
                float isc = inject_scale[(u64)tok * (u64)hc_count + (u64)c];
                float* rc = r_tok + (u64)c * (u64)hidden_size;
#pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 col = tid + j * 256u;
                    if (col < hidden_size) {
                        rc[col] = fmaf(vals[j], isc, rc[col]);
                    }
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    const float* rw_tok = router_weights + (u64)tok * (u64)top_k;
    const float* p_tok = parts + (u64)tok * (u64)top_k * (u64)hidden_size;
    const float* sh_tok = shared_raw ? (shared_raw + (u64)tok * (u64)hidden_size) : nullptr;
    float* bo = block_out ? (block_out + (u64)tok * (u64)hidden_size) : nullptr;
    if (bo) {
        for (u32 col = tid; col < hidden_size; col += 256u) {
            bo[col] = qwen4_moe_combine_scalar_elem(p_tok, rw_tok, sh_tok, g_sh, top_k, hidden_size, col);
        }
        __syncthreads();
    }

    u32 abl_h = 0u;
    u32 rmax = 0u;
    float gscale = 0.0f;
    const float* m_mat = nullptr;
    const float* basis = nullptr;
    u32 rank = resolve_abl4_header(
        abl_slot, abl_layer, abl_site, abl_scale_override, abl_h, rmax, gscale, m_mat, basis
    );
    if (rank > 0u) {
        u32 lane = tid & 31u;
        u32 warp = tid >> 5;
        for (u32 r = 0u; r < rank; ++r) {
            float d = 0.0f;
            for (u32 col = tid; col < hidden_size; col += 256u) {
                if (col < abl_h) {
                    float v = bo
                        ? bo[col]
                        : qwen4_moe_combine_scalar_elem(p_tok, rw_tok, sh_tok, g_sh, top_k, hidden_size, col);
                    d = fmaf(v, basis[(u64)col * (u64)rmax + (u64)r], d);
                }
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0u) s_wred[warp] = d;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
#pragma unroll
                for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
                s_dots[r] = tot;
            }
            __syncthreads();
        }
        if (tid < rank) {
            float acc = 0.0f;
            for (u32 j = 0u; j < rank; ++j) {
                acc = fmaf(m_mat[(u64)tid * (u64)rmax + (u64)j], s_dots[j], acc);
            }
            s_proj[tid] = gscale * acc;
        }
        __syncthreads();
    }

    u64 hc_dim = (u64)hc_count * (u64)hidden_size;
    float* r_tok = (r_streams && inject_scale) ? (r_streams + (u64)tok * hc_dim) : nullptr;
    for (u32 col = tid; col < hidden_size; col += 256u) {
        float v = bo
            ? bo[col]
            : qwen4_moe_combine_scalar_elem(p_tok, rw_tok, sh_tok, g_sh, top_k, hidden_size, col);
        if (rank > 0u && col < abl_h) {
            for (u32 r = 0u; r < rank; ++r) {
                v -= s_proj[r] * basis[(u64)col * (u64)rmax + (u64)r];
            }
            if (bo) bo[col] = v;
        }
        if (r_tok) {
            for (u32 c = 0u; c < hc_count; ++c) {
                float isc = inject_scale[(u64)tok * (u64)hc_count + (u64)c];
                float* rc = r_tok + (u64)c * (u64)hidden_size;
                rc[col] = fmaf(v, isc, rc[col]);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_moe_build_prefill_plan(
    const u32* __restrict__ expert_ids,
    u32* __restrict__ counts,
    u32* __restrict__ offsets,
    u32* __restrict__ sorted_task_ids,
    u32* __restrict__ tile_expert_ids,
    u32* __restrict__ tile_m0,
    u32* __restrict__ total_tiles_dev,
    u32 total_tasks,
    u32 num_experts,
    u32 tile_m,
    u32 max_tiles,
    u32 pdl
) {
    __shared__ u32 s_cnt[256];
    __shared__ u32 s_off[257];
    __shared__ u32 s_cur[256];
    __shared__ u32 s_tile_off[257];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    if (tid < 256u) {
        s_cnt[tid] = 0u;
    }
    __syncthreads();

    for (u32 t = tid; t < total_tasks; t += 256u) {
        u32 e = expert_ids[t];
        if (e < num_experts && e < 256u) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        u32 acc = 0u;
        u32 tacc = 0u;
        for (u32 e = 0u; e < 256u; ++e) {
            u32 c = (e < num_experts) ? s_cnt[e] : 0u;
            s_off[e] = acc;
            s_cur[e] = acc;
            s_tile_off[e] = tacc;
            acc += c;
            tacc += (c + tile_m - 1u) / tile_m;
        }
        s_off[256] = acc;
        s_tile_off[256] = tacc;
        *total_tiles_dev = (tacc < max_tiles) ? tacc : max_tiles;
    }
    __syncthreads();

    if (tid < num_experts && tid < 256u) {
        counts[tid] = s_cnt[tid];
        offsets[tid] = s_off[tid];
    }
    if (tid == 0u) {
        offsets[num_experts] = s_off[num_experts];
    }

    for (u32 t = tid; t < total_tasks; t += 256u) {
        u32 e = expert_ids[t];
        if (e < num_experts && e < 256u) {
            u32 pos = atomicAdd(&s_cur[e], 1u);
            sorted_task_ids[pos] = t;
        }
    }

    if (tid < num_experts && tid < 256u) {
        u32 c = s_cnt[tid];
        u32 nt = (c + tile_m - 1u) / tile_m;
        u32 base_t = s_tile_off[tid];
        for (u32 k = 0u; k < nt; ++k) {
            u32 ti = base_t + k;
            if (ti < max_tiles) {
                tile_expert_ids[ti] = tid;
                tile_m0[ti] = k * tile_m;
            }
        }
    }
    __syncthreads();
    u32 tot_t = s_tile_off[256];
    for (u32 ti = tot_t + tid; ti < max_tiles; ti += 256u) {
        tile_expert_ids[ti] = 0xffffffffu;
        tile_m0[ti] = 0u;
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ void fwht128_warp32(float& v0, float& v1, float& v2, float& v3, i32 lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
#pragma unroll
    for (i32 len = 1; len < 32; len <<= 1) {
        float s = (lane & len) ? -1.0f : 1.0f;
        float o0 = __shfl_xor_sync(0xffffffffu, v0, len);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, len);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, len);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, len);
        v0 = fmaf(s, v0, o0);
        v1 = fmaf(s, v1, o1);
        v2 = fmaf(s, v2, o2);
        v3 = fmaf(s, v3, o3);
    }
    const float sc = 0.08838834764831845f;
    v0 *= sc;
    v1 *= sc;
    v2 *= sc;
    v3 *= sc;
}

__device__ __forceinline__ void stq_warp_quant_store128(
    float v0,
    float v1,
    float v2,
    float v3,
    u32 lane,
    u16* hi_row,
    float* inv_slot
) {
    fwht128_warp32(v0, v1, v2, v3, (i32)lane);
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    bool live = mx >= 0x1p-100f;
    i32 ex = live ? ((i32)((__float_as_uint(mx) >> 23) & 0xffu) - 126) : 0;
    float s = live ? __uint_as_float((u32)(127 + 6 - ex) << 23) : 0.0f;
    hi_row[lane] = f32_to_f16(v0 * s);
    hi_row[lane + 32u] = f32_to_f16(v1 * s);
    hi_row[lane + 64u] = f32_to_f16(v2 * s);
    hi_row[lane + 96u] = f32_to_f16(v3 * s);
    if (lane == 0u) {
        *inv_slot = live ? __uint_as_float((u32)(127 + ex - 6) << 23) : 0.0f;
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void qwen4_stq_prefill_prep_gu(
    const void* __restrict__ x,
    u32 x_bf16,
    const u8* __restrict__ experts_base,
    const u32* __restrict__ expert_ids,
    const u32* __restrict__ sorted_task_ids,
    u16* __restrict__ hi_out,
    float* __restrict__ inv_out,
    u32 total_tasks,
    u32 top_k,
    u32 hidden_size,
    u32 ff_size,
    u64 expert_blob_bytes,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 blk = blockIdx.x;
    u32 tx = threadIdx.x;
    u32 warp = tx >> 5;
    u32 lane = tx & 31u;
    u32 s0 = blockIdx.y * 128u + warp * 32u;
    if (s0 >= total_tasks) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 nb = hidden_size >> 7;
    u32 col0 = blk * 128u + lane;
    u64 tail_bytes = (u64)(6u * (hidden_size + ff_size));
    u64 suh_u_off = 2ull * (u64)(hidden_size + ff_size);

    u32 prev_eid = 0xffffffffu;
    float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
    u32 s_end = s0 + 32u;
    if (s_end > total_tasks) s_end = total_tasks;

#pragma unroll 1
    for (u32 sorted_idx = s0; sorted_idx < s_end; ++sorted_idx) {
        u32 task_id = sorted_task_ids[sorted_idx];
        u32 tok = (top_k == 8u) ? (task_id >> 3) : (task_id / top_k);
        u32 eid = expert_ids[task_id];
        if (eid != prev_eid) {
            const u8* vec = experts_base + (u64)eid * expert_blob_bytes + (expert_blob_bytes - tail_bytes);
            const u16* suh_g = (const u16*)vec;
            const u16* suh_u = (const u16*)(vec + suh_u_off);
            sg0 = f16_to_f32(suh_g[col0]);
            sg1 = f16_to_f32(suh_g[col0 + 32u]);
            sg2 = f16_to_f32(suh_g[col0 + 64u]);
            sg3 = f16_to_f32(suh_g[col0 + 96u]);
            su0 = f16_to_f32(suh_u[col0]);
            su1 = f16_to_f32(suh_u[col0 + 32u]);
            su2 = f16_to_f32(suh_u[col0 + 64u]);
            su3 = f16_to_f32(suh_u[col0 + 96u]);
            prev_eid = eid;
        }
        u64 x_base = (u64)tok * (u64)hidden_size + (u64)col0;
        float x0 = ld_act(x, x_base, x_bf16);
        float x1 = ld_act(x, x_base + 32ull, x_bf16);
        float x2 = ld_act(x, x_base + 64ull, x_bf16);
        float x3 = ld_act(x, x_base + 96ull, x_bf16);

        stq_warp_quant_store128(
            x0 * sg0,
            x1 * sg1,
            x2 * sg2,
            x3 * sg3,
            lane,
            hi_out + (u64)sorted_idx * (u64)hidden_size + (u64)(blk * 128u),
            inv_out + (u64)blk * (u64)total_tasks + (u64)sorted_idx
        );
        stq_warp_quant_store128(
            x0 * su0,
            x1 * su1,
            x2 * su2,
            x3 * su3,
            lane,
            hi_out + ((u64)total_tasks + (u64)sorted_idx) * (u64)hidden_size + (u64)(blk * 128u),
            inv_out + ((u64)nb + (u64)blk) * (u64)total_tasks + (u64)sorted_idx
        );
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 6) void qwen4_stq_prefill_swiglu_prep_down(
    const u8* __restrict__ experts_base,
    const u32* __restrict__ expert_ids,
    const u32* __restrict__ sorted_task_ids,
    const float* __restrict__ u_gu_post,
    u16* __restrict__ hi_down,
    float* __restrict__ inv_down,
    u32 total_tasks,
    u32 hidden_size,
    u32 ff_size,
    u64 expert_blob_bytes,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 blk = blockIdx.x;
    u32 tx = threadIdx.x;
    u32 warp = tx >> 5;
    u32 lane = tx & 31u;
    u32 s0 = blockIdx.y * 128u + warp * 32u;
    if (s0 >= total_tasks) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 col0 = blk * 128u + lane;
    u64 tail_bytes = (u64)(6u * (hidden_size + ff_size));
    u64 suh_d_off = 4ull * (u64)(hidden_size + ff_size);

    u32 prev_eid = 0xffffffffu;
    float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
    u32 s_end = s0 + 32u;
    if (s_end > total_tasks) s_end = total_tasks;

#pragma unroll 1
    for (u32 sorted_idx = s0; sorted_idx < s_end; ++sorted_idx) {
        u32 task_id = sorted_task_ids[sorted_idx];
        u32 eid = expert_ids[task_id];
        if (eid != prev_eid) {
            const u8* vec = experts_base + (u64)eid * expert_blob_bytes + (expert_blob_bytes - tail_bytes);
            const u16* suh_d = (const u16*)(vec + suh_d_off);
            sd0 = f16_to_f32(suh_d[col0]);
            sd1 = f16_to_f32(suh_d[col0 + 32u]);
            sd2 = f16_to_f32(suh_d[col0 + 64u]);
            sd3 = f16_to_f32(suh_d[col0 + 96u]);
            prev_eid = eid;
        }
        const float* gp = u_gu_post + (u64)sorted_idx * (u64)ff_size + (u64)col0;
        const float* up = u_gu_post + ((u64)total_tasks + (u64)sorted_idx) * (u64)ff_size + (u64)col0;
        float h0 = (silu_f(gp[0]) * up[0]) * sd0;
        float h1 = (silu_f(gp[32]) * up[32]) * sd1;
        float h2 = (silu_f(gp[64]) * up[64]) * sd2;
        float h3 = (silu_f(gp[96]) * up[96]) * sd3;

        stq_warp_quant_store128(
            h0,
            h1,
            h2,
            h3,
            lane,
            hi_down + (u64)sorted_idx * (u64)ff_size + (u64)(blk * 128u),
            inv_down + (u64)blk * (u64)total_tasks + (u64)sorted_idx
        );
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_stq_prefill_grouped_gemm_bm256(
    const u8* __restrict__ experts_base,
    const u32* __restrict__ offsets,
    const u32* __restrict__ sorted_task_ids,
    const u32* __restrict__ tile_expert_ids,
    const u32* __restrict__ tile_m0,
    const u32* __restrict__ total_tiles_dev,
    const u16* __restrict__ hi_in,
    const float* __restrict__ inv_in,
    float* __restrict__ out_f32,
    u32 total_tasks,
    u32 n_dim,
    u32 k_dim,
    u32 tail_bytes_u32,
    u64 mat0_byte_off,
    u64 mat1_byte_off,
    u64 svh0_byte_off,
    u64 svh1_byte_off,
    u64 expert_blob_bytes,
    u32 scatter_parts,
    u32 pdl
) {
    extern __shared__ __align__(1024) u8 raw_stq_smem[];
    u16 (*s_hi)[256][64] = (u16 (*)[256][64])raw_stq_smem;
    u32 (*s_w)[4][256] = (u32 (*)[4][256])(raw_stq_smem + 65536);
    uint4 (*s_wf)[4][32] = (uint4 (*)[4][32])(raw_stq_smem + 65536 + 8192);
    float* s_inv = (float*)(raw_stq_smem + 65536 + 8192 + 16384);
    float (*out_sm)[132] = (float (*)[132])raw_stq_smem;

    pdl_wait(pdl);
    u32 tile_idx = blockIdx.y;
    u32 tot_tiles = total_tiles_dev ? *total_tiles_dev : gridDim.y;
    if (tile_idx >= tot_tiles) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 eid = tile_expert_ids[tile_idx];
    if (eid == 0xffffffffu) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 grp_start = offsets[eid];
    u32 grp_end = offsets[eid + 1u];
    u32 m0_local = tile_m0[tile_idx];
    u32 row_base = grp_start + m0_local;
    if (row_base >= grp_end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 valid_m = grp_end - row_base;
    if (valid_m > 256u) valid_m = 256u;

    u32 mat = blockIdx.z;
    u32 bn0 = blockIdx.x * 128u;
    if (bn0 >= n_dim) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 warp_m = warp >> 2;
    u32 warp_n = warp & 3u;
    u32 gid = lane >> 2;
    u32 tig = lane & 3u;

    u64 mat_off = (mat == 0u) ? mat0_byte_off : mat1_byte_off;
    const u8* exp_ptr = experts_base + (u64)eid * expert_blob_bytes;
    const u32* w_mat = (const u32*)(exp_ptr + mat_off);
    u32 kt_n = k_dim >> 4;
    u32 nb = k_dim >> 7;
    u32 pb0 = bn0 >> 5;

    const u16* hi_mat = hi_in + (u64)mat * (u64)total_tasks * (u64)k_dim;
    const float* inv_mat = inv_in + (u64)mat * (u64)nb * (u64)total_tasks;

    auto load_half = [&](i32 st, u32 hidx) {
#pragma unroll
        for (u32 step = 0u; step < 4u; ++step) {
            u32 idx = tid + step * 512u;
            u32 r = idx >> 3;
            u32 c8 = (idx & 7u) << 3;
            u32 c8_sw = c8 ^ ((r & 7u) << 3);
            u16* dst = &s_hi[st][r][c8_sw];
            if (r < valid_m) {
                const u16* src = hi_mat + (u64)(row_base + r) * (u64)k_dim + (u64)hidx * 64ull + (u64)c8;
                cp_async_cg_16(dst, src);
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 256u) {
            u32 w_pb = tid >> 6;
            u32 w_vec = tid & 63u;
            const uint4* wsrc = (const uint4*)(w_mat + (u64)(pb0 + w_pb) * (u64)kt_n * 64ull + (u64)(4u * hidx) * 64ull);
            uint4* wdst = (uint4*)(&s_w[st][w_pb][0]);
            cp_async_cg_16(wdst + w_vec, wsrc + w_vec);
        }
        cp_async_commit();
    };

    float acc0[8][4];
    float acc1[8][4];
#pragma unroll
    for (i32 nt = 0; nt < 8; ++nt) {
        acc0[nt][0] = 0.0f;
        acc0[nt][1] = 0.0f;
        acc0[nt][2] = 0.0f;
        acc0[nt][3] = 0.0f;
        acc1[nt][0] = 0.0f;
        acc1[nt][1] = 0.0f;
        acc1[nt][2] = 0.0f;
        acc1[nt][3] = 0.0f;
    }

    load_half(0, 0u);
    i32 stage = 0;
    bool warp_active = (warp_m * 64u) < valid_m;
    u32 dec_rt = warp >> 1;
    u32 dec_pb = dec_rt >> 1;
    u32 dec_sub = dec_rt & 1u;
    u32 dec_ks0 = (warp & 1u) * 2u;
    u32 ld_sub = lane >> 3;
    u32 ld_r_off = ((ld_sub >> 1) << 3) + (lane & 7u);
    u32 ld_c_off = (ld_sub & 1u) << 3;

#pragma unroll 1
    for (u32 blk = 0u; blk < nb; ++blk) {
        u32 dh0[8][2];
        u32 dh1[8][2];
#pragma unroll
        for (i32 nt = 0; nt < 8; ++nt) {
            dh0[nt][0] = 0u;
            dh0[nt][1] = 0u;
            dh1[nt][0] = 0u;
            dh1[nt][1] = 0u;
        }

#pragma unroll 1
        for (u32 half = 0u; half < 2u; ++half) {
            u32 hidx = 2u * blk + half;
            bool has_next = (half == 0u) || (blk + 1u < nb);
            if (has_next) {
                load_half(stage ^ 1, hidx + 1u);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            if (half == 0u && tid < 256u) {
                s_inv[tid] = (tid < valid_m)
                    ? inv_mat[(u64)blk * (u64)total_tasks + (u64)(row_base + tid)]
                    : 0.0f;
            }
            __syncthreads();

#pragma unroll
            for (u32 kd = 0u; kd < 2u; ++kd) {
                u32 ks = dec_ks0 + kd;
                u32 af_my[4];
                decode_pair1_n64_frag(&s_w[stage][dec_pb][ks * 64u + dec_sub * 32u], (i32)lane, af_my);
                s_wf[dec_rt][ks][lane] = make_uint4(af_my[0], af_my[1], af_my[2], af_my[3]);
            }
            __syncthreads();

            if (warp_active) {
#pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    uint4 wf0 = s_wf[warp_n * 2u][ks][lane];
                    uint4 wf1 = s_wf[warp_n * 2u + 1u][ks][lane];
                    u32 af0[4] = {wf0.x, wf0.y, wf0.z, wf0.w};
                    u32 af1[4] = {wf1.x, wf1.y, wf1.z, wf1.w};
                    u32 k_col = (ks << 4) + ld_c_off;
#pragma unroll
                    for (i32 pnt = 0; pnt < 4; ++pnt) {
                        u32 r_tok = warp_m * 64u + (u32)pnt * 16u + ld_r_off;
                        u32 c_sw = k_col ^ ((r_tok & 7u) << 3);
                        u32 b0, b1, b2, b3;
                        ldsm_x4(b0, b1, b2, b3, &s_hi[stage][r_tok][c_sw]);
                        mma16816_f16_acc(dh0[2 * pnt], af0, b0, b1);
                        mma16816_f16_acc(dh1[2 * pnt], af1, b0, b1);
                        mma16816_f16_acc(dh0[2 * pnt + 1], af0, b2, b3);
                        mma16816_f16_acc(dh1[2 * pnt + 1], af1, b2, b3);
                    }
                }
                if (half == 1u) {
                    u32 c0 = tig * 2u;
                    u32 c1 = c0 + 1u;
#pragma unroll
                    for (i32 nt = 0; nt < 8; ++nt) {
                        u32 base_r = warp_m * 64u + (u32)nt * 8u;
                        float s0 = s_inv[base_r + c0];
                        float s1 = s_inv[base_r + c1];
                        stq_fold_f16_pair(acc0[nt], acc1[nt], dh0[nt], dh1[nt], s0, s1);
                    }
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    u64 svh_off = (mat == 0u) ? svh0_byte_off : svh1_byte_off;
    const u16* svh = (const u16*)(exp_ptr + (expert_blob_bytes - (u64)tail_bytes_u32) + svh_off);
    float sv0 = f16_to_f32(svh[bn0 + lane]);
    float sv1 = f16_to_f32(svh[bn0 + 32u + lane]);
    float sv2 = f16_to_f32(svh[bn0 + 64u + lane]);
    float sv3 = f16_to_f32(svh[bn0 + 96u + lane]);
    float* out_mat = out_f32 + (u64)mat * (u64)total_tasks * (u64)n_dim;

    for (u32 pass = 0u; pass < 4u; ++pass) {
        u32 pass_m0 = pass * 64u;
        if (pass_m0 >= valid_m) break;
        if (warp_m == pass) {
            u32 c0 = tig * 2u;
            u32 c1 = c0 + 1u;
            u32 r0_0 = warp_n * 32u + gid;
            u32 r0_1 = r0_0 + 16u;
#pragma unroll
            for (i32 nt = 0; nt < 8; ++nt) {
                u32 lt0 = (u32)nt * 8u + c0;
                u32 lt1 = (u32)nt * 8u + c1;
                out_sm[lt0][r0_0] = acc0[nt][0];
                out_sm[lt1][r0_0] = acc0[nt][1];
                out_sm[lt0][r0_0 + 8u] = acc0[nt][2];
                out_sm[lt1][r0_0 + 8u] = acc0[nt][3];
                out_sm[lt0][r0_1] = acc1[nt][0];
                out_sm[lt1][r0_1] = acc1[nt][1];
                out_sm[lt0][r0_1 + 8u] = acc1[nt][2];
                out_sm[lt1][r0_1 + 8u] = acc1[nt][3];
            }
        }
        __syncthreads();

        u32 pass_lim = valid_m - pass_m0;
        if (pass_lim > 64u) pass_lim = 64u;
        for (u32 lt = warp; lt < pass_lim; lt += 16u) {
            float v0 = out_sm[lt][lane];
            float v1 = out_sm[lt][lane + 32u];
            float v2 = out_sm[lt][lane + 64u];
            float v3 = out_sm[lt][lane + 96u];
            fwht128_warp32(v0, v1, v2, v3, (i32)lane);
            u32 sorted_idx = row_base + pass_m0 + lt;
            u32 dst_row = scatter_parts ? sorted_task_ids[sorted_idx] : sorted_idx;
            float* dst = out_mat + (u64)dst_row * (u64)n_dim + (u64)bn0;
            dst[lane] = v0 * sv0;
            dst[lane + 32u] = v1 * sv1;
            dst[lane + 64u] = v2 * sv2;
            dst[lane + 96u] = v3 * sv3;
        }
        if (pass + 1u < 4u && (pass_m0 + 64u) < valid_m) {
            __syncthreads();
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_stq_prefill_grouped_gemm_bm64(
    const u8* __restrict__ experts_base,
    const u32* __restrict__ offsets,
    const u32* __restrict__ sorted_task_ids,
    const u32* __restrict__ tile_expert_ids,
    const u32* __restrict__ tile_m0,
    const u32* __restrict__ total_tiles_dev,
    const u16* __restrict__ hi_in,
    const float* __restrict__ inv_in,
    float* __restrict__ out_f32,
    u32 total_tasks,
    u32 n_dim,
    u32 k_dim,
    u32 tail_bytes_u32,
    u64 mat0_byte_off,
    u64 mat1_byte_off,
    u64 svh0_byte_off,
    u64 svh1_byte_off,
    u64 expert_blob_bytes,
    u32 scatter_parts,
    u32 pdl
) {
    __shared__ __align__(128) u8 raw_stq64_smem[41216];
    u16 (*s_hi)[64][64] = (u16 (*)[64][64])raw_stq64_smem;
    u32 (*s_w)[4][256] = (u32 (*)[4][256])(raw_stq64_smem + 16384);
    uint4 (*s_wf)[4][32] = (uint4 (*)[4][32])(raw_stq64_smem + 16384 + 8192);
    float* s_inv = (float*)(raw_stq64_smem + 16384 + 8192 + 16384);
    float (*out_sm)[132] = (float (*)[132])raw_stq64_smem;

    pdl_wait(pdl);
    u32 tile_idx = blockIdx.y;
    u32 tot_tiles = total_tiles_dev ? *total_tiles_dev : gridDim.y;
    if (tile_idx >= tot_tiles) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 eid = tile_expert_ids[tile_idx];
    if (eid == 0xffffffffu) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 grp_start = offsets[eid];
    u32 grp_end = offsets[eid + 1u];
    u32 m0_local = tile_m0[tile_idx];
    u32 row_base = grp_start + m0_local;
    if (row_base >= grp_end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 valid_m = grp_end - row_base;
    if (valid_m > 64u) valid_m = 64u;

    u32 mat = blockIdx.z;
    u32 bn0 = blockIdx.x * 128u;
    if (bn0 >= n_dim) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 warp_m = warp >> 2;
    u32 warp_n = warp & 3u;
    u32 gid = lane >> 2;
    u32 tig = lane & 3u;

    u64 mat_off = (mat == 0u) ? mat0_byte_off : mat1_byte_off;
    const u8* exp_ptr = experts_base + (u64)eid * expert_blob_bytes;
    const u32* w_mat = (const u32*)(exp_ptr + mat_off);
    u32 kt_n = k_dim >> 4;
    u32 nb = k_dim >> 7;
    u32 pb0 = bn0 >> 5;

    const u16* hi_mat = hi_in + (u64)mat * (u64)total_tasks * (u64)k_dim;
    const float* inv_mat = inv_in + (u64)mat * (u64)nb * (u64)total_tasks;

    auto load_half = [&](i32 st, u32 hidx) {
#pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 idx = tid + step * 256u;
            u32 r = idx >> 3;
            u32 c8 = (idx & 7u) << 3;
            u32 c8_sw = c8 ^ ((r & 7u) << 3);
            u16* dst = &s_hi[st][r][c8_sw];
            if (r < valid_m) {
                const u16* src = hi_mat + (u64)(row_base + r) * (u64)k_dim + (u64)hidx * 64ull + (u64)c8;
                cp_async_cg_16(dst, src);
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        u32 w_pb = tid >> 6;
        u32 w_vec = tid & 63u;
        const uint4* wsrc = (const uint4*)(w_mat + (u64)(pb0 + w_pb) * (u64)kt_n * 64ull + (u64)(4u * hidx) * 64ull);
        uint4* wdst = (uint4*)(&s_w[st][w_pb][0]);
        cp_async_cg_16(wdst + w_vec, wsrc + w_vec);
        cp_async_commit();
    };

    float acc0[4][4];
    float acc1[4][4];
#pragma unroll
    for (i32 nt = 0; nt < 4; ++nt) {
        acc0[nt][0] = 0.0f;
        acc0[nt][1] = 0.0f;
        acc0[nt][2] = 0.0f;
        acc0[nt][3] = 0.0f;
        acc1[nt][0] = 0.0f;
        acc1[nt][1] = 0.0f;
        acc1[nt][2] = 0.0f;
        acc1[nt][3] = 0.0f;
    }

    load_half(0, 0u);
    i32 stage = 0;
    bool warp_active = (warp_m * 32u) < valid_m;
    u32 dec_rt = warp;
    u32 dec_pb = dec_rt >> 1;
    u32 dec_sub = dec_rt & 1u;
    u32 ld_sub = lane >> 3;
    u32 ld_r_off = ((ld_sub >> 1) << 3) + (lane & 7u);
    u32 ld_c_off = (ld_sub & 1u) << 3;

#pragma unroll 1
    for (u32 blk = 0u; blk < nb; ++blk) {
        u32 dh0[4][2];
        u32 dh1[4][2];
#pragma unroll
        for (i32 nt = 0; nt < 4; ++nt) {
            dh0[nt][0] = 0u;
            dh0[nt][1] = 0u;
            dh1[nt][0] = 0u;
            dh1[nt][1] = 0u;
        }

#pragma unroll 1
        for (u32 half = 0u; half < 2u; ++half) {
            u32 hidx = 2u * blk + half;
            bool has_next = (half == 0u) || (blk + 1u < nb);
            if (has_next) {
                load_half(stage ^ 1, hidx + 1u);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            if (half == 0u && tid < 64u) {
                s_inv[tid] = (tid < valid_m)
                    ? inv_mat[(u64)blk * (u64)total_tasks + (u64)(row_base + tid)]
                    : 0.0f;
            }
            __syncthreads();

#pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                u32 af_my[4];
                decode_pair1_n64_frag(&s_w[stage][dec_pb][ks * 64u + dec_sub * 32u], (i32)lane, af_my);
                s_wf[dec_rt][ks][lane] = make_uint4(af_my[0], af_my[1], af_my[2], af_my[3]);
            }
            __syncthreads();

            if (warp_active) {
#pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    uint4 wf0 = s_wf[warp_n * 2u][ks][lane];
                    uint4 wf1 = s_wf[warp_n * 2u + 1u][ks][lane];
                    u32 af0[4] = {wf0.x, wf0.y, wf0.z, wf0.w};
                    u32 af1[4] = {wf1.x, wf1.y, wf1.z, wf1.w};
                    u32 k_col = (ks << 4) + ld_c_off;
#pragma unroll
                    for (i32 pnt = 0; pnt < 2; ++pnt) {
                        u32 r_tok = warp_m * 32u + (u32)pnt * 16u + ld_r_off;
                        u32 c_sw = k_col ^ ((r_tok & 7u) << 3);
                        u32 b0, b1, b2, b3;
                        ldsm_x4(b0, b1, b2, b3, &s_hi[stage][r_tok][c_sw]);
                        mma16816_f16_acc(dh0[2 * pnt], af0, b0, b1);
                        mma16816_f16_acc(dh1[2 * pnt], af1, b0, b1);
                        mma16816_f16_acc(dh0[2 * pnt + 1], af0, b2, b3);
                        mma16816_f16_acc(dh1[2 * pnt + 1], af1, b2, b3);
                    }
                }
                if (half == 1u) {
                    u32 c0 = tig * 2u;
                    u32 c1 = c0 + 1u;
#pragma unroll
                    for (i32 nt = 0; nt < 4; ++nt) {
                        u32 base_r = warp_m * 32u + (u32)nt * 8u;
                        float s0 = s_inv[base_r + c0];
                        float s1 = s_inv[base_r + c1];
                        stq_fold_f16_pair(acc0[nt], acc1[nt], dh0[nt], dh1[nt], s0, s1);
                    }
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    u64 svh_off = (mat == 0u) ? svh0_byte_off : svh1_byte_off;
    const u16* svh = (const u16*)(exp_ptr + (expert_blob_bytes - (u64)tail_bytes_u32) + svh_off);
    float sv0 = f16_to_f32(svh[bn0 + lane]);
    float sv1 = f16_to_f32(svh[bn0 + 32u + lane]);
    float sv2 = f16_to_f32(svh[bn0 + 64u + lane]);
    float sv3 = f16_to_f32(svh[bn0 + 96u + lane]);
    float* out_mat = out_f32 + (u64)mat * (u64)total_tasks * (u64)n_dim;

    if (warp_active) {
        u32 c0 = tig * 2u;
        u32 c1 = c0 + 1u;
        u32 r0_0 = warp_n * 32u + gid;
        u32 r0_1 = r0_0 + 16u;
#pragma unroll
        for (i32 nt = 0; nt < 4; ++nt) {
            u32 lt0 = warp_m * 32u + (u32)nt * 8u + c0;
            u32 lt1 = warp_m * 32u + (u32)nt * 8u + c1;
            out_sm[lt0][r0_0] = acc0[nt][0];
            out_sm[lt1][r0_0] = acc0[nt][1];
            out_sm[lt0][r0_0 + 8u] = acc0[nt][2];
            out_sm[lt1][r0_0 + 8u] = acc0[nt][3];
            out_sm[lt0][r0_1] = acc1[nt][0];
            out_sm[lt1][r0_1] = acc1[nt][1];
            out_sm[lt0][r0_1 + 8u] = acc1[nt][2];
            out_sm[lt1][r0_1 + 8u] = acc1[nt][3];
        }
    }
    __syncthreads();

    for (u32 lt = warp; lt < valid_m; lt += 8u) {
        float v0 = out_sm[lt][lane];
        float v1 = out_sm[lt][lane + 32u];
        float v2 = out_sm[lt][lane + 64u];
        float v3 = out_sm[lt][lane + 96u];
        fwht128_warp32(v0, v1, v2, v3, (i32)lane);
        u32 sorted_idx = row_base + lt;
        u32 dst_row = scatter_parts ? sorted_task_ids[sorted_idx] : sorted_idx;
        float* dst = out_mat + (u64)dst_row * (u64)n_dim + (u64)bn0;
        dst[lane] = v0 * sv0;
        dst[lane + 32u] = v1 * sv1;
        dst[lane + 64u] = v2 * sv2;
        dst[lane + 96u] = v3 * sv3;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 1) void qwen4_stq_prefill_grouped_gemm_bm128(
    const u8* __restrict__ experts_base,
    const u32* __restrict__ offsets,
    const u32* __restrict__ sorted_task_ids,
    const u32* __restrict__ tile_expert_ids,
    const u32* __restrict__ tile_m0,
    const u32* __restrict__ total_tiles_dev,
    const u16* __restrict__ hi_in,
    const float* __restrict__ inv_in,
    float* __restrict__ out_f32,
    u32 total_tasks,
    u32 n_dim,
    u32 k_dim,
    u32 tail_bytes_u32,
    u64 mat0_byte_off,
    u64 mat1_byte_off,
    u64 svh0_byte_off,
    u64 svh1_byte_off,
    u64 expert_blob_bytes,
    u32 scatter_parts,
    u32 pdl
) {
    extern __shared__ __align__(1024) u8 raw_stq128_smem[];
    u16 (*s_hi)[128][64] = (u16 (*)[128][64])raw_stq128_smem;
    u32 (*s_w)[4][256] = (u32 (*)[4][256])(raw_stq128_smem + 32768);
    uint4 (*s_wf)[4][32] = (uint4 (*)[4][32])(raw_stq128_smem + 32768 + 8192);
    float* s_inv = (float*)(raw_stq128_smem + 32768 + 8192 + 16384);
    float (*out_sm)[132] = (float (*)[132])raw_stq128_smem;

    pdl_wait(pdl);
    u32 tile_idx = blockIdx.y;
    u32 tot_tiles = total_tiles_dev ? *total_tiles_dev : gridDim.y;
    if (tile_idx >= tot_tiles) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 eid = tile_expert_ids[tile_idx];
    if (eid == 0xffffffffu) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 grp_start = offsets[eid];
    u32 grp_end = offsets[eid + 1u];
    u32 m0_local = tile_m0[tile_idx];
    u32 row_base = grp_start + m0_local;
    if (row_base >= grp_end) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 valid_m = grp_end - row_base;
    if (valid_m > 128u) valid_m = 128u;

    u32 mat = blockIdx.z;
    u32 bn0 = blockIdx.x * 128u;
    if (bn0 >= n_dim) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 warp_m = warp >> 2;
    u32 warp_n = warp & 3u;
    u32 gid = lane >> 2;
    u32 tig = lane & 3u;

    u64 mat_off = (mat == 0u) ? mat0_byte_off : mat1_byte_off;
    const u8* exp_ptr = experts_base + (u64)eid * expert_blob_bytes;
    const u32* w_mat = (const u32*)(exp_ptr + mat_off);
    u32 kt_n = k_dim >> 4;
    u32 nb = k_dim >> 7;
    u32 pb0 = bn0 >> 5;

    const u16* hi_mat = hi_in + (u64)mat * (u64)total_tasks * (u64)k_dim;
    const float* inv_mat = inv_in + (u64)mat * (u64)nb * (u64)total_tasks;

    auto load_half = [&](i32 st, u32 hidx) {
#pragma unroll
        for (u32 step = 0u; step < 4u; ++step) {
            u32 idx = tid + step * 256u;
            u32 r = idx >> 3;
            u32 c8 = (idx & 7u) << 3;
            u32 c8_sw = c8 ^ ((r & 7u) << 3);
            u16* dst = &s_hi[st][r][c8_sw];
            if (r < valid_m) {
                const u16* src = hi_mat + (u64)(row_base + r) * (u64)k_dim + (u64)hidx * 64ull + (u64)c8;
                cp_async_cg_16(dst, src);
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        u32 w_pb = tid >> 6;
        u32 w_vec = tid & 63u;
        const uint4* wsrc = (const uint4*)(w_mat + (u64)(pb0 + w_pb) * (u64)kt_n * 64ull + (u64)(4u * hidx) * 64ull);
        uint4* wdst = (uint4*)(&s_w[st][w_pb][0]);
        cp_async_cg_16(wdst + w_vec, wsrc + w_vec);
        cp_async_commit();
    };

    float acc0[8][4];
    float acc1[8][4];
#pragma unroll
    for (i32 nt = 0; nt < 8; ++nt) {
        acc0[nt][0] = 0.0f;
        acc0[nt][1] = 0.0f;
        acc0[nt][2] = 0.0f;
        acc0[nt][3] = 0.0f;
        acc1[nt][0] = 0.0f;
        acc1[nt][1] = 0.0f;
        acc1[nt][2] = 0.0f;
        acc1[nt][3] = 0.0f;
    }

    load_half(0, 0u);
    i32 stage = 0;
    bool warp_active = (warp_m * 64u) < valid_m;
    u32 dec_rt = warp;
    u32 dec_pb = dec_rt >> 1;
    u32 dec_sub = dec_rt & 1u;
    u32 ld_sub = lane >> 3;
    u32 ld_r_off = ((ld_sub >> 1) << 3) + (lane & 7u);
    u32 ld_c_off = (ld_sub & 1u) << 3;

#pragma unroll 1
    for (u32 blk = 0u; blk < nb; ++blk) {
        u32 dh0[8][2];
        u32 dh1[8][2];
#pragma unroll
        for (i32 nt = 0; nt < 8; ++nt) {
            dh0[nt][0] = 0u;
            dh0[nt][1] = 0u;
            dh1[nt][0] = 0u;
            dh1[nt][1] = 0u;
        }

#pragma unroll 1
        for (u32 half = 0u; half < 2u; ++half) {
            u32 hidx = 2u * blk + half;
            bool has_next = (half == 0u) || (blk + 1u < nb);
            if (has_next) {
                load_half(stage ^ 1, hidx + 1u);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            if (half == 0u && tid < 128u) {
                s_inv[tid] = (tid < valid_m)
                    ? inv_mat[(u64)blk * (u64)total_tasks + (u64)(row_base + tid)]
                    : 0.0f;
            }
            __syncthreads();

#pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                u32 af_my[4];
                decode_pair1_n64_frag(&s_w[stage][dec_pb][ks * 64u + dec_sub * 32u], (i32)lane, af_my);
                s_wf[dec_rt][ks][lane] = make_uint4(af_my[0], af_my[1], af_my[2], af_my[3]);
            }
            __syncthreads();

            if (warp_active) {
#pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    uint4 wf0 = s_wf[warp_n * 2u][ks][lane];
                    uint4 wf1 = s_wf[warp_n * 2u + 1u][ks][lane];
                    u32 af0[4] = {wf0.x, wf0.y, wf0.z, wf0.w};
                    u32 af1[4] = {wf1.x, wf1.y, wf1.z, wf1.w};
                    u32 k_col = (ks << 4) + ld_c_off;
#pragma unroll
                    for (i32 pnt = 0; pnt < 4; ++pnt) {
                        u32 r_tok = warp_m * 64u + (u32)pnt * 16u + ld_r_off;
                        u32 c_sw = k_col ^ ((r_tok & 7u) << 3);
                        u32 b0, b1, b2, b3;
                        ldsm_x4(b0, b1, b2, b3, &s_hi[stage][r_tok][c_sw]);
                        mma16816_f16_acc(dh0[2 * pnt], af0, b0, b1);
                        mma16816_f16_acc(dh1[2 * pnt], af1, b0, b1);
                        mma16816_f16_acc(dh0[2 * pnt + 1], af0, b2, b3);
                        mma16816_f16_acc(dh1[2 * pnt + 1], af1, b2, b3);
                    }
                }
                if (half == 1u) {
                    u32 c0 = tig * 2u;
                    u32 c1 = c0 + 1u;
#pragma unroll
                    for (i32 nt = 0; nt < 8; ++nt) {
                        u32 base_r = warp_m * 64u + (u32)nt * 8u;
                        float s0 = s_inv[base_r + c0];
                        float s1 = s_inv[base_r + c1];
                        stq_fold_f16_pair(acc0[nt], acc1[nt], dh0[nt], dh1[nt], s0, s1);
                    }
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    u64 svh_off = (mat == 0u) ? svh0_byte_off : svh1_byte_off;
    const u16* svh = (const u16*)(exp_ptr + (expert_blob_bytes - (u64)tail_bytes_u32) + svh_off);
    float sv0 = f16_to_f32(svh[bn0 + lane]);
    float sv1 = f16_to_f32(svh[bn0 + 32u + lane]);
    float sv2 = f16_to_f32(svh[bn0 + 64u + lane]);
    float sv3 = f16_to_f32(svh[bn0 + 96u + lane]);
    float* out_mat = out_f32 + (u64)mat * (u64)total_tasks * (u64)n_dim;

    for (u32 pass = 0u; pass < 2u; ++pass) {
        u32 pass_m0 = pass * 64u;
        if (pass_m0 >= valid_m) break;
        if (warp_m == pass) {
            u32 c0 = tig * 2u;
            u32 c1 = c0 + 1u;
            u32 r0_0 = warp_n * 32u + gid;
            u32 r0_1 = r0_0 + 16u;
#pragma unroll
            for (i32 nt = 0; nt < 8; ++nt) {
                u32 lt0 = (u32)nt * 8u + c0;
                u32 lt1 = (u32)nt * 8u + c1;
                out_sm[lt0][r0_0] = acc0[nt][0];
                out_sm[lt1][r0_0] = acc0[nt][1];
                out_sm[lt0][r0_0 + 8u] = acc0[nt][2];
                out_sm[lt1][r0_0 + 8u] = acc0[nt][3];
                out_sm[lt0][r0_1] = acc1[nt][0];
                out_sm[lt1][r0_1] = acc1[nt][1];
                out_sm[lt0][r0_1 + 8u] = acc1[nt][2];
                out_sm[lt1][r0_1 + 8u] = acc1[nt][3];
            }
        }
        __syncthreads();

        u32 pass_lim = valid_m - pass_m0;
        if (pass_lim > 64u) pass_lim = 64u;
        for (u32 lt = warp; lt < pass_lim; lt += 8u) {
            float v0 = out_sm[lt][lane];
            float v1 = out_sm[lt][lane + 32u];
            float v2 = out_sm[lt][lane + 64u];
            float v3 = out_sm[lt][lane + 96u];
            fwht128_warp32(v0, v1, v2, v3, (i32)lane);
            u32 sorted_idx = row_base + pass_m0 + lt;
            u32 dst_row = scatter_parts ? sorted_task_ids[sorted_idx] : sorted_idx;
            float* dst = out_mat + (u64)dst_row * (u64)n_dim + (u64)bn0;
            dst[lane] = v0 * sv0;
            dst[lane + 32u] = v1 * sv1;
            dst[lane + 64u] = v2 * sv2;
            dst[lane + 96u] = v3 * sv3;
        }
        if (pass == 0u && (pass_m0 + 64u) < valid_m) {
            __syncthreads();
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 8) void qwen4_quantize_act_i8_k128(
    const void* __restrict__ x,
    u32 x_bf16,
    i8* __restrict__ out_q,
    float* __restrict__ out_scale,
    u32 m_rows,
    u32 m_padded,
    u32 k_cols,
    u32 pdl
) {
    __shared__ float smax[4];

    pdl_wait(pdl);
    u32 blk = blockIdx.x;
    u32 row0 = blockIdx.y * 16u;
    u32 tx = threadIdx.x;
    u32 col = blk * 128u + tx;
    if (row0 >= m_padded || col >= k_cols) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 lane = tx & 31u;
    u32 warp = tx >> 5;
    u32 r_end = (row0 + 16u < m_padded) ? (row0 + 16u) : m_padded;
#pragma unroll 1
    for (u32 row = row0; row < r_end; ++row) {
        if (row >= m_rows) {
            out_q[(u64)row * (u64)k_cols + (u64)col] = 0;
            if (tx == 0u) {
                out_scale[(u64)blk * (u64)m_padded + (u64)row] = 0.0f;
            }
            continue;
        }
        float v = ld_act(x, (u64)row * (u64)k_cols + (u64)col, x_bf16);
        float mx = fabsf(v);
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0u) smax[warp] = mx;
        __syncthreads();
        float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
        __syncthreads();
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_q[(u64)row * (u64)k_cols + (u64)col] = (i8)f32_to_s8_rni(v * inv);
        if (tx == 0u) {
            out_scale[(u64)blk * (u64)m_padded + (u64)row] = sc;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 8) void qwen4_swiglu_quantize_i8_k128(
    const void* __restrict__ gate_up,
    u32 in_bf16,
    u32 up_offset,
    u32 in_stride,
    i8* __restrict__ out_q,
    float* __restrict__ out_scale,
    u32 m_rows,
    u32 m_padded,
    u32 k_cols,
    u32 pdl
) {
    __shared__ float smax[4];

    pdl_wait(pdl);
    u32 blk = blockIdx.x;
    u32 row0 = blockIdx.y * 16u;
    u32 tx = threadIdx.x;
    u32 col = blk * 128u + tx;
    if (row0 >= m_padded || col >= k_cols) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 lane = tx & 31u;
    u32 warp = tx >> 5;
    u32 r_end = (row0 + 16u < m_padded) ? (row0 + 16u) : m_padded;
#pragma unroll 1
    for (u32 row = row0; row < r_end; ++row) {
        if (row >= m_rows) {
            out_q[(u64)row * (u64)k_cols + (u64)col] = 0;
            if (tx == 0u) {
                out_scale[(u64)blk * (u64)m_padded + (u64)row] = 0.0f;
            }
            continue;
        }
        u64 base = (u64)row * (u64)in_stride;
        float g = ld_act(gate_up, base + (u64)col, in_bf16);
        float u = ld_act(gate_up, base + (u64)up_offset + (u64)col, in_bf16);
        float v = silu_f(g) * u;
        float mx = fabsf(v);
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0u) smax[warp] = mx;
        __syncthreads();
        float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
        __syncthreads();
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_q[(u64)row * (u64)k_cols + (u64)col] = (i8)f32_to_s8_rni(v * inv);
        if (tx == 0u) {
            out_scale[(u64)blk * (u64)m_padded + (u64)row] = sc;
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ void qwen4_warp_quant_block128(
    const void* __restrict__ x_raw,
    u32 x_bf16,
    u32 swiglu_up_offset,
    u32 row,
    u32 col0,
    u32 lb,
    u32 k_cols,
    u32 lane,
    u32* dst_q_words,
    float* dst_sc
) {
    u32 c0 = col0 + lb * 128u + lane * 4u;
    float v0, v1, v2, v3;
    if (swiglu_up_offset == 0u) {
        u64 base = (u64)row * (u64)k_cols + (u64)c0;
        if (x_bf16) {
            uint2 bv = *(const uint2*)(((const u16*)x_raw) + base);
            v0 = bf16_to_f32((u16)(bv.x & 0xffffu));
            v1 = bf16_to_f32((u16)(bv.x >> 16));
            v2 = bf16_to_f32((u16)(bv.y & 0xffffu));
            v3 = bf16_to_f32((u16)(bv.y >> 16));
        } else {
            float4 fv = *(const float4*)(((const float*)x_raw) + base);
            v0 = fv.x;
            v1 = fv.y;
            v2 = fv.z;
            v3 = fv.w;
        }
    } else {
        u64 in_stride = (u64)k_cols * 2ull;
        u64 g_base = (u64)row * in_stride + (u64)c0;
        u64 u_base = g_base + (u64)swiglu_up_offset;
        if (x_bf16) {
            uint2 gv = *(const uint2*)(((const u16*)x_raw) + g_base);
            uint2 uv = *(const uint2*)(((const u16*)x_raw) + u_base);
            v0 = silu_f(bf16_to_f32((u16)(gv.x & 0xffffu))) * bf16_to_f32((u16)(uv.x & 0xffffu));
            v1 = silu_f(bf16_to_f32((u16)(gv.x >> 16))) * bf16_to_f32((u16)(uv.x >> 16));
            v2 = silu_f(bf16_to_f32((u16)(gv.y & 0xffffu))) * bf16_to_f32((u16)(uv.y & 0xffffu));
            v3 = silu_f(bf16_to_f32((u16)(gv.y >> 16))) * bf16_to_f32((u16)(uv.y >> 16));
        } else {
            float4 gv = *(const float4*)(((const float*)x_raw) + g_base);
            float4 uv = *(const float4*)(((const float*)x_raw) + u_base);
            v0 = silu_f(gv.x) * uv.x;
            v1 = silu_f(gv.y) * uv.y;
            v2 = silu_f(gv.z) * uv.z;
            v3 = silu_f(gv.w) * uv.w;
        }
    }
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    float sc = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    u32 q0 = (u32)(u8)(i8)f32_to_s8_rni(v0 * inv);
    u32 q1 = (u32)(u8)(i8)f32_to_s8_rni(v1 * inv);
    u32 q2 = (u32)(u8)(i8)f32_to_s8_rni(v2 * inv);
    u32 q3 = (u32)(u8)(i8)f32_to_s8_rni(v3 * inv);
    dst_q_words[lb * 32u + lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane == 0u) {
        dst_sc[lb] = sc;
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void qwen4_i8_decode_gemv_m1_r1(
    const void* __restrict__ x_raw,
    u32 x_bf16,
    u32 swiglu_up_offset,
    const i8* __restrict__ qx,
    const float* __restrict__ a_scale,
    u32 a_scale_stride,
    const i8* __restrict__ w_codes,
    const float* __restrict__ w_scale,
    void* __restrict__ y,
    u32 y_bf16,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) uint4 s_qx[512];
    __shared__ float s_asc[64];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 k16 = k_cols >> 4;
    u32 nb = k_cols >> 7;

    if (qx && a_scale) {
        for (u32 i = tid; i < k16; i += 256u) {
            s_qx[i] = ((const uint4*)qx)[i];
        }
        for (u32 b = tid; b < nb; b += 256u) {
            s_asc[b] = a_scale[(u64)b * (u64)a_scale_stride];
        }
    } else {
        for (u32 b = warp; b < nb; b += 8u) {
            qwen4_warp_quant_block128(x_raw, x_bf16, swiglu_up_offset, 0u, 0u, b, k_cols, lane, (u32*)s_qx, s_asc);
        }
    }
    __syncthreads();

    u32 r0 = blockIdx.x * 8u + warp;
    if (r0 >= n_rows) {
        pdl_launch_dependents(pdl);
        return;
    }

    float acc0 = 0.0f;
    const uint4* w0 = (const uint4*)(w_codes + (u64)r0 * (u64)k_cols);
    for (u32 j = lane; j < k16; j += 32u) {
        uint4 av = s_qx[j];
        float sc = s_asc[j >> 3];
        uint4 b0 = ld_nc_v4(w0 + j);
        i32 s0 = dp4a_s8(av.x, b0.x, 0);
        s0 = dp4a_s8(av.y, b0.y, s0);
        s0 = dp4a_s8(av.z, b0.z, s0);
        s0 = dp4a_s8(av.w, b0.w, s0);
        acc0 = fmaf((float)s0, sc, acc0);
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
    }
    if (lane == 0u) {
        st_act(y, r0, acc0 * w_scale[r0], y_bf16);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 3) void qwen4_i8_decode_gemv_m1_r4(
    const void* __restrict__ x_raw,
    u32 x_bf16,
    u32 swiglu_up_offset,
    const i8* __restrict__ qx,
    const float* __restrict__ a_scale,
    u32 a_scale_stride,
    const i8* __restrict__ w_codes,
    const float* __restrict__ w_scale,
    void* __restrict__ y,
    u32 y_bf16,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) uint4 s_qx[512];
    __shared__ float s_asc[64];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 k16 = k_cols >> 4;
    u32 nb = k_cols >> 7;

    if (qx && a_scale) {
        for (u32 i = tid; i < k16; i += 256u) {
            s_qx[i] = ((const uint4*)qx)[i];
        }
        for (u32 b = tid; b < nb; b += 256u) {
            s_asc[b] = a_scale[(u64)b * (u64)a_scale_stride];
        }
    } else {
        for (u32 b = warp; b < nb; b += 8u) {
            qwen4_warp_quant_block128(x_raw, x_bf16, swiglu_up_offset, 0u, 0u, b, k_cols, lane, (u32*)s_qx, s_asc);
        }
    }
    __syncthreads();

    u32 r0 = (blockIdx.x * 8u + warp) * 4u;
    if (r0 >= n_rows) {
        pdl_launch_dependents(pdl);
        return;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const uint4* w0 = (const uint4*)(w_codes + (u64)r0 * (u64)k_cols);
    const uint4* w1 = (r0 + 1u < n_rows) ? (const uint4*)(w_codes + (u64)(r0 + 1u) * (u64)k_cols) : w0;
    const uint4* w2 = (r0 + 2u < n_rows) ? (const uint4*)(w_codes + (u64)(r0 + 2u) * (u64)k_cols) : w0;
    const uint4* w3 = (r0 + 3u < n_rows) ? (const uint4*)(w_codes + (u64)(r0 + 3u) * (u64)k_cols) : w0;

    for (u32 j = lane; j < k16; j += 32u) {
        uint4 av = s_qx[j];
        float sc = s_asc[j >> 3];

        uint4 b0 = ld_nc_v4(w0 + j);
        i32 s0 = dp4a_s8(av.x, b0.x, 0);
        s0 = dp4a_s8(av.y, b0.y, s0);
        s0 = dp4a_s8(av.z, b0.z, s0);
        s0 = dp4a_s8(av.w, b0.w, s0);
        acc0 = fmaf((float)s0, sc, acc0);

        if (r0 + 1u < n_rows) {
            uint4 b1 = ld_nc_v4(w1 + j);
            i32 s1 = dp4a_s8(av.x, b1.x, 0);
            s1 = dp4a_s8(av.y, b1.y, s1);
            s1 = dp4a_s8(av.z, b1.z, s1);
            s1 = dp4a_s8(av.w, b1.w, s1);
            acc1 = fmaf((float)s1, sc, acc1);
        }
        if (r0 + 2u < n_rows) {
            uint4 b2 = ld_nc_v4(w2 + j);
            i32 s2 = dp4a_s8(av.x, b2.x, 0);
            s2 = dp4a_s8(av.y, b2.y, s2);
            s2 = dp4a_s8(av.z, b2.z, s2);
            s2 = dp4a_s8(av.w, b2.w, s2);
            acc2 = fmaf((float)s2, sc, acc2);
        }
        if (r0 + 3u < n_rows) {
            uint4 b3 = ld_nc_v4(w3 + j);
            i32 s3 = dp4a_s8(av.x, b3.x, 0);
            s3 = dp4a_s8(av.y, b3.y, s3);
            s3 = dp4a_s8(av.z, b3.z, s3);
            s3 = dp4a_s8(av.w, b3.w, s3);
            acc3 = fmaf((float)s3, sc, acc3);
        }
    }

#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, o);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, o);
    }

    if (lane == 0u) {
        st_act(y, r0, acc0 * w_scale[r0], y_bf16);
        if (r0 + 1u < n_rows) st_act(y, r0 + 1u, acc1 * w_scale[r0 + 1u], y_bf16);
        if (r0 + 2u < n_rows) st_act(y, r0 + 2u, acc2 * w_scale[r0 + 2u], y_bf16);
        if (r0 + 3u < n_rows) st_act(y, r0 + 3u, acc3 * w_scale[r0 + 3u], y_bf16);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_i8_decode_gemv_m8_r4(
    const void* __restrict__ x_raw,
    u32 x_bf16,
    u32 swiglu_up_offset,
    const i8* __restrict__ qx,
    const float* __restrict__ a_scale,
    u32 a_scale_stride,
    const i8* __restrict__ w_codes,
    const float* __restrict__ w_scale,
    void* __restrict__ y,
    u32 y_bf16,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) uint4 s_qx[8][256];
    __shared__ float s_asc[8][32];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 r0 = (blockIdx.x * 8u + warp) * 4u;
    u32 m_act = (m_rows > 8u) ? 8u : m_rows;

    float acc0[8];
    float acc1[8];
    float acc2[8];
    float acc3[8];
#pragma unroll
    for (u32 m = 0u; m < 8u; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
        acc3[m] = 0.0f;
    }

    for (u32 col0 = 0u; col0 < k_cols; col0 += 4096u) {
        u32 chunk_cols = (k_cols - col0 > 4096u) ? 4096u : (k_cols - col0);
        u32 chunk_k16 = chunk_cols >> 4;
        u32 chunk_nb = chunk_cols >> 7;

        if (qx && a_scale) {
            for (u32 m = 0u; m < m_act; ++m) {
                const uint4* qrow = (const uint4*)(qx + (u64)m * (u64)k_cols + (u64)col0);
                for (u32 j = tid; j < chunk_k16; j += 256u) {
                    s_qx[m][j] = qrow[j];
                }
                for (u32 lb = tid; lb < chunk_nb; lb += 256u) {
                    s_asc[m][lb] = a_scale[(u64)((col0 >> 7) + lb) * (u64)a_scale_stride + (u64)m];
                }
            }
        } else {
            for (u32 m = 0u; m < m_act; ++m) {
                for (u32 lb = warp; lb < chunk_nb; lb += 8u) {
                    qwen4_warp_quant_block128(
                        x_raw, x_bf16, swiglu_up_offset, m, col0, lb, k_cols, lane,
                        (u32*)(&s_qx[m][0]), &s_asc[m][0]
                    );
                }
            }
        }
        __syncthreads();

        if (r0 < n_rows) {
            const uint4* w0 = (const uint4*)(w_codes + (u64)r0 * (u64)k_cols + (u64)col0);
            const uint4* w1 = (r0 + 1u < n_rows)
                ? (const uint4*)(w_codes + (u64)(r0 + 1u) * (u64)k_cols + (u64)col0)
                : w0;
            const uint4* w2 = (r0 + 2u < n_rows)
                ? (const uint4*)(w_codes + (u64)(r0 + 2u) * (u64)k_cols + (u64)col0)
                : w0;
            const uint4* w3 = (r0 + 3u < n_rows)
                ? (const uint4*)(w_codes + (u64)(r0 + 3u) * (u64)k_cols + (u64)col0)
                : w0;

            for (u32 j = lane; j < chunk_k16; j += 32u) {
                u32 lb = j >> 3;
                uint4 b0 = ld_nc_v4(w0 + j);
                uint4 b1 = (r0 + 1u < n_rows) ? ld_nc_v4(w1 + j) : make_uint4(0u, 0u, 0u, 0u);
                uint4 b2 = (r0 + 2u < n_rows) ? ld_nc_v4(w2 + j) : make_uint4(0u, 0u, 0u, 0u);
                uint4 b3 = (r0 + 3u < n_rows) ? ld_nc_v4(w3 + j) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (u32 m = 0u; m < 8u; ++m) {
                    if (m < m_act) {
                        uint4 av = s_qx[m][j];
                        float sc = s_asc[m][lb];
                        i32 s0 = dp4a_s8(av.x, b0.x, 0);
                        s0 = dp4a_s8(av.y, b0.y, s0);
                        s0 = dp4a_s8(av.z, b0.z, s0);
                        s0 = dp4a_s8(av.w, b0.w, s0);
                        acc0[m] = fmaf((float)s0, sc, acc0[m]);
                        if (r0 + 1u < n_rows) {
                            i32 s1 = dp4a_s8(av.x, b1.x, 0);
                            s1 = dp4a_s8(av.y, b1.y, s1);
                            s1 = dp4a_s8(av.z, b1.z, s1);
                            s1 = dp4a_s8(av.w, b1.w, s1);
                            acc1[m] = fmaf((float)s1, sc, acc1[m]);
                        }
                        if (r0 + 2u < n_rows) {
                            i32 s2 = dp4a_s8(av.x, b2.x, 0);
                            s2 = dp4a_s8(av.y, b2.y, s2);
                            s2 = dp4a_s8(av.z, b2.z, s2);
                            s2 = dp4a_s8(av.w, b2.w, s2);
                            acc2[m] = fmaf((float)s2, sc, acc2[m]);
                        }
                        if (r0 + 3u < n_rows) {
                            i32 s3 = dp4a_s8(av.x, b3.x, 0);
                            s3 = dp4a_s8(av.y, b3.y, s3);
                            s3 = dp4a_s8(av.z, b3.z, s3);
                            s3 = dp4a_s8(av.w, b3.w, s3);
                            acc3[m] = fmaf((float)s3, sc, acc3[m]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r0 < n_rows) {
        float ws0 = w_scale[r0];
        float ws1 = (r0 + 1u < n_rows) ? w_scale[r0 + 1u] : 0.0f;
        float ws2 = (r0 + 2u < n_rows) ? w_scale[r0 + 2u] : 0.0f;
        float ws3 = (r0 + 3u < n_rows) ? w_scale[r0 + 3u] : 0.0f;
#pragma unroll
        for (u32 m = 0u; m < 8u; ++m) {
            if (m < m_act) {
                float v0 = acc0[m];
                float v1 = acc1[m];
                float v2 = acc2[m];
                float v3 = acc3[m];
#pragma unroll
                for (i32 o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, o);
                    v2 += __shfl_xor_sync(0xffffffffu, v2, o);
                    v3 += __shfl_xor_sync(0xffffffffu, v3, o);
                }
                if (lane == 0u) {
                    u64 row_base = (u64)m * (u64)n_rows;
                    st_act(y, row_base + (u64)r0, v0 * ws0, y_bf16);
                    if (r0 + 1u < n_rows) st_act(y, row_base + (u64)(r0 + 1u), v1 * ws1, y_bf16);
                    if (r0 + 2u < n_rows) st_act(y, row_base + (u64)(r0 + 2u), v2 * ws2, y_bf16);
                    if (r0 + 3u < n_rows) st_act(y, row_base + (u64)(r0 + 3u), v3 * ws3, y_bf16);
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 3) void qwen4_i8_decode_gemv_multi(
    const void* __restrict__ x_raw,
    u32 x_bf16,
    u32 swiglu_up_offset,
    const i8* __restrict__ qx,
    const float* __restrict__ a_scale,
    u32 a_scale_stride,
    const i8* __restrict__ w_codes,
    const float* __restrict__ w_scale,
    void* __restrict__ y,
    u32 y_bf16,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) uint4 s_qx[16][128];
    __shared__ float s_asc[16][16];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 r0 = (blockIdx.x * 8u + warp) * 2u;
    u32 m_act = (m_rows > 16u) ? 16u : m_rows;

    float acc0[16];
    float acc1[16];
#pragma unroll
    for (u32 m = 0u; m < 16u; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (u32 col0 = 0u; col0 < k_cols; col0 += 2048u) {
        u32 chunk_cols = (k_cols - col0 > 2048u) ? 2048u : (k_cols - col0);
        u32 chunk_k16 = chunk_cols >> 4;
        u32 chunk_nb = chunk_cols >> 7;

        if (qx && a_scale) {
            for (u32 m = 0u; m < m_act; ++m) {
                const uint4* qrow = (const uint4*)(qx + (u64)m * (u64)k_cols + (u64)col0);
                for (u32 j = tid; j < chunk_k16; j += 256u) {
                    s_qx[m][j] = qrow[j];
                }
                for (u32 lb = tid; lb < chunk_nb; lb += 256u) {
                    s_asc[m][lb] = a_scale[(u64)((col0 >> 7) + lb) * (u64)a_scale_stride + (u64)m];
                }
            }
        } else {
            for (u32 m = 0u; m < m_act; ++m) {
                for (u32 lb = warp; lb < chunk_nb; lb += 8u) {
                    qwen4_warp_quant_block128(
                        x_raw, x_bf16, swiglu_up_offset, m, col0, lb, k_cols, lane,
                        (u32*)(&s_qx[m][0]), &s_asc[m][0]
                    );
                }
            }
        }
        __syncthreads();

        if (r0 < n_rows) {
            const uint4* w0 = (const uint4*)(w_codes + (u64)r0 * (u64)k_cols + (u64)col0);
            const uint4* w1 = (r0 + 1u < n_rows)
                ? (const uint4*)(w_codes + (u64)(r0 + 1u) * (u64)k_cols + (u64)col0)
                : w0;

            for (u32 j = lane; j < chunk_k16; j += 32u) {
                u32 lb = j >> 3;
                uint4 b0 = ld_nc_v4(w0 + j);
                uint4 b1 = (r0 + 1u < n_rows) ? ld_nc_v4(w1 + j) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (u32 m = 0u; m < 16u; ++m) {
                    if (m < m_act) {
                        uint4 av = s_qx[m][j];
                        float sc = s_asc[m][lb];
                        i32 s0 = dp4a_s8(av.x, b0.x, 0);
                        s0 = dp4a_s8(av.y, b0.y, s0);
                        s0 = dp4a_s8(av.z, b0.z, s0);
                        s0 = dp4a_s8(av.w, b0.w, s0);
                        acc0[m] = fmaf((float)s0, sc, acc0[m]);
                        if (r0 + 1u < n_rows) {
                            i32 s1 = dp4a_s8(av.x, b1.x, 0);
                            s1 = dp4a_s8(av.y, b1.y, s1);
                            s1 = dp4a_s8(av.z, b1.z, s1);
                            s1 = dp4a_s8(av.w, b1.w, s1);
                            acc1[m] = fmaf((float)s1, sc, acc1[m]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r0 < n_rows) {
        float ws0 = w_scale[r0];
        float ws1 = (r0 + 1u < n_rows) ? w_scale[r0 + 1u] : 0.0f;
#pragma unroll
        for (u32 m = 0u; m < 16u; ++m) {
            if (m < m_act) {
                float v0 = acc0[m];
                float v1 = acc1[m];
#pragma unroll
                for (i32 o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, o);
                }
                if (lane == 0u) {
                    st_act(y, (u64)m * (u64)n_rows + (u64)r0, v0 * ws0, y_bf16);
                    if (r0 + 1u < n_rows) {
                        st_act(y, (u64)m * (u64)n_rows + (u64)(r0 + 1u), v1 * ws1, y_bf16);
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

struct __align__(64) Qwen4TmaDesc {
    u64 w[16];
};

struct Qwen4I8TmaGemmArgs {
    Qwen4TmaDesc tm_a;
    Qwen4TmaDesc tm_b;
    const float* a_scale;
    const float* w_scale;
    void* dst;
    u32 m_rows;
    u32 m_padded;
    u32 n_rows;
    u32 k_cols;
    u32 dst_bf16;
    u32 pdl;
};

__device__ __forceinline__ void q4_mbar_init(u64* b, u32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(n) : "memory");
}

__device__ __forceinline__ void q4_mbar_wait(u64* b, u32 phase) {
    asm volatile(
        "{\n"
        ".reg .pred d;\n"
        "w_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n"
        "@d bra e_%=;\n"
        "bra w_%=;\n"
        "e_%=:\n"
        "}\n"
        :: "r"(smem_u32(b)), "r"(phase), "r"(0x989680u) : "memory");
}

__device__ __forceinline__ void q4_mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ void q4_mbar_expect(u64* b, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void q4_tma2d(void* dst, const Qwen4TmaDesc* map, i32 c0, i32 c1, u64* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ i32 q4_sw128(i32 row, i32 byte) {
    return row * 128 + (byte ^ ((row & 7) << 4));
}

extern "C" __global__ __launch_bounds__(128, 6) void qwen4_i8_decode_mma_m16_bn32(
    const i8* __restrict__ qx,
    const float* __restrict__ a_scale,
    u32 m_padded,
    const i8* __restrict__ w_codes,
    const float* __restrict__ w_scale,
    void* __restrict__ dst,
    u32 dst_bf16,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) u8 s_act[2][16 * 128];
    __shared__ __align__(16) u8 s_wgt[2][32 * 128];
    __shared__ float s_asc[2][16];
    __shared__ float s_wsc[32];

    pdl_wait(pdl);
    u32 row0 = blockIdx.x * 32u;
    if (row0 >= n_rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;

    if (tid < 32u) {
        s_wsc[tid] = (row0 + tid < n_rows) ? w_scale[row0 + tid] : 0.0f;
    }

    auto load_tile = [&](i32 st, u32 kt) {
        u32 ar = tid >> 3;
        u32 ac16 = (tid & 7u) << 4;
        u8* adst = s_act[st] + q4_sw128((i32)ar, (i32)ac16);
        if (ar < m_rows) {
            cp_async_cg_16(adst, qx + (u64)ar * (u64)k_cols + (u64)kt * 128ull + (u64)ac16);
        } else {
            *(uint4*)adst = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (u32 s = 0u; s < 2u; ++s) {
            u32 idx = tid + s * 128u;
            u32 wr = idx >> 3;
            u32 wc16 = (idx & 7u) << 4;
            u8* wdst = s_wgt[st] + q4_sw128((i32)wr, (i32)wc16);
            if (row0 + wr < n_rows) {
                cp_async_cg_16(wdst, w_codes + (u64)(row0 + wr) * (u64)k_cols + (u64)kt * 128ull + (u64)wc16);
            } else {
                *(uint4*)wdst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16u) {
            s_asc[st][tid] = (tid < m_rows) ? a_scale[(u64)kt * (u64)m_padded + (u64)tid] : 0.0f;
        }
        cp_async_commit();
    };

    i32 am = (i32)(lane >> 3);
    i32 a_row = (i32)(lane & 7u) + ((am & 1) << 3);
    i32 a_col = (am >> 1) * 16;
    i32 b_row = (i32)(warp * 8u) + (i32)(lane & 7u);
    i32 b_col = (((i32)(lane >> 3)) & 1) * 16;

    float acc_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 k_tiles = k_cols >> 7;
    u32 g = lane >> 2;
    u32 q = lane & 3u;

    load_tile(0, 0u);
#pragma unroll 1
    for (u32 kt = 0u; kt < k_tiles; ++kt) {
        i32 st = (i32)(kt & 1u);
        if (kt + 1u < k_tiles) {
            load_tile(st ^ 1, kt + 1u);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        i32 acc_i[4] = {0, 0, 0, 0};
#pragma unroll
        for (i32 ks = 0; ks < 4; ++ks) {
            u32 af0, af1, af2, af3;
            u32 bf0, bf1;
            ldsm_x4(af0, af1, af2, af3, s_act[st] + q4_sw128(a_row, ks * 32 + a_col));
            ldsm_x2(bf0, bf1, s_wgt[st] + q4_sw128(b_row, ks * 32 + b_col));
            mma16832_s8(acc_i, af0, af1, af2, af3, bf0, bf1);
        }
        float sa0 = s_asc[st][g];
        float sa1 = s_asc[st][g + 8u];
        acc_f[0] = fmaf((float)acc_i[0], sa0, acc_f[0]);
        acc_f[1] = fmaf((float)acc_i[1], sa0, acc_f[1]);
        acc_f[2] = fmaf((float)acc_i[2], sa1, acc_f[2]);
        acc_f[3] = fmaf((float)acc_i[3], sa1, acc_f[3]);
        __syncthreads();
    }

    u32 lr = warp * 8u + (q << 1);
    u32 gr = row0 + lr;
#pragma unroll
    for (u32 h = 0u; h < 2u; ++h) {
        u32 tk = g + h * 8u;
        if (tk < m_rows) {
            if (gr < n_rows) {
                st_act(dst, (u64)tk * (u64)n_rows + (u64)gr, acc_f[2u * h] * s_wsc[lr], dst_bf16);
            }
            if (gr + 1u < n_rows) {
                st_act(dst, (u64)tk * (u64)n_rows + (u64)(gr + 1u), acc_f[2u * h + 1u] * s_wsc[lr + 1u], dst_bf16);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(288, 1) void qwen4_i8_prefill_tma_gemm(
    const __grid_constant__ Qwen4I8TmaGemmArgs p
) {
    extern __shared__ __align__(1024) u8 raw_smem[];
    u8* s_act = raw_smem;
    u8* s_wgt = raw_smem + 2 * 128 * 128;
    u64* mbar_full = (u64*)(raw_smem + 4 * 128 * 128);
    u64* mbar_empty = mbar_full + 2;
    float* sc_tok = (float*)(mbar_empty + 2);
    float* sc_row = sc_tok + 2 * 128;

    pdl_wait(p.pdl);

    i32 tok0 = (i32)(blockIdx.y * 128u);
    i32 row0 = (i32)(blockIdx.x * 128u);
    i32 k_tiles = (i32)(p.k_cols >> 7);

    if (threadIdx.x == 0u) {
        q4_mbar_init(mbar_full + 0, 1u);
        q4_mbar_init(mbar_full + 1, 1u);
        q4_mbar_init(mbar_empty + 0, 8u);
        q4_mbar_init(mbar_empty + 1, 8u);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (threadIdx.x >= 32u) {
        u32 ctid = threadIdx.x - 32u;
        if (ctid < 128u) {
            u32 gr = (u32)row0 + ctid;
            sc_row[ctid] = (gr < p.n_rows) ? p.w_scale[gr] : 0.0f;
        }
    }
    __syncthreads();

    if (threadIdx.x < 32u) {
        if (threadIdx.x == 0u) {
            for (i32 kt = 0; kt < k_tiles; ++kt) {
                i32 st = kt & 1;
                q4_mbar_wait(mbar_empty + st, 1u ^ ((u32)(kt >> 1) & 1u));
                q4_mbar_expect(mbar_full + st, 32768u);
                q4_tma2d(s_act + st * 16384, &p.tm_a, kt * 128, tok0, mbar_full + st);
                q4_tma2d(s_wgt + st * 16384, &p.tm_b, kt * 128, row0, mbar_full + st);
            }
        }
        return;
    }

    u32 tid = threadIdx.x - 32u;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    i32 wtk = (i32)(warp >> 1);
    i32 wrw = (i32)(warp & 1u);

    i32 am = (i32)(lane >> 3);
    i32 a_row = (i32)(lane & 7u) + ((am & 1) << 3);
    i32 a_col = (am >> 1) * 16;
    i32 b_row = (i32)(lane & 7u) + (((i32)(lane >> 4)) << 3);
    i32 b_col = (((i32)(lane >> 3)) & 1) * 16;

    float acc_f[2][8][4];
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 mr = 0; mr < 8; ++mr) {
            acc_f[mt][mr][0] = 0.0f;
            acc_f[mt][mr][1] = 0.0f;
            acc_f[mt][mr][2] = 0.0f;
            acc_f[mt][mr][3] = 0.0f;
        }
    }

    i32 g = (i32)(lane >> 2);
    i32 q = (i32)(lane & 3u);

    for (i32 kt = 0; kt < k_tiles; ++kt) {
        i32 st = kt & 1;
        if (tid < 128u) {
            u32 gt = (u32)tok0 + tid;
            sc_tok[st * 128 + (i32)tid] = (gt < p.m_rows)
                ? p.a_scale[(u64)kt * (u64)p.m_padded + (u64)gt]
                : 0.0f;
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        q4_mbar_wait(mbar_full + st, (u32)(kt >> 1) & 1u);

        const u8* as = s_act + st * 16384;
        const u8* ws = s_wgt + st * 16384;

        i32 acc_i[2][8][4];
#pragma unroll
        for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (i32 mr = 0; mr < 8; ++mr) {
                acc_i[mt][mr][0] = 0;
                acc_i[mt][mr][1] = 0;
                acc_i[mt][mr][2] = 0;
                acc_i[mt][mr][3] = 0;
            }
        }

#pragma unroll
        for (i32 ks = 0; ks < 4; ++ks) {
            u32 af[2][4];
            u32 bf[8][2];
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
                ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], as + q4_sw128(wtk * 32 + mt * 16 + a_row, ks * 32 + a_col));
            }
#pragma unroll
            for (i32 mr = 0; mr < 8; mr += 2) {
                ldsm_x4(bf[mr][0], bf[mr][1], bf[mr + 1][0], bf[mr + 1][1], ws + q4_sw128(wrw * 64 + mr * 8 + b_row, ks * 32 + b_col));
            }
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (i32 mr = 0; mr < 8; ++mr) {
                    mma16832_s8(acc_i[mt][mr], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[mr][0], bf[mr][1]);
                }
            }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0u) {
            q4_mbar_arrive(mbar_empty + st);
        }

        const float* st_tok = sc_tok + st * 128;
#pragma unroll
        for (i32 mt = 0; mt < 2; ++mt) {
            float sa0 = st_tok[wtk * 32 + mt * 16 + g];
            float sa1 = st_tok[wtk * 32 + mt * 16 + g + 8];
#pragma unroll
            for (i32 mr = 0; mr < 8; ++mr) {
                acc_f[mt][mr][0] = fmaf((float)acc_i[mt][mr][0], sa0, acc_f[mt][mr][0]);
                acc_f[mt][mr][1] = fmaf((float)acc_i[mt][mr][1], sa0, acc_f[mt][mr][1]);
                acc_f[mt][mr][2] = fmaf((float)acc_i[mt][mr][2], sa1, acc_f[mt][mr][2]);
                acc_f[mt][mr][3] = fmaf((float)acc_i[mt][mr][3], sa1, acc_f[mt][mr][3]);
            }
        }
    }

    i32 c2 = 2 * q;
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 h = 0; h < 2; ++h) {
            u32 tk = (u32)(tok0 + wtk * 32 + mt * 16 + g + h * 8);
            if (tk < p.m_rows) {
#pragma unroll
                for (i32 mr = 0; mr < 8; ++mr) {
                    i32 lr = wrw * 64 + mr * 8 + c2;
                    u32 gr = (u32)(row0 + lr);
                    if (gr < p.n_rows) {
                        float v0 = acc_f[mt][mr][2 * h] * sc_row[lr];
                        float v1 = acc_f[mt][mr][2 * h + 1] * sc_row[lr + 1];
                        if (p.dst_bf16) {
                            if (gr + 1u < p.n_rows) {
                                *(u32*)(((u16*)p.dst) + (u64)tk * (u64)p.n_rows + (u64)gr) = f32x2_to_bf16x2(v0, v1);
                            } else {
                                ((u16*)p.dst)[(u64)tk * (u64)p.n_rows + (u64)gr] = f32_to_bf16(v0);
                            }
                        } else {
                            if (gr + 1u < p.n_rows) {
                                *(float2*)(((float*)p.dst) + (u64)tk * (u64)p.n_rows + (u64)gr) = make_float2(v0, v1);
                            } else {
                                ((float*)p.dst)[(u64)tk * (u64)p.n_rows + (u64)gr] = v0;
                            }
                        }
                    }
                }
            }
        }
    }
    pdl_launch_dependents(p.pdl);
}

extern "C" __global__ __launch_bounds__(128, 2) void qwen4_i8_fallback_gemm(
    const i8* __restrict__ qx,
    const float* __restrict__ a_scale,
    u32 m_padded,
    const i8* __restrict__ w_codes,
    const float* __restrict__ w_scale,
    void* __restrict__ dst,
    u32 dst_bf16,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) u8 s_act[64 * 128];
    __shared__ __align__(16) u8 s_wgt[64 * 128];
    __shared__ float s_asc[64];
    __shared__ float s_wsc[64];

    pdl_wait(pdl);
    u32 tok0 = blockIdx.y * 64u;
    u32 row0 = blockIdx.x * 64u;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    i32 wtk = (i32)(warp >> 1);
    i32 wrw = (i32)(warp & 1u);

    if (tid < 64u) {
        s_wsc[tid] = (row0 + tid < n_rows) ? w_scale[row0 + tid] : 0.0f;
    }

    i32 am = (i32)(lane >> 3);
    i32 a_row = (i32)(lane & 7u) + ((am & 1) << 3);
    i32 a_col = (am >> 1) * 16;
    i32 b_row = (i32)(lane & 7u) + (((i32)(lane >> 4)) << 3);
    i32 b_col = (((i32)(lane >> 3)) & 1) * 16;

    float acc_f[2][4][4];
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 mr = 0; mr < 4; ++mr) {
            acc_f[mt][mr][0] = 0.0f;
            acc_f[mt][mr][1] = 0.0f;
            acc_f[mt][mr][2] = 0.0f;
            acc_f[mt][mr][3] = 0.0f;
        }
    }

    u32 k_tiles = k_cols >> 7;
    i32 g = (i32)(lane >> 2);
    i32 q = (i32)(lane & 3u);

    for (u32 kt = 0u; kt < k_tiles; ++kt) {
        for (u32 idx = tid; idx < 512u; idx += 128u) {
            u32 r = idx >> 3;
            u32 c16 = (idx & 7u) << 4;
            u8* adst = s_act + q4_sw128((i32)r, (i32)c16);
            if (tok0 + r < m_rows) {
                *(uint4*)adst = *(const uint4*)(qx + (u64)(tok0 + r) * (u64)k_cols + (u64)kt * 128ull + (u64)c16);
            } else {
                *(uint4*)adst = make_uint4(0u, 0u, 0u, 0u);
            }
            u8* wdst = s_wgt + q4_sw128((i32)r, (i32)c16);
            if (row0 + r < n_rows) {
                *(uint4*)wdst = *(const uint4*)(w_codes + (u64)(row0 + r) * (u64)k_cols + (u64)kt * 128ull + (u64)c16);
            } else {
                *(uint4*)wdst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64u) {
            s_asc[tid] = (tok0 + tid < m_rows) ? a_scale[(u64)kt * (u64)m_padded + (u64)(tok0 + tid)] : 0.0f;
        }
        __syncthreads();

        i32 acc_i[2][4][4];
#pragma unroll
        for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (i32 mr = 0; mr < 4; ++mr) {
                acc_i[mt][mr][0] = 0;
                acc_i[mt][mr][1] = 0;
                acc_i[mt][mr][2] = 0;
                acc_i[mt][mr][3] = 0;
            }
        }

#pragma unroll
        for (i32 ks = 0; ks < 4; ++ks) {
            u32 af[2][4];
            u32 bf[4][2];
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
                ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], s_act + q4_sw128(wtk * 32 + mt * 16 + a_row, ks * 32 + a_col));
            }
#pragma unroll
            for (i32 mr = 0; mr < 4; mr += 2) {
                ldsm_x4(bf[mr][0], bf[mr][1], bf[mr + 1][0], bf[mr + 1][1], s_wgt + q4_sw128(wrw * 32 + mr * 8 + b_row, ks * 32 + b_col));
            }
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (i32 mr = 0; mr < 4; ++mr) {
                    mma16832_s8(acc_i[mt][mr], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[mr][0], bf[mr][1]);
                }
            }
        }

#pragma unroll
        for (i32 mt = 0; mt < 2; ++mt) {
            float sa0 = s_asc[wtk * 32 + mt * 16 + g];
            float sa1 = s_asc[wtk * 32 + mt * 16 + g + 8];
#pragma unroll
            for (i32 mr = 0; mr < 4; ++mr) {
                acc_f[mt][mr][0] = fmaf((float)acc_i[mt][mr][0], sa0, acc_f[mt][mr][0]);
                acc_f[mt][mr][1] = fmaf((float)acc_i[mt][mr][1], sa0, acc_f[mt][mr][1]);
                acc_f[mt][mr][2] = fmaf((float)acc_i[mt][mr][2], sa1, acc_f[mt][mr][2]);
                acc_f[mt][mr][3] = fmaf((float)acc_i[mt][mr][3], sa1, acc_f[mt][mr][3]);
            }
        }
        __syncthreads();
    }

    i32 c2 = 2 * q;
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 h = 0; h < 2; ++h) {
            u32 tk = tok0 + (u32)(wtk * 32 + mt * 16 + g + h * 8);
            if (tk < m_rows) {
#pragma unroll
                for (i32 mr = 0; mr < 4; ++mr) {
                    i32 lr = wrw * 32 + mr * 8 + c2;
                    u32 gr = row0 + (u32)lr;
                    if (gr < n_rows) {
                        st_act(dst, (u64)tk * (u64)n_rows + (u64)gr, acc_f[mt][mr][2 * h] * s_wsc[lr], dst_bf16);
                    }
                    if (gr + 1u < n_rows) {
                        st_act(dst, (u64)tk * (u64)n_rows + (u64)(gr + 1u), acc_f[mt][mr][2 * h + 1] * s_wsc[lr + 1], dst_bf16);
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_embed_q8_0(
    const u8* __restrict__ table_q8_0,
    const u32* __restrict__ token_ids,
    float* __restrict__ out_emb,
    float* __restrict__ out_r_streams,
    u32 token_offset,
    u32 num_tokens,
    u32 hidden_size,
    u32 vocab_size,
    u32 hc_count,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 tok_i = blockIdx.x;
    if (tok_i >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tok = token_ids[token_offset + tok_i];
    if (vocab_size > 0u && tok >= vocab_size) tok = 0u;

    u32 n_blocks = hidden_size >> 5;
    u64 row_bytes = (u64)n_blocks * 34ull;
    const u8* row_ptr = table_q8_0 + (u64)tok * row_bytes;

    for (u32 col = threadIdx.x; col < hidden_size; col += 256u) {
        u32 b = col >> 5;
        u32 j = col & 31u;
        const u8* bp = row_ptr + (u64)b * 34ull;
        u16 d_bits = (u16)bp[0] | ((u16)bp[1] << 8);
        float d = f16_to_f32(d_bits);
        i8 q = (i8)bp[2u + j];
        float v = d * (float)q;
        if (out_emb) {
            out_emb[(u64)tok_i * (u64)hidden_size + (u64)col] = v;
        }
        if (out_r_streams) {
            u64 hc_dim = (u64)hc_count * (u64)hidden_size;
            float* r_tok = out_r_streams + (u64)tok_i * hc_dim;
            for (u32 c = 0u; c < hc_count; ++c) {
                r_tok[(u64)c * (u64)hidden_size + (u64)col] = v;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_q8_0_gemv(
    const void* __restrict__ x,
    u32 x_bf16,
    const u8* __restrict__ w_q8_0,
    void* __restrict__ y,
    u32 y_bf16,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) float s_x[16][512];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 r = blockIdx.x * 4u + warp;
    u32 m0 = blockIdx.y * 16u;
    if (m0 >= m_rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m_act = (m_rows - m0 > 16u) ? 16u : (m_rows - m0);

    u32 n_blocks_total = k_cols >> 5;
    u64 w_row_bytes = (u64)n_blocks_total * 34ull;
    float acc[16];
#pragma unroll
    for (u32 m = 0u; m < 16u; ++m) {
        acc[m] = 0.0f;
    }

    u32 blk_in_w = lane >> 3;
    u32 sub = lane & 7u;

    for (u32 col0 = 0u; col0 < k_cols; col0 += 512u) {
        u32 chunk_cols = (k_cols - col0 > 512u) ? 512u : (k_cols - col0);
        for (u32 m = 0u; m < m_act; ++m) {
            u64 rbase = (u64)(m0 + m) * (u64)k_cols + (u64)col0;
            for (u32 c = tid; c < chunk_cols; c += 128u) {
                s_x[m][c] = ld_act(x, rbase + (u64)c, x_bf16);
            }
        }
        __syncthreads();

        if (r < n_rows) {
            u32 b_start = col0 >> 5;
            u32 b_cnt = chunk_cols >> 5;
            const u8* wp = w_q8_0 + (u64)r * w_row_bytes + (u64)b_start * 34ull;
            for (u32 b = blk_in_w; b < b_cnt; b += 4u) {
                const u8* bp = wp + (u64)b * 34ull;
                float d = f16_to_f32(__ldg((const u16*)bp));
                u16 q01 = __ldg((const u16*)(bp + 2u + sub * 4u));
                u16 q23 = __ldg((const u16*)(bp + 4u + sub * 4u));
                float w0 = d * (float)((i8)(q01 & 0xffu));
                float w1 = d * (float)((i8)(q01 >> 8));
                float w2 = d * (float)((i8)(q23 & 0xffu));
                float w3 = d * (float)((i8)(q23 >> 8));
                u32 c0 = b * 32u + sub * 4u;
#pragma unroll
                for (u32 m = 0u; m < 16u; ++m) {
                    if (m < m_act) {
                        float4 xv = *(const float4*)(&s_x[m][c0]);
                        float v = acc[m];
                        v = fmaf(w0, xv.x, v);
                        v = fmaf(w1, xv.y, v);
                        v = fmaf(w2, xv.z, v);
                        v = fmaf(w3, xv.w, v);
                        acc[m] = v;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r < n_rows) {
#pragma unroll
        for (u32 m = 0u; m < 16u; ++m) {
            if (m < m_act) {
                float v = acc[m];
#pragma unroll
                for (i32 o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0u) {
                    st_act(y, (u64)(m0 + m) * (u64)n_rows + (u64)r, v, y_bf16);
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_bf16_gemv(
    const void* __restrict__ x,
    u32 x_bf16,
    const u16* __restrict__ w_bf16,
    void* __restrict__ y,
    u32 y_bf16,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) float s_x[16][512];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 r = blockIdx.x * 8u + warp;
    u32 m0 = blockIdx.y * 16u;
    if (m0 >= m_rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m_act = (m_rows - m0 > 16u) ? 16u : (m_rows - m0);

    float acc[16];
#pragma unroll
    for (u32 m = 0u; m < 16u; ++m) {
        acc[m] = 0.0f;
    }

    for (u32 col0 = 0u; col0 < k_cols; col0 += 512u) {
        u32 chunk_cols = (k_cols - col0 > 512u) ? 512u : (k_cols - col0);
        for (u32 m = 0u; m < m_act; ++m) {
            u64 rbase = (u64)(m0 + m) * (u64)k_cols + (u64)col0;
            for (u32 c = tid; c < chunk_cols; c += 256u) {
                s_x[m][c] = ld_act(x, rbase + (u64)c, x_bf16);
            }
        }
        __syncthreads();

        if (r < n_rows) {
            const uint4* w4 = (const uint4*)(w_bf16 + (u64)r * (u64)k_cols + (u64)col0);
            u32 n8 = chunk_cols >> 3;
            for (u32 j = lane; j < n8; j += 32u) {
                uint4 wv = __ldg(w4 + j);
                float wf0 = bf16_to_f32((u16)(wv.x & 0xffffu));
                float wf1 = bf16_to_f32((u16)(wv.x >> 16));
                float wf2 = bf16_to_f32((u16)(wv.y & 0xffffu));
                float wf3 = bf16_to_f32((u16)(wv.y >> 16));
                float wf4 = bf16_to_f32((u16)(wv.z & 0xffffu));
                float wf5 = bf16_to_f32((u16)(wv.z >> 16));
                float wf6 = bf16_to_f32((u16)(wv.w & 0xffffu));
                float wf7 = bf16_to_f32((u16)(wv.w >> 16));
                u32 c0 = j << 3;
#pragma unroll
                for (u32 m = 0u; m < 16u; ++m) {
                    if (m < m_act) {
                        float4 x0 = *(const float4*)(&s_x[m][c0]);
                        float4 x1 = *(const float4*)(&s_x[m][c0 + 4u]);
                        float a = acc[m];
                        a = fmaf(wf0, x0.x, a);
                        a = fmaf(wf1, x0.y, a);
                        a = fmaf(wf2, x0.z, a);
                        a = fmaf(wf3, x0.w, a);
                        a = fmaf(wf4, x1.x, a);
                        a = fmaf(wf5, x1.y, a);
                        a = fmaf(wf6, x1.z, a);
                        a = fmaf(wf7, x1.w, a);
                        acc[m] = a;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r < n_rows) {
#pragma unroll
        for (u32 m = 0u; m < 16u; ++m) {
            if (m < m_act) {
                float v = acc[m];
#pragma unroll
                for (i32 o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0u) {
                    st_act(y, (u64)(m0 + m) * (u64)n_rows + (u64)r, v, y_bf16);
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ void split_f32x2_to_bf16x2_pair(float a, float b, u32& hi2, u32& lo2) {
    u32 h = f32x2_to_bf16x2(a, b);
    float ah = bf16_to_f32((u16)(h & 0xffffu));
    float bh = bf16_to_f32((u16)(h >> 16));
    hi2 = h;
    lo2 = f32x2_to_bf16x2(a - ah, b - bh);
}

extern "C" __global__ __launch_bounds__(128, 2) void qwen4_bf16_gemm_prefill(
    const void* __restrict__ x,
    u32 x_bf16,
    const u16* __restrict__ w_bf16,
    void* __restrict__ y,
    u32 y_bf16,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) u16 s_a[64][72];
    __shared__ __align__(16) u16 s_alo[64][72];
    __shared__ __align__(16) u16 s_b[64][72];

    pdl_wait(pdl);
    u32 tok0 = blockIdx.y * 64u;
    u32 row0 = blockIdx.x * 64u;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wtk = warp >> 1;
    u32 wrw = warp & 1u;

    float acc[2][4][4];
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 mr = 0; mr < 4; ++mr) {
            acc[mt][mr][0] = 0.0f;
            acc[mt][mr][1] = 0.0f;
            acc[mt][mr][2] = 0.0f;
            acc[mt][mr][3] = 0.0f;
        }
    }

    for (u32 k0 = 0u; k0 < k_cols; k0 += 64u) {
        for (u32 idx = tid; idx < 1024u; idx += 128u) {
            u32 r = idx >> 4;
            u32 c4 = (idx & 15u) << 2;
            if (tok0 + r < m_rows) {
                if (x_bf16) {
                    *(uint2*)(&s_a[r][c4]) = *(const uint2*)(((const u16*)x) + (u64)(tok0 + r) * (u64)k_cols + (u64)(k0 + c4));
                } else {
                    float4 xv = *(const float4*)(((const float*)x) + (u64)(tok0 + r) * (u64)k_cols + (u64)(k0 + c4));
                    u32 h0, l0, h1, l1;
                    split_f32x2_to_bf16x2_pair(xv.x, xv.y, h0, l0);
                    split_f32x2_to_bf16x2_pair(xv.z, xv.w, h1, l1);
                    *(uint2*)(&s_a[r][c4]) = make_uint2(h0, h1);
                    *(uint2*)(&s_alo[r][c4]) = make_uint2(l0, l1);
                }
            } else {
                *(uint2*)(&s_a[r][c4]) = make_uint2(0u, 0u);
                if (!x_bf16) {
                    *(uint2*)(&s_alo[r][c4]) = make_uint2(0u, 0u);
                }
            }
            if (row0 + r < n_rows) {
                *(uint2*)(&s_b[r][c4]) = *(const uint2*)(w_bf16 + (u64)(row0 + r) * (u64)k_cols + (u64)(k0 + c4));
            } else {
                *(uint2*)(&s_b[r][c4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            u32 af[2][4];
            u32 bf[4][2];
            u32 a_lr = (lane & 7u) + (((lane >> 3) & 1u) << 3);
            u32 a_lc = ks * 16u + ((lane >> 4) << 3);
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
                ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &s_a[wtk * 32u + (u32)mt * 16u + a_lr][a_lc]);
            }
            u32 b_lr = lane & 7u;
            u32 b_lc = ks * 16u + (((lane >> 3) & 1u) << 3);
#pragma unroll
            for (i32 mr = 0; mr < 4; ++mr) {
                ldsm_x2(bf[mr][0], bf[mr][1], &s_b[wrw * 32u + (u32)mr * 8u + b_lr][b_lc]);
            }
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (i32 mr = 0; mr < 4; ++mr) {
                    mma16816_bf16(acc[mt][mr], af[mt], bf[mr][0], bf[mr][1]);
                }
            }
            if (!x_bf16) {
#pragma unroll
                for (i32 mt = 0; mt < 2; ++mt) {
                    ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &s_alo[wtk * 32u + (u32)mt * 16u + a_lr][a_lc]);
#pragma unroll
                    for (i32 mr = 0; mr < 4; ++mr) {
                        mma16816_bf16(acc[mt][mr], af[mt], bf[mr][0], bf[mr][1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    u32 g = lane >> 2;
    u32 c2 = (lane & 3u) << 1;
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 h = 0; h < 2; ++h) {
            u32 tk = tok0 + wtk * 32u + (u32)mt * 16u + g + (u32)h * 8u;
            if (tk < m_rows) {
#pragma unroll
                for (i32 mr = 0; mr < 4; ++mr) {
                    u32 gr = row0 + wrw * 32u + (u32)mr * 8u + c2;
                    if (gr < n_rows) {
                        st_act(y, (u64)tk * (u64)n_rows + (u64)gr, acc[mt][mr][2 * h], y_bf16);
                    }
                    if (gr + 1u < n_rows) {
                        st_act(y, (u64)tk * (u64)n_rows + (u64)(gr + 1u), acc[mt][mr][2 * h + 1], y_bf16);
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_hc_rms_norm(
    const float* __restrict__ r_streams,
    const float* __restrict__ w_norm,
    const u16* __restrict__ inject_bf16,
    float* __restrict__ xn_out,
    u16* __restrict__ xn_f16_out,
    float* __restrict__ inj_part_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count,
    float eps,
    u32 pdl
) {
    __shared__ float s_wred[8];
    __shared__ float s_ip[4][8];
    __shared__ float s_inv;

    pdl_wait(pdl);
    u32 stream_c = blockIdx.x;
    u32 tile_toks = (gridDim.y < num_tokens) ? ((num_tokens <= 16u) ? 16u : 4u) : 1u;
    u32 tok0 = blockIdx.y * tile_toks;
    if (stream_c >= hc_count || tok0 >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tok_end = (tok0 + tile_toks < num_tokens) ? (tok0 + tile_toks) : num_tokens;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;

    u64 hc_dim = (u64)hc_count * (u64)hidden_size;
    const float* wn = w_norm + (u64)stream_c * (u64)hidden_size;

    if ((hidden_size & 7u) == 0u
        && hidden_size <= 2048u
        && hc_count <= 4u
        && ((((u64)r_streams | (u64)w_norm | (u64)xn_out) & 15ull) == 0ull)
        && ((((u64)xn_f16_out | (u64)inject_bf16) & 7ull) == 0ull))
    {
        u32 d0 = tid * 8u;
        bool active_d = (d0 < hidden_size);
        float4 wn0 = active_d ? __ldg((const float4*)(wn + d0)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 wn1 = active_d ? __ldg((const float4*)(wn + d0 + 4u)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool do_inj = (inject_bf16 != nullptr) && (inj_part_out != nullptr);
        uint2 iw0[4];
        uint2 iw1[4];
        if (do_inj) {
#pragma unroll
            for (u32 ir = 0u; ir < 4u; ++ir) {
                if (ir < hc_count && active_d) {
                    const u16* iw = inject_bf16 + ((u64)ir * (u64)hc_count + (u64)stream_c) * (u64)hidden_size + (u64)d0;
                    iw0[ir] = __ldg((const uint2*)iw);
                    iw1[ir] = __ldg((const uint2*)(iw + 4u));
                } else {
                    iw0[ir] = make_uint2(0u, 0u);
                    iw1[ir] = make_uint2(0u, 0u);
                }
            }
        }

#pragma unroll 1
        for (u32 tok = tok0; tok < tok_end; ++tok) {
            u64 base = (u64)tok * hc_dim + (u64)stream_c * (u64)hidden_size;
            float4 v0 = active_d ? *(const float4*)(r_streams + base + (u64)d0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = active_d ? *(const float4*)(r_streams + base + (u64)d0 + 4ull) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sq = 0.0f;
            sq = fmaf(v0.x, v0.x, sq);
            sq = fmaf(v0.y, v0.y, sq);
            sq = fmaf(v0.z, v0.z, sq);
            sq = fmaf(v0.w, v0.w, sq);
            sq = fmaf(v1.x, v1.x, sq);
            sq = fmaf(v1.y, v1.y, sq);
            sq = fmaf(v1.z, v1.z, sq);
            sq = fmaf(v1.w, v1.w, sq);
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0u) s_wred[warp] = sq;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
#pragma unroll
                for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
                s_inv = rsqrtf(tot / (float)hidden_size + eps);
            }
            __syncthreads();
            float inv = s_inv;

            v0.x = v0.x * inv * wn0.x;
            v0.y = v0.y * inv * wn0.y;
            v0.z = v0.z * inv * wn0.z;
            v0.w = v0.w * inv * wn0.w;
            v1.x = v1.x * inv * wn1.x;
            v1.y = v1.y * inv * wn1.y;
            v1.z = v1.z * inv * wn1.z;
            v1.w = v1.w * inv * wn1.w;

            if (active_d) {
                if (xn_out) {
                    *(float4*)(xn_out + base + (u64)d0) = v0;
                    *(float4*)(xn_out + base + (u64)d0 + 4ull) = v1;
                }
                if (xn_f16_out) {
                    *(uint2*)(xn_f16_out + base + (u64)d0) = make_uint2(f32x2_to_f16x2(v0.x, v0.y), f32x2_to_f16x2(v0.z, v0.w));
                    *(uint2*)(xn_f16_out + base + (u64)d0 + 4ull) = make_uint2(f32x2_to_f16x2(v1.x, v1.y), f32x2_to_f16x2(v1.z, v1.w));
                }
            }

            if (do_inj) {
                float p_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (u32 ir = 0u; ir < 4u; ++ir) {
                    if (ir < hc_count) {
                        float acc = 0.0f;
                        if (active_d) {
                            acc = fmaf(v0.x, bf16_to_f32((u16)(iw0[ir].x & 0xffffu)), acc);
                            acc = fmaf(v0.y, bf16_to_f32((u16)(iw0[ir].x >> 16)), acc);
                            acc = fmaf(v0.z, bf16_to_f32((u16)(iw0[ir].y & 0xffffu)), acc);
                            acc = fmaf(v0.w, bf16_to_f32((u16)(iw0[ir].y >> 16)), acc);
                            acc = fmaf(v1.x, bf16_to_f32((u16)(iw1[ir].x & 0xffffu)), acc);
                            acc = fmaf(v1.y, bf16_to_f32((u16)(iw1[ir].x >> 16)), acc);
                            acc = fmaf(v1.z, bf16_to_f32((u16)(iw1[ir].y & 0xffffu)), acc);
                            acc = fmaf(v1.w, bf16_to_f32((u16)(iw1[ir].y >> 16)), acc);
                        }
#pragma unroll
                        for (i32 o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                        p_acc[ir] = acc;
                    }
                }
                if (lane == 0u) {
#pragma unroll
                    for (u32 ir = 0u; ir < 4u; ++ir) {
                        s_ip[ir][warp] = p_acc[ir];
                    }
                }
                __syncthreads();
                if (warp < hc_count && lane == 0u) {
                    float tot = 0.0f;
#pragma unroll
                    for (u32 w = 0u; w < 8u; ++w) tot += s_ip[warp][w];
                    inj_part_out[((u64)tok * (u64)hc_count + (u64)warp) * (u64)hc_count + (u64)stream_c] = tot;
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

#pragma unroll 1
    for (u32 tok = tok0; tok < tok_end; ++tok) {
        u64 base = (u64)tok * hc_dim + (u64)stream_c * (u64)hidden_size;
        float sq = 0.0f;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            float v = r_streams[base + (u64)d];
            sq = fmaf(v, v, sq);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0u) s_wred[warp] = sq;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
            s_inv = rsqrtf(tot / (float)hidden_size + eps);
        }
        __syncthreads();
        float inv = s_inv;

        for (u32 d = tid; d < hidden_size; d += 256u) {
            float v = r_streams[base + (u64)d] * inv * wn[d];
            if (xn_out) {
                xn_out[base + (u64)d] = v;
            }
            if (xn_f16_out) {
                xn_f16_out[base + (u64)d] = f32_to_f16(v);
            }
        }

        if (inject_bf16 && inj_part_out) {
            for (u32 ir = 0u; ir < hc_count; ++ir) {
                const u16* iw = inject_bf16 + ((u64)ir * (u64)hc_count + (u64)stream_c) * (u64)hidden_size;
                float p_acc = 0.0f;
                for (u32 d = tid; d < hidden_size; d += 256u) {
                    float v = r_streams[base + (u64)d] * inv * wn[d];
                    p_acc = fmaf(v, bf16_to_f32(iw[d]), p_acc);
                }
#pragma unroll
                for (i32 o = 16; o > 0; o >>= 1) p_acc += __shfl_xor_sync(0xffffffffu, p_acc, o);
                if (lane == 0u) s_wred[warp] = p_acc;
                __syncthreads();
                if (tid == 0u) {
                    float tot = 0.0f;
#pragma unroll
                    for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
                    inj_part_out[((u64)tok * (u64)hc_count + (u64)ir) * (u64)hc_count + (u64)stream_c] = tot;
                }
                __syncthreads();
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_hc_down_inject_splitk_part(
    const float* __restrict__ xn,
    const u8* __restrict__ down_codes,
    const u16* __restrict__ inject_bf16,
    float* __restrict__ part_out,
    u32 num_tokens,
    u32 hc_dim,
    u32 hc_lr,
    u32 hc_count,
    u32 pdl
) {
    __shared__ __align__(16) float s_x[16][256];
    __shared__ float s_red[4][16];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 row = blockIdx.x;
    u32 sk = blockIdx.y;
    u32 total_rows = hc_lr + (inject_bf16 ? hc_count : 0u);
    u32 m_act = (num_tokens > 16u) ? 16u : num_tokens;
    u32 k_per = hc_dim >> 2;
    u32 k_start = sk * k_per;
    u32 k_end = k_start + k_per;

    float acc[16];
#pragma unroll
    for (u32 m = 0u; m < 16u; ++m) {
        acc[m] = 0.0f;
    }

    for (u32 col0 = k_start; col0 < k_end; col0 += 256u) {
        u32 chunk_cols = (k_end - col0 > 256u) ? 256u : (k_end - col0);
        u32 n4 = chunk_cols >> 2;
        for (u32 m = 0u; m < m_act; ++m) {
            const float* xm = xn + (u64)m * (u64)hc_dim + (u64)col0;
            if (tid < n4) {
                *(float4*)(&s_x[m][tid * 4u]) = *(const float4*)(xm + tid * 4u);
            }
        }
        __syncthreads();

        if (row < hc_lr) {
            const u32* w1 = (const u32*)(down_codes + (u64)row * (u64)hc_dim + (u64)col0);
            if (tid < n4) {
                u32 wv = __ldg(w1 + tid);
                u32 c0 = tid << 2;
                float a0, a1, a2, a3;
                f16x2_to_f32x2(e4m3x2_to_f16x2((u16)(wv & 0xffffu)), a0, a1);
                f16x2_to_f32x2(e4m3x2_to_f16x2((u16)(wv >> 16)), a2, a3);
#pragma unroll
                for (u32 m = 0u; m < 16u; ++m) {
                    if (m < m_act) {
                        float4 xv = *(const float4*)(&s_x[m][c0]);
                        float v = acc[m];
                        v = fmaf(a0, xv.x, v);
                        v = fmaf(a1, xv.y, v);
                        v = fmaf(a2, xv.z, v);
                        v = fmaf(a3, xv.w, v);
                        acc[m] = v;
                    }
                }
            }
        } else if (row < total_rows && inject_bf16) {
            u32 ir = row - hc_lr;
            const uint2* w2 = (const uint2*)(inject_bf16 + (u64)ir * (u64)hc_dim + (u64)col0);
            if (tid < n4) {
                uint2 wv = __ldg(w2 + tid);
                u32 c0 = tid << 2;
                float b0 = bf16_to_f32((u16)(wv.x & 0xffffu));
                float b1 = bf16_to_f32((u16)(wv.x >> 16));
                float b2 = bf16_to_f32((u16)(wv.y & 0xffffu));
                float b3 = bf16_to_f32((u16)(wv.y >> 16));
#pragma unroll
                for (u32 m = 0u; m < 16u; ++m) {
                    if (m < m_act) {
                        float4 xv = *(const float4*)(&s_x[m][c0]);
                        float v = acc[m];
                        v = fmaf(b0, xv.x, v);
                        v = fmaf(b1, xv.y, v);
                        v = fmaf(b2, xv.z, v);
                        v = fmaf(b3, xv.w, v);
                        acc[m] = v;
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (u32 m = 0u; m < 16u; ++m) {
        float v = acc[m];
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0u) {
            s_red[warp][m] = v;
        }
    }
    __syncthreads();

    if (row < total_rows && tid < m_act) {
        float tot = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        part_out[((u64)sk * (u64)total_rows + (u64)row) * 16ull + (u64)tid] = tot;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 4) void qwen4_hc_down_inject_splitk_reduce(
    const float* __restrict__ part_in,
    const u16* __restrict__ down_scales,
    float* __restrict__ lo_out,
    float* __restrict__ inject_scale_out,
    u32 num_tokens,
    u32 total_rows,
    u32 hc_lr,
    u32 hc_count,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 idx = blockIdx.x * 256u + threadIdx.x;
    u32 m_act = (num_tokens > 16u) ? 16u : num_tokens;
    u32 row = idx >> 4;
    u32 m = idx & 15u;
    if (row < total_rows && m < m_act) {
        u64 stride = (u64)total_rows * 16ull;
        u64 off = (u64)row * 16ull + (u64)m;
        float tot = part_in[off] + part_in[stride + off] + part_in[2ull * stride + off] + part_in[3ull * stride + off];
        float inv_hc = 1.0f / (float)hc_count;
        if (row < hc_lr) {
            float dsc = bf16_to_f32(down_scales[row]) * inv_hc;
            lo_out[(u64)m * (u64)hc_lr + (u64)row] = silu_f(tot * dsc);
        } else if (inject_scale_out) {
            u32 ir = row - hc_lr;
            inject_scale_out[(u64)m * (u64)hc_count + (u64)ir] = 2.0f * sigmoid_f(tot * inv_hc);
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_hc_down_inject_decode(
    const float* __restrict__ xn,
    const u8* __restrict__ down_codes,
    const u16* __restrict__ down_scales,
    const u16* __restrict__ inject_bf16,
    float* __restrict__ lo_out,
    float* __restrict__ inject_scale_out,
    u32 num_tokens,
    u32 hc_dim,
    u32 hc_lr,
    u32 hc_count,
    u32 pdl
) {
    __shared__ __align__(16) float s_x[16][512];
    __shared__ float s_red[2][4][16];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 row_sub = warp >> 2;
    u32 sub_warp = warp & 3u;
    u32 lane128 = sub_warp * 32u + lane;
    u32 row = blockIdx.x * 2u + row_sub;
    u32 total_rows = hc_lr + (inject_bf16 ? hc_count : 0u);
    u32 m_act = (num_tokens > 16u) ? 16u : num_tokens;

    float acc[16];
#pragma unroll
    for (u32 m = 0u; m < 16u; ++m) {
        acc[m] = 0.0f;
    }
    float inv_hc = 1.0f / (float)hc_count;

    for (u32 col0 = 0u; col0 < hc_dim; col0 += 512u) {
        u32 chunk_cols = (hc_dim - col0 > 512u) ? 512u : (hc_dim - col0);
        u32 n4 = chunk_cols >> 2;
        for (u32 m = 0u; m < m_act; ++m) {
            const float* xm = xn + (u64)m * (u64)hc_dim + (u64)col0;
            for (u32 c4 = tid; c4 < n4; c4 += 256u) {
                *(float4*)(&s_x[m][c4 * 4u]) = *(const float4*)(xm + c4 * 4u);
            }
            for (u32 c = (n4 << 2) + tid; c < chunk_cols; c += 256u) {
                s_x[m][c] = xm[c];
            }
        }
        __syncthreads();

        if (row < hc_lr) {
            const u32* w1 = (const u32*)(down_codes + (u64)row * (u64)hc_dim + (u64)col0);
            for (u32 j = lane128; j < n4; j += 128u) {
                u32 wv = __ldg(w1 + j);
                u32 c0 = j << 2;
                float a0, a1, a2, a3;
                f16x2_to_f32x2(e4m3x2_to_f16x2((u16)(wv & 0xffffu)), a0, a1);
                f16x2_to_f32x2(e4m3x2_to_f16x2((u16)(wv >> 16)), a2, a3);
#pragma unroll
                for (u32 m = 0u; m < 16u; ++m) {
                    if (m < m_act) {
                        float4 xv = *(const float4*)(&s_x[m][c0]);
                        float v = acc[m];
                        v = fmaf(a0, xv.x, v);
                        v = fmaf(a1, xv.y, v);
                        v = fmaf(a2, xv.z, v);
                        v = fmaf(a3, xv.w, v);
                        acc[m] = v;
                    }
                }
            }
        } else if (row < total_rows && inject_bf16) {
            u32 ir = row - hc_lr;
            const uint2* w2 = (const uint2*)(inject_bf16 + (u64)ir * (u64)hc_dim + (u64)col0);
            for (u32 j = lane128; j < n4; j += 128u) {
                uint2 wv = __ldg(w2 + j);
                u32 c0 = j << 2;
                float b0 = bf16_to_f32((u16)(wv.x & 0xffffu));
                float b1 = bf16_to_f32((u16)(wv.x >> 16));
                float b2 = bf16_to_f32((u16)(wv.y & 0xffffu));
                float b3 = bf16_to_f32((u16)(wv.y >> 16));
#pragma unroll
                for (u32 m = 0u; m < 16u; ++m) {
                    if (m < m_act) {
                        float4 xv = *(const float4*)(&s_x[m][c0]);
                        float v = acc[m];
                        v = fmaf(b0, xv.x, v);
                        v = fmaf(b1, xv.y, v);
                        v = fmaf(b2, xv.z, v);
                        v = fmaf(b3, xv.w, v);
                        acc[m] = v;
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (u32 m = 0u; m < 16u; ++m) {
        float v = acc[m];
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0u) {
            s_red[row_sub][sub_warp][m] = v;
        }
    }
    __syncthreads();

    if (row < total_rows && sub_warp == 0u && lane == 0u) {
        float dsc = (row < hc_lr) ? (bf16_to_f32(down_scales[row]) * inv_hc) : inv_hc;
#pragma unroll
        for (u32 m = 0u; m < 16u; ++m) {
            if (m < m_act) {
                float tot = s_red[row_sub][0][m] + s_red[row_sub][1][m] + s_red[row_sub][2][m] + s_red[row_sub][3][m];
                if (row < hc_lr) {
                    lo_out[(u64)m * (u64)hc_lr + (u64)row] = silu_f(tot * dsc);
                } else if (inject_scale_out) {
                    u32 ir = row - hc_lr;
                    inject_scale_out[(u64)m * (u64)hc_count + (u64)ir] = 2.0f * sigmoid_f(tot * dsc);
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_hc_up_mix_decode(
    const float* __restrict__ xn,
    const float* __restrict__ lo,
    const u8* __restrict__ up_codes,
    const u16* __restrict__ up_scales,
    float* __restrict__ mixed_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_lr,
    u32 hc_count,
    u32 pdl
) {
    __shared__ __align__(16) float s_lo[16][256];
    __shared__ float s_dot[8][16];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 m_act = (num_tokens > 16u) ? 16u : num_tokens;
    for (u32 m = 0u; m < m_act; ++m) {
        const float* lm = lo + (u64)m * (u64)hc_lr;
        for (u32 r = tid; r < hc_lr; r += 128u) {
            s_lo[m][r] = lm[r];
        }
    }
    __syncthreads();

    u32 d_local = tid >> 4;
    u32 d = blockIdx.x * 8u + d_local;
    u32 sub_lane = tid & 15u;
    if (d >= hidden_size) {
        pdl_launch_dependents(pdl);
        return;
    }

    u64 hc_dim = (u64)hc_count * (u64)hidden_size;
    float my_mix = 0.0f;

    for (u32 c = 0u; c < hc_count; ++c) {
        u32 row = c * hidden_size + d;
        const u32* w1 = (const u32*)(up_codes + (u64)row * (u64)hc_lr);
        u32 n4 = hc_lr >> 2;
        float dot[16];
#pragma unroll
        for (u32 m = 0u; m < 16u; ++m) {
            dot[m] = 0.0f;
        }
        for (u32 j = sub_lane; j < n4; j += 16u) {
            u32 w32 = __ldg(w1 + j);
            float a0, a1, a2, a3;
            f16x2_to_f32x2(e4m3x2_to_f16x2((u16)(w32 & 0xffffu)), a0, a1);
            f16x2_to_f32x2(e4m3x2_to_f16x2((u16)(w32 >> 16)), a2, a3);
            u32 bc = j << 2;
#pragma unroll
            for (u32 m = 0u; m < 16u; ++m) {
                if (m < m_act) {
                    float4 lv = *(const float4*)(&s_lo[m][bc]);
                    float v = dot[m];
                    v = fmaf(a0, lv.x, v);
                    v = fmaf(a1, lv.y, v);
                    v = fmaf(a2, lv.z, v);
                    v = fmaf(a3, lv.w, v);
                    dot[m] = v;
                }
            }
        }
        float usc = bf16_to_f32(up_scales[row]);
#pragma unroll
        for (u32 m = 0u; m < 16u; ++m) {
            if (m < m_act) {
                float v = dot[m];
#pragma unroll
                for (i32 o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (sub_lane == 0u) {
                    s_dot[d_local][m] = v;
                }
            }
        }
        __syncwarp();
        if (sub_lane < m_act) {
            float gate = sigmoid_f(s_dot[d_local][sub_lane] * usc);
            my_mix = fmaf(xn[(u64)sub_lane * hc_dim + (u64)c * (u64)hidden_size + (u64)d], gate, my_mix);
        }
        __syncwarp();
    }

    if (sub_lane < m_act) {
        mixed_out[(u64)sub_lane * (u64)hidden_size + (u64)d] = my_mix * (1.0f / (float)hc_count);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 2) void qwen4_hc_fp8_gemm_prefill(
    const void* __restrict__ x_in,
    u32 x_is_f16,
    const u8* __restrict__ w_codes,
    const u16* __restrict__ w_scales,
    float* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 mode_silu_div4,
    float inv_hc,
    u32 pdl
) {
    __shared__ __align__(16) u16 s_a[64][72];
    __shared__ __align__(16) u16 s_b[64][72];
    __shared__ float s_wsc[64];

    pdl_wait(pdl);
    u32 tok0 = blockIdx.y * 64u;
    u32 row0 = blockIdx.x * 64u;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wtk = warp >> 1;
    u32 wrw = warp & 1u;

    if (tid < 64u) {
        s_wsc[tid] = (row0 + tid < n_rows) ? bf16_to_f32(w_scales[row0 + tid]) : 0.0f;
    }

    float acc[2][4][4];
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 mr = 0; mr < 4; ++mr) {
            acc[mt][mr][0] = 0.0f;
            acc[mt][mr][1] = 0.0f;
            acc[mt][mr][2] = 0.0f;
            acc[mt][mr][3] = 0.0f;
        }
    }

    u32 g = lane >> 2;
    u32 q = lane & 3u;

    for (u32 k0 = 0u; k0 < k_cols; k0 += 64u) {
        for (u32 idx = tid; idx < 1024u; idx += 128u) {
            u32 r = idx >> 4;
            u32 c4 = (idx & 15u) << 2;
            if (tok0 + r < m_rows) {
                if (x_is_f16) {
                    *(uint2*)(&s_a[r][c4]) = *(const uint2*)(((const u16*)x_in) + (u64)(tok0 + r) * (u64)k_cols + (u64)(k0 + c4));
                } else {
                    float4 xv = *(const float4*)(((const float*)x_in) + (u64)(tok0 + r) * (u64)k_cols + (u64)(k0 + c4));
                    *(u32*)(&s_a[r][c4]) = f32x2_to_f16x2(xv.x, xv.y);
                    *(u32*)(&s_a[r][c4 + 2u]) = f32x2_to_f16x2(xv.z, xv.w);
                }
            } else {
                *(uint2*)(&s_a[r][c4]) = make_uint2(0u, 0u);
            }
            if (row0 + r < n_rows) {
                u32 w4 = *(const u32*)(w_codes + (u64)(row0 + r) * (u64)k_cols + (u64)(k0 + c4));
                *(u32*)(&s_b[r][c4]) = e4m3x2_to_f16x2((u16)(w4 & 0xffffu));
                *(u32*)(&s_b[r][c4 + 2u]) = e4m3x2_to_f16x2((u16)(w4 >> 16));
            } else {
                *(uint2*)(&s_b[r][c4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            u32 af[2][4];
            u32 bf[4][2];
            u32 a_lr = (lane & 7u) + (((lane >> 3) & 1u) << 3);
            u32 a_lc = ks * 16u + ((lane >> 4) << 3);
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
                ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &s_a[wtk * 32u + (u32)mt * 16u + a_lr][a_lc]);
            }
            u32 b_lr = lane & 7u;
            u32 b_lc = ks * 16u + (((lane >> 3) & 1u) << 3);
#pragma unroll
            for (i32 mr = 0; mr < 4; ++mr) {
                ldsm_x2(bf[mr][0], bf[mr][1], &s_b[wrw * 32u + (u32)mr * 8u + b_lr][b_lc]);
            }
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (i32 mr = 0; mr < 4; ++mr) {
                    mma16816_f32(acc[mt][mr], af[mt], bf[mr][0], bf[mr][1]);
                }
            }
        }
        __syncthreads();
    }

    u32 c2 = 2u * q;
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 h = 0; h < 2; ++h) {
            u32 tk = tok0 + wtk * 32u + (u32)mt * 16u + g + (u32)h * 8u;
            if (tk < m_rows) {
#pragma unroll
                for (i32 mr = 0; mr < 4; ++mr) {
                    u32 lr = wrw * 32u + (u32)mr * 8u + c2;
                    u32 gr = row0 + lr;
                    if (gr < n_rows) {
                        float v0 = acc[mt][mr][2 * h] * s_wsc[lr];
                        if (mode_silu_div4 == 1u) v0 = silu_f(v0 * inv_hc);
                        else if (mode_silu_div4 == 2u) v0 = sigmoid_f(v0);
                        out[(u64)tk * (u64)n_rows + (u64)gr] = v0;
                    }
                    if (gr + 1u < n_rows) {
                        float v1 = acc[mt][mr][2 * h + 1] * s_wsc[lr + 1u];
                        if (mode_silu_div4 == 1u) v1 = silu_f(v1 * inv_hc);
                        else if (mode_silu_div4 == 2u) v1 = sigmoid_f(v1);
                        out[(u64)tk * (u64)n_rows + (u64)(gr + 1u)] = v1;
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 5) void qwen4_hc_fp8_down_splitk_part(
    const u16* __restrict__ x_f16,
    const u8* __restrict__ w_codes,
    float* __restrict__ part_out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 pdl
) {
    __shared__ __align__(16) u16 s_a[32][72];
    __shared__ __align__(16) u16 s_b[64][72];

    pdl_wait(pdl);
    u32 tok0 = blockIdx.y * 32u;
    u32 row0 = blockIdx.x * 64u;
    u32 sk = blockIdx.z;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wtk = warp >> 1;
    u32 wrw = warp & 1u;

    u32 k_chunk = k_cols >> 3;
    u32 k_start = sk * k_chunk;
    u32 k_end = k_start + k_chunk;

    float acc[4][4];
#pragma unroll
    for (i32 mr = 0; mr < 4; ++mr) {
        acc[mr][0] = 0.0f;
        acc[mr][1] = 0.0f;
        acc[mr][2] = 0.0f;
        acc[mr][3] = 0.0f;
    }

    u32 a_lr = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 b_lr = lane & 7u;

#pragma unroll 1
    for (u32 k0 = k_start; k0 < k_end; k0 += 64u) {
        uint2 xa_buf[4];
#pragma unroll
        for (u32 u = 0u; u < 4u; ++u) {
            u32 idx = tid + u * 128u;
            u32 r = idx >> 4;
            u32 c4 = (idx & 15u) << 2;
            xa_buf[u] = (tok0 + r < m_rows)
                ? __ldg((const uint2*)(x_f16 + (u64)(tok0 + r) * (u64)k_cols + (u64)(k0 + c4)))
                : make_uint2(0u, 0u);
        }
        u32 wb_buf[8];
#pragma unroll
        for (u32 u = 0u; u < 8u; ++u) {
            u32 idx = tid + u * 128u;
            u32 r = idx >> 4;
            u32 c4 = (idx & 15u) << 2;
            wb_buf[u] = (row0 + r < n_rows)
                ? __ldg((const u32*)(w_codes + (u64)(row0 + r) * (u64)k_cols + (u64)(k0 + c4)))
                : 0u;
        }
#pragma unroll
        for (u32 u = 0u; u < 4u; ++u) {
            u32 idx = tid + u * 128u;
            *(uint2*)(&s_a[idx >> 4][(idx & 15u) << 2]) = xa_buf[u];
        }
#pragma unroll
        for (u32 u = 0u; u < 8u; ++u) {
            u32 idx = tid + u * 128u;
            u32 r = idx >> 4;
            u32 c4 = (idx & 15u) << 2;
            u32 w4 = wb_buf[u];
            *(u32*)(&s_b[r][c4]) = e4m3x2_to_f16x2((u16)(w4 & 0xffffu));
            *(u32*)(&s_b[r][c4 + 2u]) = e4m3x2_to_f16x2((u16)(w4 >> 16));
        }
        __syncthreads();

#pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            u32 af[4];
            u32 a_lc = ks * 16u + ((lane >> 4) << 3);
            ldsm_x4(af[0], af[1], af[2], af[3], &s_a[wtk * 16u + a_lr][a_lc]);
            u32 b_lc = ks * 16u + (((lane >> 3) & 1u) << 3);
#pragma unroll
            for (i32 mr = 0; mr < 4; ++mr) {
                u32 bf0, bf1;
                ldsm_x2(bf0, bf1, &s_b[wrw * 32u + (u32)mr * 8u + b_lr][b_lc]);
                mma16816_f32(acc[mr], af, bf0, bf1);
            }
        }
        __syncthreads();
    }

    u32 g = lane >> 2;
    u32 c2 = (lane & 3u) << 1;
    float* sk_out = part_out + (u64)sk * (u64)m_rows * (u64)n_rows;
#pragma unroll
    for (i32 h = 0; h < 2; ++h) {
        u32 tk = tok0 + wtk * 16u + g + (u32)h * 8u;
        if (tk < m_rows) {
#pragma unroll
            for (i32 mr = 0; mr < 4; ++mr) {
                u32 gr = row0 + wrw * 32u + (u32)mr * 8u + c2;
                if (gr < n_rows) {
                    sk_out[(u64)tk * (u64)n_rows + (u64)gr] = acc[mr][2 * h];
                }
                if (gr + 1u < n_rows) {
                    sk_out[(u64)tk * (u64)n_rows + (u64)(gr + 1u)] = acc[mr][2 * h + 1];
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 4) void qwen4_hc_fp8_down_splitk_reduce(
    const float* __restrict__ part_in,
    const u16* __restrict__ w_scales,
    float* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 mode_silu_div4,
    float inv_hc,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 idx = blockIdx.x * 256u + threadIdx.x;
    u32 total = m_rows * n_rows;
    if (idx < total) {
        u32 col = (n_rows == 64u) ? (idx & 63u) : (idx % n_rows);
        u64 stride = (u64)total;
        float sum = part_in[idx]
            + part_in[stride + idx]
            + part_in[2ull * stride + idx]
            + part_in[3ull * stride + idx]
            + part_in[4ull * stride + idx]
            + part_in[5ull * stride + idx]
            + part_in[6ull * stride + idx]
            + part_in[7ull * stride + idx];
        float v = sum * bf16_to_f32(w_scales[col]);
        if (mode_silu_div4 == 1u) v = silu_f(v * inv_hc);
        else if (mode_silu_div4 == 2u) v = sigmoid_f(v);
        out[idx] = v;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(64, 6) void qwen4_hc_fp8_down_gemm_bn16(
    const void* __restrict__ x_in,
    u32 x_is_f16,
    const u8* __restrict__ w_codes,
    const u16* __restrict__ w_scales,
    float* __restrict__ out,
    u32 m_rows,
    u32 n_rows,
    u32 k_cols,
    u32 mode_silu_div4,
    float inv_hc,
    u32 pdl
) {
    __shared__ __align__(16) u16 s_a[32][72];
    __shared__ __align__(16) u16 s_b[16][72];
    __shared__ float s_wsc[16];

    pdl_wait(pdl);
    u32 tok0 = blockIdx.y * 32u;
    u32 row0 = blockIdx.x * 16u;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;

    if (tid < 16u) {
        s_wsc[tid] = (row0 + tid < n_rows) ? bf16_to_f32(w_scales[row0 + tid]) : 0.0f;
    }

    float acc[2][4];
#pragma unroll
    for (i32 mr = 0; mr < 2; ++mr) {
        acc[mr][0] = 0.0f;
        acc[mr][1] = 0.0f;
        acc[mr][2] = 0.0f;
        acc[mr][3] = 0.0f;
    }

    u32 a_lr = (lane & 7u) + (((lane >> 3) & 1u) << 3);
    u32 b_lr = lane & 7u;

#pragma unroll 1
    for (u32 k0 = 0u; k0 < k_cols; k0 += 64u) {
        for (u32 idx = tid; idx < 512u; idx += 64u) {
            u32 r = idx >> 4;
            u32 c4 = (idx & 15u) << 2;
            if (tok0 + r < m_rows) {
                if (x_is_f16) {
                    *(uint2*)(&s_a[r][c4]) = *(const uint2*)(((const u16*)x_in) + (u64)(tok0 + r) * (u64)k_cols + (u64)(k0 + c4));
                } else {
                    float4 xv = *(const float4*)(((const float*)x_in) + (u64)(tok0 + r) * (u64)k_cols + (u64)(k0 + c4));
                    *(u32*)(&s_a[r][c4]) = f32x2_to_f16x2(xv.x, xv.y);
                    *(u32*)(&s_a[r][c4 + 2u]) = f32x2_to_f16x2(xv.z, xv.w);
                }
            } else {
                *(uint2*)(&s_a[r][c4]) = make_uint2(0u, 0u);
            }
        }
        for (u32 idx = tid; idx < 256u; idx += 64u) {
            u32 r = idx >> 4;
            u32 c4 = (idx & 15u) << 2;
            if (row0 + r < n_rows) {
                u32 w4 = *(const u32*)(w_codes + (u64)(row0 + r) * (u64)k_cols + (u64)(k0 + c4));
                *(u32*)(&s_b[r][c4]) = e4m3x2_to_f16x2((u16)(w4 & 0xffffu));
                *(u32*)(&s_b[r][c4 + 2u]) = e4m3x2_to_f16x2((u16)(w4 >> 16));
            } else {
                *(uint2*)(&s_b[r][c4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            u32 af[4];
            u32 a_lc = ks * 16u + ((lane >> 4) << 3);
            ldsm_x4(af[0], af[1], af[2], af[3], &s_a[warp * 16u + a_lr][a_lc]);
            u32 b_lc = ks * 16u + (((lane >> 3) & 1u) << 3);
#pragma unroll
            for (i32 mr = 0; mr < 2; ++mr) {
                u32 bf0, bf1;
                ldsm_x2(bf0, bf1, &s_b[(u32)mr * 8u + b_lr][b_lc]);
                mma16816_f32(acc[mr], af, bf0, bf1);
            }
        }
        __syncthreads();
    }

    u32 g = lane >> 2;
    u32 c2 = (lane & 3u) << 1;
#pragma unroll
    for (i32 h = 0; h < 2; ++h) {
        u32 tk = tok0 + warp * 16u + g + (u32)h * 8u;
        if (tk < m_rows) {
#pragma unroll
            for (i32 mr = 0; mr < 2; ++mr) {
                u32 lr = (u32)mr * 8u + c2;
                u32 gr = row0 + lr;
                if (gr < n_rows) {
                    float v0 = acc[mr][2 * h] * s_wsc[lr];
                    if (mode_silu_div4 == 1u) v0 = silu_f(v0 * inv_hc);
                    else if (mode_silu_div4 == 2u) v0 = sigmoid_f(v0);
                    out[(u64)tk * (u64)n_rows + (u64)gr] = v0;
                }
                if (gr + 1u < n_rows) {
                    float v1 = acc[mr][2 * h + 1] * s_wsc[lr + 1u];
                    if (mode_silu_div4 == 1u) v1 = silu_f(v1 * inv_hc);
                    else if (mode_silu_div4 == 2u) v1 = sigmoid_f(v1);
                    out[(u64)tk * (u64)n_rows + (u64)(gr + 1u)] = v1;
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 4) void qwen4_hc_fp8_up_fused_prefill(
    const float* __restrict__ lo_in,
    const u16* __restrict__ xn_f16,
    const u8* __restrict__ up_codes,
    const u16* __restrict__ up_scales,
    float* __restrict__ mixed_out,
    u32 m_rows,
    u32 hidden_size,
    u32 hc_lr,
    u32 hc_count,
    float inv_hc,
    u32 pdl
) {
    __shared__ __align__(16) u8 raw_up_smem[18432];
    __shared__ float s_wsc[64];
    u16 (*s_a)[72] = (u16 (*)[72])raw_up_smem;
    u16 (*s_b)[72] = (u16 (*)[72])(raw_up_smem + 9216);
    float (*s_out)[68] = (float (*)[68])raw_up_smem;

    pdl_wait(pdl);
    u32 tok0 = blockIdx.y * 64u;
    u32 d0 = blockIdx.x * 64u;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wtk = warp >> 1;
    u32 wrw = warp & 1u;
    u32 g = lane >> 2;
    u32 q = lane & 3u;
    u32 c2 = 2u * q;

    float mix_acc[2][4][4];
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 mr = 0; mr < 4; ++mr) {
            mix_acc[mt][mr][0] = 0.0f;
            mix_acc[mt][mr][1] = 0.0f;
            mix_acc[mt][mr][2] = 0.0f;
            mix_acc[mt][mr][3] = 0.0f;
        }
    }

    bool preload_a = (hc_lr <= 64u);
    if (preload_a) {
#pragma unroll
        for (u32 u = 0u; u < 8u; ++u) {
            u32 idx = tid + u * 128u;
            u32 r = idx >> 4;
            u32 c4 = (idx & 15u) << 2;
            if (tok0 + r < m_rows && c4 + 3u < hc_lr) {
                float4 xv = __ldg((const float4*)(lo_in + (u64)(tok0 + r) * (u64)hc_lr + (u64)c4));
                *(u32*)(&s_a[r][c4]) = f32x2_to_f16x2(xv.x, xv.y);
                *(u32*)(&s_a[r][c4 + 2u]) = f32x2_to_f16x2(xv.z, xv.w);
            } else {
                *(uint2*)(&s_a[r][c4]) = make_uint2(0u, 0u);
            }
        }
    }

    bool fast_x = ((hidden_size & 3u) == 0u) && (d0 + 64u <= hidden_size);
    for (u32 c = 0u; c < hc_count; ++c) {
        u32 row0 = c * hidden_size + d0;
        if (tid < 64u) {
            s_wsc[tid] = (d0 + tid < hidden_size) ? bf16_to_f32(up_scales[row0 + tid]) : 0.0f;
        }

        float acc[2][4][4];
#pragma unroll
        for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (i32 mr = 0; mr < 4; ++mr) {
                acc[mt][mr][0] = 0.0f;
                acc[mt][mr][1] = 0.0f;
                acc[mt][mr][2] = 0.0f;
                acc[mt][mr][3] = 0.0f;
            }
        }

        for (u32 k0 = 0u; k0 < hc_lr; k0 += 64u) {
            if (!preload_a) {
#pragma unroll
                for (u32 u = 0u; u < 8u; ++u) {
                    u32 idx = tid + u * 128u;
                    u32 r = idx >> 4;
                    u32 c4 = (idx & 15u) << 2;
                    if (tok0 + r < m_rows && k0 + c4 + 3u < hc_lr) {
                        float4 xv = __ldg((const float4*)(lo_in + (u64)(tok0 + r) * (u64)hc_lr + (u64)(k0 + c4)));
                        *(u32*)(&s_a[r][c4]) = f32x2_to_f16x2(xv.x, xv.y);
                        *(u32*)(&s_a[r][c4 + 2u]) = f32x2_to_f16x2(xv.z, xv.w);
                    } else {
                        *(uint2*)(&s_a[r][c4]) = make_uint2(0u, 0u);
                    }
                }
            }
            u32 wb_buf[8];
#pragma unroll
            for (u32 u = 0u; u < 8u; ++u) {
                u32 idx = tid + u * 128u;
                u32 r = idx >> 4;
                u32 c4 = (idx & 15u) << 2;
                wb_buf[u] = (d0 + r < hidden_size && k0 + c4 + 3u < hc_lr)
                    ? __ldg((const u32*)(up_codes + (u64)(row0 + r) * (u64)hc_lr + (u64)(k0 + c4)))
                    : 0u;
            }
#pragma unroll
            for (u32 u = 0u; u < 8u; ++u) {
                u32 idx = tid + u * 128u;
                u32 r = idx >> 4;
                u32 c4 = (idx & 15u) << 2;
                u32 w4 = wb_buf[u];
                *(u32*)(&s_b[r][c4]) = e4m3x2_to_f16x2((u16)(w4 & 0xffffu));
                *(u32*)(&s_b[r][c4 + 2u]) = e4m3x2_to_f16x2((u16)(w4 >> 16));
            }
            __syncthreads();

#pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                u32 af[2][4];
                u32 bf[4][2];
                u32 a_lr = (lane & 7u) + (((lane >> 3) & 1u) << 3);
                u32 a_lc = ks * 16u + ((lane >> 4) << 3);
#pragma unroll
                for (i32 mt = 0; mt < 2; ++mt) {
                    ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &s_a[wtk * 32u + (u32)mt * 16u + a_lr][a_lc]);
                }
                u32 b_lr = lane & 7u;
                u32 b_lc = ks * 16u + (((lane >> 3) & 1u) << 3);
#pragma unroll
                for (i32 mr = 0; mr < 4; ++mr) {
                    ldsm_x2(bf[mr][0], bf[mr][1], &s_b[wrw * 32u + (u32)mr * 8u + b_lr][b_lc]);
                }
#pragma unroll
                for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (i32 mr = 0; mr < 4; ++mr) {
                        mma16816_f32(acc[mt][mr], af[mt], bf[mr][0], bf[mr][1]);
                    }
                }
            }
            __syncthreads();
        }

        if (fast_x) {
            uint2 xb_buf[8];
#pragma unroll
            for (u32 u = 0u; u < 8u; ++u) {
                u32 idx = tid + u * 128u;
                u32 r = idx >> 4;
                u32 c4 = (idx & 15u) << 2;
                xb_buf[u] = (tok0 + r < m_rows)
                    ? __ldg((const uint2*)(xn_f16 + ((u64)(tok0 + r) * (u64)hc_count + (u64)c) * (u64)hidden_size + (u64)(d0 + c4)))
                    : make_uint2(0u, 0u);
            }
#pragma unroll
            for (u32 u = 0u; u < 8u; ++u) {
                u32 idx = tid + u * 128u;
                *(uint2*)(&s_b[idx >> 4][(idx & 15u) << 2]) = xb_buf[u];
            }
        } else {
            for (u32 idx = tid; idx < 1024u; idx += 128u) {
                u32 r = idx >> 4;
                u32 c4 = (idx & 15u) << 2;
                for (u32 j = 0u; j < 4u; ++j) {
                    s_b[r][c4 + j] = (tok0 + r < m_rows && d0 + c4 + j < hidden_size)
                        ? xn_f16[((u64)(tok0 + r) * (u64)hc_count + (u64)c) * (u64)hidden_size + (u64)(d0 + c4 + j)]
                        : 0u;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (i32 h = 0; h < 2; ++h) {
                u32 lr_tok = wtk * 32u + (u32)mt * 16u + g + (u32)h * 8u;
                if (tok0 + lr_tok < m_rows) {
#pragma unroll
                    for (i32 mr = 0; mr < 4; ++mr) {
                        u32 lr = wrw * 32u + (u32)mr * 8u + c2;
                        u32 xp = *(const u32*)(&s_b[lr_tok][lr]);
                        if (d0 + lr < hidden_size) {
                            float g0 = sigmoid_f(acc[mt][mr][2 * h] * s_wsc[lr]);
                            mix_acc[mt][mr][2 * h] = fmaf(f16_to_f32((u16)(xp & 0xffffu)), g0, mix_acc[mt][mr][2 * h]);
                        }
                        if (d0 + lr + 1u < hidden_size) {
                            float g1 = sigmoid_f(acc[mt][mr][2 * h + 1] * s_wsc[lr + 1u]);
                            mix_acc[mt][mr][2 * h + 1] = fmaf(f16_to_f32((u16)(xp >> 16)), g1, mix_acc[mt][mr][2 * h + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 h = 0; h < 2; ++h) {
            u32 lr_tok = wtk * 32u + (u32)mt * 16u + g + (u32)h * 8u;
#pragma unroll
            for (i32 mr = 0; mr < 4; ++mr) {
                u32 lr = wrw * 32u + (u32)mr * 8u + c2;
                *(float2*)(&s_out[lr_tok][lr]) = make_float2(
                    mix_acc[mt][mr][2 * h] * inv_hc,
                    mix_acc[mt][mr][2 * h + 1] * inv_hc
                );
            }
        }
    }
    __syncthreads();

    for (u32 idx = tid; idx < 1024u; idx += 128u) {
        u32 r = idx >> 4;
        u32 c4 = (idx & 15u) << 2;
        if (tok0 + r < m_rows) {
            if (d0 + c4 + 3u < hidden_size && ((hidden_size & 3u) == 0u)) {
                *(float4*)(mixed_out + (u64)(tok0 + r) * (u64)hidden_size + (u64)(d0 + c4)) =
                    *(const float4*)(&s_out[r][c4]);
            } else {
                for (u32 j = 0u; j < 4u; ++j) {
                    if (d0 + c4 + j < hidden_size) {
                        mixed_out[(u64)(tok0 + r) * (u64)hidden_size + (u64)(d0 + c4 + j)] = s_out[r][c4 + j];
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_hc_inject_scale_prefill(
    const float* __restrict__ inj_part,
    float* __restrict__ inject_scale_out,
    u32 total_elems,
    u32 hc_count,
    float inv_hc,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < total_elems) {
        float sum = 0.0f;
        u64 base = (u64)idx * (u64)hc_count;
        for (u32 c = 0u; c < hc_count; ++c) {
            sum += inj_part[base + (u64)c];
        }
        inject_scale_out[idx] = 2.0f * sigmoid_f(sum * inv_hc);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_hc_write_abl(
    const void* __restrict__ block_in,
    u32 in_bf16,
    const void* __restrict__ abl_slot,
    u32 abl_layer,
    u32 abl_site,
    float abl_scale_override,
    const float* __restrict__ inject_scale,
    float* __restrict__ r_streams,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count,
    u32 pdl
) {
    __shared__ float s_wred[8];
    __shared__ float s_dots[64];
    __shared__ float s_proj[64];

    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    if (tok >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;

    if (!in_bf16 && (hidden_size & 3u) == 0u && hidden_size <= 2048u) {
        u32 c0 = tid * 4u;
        u32 c1 = c0 + 1024u;
        float vals[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float* bin = ((const float*)block_in) + (u64)tok * (u64)hidden_size;
        if (c0 < hidden_size) {
            float4 v0 = __ldg((const float4*)(bin + c0));
            vals[0] = v0.x;
            vals[1] = v0.y;
            vals[2] = v0.z;
            vals[3] = v0.w;
        }
        if (c1 < hidden_size) {
            float4 v1 = __ldg((const float4*)(bin + c1));
            vals[4] = v1.x;
            vals[5] = v1.y;
            vals[6] = v1.z;
            vals[7] = v1.w;
        }
        if (abl_slot) {
            apply_abl4_inplace_2048(vals, abl_slot, abl_layer, abl_site, abl_scale_override, s_wred, s_dots, s_proj, 1u);
        }
        u64 hc_dim = (u64)hc_count * (u64)hidden_size;
        float* r_tok = r_streams + (u64)tok * hc_dim;
        for (u32 c = 0u; c < hc_count; ++c) {
            float isc = inject_scale[(u64)tok * (u64)hc_count + (u64)c];
            float* rc = r_tok + (u64)c * (u64)hidden_size;
            if (c0 < hidden_size) {
                float4 r0 = *(const float4*)(rc + c0);
                *(float4*)(rc + c0) = make_float4(
                    fmaf(vals[0], isc, r0.x),
                    fmaf(vals[1], isc, r0.y),
                    fmaf(vals[2], isc, r0.z),
                    fmaf(vals[3], isc, r0.w)
                );
            }
            if (c1 < hidden_size) {
                float4 r1 = *(const float4*)(rc + c1);
                *(float4*)(rc + c1) = make_float4(
                    fmaf(vals[4], isc, r1.x),
                    fmaf(vals[5], isc, r1.y),
                    fmaf(vals[6], isc, r1.z),
                    fmaf(vals[7], isc, r1.w)
                );
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    if (hidden_size <= 2048u) {
        float vals[8];
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 col = tid + j * 256u;
            vals[j] = (col < hidden_size)
                ? ld_act(block_in, (u64)tok * (u64)hidden_size + (u64)col, in_bf16)
                : 0.0f;
        }

        if (abl_slot) {
            apply_abl4_inplace_2048(vals, abl_slot, abl_layer, abl_site, abl_scale_override, s_wred, s_dots, s_proj, 0u);
        }

        u64 hc_dim = (u64)hc_count * (u64)hidden_size;
        float* r_tok = r_streams + (u64)tok * hc_dim;
        for (u32 c = 0u; c < hc_count; ++c) {
            float isc = inject_scale[(u64)tok * (u64)hc_count + (u64)c];
            float* rc = r_tok + (u64)c * (u64)hidden_size;
#pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 col = tid + j * 256u;
                if (col < hidden_size) {
                    rc[col] = fmaf(vals[j], isc, rc[col]);
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 abl_h = 0u;
    u32 rmax = 0u;
    float gscale = 0.0f;
    const float* m_mat = nullptr;
    const float* basis = nullptr;
    u32 rank = resolve_abl4_header(
        abl_slot, abl_layer, abl_site, abl_scale_override, abl_h, rmax, gscale, m_mat, basis
    );
    if (rank > 0u) {
        u32 lane = tid & 31u;
        u32 warp = tid >> 5;
        for (u32 r = 0u; r < rank; ++r) {
            float d = 0.0f;
            for (u32 col = tid; col < hidden_size; col += 256u) {
                if (col < abl_h) {
                    float v = ld_act(block_in, (u64)tok * (u64)hidden_size + (u64)col, in_bf16);
                    d = fmaf(v, basis[(u64)col * (u64)rmax + (u64)r], d);
                }
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0u) s_wred[warp] = d;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
#pragma unroll
                for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
                s_dots[r] = tot;
            }
            __syncthreads();
        }
        if (tid < rank) {
            float acc = 0.0f;
            for (u32 j = 0u; j < rank; ++j) {
                acc = fmaf(m_mat[(u64)tid * (u64)rmax + (u64)j], s_dots[j], acc);
            }
            s_proj[tid] = gscale * acc;
        }
        __syncthreads();
    }

    u64 hc_dim = (u64)hc_count * (u64)hidden_size;
    float* r_tok = r_streams + (u64)tok * hc_dim;
    for (u32 col = tid; col < hidden_size; col += 256u) {
        float v = ld_act(block_in, (u64)tok * (u64)hidden_size + (u64)col, in_bf16);
        if (rank > 0u && col < abl_h) {
            for (u32 r = 0u; r < rank; ++r) {
                v -= s_proj[r] * basis[(u64)col * (u64)rmax + (u64)r];
            }
        }
        for (u32 c = 0u; c < hc_count; ++c) {
            float isc = inject_scale[(u64)tok * (u64)hc_count + (u64)c];
            float* rc = r_tok + (u64)c * (u64)hidden_size;
            rc[col] = fmaf(v, isc, rc[col]);
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ i32 iq4nl_val(u32 nib) {
    u32 idx = nib & 15u;
    u32 grp = idx >> 2;
    u32 w = (grp == 0u) ? 0xbfad9881u
          : (grp == 1u) ? 0xf6eaddcfu
          : (grp == 2u) ? 0x26190d01u
                        : 0x71594535u;
    u32 shift = (idx & 3u) << 3;
    return (i32)((i8)((w >> shift) & 0xffu));
}

extern "C" __global__ __launch_bounds__(256) void qwen4_ple_ngram_gather_iq4nl(
    const u8* __restrict__ ple_table,
    const u32* __restrict__ token_ids,
    i32* __restrict__ prev_tokens,
    const u64* __restrict__ multipliers,
    const u64* __restrict__ head_vocab_sizes,
    const u64* __restrict__ head_offsets,
    float* __restrict__ out_ple_emb,
    u32 token_offset,
    u32 num_tokens,
    u32 ple_head_dim,
    u32 ple_num_heads,
    i32 ple_eos_id,
    u32 advance_prev,
    u32 pdl
) {
    __shared__ u64 s_rows[16];

    pdl_wait(pdl);
    if (advance_prev == 2u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u && prev_tokens) {
            i32 new_p1 = (i32)token_ids[token_offset + num_tokens - 1u];
            i32 new_p0 = (num_tokens >= 2u)
                ? (i32)token_ids[token_offset + num_tokens - 2u]
                : prev_tokens[1];
            prev_tokens[0] = new_p0;
            prev_tokens[1] = new_p1;
        }
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tok_i = blockIdx.x;
    if (tok_i >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;

    if (tid == 0u) {
        i32 cur = (i32)token_ids[token_offset + tok_i];
        i32 p1 = (tok_i >= 1u) ? (i32)token_ids[token_offset + tok_i - 1u] : (prev_tokens ? prev_tokens[1] : -1);
        i32 p2 = (tok_i >= 2u) ? (i32)token_ids[token_offset + tok_i - 2u]
               : (tok_i == 1u) ? (prev_tokens ? prev_tokens[1] : -1)
               : (prev_tokens ? prev_tokens[0] : -1);

        i64 ctx0 = (i64)cur;
        bool cut1 = (p1 < 0) || (p1 == ple_eos_id);
        i64 ctx1 = cut1 ? (i64)ple_eos_id : (i64)p1;
        bool cut2 = cut1 || (p2 < 0) || (p2 == ple_eos_id);
        i64 ctx2 = cut2 ? (i64)ple_eos_id : (i64)p2;

        u64 m0 = multipliers[0];
        u64 m1 = multipliers[1];
        u64 m2 = multipliers[2];
        u64 mix2 = ((u64)ctx0 * m0) ^ ((u64)ctx1 * m1);
        u64 mix3 = mix2 ^ ((u64)ctx2 * m2);

        u32 half_h = ple_num_heads >> 1;
        for (u32 h = 0u; h < ple_num_heads && h < 16u; ++h) {
            u64 mx = (h < half_h) ? mix2 : mix3;
            s_rows[h] = (mx % head_vocab_sizes[h]) + head_offsets[h];
        }
    }
    __syncthreads();

    u32 total_dim = ple_num_heads * ple_head_dim;
    u64 row_bytes = ((u64)ple_head_dim >> 5) * 18ull;

    for (u32 c = tid; c < total_dim; c += 256u) {
        u32 h = c / ple_head_dim;
        u32 d = c - h * ple_head_dim;
        u32 blk = d >> 5;
        u32 in_blk = d & 31u;
        const u8* bp = ple_table + s_rows[h] * row_bytes + (u64)blk * 18ull;
        u16 sc_bits = (u16)bp[0] | ((u16)bp[1] << 8);
        float sc = f16_to_f32(sc_bits);
        u8 qb = bp[2u + (in_blk & 15u)];
        u32 nib = (in_blk < 16u) ? (qb & 15u) : (qb >> 4);
        out_ple_emb[(u64)tok_i * (u64)total_dim + (u64)c] = sc * (float)iq4nl_val(nib);
    }
    __syncthreads();

    if (advance_prev && prev_tokens && tok_i + 1u == num_tokens && tid == 0u) {
        i32 new_p1 = (i32)token_ids[token_offset + num_tokens - 1u];
        i32 new_p0 = (num_tokens >= 2u)
            ? (i32)token_ids[token_offset + num_tokens - 2u]
            : prev_tokens[1];
        prev_tokens[0] = new_p0;
        prev_tokens[1] = new_p1;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_ple_gate_conv_add(
    const float* __restrict__ ple_key_proj,
    const float* __restrict__ ple_val_proj,
    const float* __restrict__ norm_key_w,
    const float* __restrict__ norm_query_w,
    const float* __restrict__ norm_conv_w,
    const u16* __restrict__ conv1d_f16,
    float* __restrict__ ple_hist,
    float* __restrict__ r_streams,
    float* __restrict__ norm_seq_scratch,
    u32 num_tokens,
    u32 hidden_size,
    u32 hc_count,
    float eps,
    u32 pdl
) {
    __shared__ float s_wred[8];
    __shared__ float s_inv_k;
    __shared__ float s_inv_q;
    __shared__ float s_gate;
    __shared__ float s_inv_c;

    pdl_wait(pdl);
    u32 stream_c = blockIdx.x;
    if (stream_c >= hc_count) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u64 hc_dim = (u64)hc_count * (u64)hidden_size;
    float inv_sqrt_d = rsqrtf((float)hidden_size);

    for (u32 tok = 0u; tok < num_tokens; ++tok) {
        u64 base = (u64)tok * hc_dim + (u64)stream_c * (u64)hidden_size;
        u64 w_off = (u64)stream_c * (u64)hidden_size;

        float sq_k = 0.0f;
        float sq_q = 0.0f;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            float kv = ple_key_proj[base + (u64)d];
            float qv = r_streams[base + (u64)d];
            sq_k = fmaf(kv, kv, sq_k);
            sq_q = fmaf(qv, qv, sq_q);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) {
            sq_k += __shfl_xor_sync(0xffffffffu, sq_k, o);
            sq_q += __shfl_xor_sync(0xffffffffu, sq_q, o);
        }
        if (lane == 0u) s_wred[warp] = sq_k;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
            s_inv_k = rsqrtf(tot / (float)hidden_size + eps);
        }
        __syncthreads();
        if (lane == 0u) s_wred[warp] = sq_q;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
            s_inv_q = rsqrtf(tot / (float)hidden_size + eps);
        }
        __syncthreads();

        float ik = s_inv_k;
        float iq = s_inv_q;
        float dot_kq = 0.0f;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            float kn = ple_key_proj[base + (u64)d] * ik * norm_key_w[w_off + (u64)d];
            float qn = r_streams[base + (u64)d] * iq * norm_query_w[w_off + (u64)d];
            dot_kq = fmaf(kn, qn, dot_kq);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) dot_kq += __shfl_xor_sync(0xffffffffu, dot_kq, o);
        if (lane == 0u) s_wred[warp] = dot_kq;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
            float s = tot * inv_sqrt_d;
            float mag = sqrtf(fmaxf(fabsf(s), eps));
            float signed_sqrt = (s < 0.0f) ? -mag : mag;
            s_gate = sigmoid_f(signed_sqrt);
        }
        __syncthreads();

        float g = s_gate;
        float sq_c = 0.0f;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            float gv = ple_val_proj[(u64)tok * (u64)hidden_size + (u64)d] * g;
            sq_c = fmaf(gv, gv, sq_c);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) sq_c += __shfl_xor_sync(0xffffffffu, sq_c, o);
        if (lane == 0u) s_wred[warp] = sq_c;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
            s_inv_c = rsqrtf(tot / (float)hidden_size + eps);
        }
        __syncthreads();

        float ic = s_inv_c;
        for (u32 d = tid; d < hidden_size; d += 256u) {
            u64 ch = w_off + (u64)d;
            float gv = ple_val_proj[(u64)tok * (u64)hidden_size + (u64)d] * g;
            float nv = gv * ic * norm_conv_w[ch];
            norm_seq_scratch[(u64)tok * hc_dim + ch] = nv;

            float* hcol = ple_hist + ch * 9ull;
            float t0 = (tok >= 9u) ? norm_seq_scratch[(u64)(tok - 9u) * hc_dim + ch] : hcol[tok];
            float t1 = (tok >= 6u) ? norm_seq_scratch[(u64)(tok - 6u) * hc_dim + ch] : hcol[tok + 3u];
            float t2 = (tok >= 3u) ? norm_seq_scratch[(u64)(tok - 3u) * hc_dim + ch] : hcol[tok + 6u];
            const u16* cw = conv1d_f16 + ch * 4ull;
            float cv = t0 * f16_to_f32(cw[0])
                     + t1 * f16_to_f32(cw[1])
                     + t2 * f16_to_f32(cw[2])
                     + nv * f16_to_f32(cw[3]);
            r_streams[base + (u64)d] += gv + silu_f(cv);
        }
        __syncthreads();
    }

    u64 w_off = (u64)stream_c * (u64)hidden_size;
    for (u32 d = tid; d < hidden_size; d += 256u) {
        u64 ch = w_off + (u64)d;
        float* hcol = ple_hist + ch * 9ull;
        float nh[9];
#pragma unroll
        for (u32 r = 0u; r < 9u; ++r) {
            u32 virt = num_tokens + r;
            nh[r] = (virt < 9u) ? hcol[virt] : norm_seq_scratch[(u64)(virt - 9u) * hc_dim + ch];
        }
#pragma unroll
        for (u32 r = 0u; r < 9u; ++r) {
            hcol[r] = nh[r];
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128) void qwen4_gdn_conv_l2_prep(
    const float* __restrict__ qkv_in,
    u32 qkv_stride,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    u32 num_tokens,
    u32 conv_channels,
    u32 qk_heads_total,
    float eps,
    u32 pdl
) {
    __shared__ float s_part[4];

    pdl_wait(pdl);
    u32 head_blk = blockIdx.x;
    u32 tx = threadIdx.x;
    u32 ch = head_blk * 128u + tx;
    if (ch >= conv_channels) {
        pdl_launch_dependents(pdl);
        return;
    }

    float* h3 = conv_hist + (u64)ch * 3ull;
    float v0 = h3[0];
    float v1 = h3[1];
    float v2 = h3[2];
    const float* cw = conv_w + (u64)ch * 4ull;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];

    u32 lane = tx & 31u;
    u32 warp = tx >> 5;

    for (u32 t = 0u; t < num_tokens; ++t) {
        float x = qkv_in[(u64)t * (u64)qkv_stride + (u64)ch];
        float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = silu_f(sum);
        if (head_blk < qk_heads_total) {
            float sq = y * y;
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0u) s_part[warp] = sq;
            __syncthreads();
            float ss = s_part[0] + s_part[1] + s_part[2] + s_part[3];
            y *= rsqrtf(ss + eps);
            __syncthreads();
        }
        conv_out[(u64)t * (u64)conv_channels + (u64)ch] = y;
    }

    h3[0] = v0;
    h3[1] = v1;
    h3[2] = v2;
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 8) void qwen4_gdn_conv_l2_parallel(
    const float* __restrict__ qkv_in,
    u32 qkv_stride,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float* __restrict__ conv_out,
    u32 num_tokens,
    u32 conv_channels,
    u32 qk_heads_total,
    float eps,
    u32 pdl
) {
    __shared__ float s_part[4];

    pdl_wait(pdl);
    u32 head_blk = blockIdx.x;
    u32 t0 = blockIdx.y * 32u;
    u32 tx = threadIdx.x;
    u32 ch = head_blk * 128u + tx;
    if (ch >= conv_channels || t0 >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }

    const float* h3 = conv_hist + (u64)ch * 3ull;
    const float* cw = conv_w + (u64)ch * 4ull;
    float cw0 = cw[0], cw1 = cw[1], cw2 = cw[2], cw3 = cw[3];
    float v0 = (t0 >= 3u) ? qkv_in[(u64)(t0 - 3u) * (u64)qkv_stride + (u64)ch] : ((t0 == 0u) ? h3[0] : ((t0 == 1u) ? h3[1] : h3[2]));
    float v1 = (t0 >= 2u) ? qkv_in[(u64)(t0 - 2u) * (u64)qkv_stride + (u64)ch] : ((t0 == 0u) ? h3[1] : h3[2]);
    float v2 = (t0 >= 1u) ? qkv_in[(u64)(t0 - 1u) * (u64)qkv_stride + (u64)ch] : h3[2];
    u32 lane = tx & 31u;
    u32 warp = tx >> 5;
    u32 t_end = (t0 + 32u < num_tokens) ? (t0 + 32u) : num_tokens;

#pragma unroll 1
    for (u32 t = t0; t < t_end; ++t) {
        float x = qkv_in[(u64)t * (u64)qkv_stride + (u64)ch];
        float sum = v0 * cw0 + v1 * cw1 + v2 * cw2 + x * cw3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = silu_f(sum);

        if (head_blk < qk_heads_total) {
            float sq = y * y;
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0u) s_part[warp] = sq;
            __syncthreads();
            float ss = s_part[0] + s_part[1] + s_part[2] + s_part[3];
            y *= rsqrtf(ss + eps);
            __syncthreads();
        }
        conv_out[(u64)t * (u64)conv_channels + (u64)ch] = y;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128) void qwen4_gdn_conv_save_hist(
    const float* __restrict__ qkv_in,
    u32 qkv_stride,
    float* __restrict__ conv_hist,
    u32 num_tokens,
    u32 conv_channels,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 ch = blockIdx.x * 128u + threadIdx.x;
    if (ch < conv_channels && num_tokens >= 3u) {
        float* h3 = conv_hist + (u64)ch * 3ull;
        h3[0] = qkv_in[(u64)(num_tokens - 3u) * (u64)qkv_stride + (u64)ch];
        h3[1] = qkv_in[(u64)(num_tokens - 2u) * (u64)qkv_stride + (u64)ch];
        h3[2] = qkv_in[(u64)(num_tokens - 1u) * (u64)qkv_stride + (u64)ch];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 3) void qwen4_gdn_alpha_beta(
    const void* __restrict__ x,
    u32 x_bf16,
    const u16* __restrict__ w_alpha,
    const u16* __restrict__ w_beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate_out,
    float* __restrict__ beta_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 num_v_heads,
    u32 pdl
) {
    __shared__ __align__(16) float s_x[16][512];
    __shared__ float s_red[2][16];

    pdl_wait(pdl);
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 row_sub = warp >> 1;
    u32 half_warp = warp & 1u;
    u32 lane64 = half_warp * 32u + lane;
    u32 row = blockIdx.x * 2u + row_sub;
    u32 tok0 = blockIdx.y * 16u;
    if (tok0 >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 m_act = (num_tokens - tok0 > 16u) ? 16u : (num_tokens - tok0);

    float acc[16];
#pragma unroll
    for (u32 m = 0u; m < 16u; ++m) {
        acc[m] = 0.0f;
    }

    for (u32 col0 = 0u; col0 < hidden_size; col0 += 512u) {
        u32 chunk_cols = (hidden_size - col0 > 512u) ? 512u : (hidden_size - col0);
        for (u32 m = 0u; m < m_act; ++m) {
            u64 rbase = (u64)(tok0 + m) * (u64)hidden_size + (u64)col0;
            for (u32 c = tid; c < chunk_cols; c += 128u) {
                s_x[m][c] = ld_act(x, rbase + (u64)c, x_bf16);
            }
        }
        __syncthreads();

        if (row < 2u * num_v_heads) {
            bool is_beta = (row >= num_v_heads);
            u32 hv = is_beta ? (row - num_v_heads) : row;
            const uint4* w4 = (const uint4*)((is_beta ? w_beta : w_alpha) + (u64)hv * (u64)hidden_size + (u64)col0);
            u32 n8 = chunk_cols >> 3;
            for (u32 j = lane64; j < n8; j += 64u) {
                uint4 wv = __ldg(w4 + j);
                u32 c0 = j << 3;
                float b0 = bf16_to_f32((u16)(wv.x & 0xffffu));
                float b1 = bf16_to_f32((u16)(wv.x >> 16));
                float b2 = bf16_to_f32((u16)(wv.y & 0xffffu));
                float b3 = bf16_to_f32((u16)(wv.y >> 16));
                float b4 = bf16_to_f32((u16)(wv.z & 0xffffu));
                float b5 = bf16_to_f32((u16)(wv.z >> 16));
                float b6 = bf16_to_f32((u16)(wv.w & 0xffffu));
                float b7 = bf16_to_f32((u16)(wv.w >> 16));
#pragma unroll
                for (u32 m = 0u; m < 16u; ++m) {
                    if (m < m_act) {
                        float4 x0 = *(const float4*)(&s_x[m][c0]);
                        float4 x1 = *(const float4*)(&s_x[m][c0 + 4u]);
                        float v = acc[m];
                        v = fmaf(b0, x0.x, v);
                        v = fmaf(b1, x0.y, v);
                        v = fmaf(b2, x0.z, v);
                        v = fmaf(b3, x0.w, v);
                        v = fmaf(b4, x1.x, v);
                        v = fmaf(b5, x1.y, v);
                        v = fmaf(b6, x1.z, v);
                        v = fmaf(b7, x1.w, v);
                        acc[m] = v;
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (u32 m = 0u; m < 16u; ++m) {
        float v = acc[m];
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[m] = v;
        if (half_warp == 1u && lane == 0u) {
            s_red[row_sub][m] = v;
        }
    }
    __syncthreads();

    if (row < 2u * num_v_heads && half_warp == 0u && lane == 0u) {
        bool is_beta = (row >= num_v_heads);
        u32 hv = is_beta ? (row - num_v_heads) : row;
        float dtb = is_beta ? 0.0f : dt_bias[hv];
        float sa = is_beta ? 0.0f : ssm_a[hv];
#pragma unroll
        for (u32 m = 0u; m < 16u; ++m) {
            if (m < m_act) {
                float tot = acc[m] + s_red[row_sub][m];
                u64 out_idx = (u64)(tok0 + m) * (u64)num_v_heads + (u64)hv;
                if (is_beta) {
                    beta_out[out_idx] = sigmoid_f(tot);
                } else {
                    gate_out[out_idx] = expf(softplus_f(tot + dtb) * sa);
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 2) void qwen4_gdn_alpha_beta_prefill(
    const void* __restrict__ x,
    u32 x_bf16,
    const u16* __restrict__ w_alpha,
    const u16* __restrict__ w_beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate_out,
    float* __restrict__ beta_out,
    u32 num_tokens,
    u32 hidden_size,
    u32 num_v_heads,
    u32 pdl
) {
    __shared__ __align__(16) u16 s_a[64][72];
    __shared__ __align__(16) u16 s_alo[64][72];
    __shared__ __align__(16) u16 s_b[64][72];

    pdl_wait(pdl);
    u32 tok0 = blockIdx.y * 64u;
    u32 row0 = blockIdx.x * 64u;
    u32 n_rows = 2u * num_v_heads;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 wtk = warp >> 1;
    u32 wrw = warp & 1u;

    float acc[2][4][4];
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 mr = 0; mr < 4; ++mr) {
            acc[mt][mr][0] = 0.0f;
            acc[mt][mr][1] = 0.0f;
            acc[mt][mr][2] = 0.0f;
            acc[mt][mr][3] = 0.0f;
        }
    }

    for (u32 k0 = 0u; k0 < hidden_size; k0 += 64u) {
        for (u32 idx = tid; idx < 1024u; idx += 128u) {
            u32 r = idx >> 4;
            u32 c4 = (idx & 15u) << 2;
            if (tok0 + r < num_tokens) {
                if (x_bf16) {
                    *(uint2*)(&s_a[r][c4]) = *(const uint2*)(((const u16*)x) + (u64)(tok0 + r) * (u64)hidden_size + (u64)(k0 + c4));
                } else {
                    float4 xv = *(const float4*)(((const float*)x) + (u64)(tok0 + r) * (u64)hidden_size + (u64)(k0 + c4));
                    u32 h0, l0, h1, l1;
                    split_f32x2_to_bf16x2_pair(xv.x, xv.y, h0, l0);
                    split_f32x2_to_bf16x2_pair(xv.z, xv.w, h1, l1);
                    *(uint2*)(&s_a[r][c4]) = make_uint2(h0, h1);
                    *(uint2*)(&s_alo[r][c4]) = make_uint2(l0, l1);
                }
            } else {
                *(uint2*)(&s_a[r][c4]) = make_uint2(0u, 0u);
                if (!x_bf16) {
                    *(uint2*)(&s_alo[r][c4]) = make_uint2(0u, 0u);
                }
            }
            u32 gr = row0 + r;
            if (gr < num_v_heads) {
                *(uint2*)(&s_b[r][c4]) = *(const uint2*)(w_alpha + (u64)gr * (u64)hidden_size + (u64)(k0 + c4));
            } else if (gr < n_rows) {
                *(uint2*)(&s_b[r][c4]) = *(const uint2*)(w_beta + (u64)(gr - num_v_heads) * (u64)hidden_size + (u64)(k0 + c4));
            } else {
                *(uint2*)(&s_b[r][c4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            u32 af[2][4];
            u32 bf[4][2];
            u32 a_lr = (lane & 7u) + (((lane >> 3) & 1u) << 3);
            u32 a_lc = ks * 16u + ((lane >> 4) << 3);
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
                ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &s_a[wtk * 32u + (u32)mt * 16u + a_lr][a_lc]);
            }
            u32 b_lr = lane & 7u;
            u32 b_lc = ks * 16u + (((lane >> 3) & 1u) << 3);
#pragma unroll
            for (i32 mr = 0; mr < 4; ++mr) {
                ldsm_x2(bf[mr][0], bf[mr][1], &s_b[wrw * 32u + (u32)mr * 8u + b_lr][b_lc]);
            }
#pragma unroll
            for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (i32 mr = 0; mr < 4; ++mr) {
                    mma16816_bf16(acc[mt][mr], af[mt], bf[mr][0], bf[mr][1]);
                }
            }
            if (!x_bf16) {
#pragma unroll
                for (i32 mt = 0; mt < 2; ++mt) {
                    ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], &s_alo[wtk * 32u + (u32)mt * 16u + a_lr][a_lc]);
#pragma unroll
                    for (i32 mr = 0; mr < 4; ++mr) {
                        mma16816_bf16(acc[mt][mr], af[mt], bf[mr][0], bf[mr][1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    u32 g = lane >> 2;
    u32 c2 = (lane & 3u) << 1;
#pragma unroll
    for (i32 mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (i32 h = 0; h < 2; ++h) {
            u32 tk = tok0 + wtk * 32u + (u32)mt * 16u + g + (u32)h * 8u;
            if (tk < num_tokens) {
#pragma unroll
                for (i32 mr = 0; mr < 4; ++mr) {
                    u32 gr0 = row0 + wrw * 32u + (u32)mr * 8u + c2;
                    for (u32 s = 0u; s < 2u; ++s) {
                        u32 gr = gr0 + s;
                        float val = acc[mt][mr][2 * h + (i32)s];
                        if (gr < num_v_heads) {
                            gate_out[(u64)tk * (u64)num_v_heads + (u64)gr] =
                                expf(softplus_f(val + dt_bias[gr]) * ssm_a[gr]);
                        } else if (gr < n_rows) {
                            u32 hv = gr - num_v_heads;
                            beta_out[(u64)tk * (u64)num_v_heads + (u64)hv] = sigmoid_f(val);
                        }
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(64, 6) void qwen4_gdn_scan_prefill(
    const float* __restrict__ conv_qkv,
    const float* __restrict__ gate_in,
    const float* __restrict__ beta_in,
    float* __restrict__ s_state,
    float* __restrict__ y_out,
    u32 num_tokens,
    u32 num_k_heads,
    u32 num_v_heads,
    u32 pdl
) {
    __shared__ __align__(16) float s_q[16][128];
    __shared__ __align__(16) float s_k[16][128];
    __shared__ float s_v[16][4];
    __shared__ float s_g[16];
    __shared__ float s_b[16];

    pdl_wait(pdl);
    u32 hv = blockIdx.x;
    u32 col_blk = blockIdx.y;
    if (hv >= num_v_heads || col_blk >= 32u) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 sub = lane >> 1;
    u32 c_in_w = lane & 1u;
    u32 c_local = warp * 2u + c_in_w;
    u32 col_base = col_blk * 4u;
    u32 col = col_base + c_local;
    u32 r0 = sub * 8u;
    u32 hk = hv % num_k_heads;

    u32 q_dim = num_k_heads * 128u;
    u32 v_dim = num_v_heads * 128u;
    u32 conv_cols = 2u * q_dim + v_dim;

    float* s_head = s_state + (u64)hv * 16384ull;
    float s[8];
#pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        s[i] = s_head[(u64)(r0 + i) * 128ull + (u64)col];
    }

    const float inv_sqrt128 = 0.08838834764831845f;

#pragma unroll 1
    for (u32 t0 = 0u; t0 < num_tokens; t0 += 16u) {
        u32 chunk = (num_tokens - t0 > 16u) ? 16u : (num_tokens - t0);
#pragma unroll
        for (u32 u = 0u; u < 8u; ++u) {
            u32 idx = tid + u * 64u;
            u32 lt = idx >> 5;
            u32 c4 = (idx & 31u) << 2;
            if (lt < chunk) {
                const float* row = conv_qkv + (u64)(t0 + lt) * (u64)conv_cols;
                *(float4*)(&s_q[lt][c4]) = __ldg((const float4*)(row + (u64)hk * 128ull + (u64)c4));
                *(float4*)(&s_k[lt][c4]) = __ldg((const float4*)(row + (u64)q_dim + (u64)hk * 128ull + (u64)c4));
            }
        }
        if (tid < chunk * 4u) {
            u32 lt = tid >> 2;
            u32 lc = tid & 3u;
            s_v[lt][lc] = __ldg(conv_qkv + (u64)(t0 + lt) * (u64)conv_cols + (u64)(2u * q_dim) + (u64)hv * 128ull + (u64)(col_base + lc));
        }
        if (tid < chunk) {
            s_g[tid] = __ldg(gate_in + (u64)(t0 + tid) * (u64)num_v_heads + (u64)hv);
            s_b[tid] = __ldg(beta_in + (u64)(t0 + tid) * (u64)num_v_heads + (u64)hv);
        }
        __syncthreads();

#pragma unroll 1
        for (u32 lt = 0u; lt < chunk; ++lt) {
            float4 k0 = *(const float4*)(&s_k[lt][r0]);
            float4 k1 = *(const float4*)(&s_k[lt][r0 + 4u]);
            float kv0 = fmaf(s[0], k0.x, s[4] * k1.x);
            float kv1 = fmaf(s[1], k0.y, s[5] * k1.y);
            float kv2 = fmaf(s[2], k0.z, s[6] * k1.z);
            float kv3 = fmaf(s[3], k0.w, s[7] * k1.w);
            float kv = (kv0 + kv1) + (kv2 + kv3);
            kv += __shfl_xor_sync(0xffffffffu, kv, 16);
            kv += __shfl_xor_sync(0xffffffffu, kv, 8);
            kv += __shfl_xor_sync(0xffffffffu, kv, 4);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);

            float g = s_g[lt];
            float d = (s_v[lt][c_local] - g * kv) * s_b[lt];

            s[0] = fmaf(g, s[0], k0.x * d);
            s[1] = fmaf(g, s[1], k0.y * d);
            s[2] = fmaf(g, s[2], k0.z * d);
            s[3] = fmaf(g, s[3], k0.w * d);
            s[4] = fmaf(g, s[4], k1.x * d);
            s[5] = fmaf(g, s[5], k1.y * d);
            s[6] = fmaf(g, s[6], k1.z * d);
            s[7] = fmaf(g, s[7], k1.w * d);

            if (y_out) {
                float4 q0 = *(const float4*)(&s_q[lt][r0]);
                float4 q1 = *(const float4*)(&s_q[lt][r0 + 4u]);
                float o0 = fmaf(s[0], q0.x, s[4] * q1.x);
                float o1 = fmaf(s[1], q0.y, s[5] * q1.y);
                float o2 = fmaf(s[2], q0.z, s[6] * q1.z);
                float o3 = fmaf(s[3], q0.w, s[7] * q1.w);
                float o = (o0 + o1) + (o2 + o3);
                o += __shfl_xor_sync(0xffffffffu, o, 16);
                o += __shfl_xor_sync(0xffffffffu, o, 8);
                o += __shfl_xor_sync(0xffffffffu, o, 4);
                o += __shfl_xor_sync(0xffffffffu, o, 2);
                if (sub == 0u) {
                    y_out[(u64)(t0 + lt) * (u64)v_dim + (u64)hv * 128ull + (u64)col] = o * inv_sqrt128;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        s_head[(u64)(r0 + i) * 128ull + (u64)col] = s[i];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(64, 8) void qwen4_gdn_scan_col8(
    const float* __restrict__ conv_qkv,
    const float* __restrict__ gate_in,
    const float* __restrict__ beta_in,
    float* __restrict__ s_state,
    float* __restrict__ y_out,
    u32 num_tokens,
    u32 num_k_heads,
    u32 num_v_heads,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 hv = blockIdx.x;
    u32 col_blk = blockIdx.y;
    if (hv >= num_v_heads || col_blk >= 8u) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 sub = lane >> 3;
    u32 c_in_w = lane & 7u;
    u32 col = col_blk * 16u + warp * 8u + c_in_w;
    u32 r0 = sub * 32u;
    u32 hk = hv % num_k_heads;

    u32 q_dim = num_k_heads * 128u;
    u32 v_dim = num_v_heads * 128u;
    u32 conv_cols = 2u * q_dim + v_dim;

    float* s_head = s_state + (u64)hv * 16384ull;
    float s[32];
#pragma unroll
    for (u32 i = 0u; i < 32u; ++i) {
        s[i] = s_head[(u64)(r0 + i) * 128ull + (u64)col];
    }

    const float inv_sqrt128 = 0.08838834764831845f;

#pragma unroll 1
    for (u32 t = 0u; t < num_tokens; ++t) {
        const float* row = conv_qkv + (u64)t * (u64)conv_cols;
        const float4* qp4 = (const float4*)(row + (u64)hk * 128ull + (u64)r0);
        const float4* kp4 = (const float4*)(row + (u64)q_dim + (u64)hk * 128ull + (u64)r0);
        float rk[32];
        float kv = 0.0f;
#pragma unroll
        for (u32 g4 = 0u; g4 < 8u; ++g4) {
            float4 k4 = __ldg(kp4 + g4);
            u32 b = g4 * 4u;
            rk[b + 0u] = k4.x;
            rk[b + 1u] = k4.y;
            rk[b + 2u] = k4.z;
            rk[b + 3u] = k4.w;
            kv = fmaf(s[b + 0u], k4.x, kv);
            kv = fmaf(s[b + 1u], k4.y, kv);
            kv = fmaf(s[b + 2u], k4.z, kv);
            kv = fmaf(s[b + 3u], k4.w, kv);
        }
        kv += __shfl_xor_sync(0xffffffffu, kv, 16);
        kv += __shfl_xor_sync(0xffffffffu, kv, 8);

        float g = __ldg(gate_in + (u64)t * (u64)num_v_heads + (u64)hv);
        float beta = __ldg(beta_in + (u64)t * (u64)num_v_heads + (u64)hv);
        float vt = __ldg(row + (u64)(2u * q_dim) + (u64)hv * 128ull + (u64)col);
        float d = (vt - g * kv) * beta;

        if (y_out) {
            float o = 0.0f;
#pragma unroll
            for (u32 g4 = 0u; g4 < 8u; ++g4) {
                float4 q4 = __ldg(qp4 + g4);
                u32 b = g4 * 4u;
                s[b + 0u] = fmaf(g, s[b + 0u], rk[b + 0u] * d);
                s[b + 1u] = fmaf(g, s[b + 1u], rk[b + 1u] * d);
                s[b + 2u] = fmaf(g, s[b + 2u], rk[b + 2u] * d);
                s[b + 3u] = fmaf(g, s[b + 3u], rk[b + 3u] * d);
                o = fmaf(s[b + 0u], q4.x, o);
                o = fmaf(s[b + 1u], q4.y, o);
                o = fmaf(s[b + 2u], q4.z, o);
                o = fmaf(s[b + 3u], q4.w, o);
            }
            o += __shfl_xor_sync(0xffffffffu, o, 16);
            o += __shfl_xor_sync(0xffffffffu, o, 8);
            if (sub == 0u) {
                y_out[(u64)t * (u64)v_dim + (u64)hv * 128ull + (u64)col] = o * inv_sqrt128;
            }
        } else {
#pragma unroll
            for (u32 i = 0u; i < 32u; ++i) {
                s[i] = fmaf(g, s[i], rk[i] * d);
            }
        }
    }

#pragma unroll
    for (u32 i = 0u; i < 32u; ++i) {
        s_head[(u64)(r0 + i) * 128ull + (u64)col] = s[i];
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 8) void qwen4_gdn_rms_gate(
    const float* __restrict__ z_in,
    u32 z_offset,
    u32 z_stride,
    const float* __restrict__ ssm_norm_w,
    float* __restrict__ y_inout,
    u32 num_tokens,
    u32 num_v_heads,
    float eps,
    u32 pdl
) {
    __shared__ float wsum[4];

    pdl_wait(pdl);
    u32 hv = blockIdx.x;
    u32 t0 = blockIdx.y * 32u;
    if (hv >= num_v_heads || t0 >= num_tokens) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 col = threadIdx.x;
    u32 lane = col & 31u;
    u32 warp = col >> 5;
    u32 v_dim = num_v_heads * 128u;
    float nw = ssm_norm_w[col];
    u32 t_end = (t0 + 32u < num_tokens) ? (t0 + 32u) : num_tokens;

#pragma unroll 1
    for (u32 t = t0; t < t_end; ++t) {
        u64 y_idx = (u64)t * (u64)v_dim + (u64)hv * 128ull + (u64)col;
        float oc = y_inout[y_idx];
        float sq = oc * oc;
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0u) wsum[warp] = sq;
        __syncthreads();
        float inv = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) * (1.0f / 128.0f) + eps);
        __syncthreads();
        float zz = z_in[(u64)t * (u64)z_stride + (u64)z_offset + (u64)hv * 128ull + (u64)col];
        y_inout[y_idx] = oc * inv * nw * sigmoid_f(zz);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_prep_kv_append(
    const float* __restrict__ qkv_in,
    u32 q_offset,
    u32 k_offset,
    u32 v_offset,
    u32 row_stride,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const u32* __restrict__ positions_dev,
    const i32* __restrict__ mrope_pos3_dev,
    u16* __restrict__ q_rot_bf16,
    u16* __restrict__ q_gate_bf16,
    u8* __restrict__ k_cache,
    u8* __restrict__ v_cache,
    u32 num_tokens,
    u32 num_q_heads,
    u32 num_kv_heads,
    u32 start_pos,
    u64 kv_cell_stride,
    float eps,
    float rope_theta,
    u32 pdl
) {
    __shared__ float s_wred[8];
    __shared__ float s_vec[256];
    __shared__ float s_inv;
    __shared__ float s_amax[4];

    pdl_wait(pdl);
    u32 tok = blockIdx.x;
    u32 h_idx = blockIdx.y;
    if (tok >= num_tokens || h_idx >= num_q_heads + num_kv_heads) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 d = threadIdx.x;
    u32 lane = d & 31u;
    u32 warp = d >> 5;
    bool is_q = (h_idx < num_q_heads);
    u32 head = is_q ? h_idx : (h_idx - num_q_heads);

    const float* row = qkv_in + (u64)tok * (u64)row_stride;
    float x = is_q
        ? row[(u64)q_offset + (u64)head * 512ull + (u64)d]
        : row[(u64)k_offset + (u64)head * 256ull + (u64)d];

    if (is_q) {
        float g = row[(u64)q_offset + (u64)head * 512ull + 256ull + (u64)d];
        q_gate_bf16[((u64)tok * (u64)num_q_heads + (u64)head) * 256ull + (u64)d] = f32_to_bf16(g);
    }

    float sq = x * x;
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0u) s_wred[warp] = sq;
    __syncthreads();
    if (d == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
        s_inv = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();

    float y = x * s_inv * (is_q ? q_norm_w[d] : k_norm_w[d]);
    s_vec[d] = y;
    __syncthreads();

    u32 cell_pos = positions_dev ? positions_dev[tok] : (start_pos + tok);
    if (d < 64u) {
        u32 pair = (d < 32u) ? d : (d - 32u);
        i32 rot_pos;
        if (!mrope_pos3_dev) {
            rot_pos = (i32)cell_pos;
        } else {
            u32 filled = (u32)mrope_pos3_dev[0];
            i32 delta = mrope_pos3_dev[1];
            rot_pos = (cell_pos < filled)
                ? mrope_pos3_dev[4ull + (u64)cell_pos * 3ull + (u64)(pair % 3u)]
                : ((i32)cell_pos + delta);
        }
        float freq = q4_powf_pos(rope_theta, -2.0f * (float)pair * (1.0f / 64.0f));
        float sn, cs;
        q4_sincos_f64((double)rot_pos * (double)freq, sn, cs);
        y = (d < 32u) ? (y * cs - s_vec[d + 32u] * sn) : (y * cs + s_vec[d - 32u] * sn);
    }

    if (is_q) {
        q_rot_bf16[((u64)tok * (u64)num_q_heads + (u64)head) * 256ull + (u64)d] = f32_to_bf16(y);
        pdl_launch_dependents(pdl);
        return;
    }

    u32 grp64 = d >> 6;
    u32 in_g = d & 63u;
    float mx = fabsf(y);
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0u) s_wred[warp] = mx;
    __syncthreads();
    if (d < 4u) {
        s_amax[d] = fmaxf(s_wred[2u * d], s_wred[2u * d + 1u]);
    }
    __syncthreads();

    float k_amax = s_amax[grp64];
    float k_sc = (k_amax > 0.0f) ? (k_amax / 127.0f) : 0.0f;
    u16 k_sc16 = f32_to_f16(k_sc);
    float k_sc_rt = f16_to_f32(k_sc16);
    float k_inv = (k_sc_rt > 0.0f) ? (1.0f / k_sc_rt) : 0.0f;
    i8 k_q = (i8)f32_to_s8_rni(y * k_inv);

    u8* kc = k_cache + (u64)cell_pos * kv_cell_stride;
    ((i8*)kc)[(u64)head * 256ull + (u64)d] = k_q;
    if (in_g == 0u) {
        u16* ks_ptr = (u16*)(kc + (u64)(num_kv_heads * 256u));
        ks_ptr[head * 4u + grp64] = k_sc16;
    }
    __syncthreads();

    float vv = row[(u64)v_offset + (u64)head * 256ull + (u64)d];
    float vmx = fabsf(vv);
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) vmx = fmaxf(vmx, __shfl_xor_sync(0xffffffffu, vmx, o));
    if (lane == 0u) s_wred[warp] = vmx;
    __syncthreads();
    if (d < 4u) {
        s_amax[d] = fmaxf(s_wred[2u * d], s_wred[2u * d + 1u]);
    }
    __syncthreads();

    float v_amax = s_amax[grp64];
    float v_sc = (v_amax > 0.0f) ? (v_amax / 127.0f) : 0.0f;
    u16 v_sc16 = f32_to_f16(v_sc);
    float v_sc_rt = f16_to_f32(v_sc16);
    float v_inv = (v_sc_rt > 0.0f) ? (1.0f / v_sc_rt) : 0.0f;
    i8 v_q = (i8)f32_to_s8_rni(vv * v_inv);

    u8* vc = v_cache + (u64)cell_pos * kv_cell_stride;
    ((i8*)vc)[(u64)head * 256ull + (u64)d] = v_q;
    if (in_g == 0u) {
        u16* vs_ptr = (u16*)(vc + (u64)(num_kv_heads * 256u));
        vs_ptr[head * 4u + grp64] = v_sc16;
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128) void qwen4_qsa_indexer_prep_and_pool4(
    const float* __restrict__ qkv_in,
    u32 idx_q_offset,
    u32 idx_k_offset,
    u32 row_stride,
    const float* __restrict__ idx_q_norm_w,
    const float* __restrict__ idx_k_norm_w,
    const u32* __restrict__ positions_dev,
    const i32* __restrict__ mrope_pos3_dev,
    float* __restrict__ idx_tail_raw,
    float* __restrict__ idx_pooled_k,
    float* __restrict__ idx_q_rot_out,
    u32 num_tokens,
    u32 idx_heads,
    u32 start_pos,
    float eps,
    float rope_theta,
    u32 pdl
) {
    __shared__ float s_wred[4];
    __shared__ float s_vec[128];
    __shared__ float s_inv;

    pdl_wait(pdl);
    u32 d = threadIdx.x;
    u32 lane = d & 31u;
    u32 warp = d >> 5;
    u32 job = blockIdx.x;

    if (job < num_tokens * idx_heads) {
        u32 tok = job / idx_heads;
        u32 h = job - tok * idx_heads;
        float x = qkv_in[(u64)tok * (u64)row_stride + (u64)idx_q_offset + (u64)h * 128ull + (u64)d];
        float sq = x * x;
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0u) s_wred[warp] = sq;
        __syncthreads();
        if (d == 0u) {
            float ss = s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3];
            s_inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        float y = x * s_inv * idx_q_norm_w[d];
        s_vec[d] = y;
        __syncthreads();

        u32 cell_pos = positions_dev ? positions_dev[tok] : (start_pos + tok);
        if (d < 64u) {
            u32 pair = (d < 32u) ? d : (d - 32u);
            i32 rot_pos;
            if (!mrope_pos3_dev) {
                rot_pos = (i32)cell_pos;
            } else {
                u32 filled = (u32)mrope_pos3_dev[0];
                i32 delta = mrope_pos3_dev[1];
                rot_pos = (cell_pos < filled)
                    ? mrope_pos3_dev[4ull + (u64)cell_pos * 3ull + (u64)(pair % 3u)]
                    : ((i32)cell_pos + delta);
            }
            float freq = q4_powf_pos(rope_theta, -2.0f * (float)pair * (1.0f / 64.0f));
            float sn, cs;
            q4_sincos_f64((double)rot_pos * (double)freq, sn, cs);
            y = (d < 32u) ? (y * cs - s_vec[d + 32u] * sn) : (y * cs + s_vec[d - 32u] * sn);
        }
        idx_q_rot_out[((u64)tok * (u64)idx_heads + (u64)h) * 128ull + (u64)d] = y;
        pdl_launch_dependents(pdl);
        return;
    }

    if (job == num_tokens * idx_heads) {
        for (u32 tok = 0u; tok < num_tokens; ++tok) {
            u32 pos = positions_dev ? positions_dev[tok] : (start_pos + tok);
            float raw_k = qkv_in[(u64)tok * (u64)row_stride + (u64)idx_k_offset + (u64)d];
            u32 slot = pos & 3u;
            if (slot < 3u) {
                idx_tail_raw[(u64)slot * 128ull + (u64)d] = raw_k;
            } else {
                u32 blk = pos >> 2;
                float mean_k = 0.25f * (
                    idx_tail_raw[0ull * 128ull + (u64)d]
                    + idx_tail_raw[1ull * 128ull + (u64)d]
                    + idx_tail_raw[2ull * 128ull + (u64)d]
                    + raw_k
                );
                float sq = mean_k * mean_k;
#pragma unroll
                for (i32 o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                if (lane == 0u) s_wred[warp] = sq;
                __syncthreads();
                if (d == 0u) {
                    float ss = s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3];
                    s_inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
                }
                __syncthreads();
                float y = mean_k * s_inv * idx_k_norm_w[d];
                s_vec[d] = y;
                __syncthreads();

                u32 blk_pos0 = blk << 2;
                if (d < 64u) {
                    u32 pair = (d < 32u) ? d : (d - 32u);
                    i32 rot_pos;
                    if (!mrope_pos3_dev) {
                        rot_pos = (i32)blk_pos0;
                    } else {
                        u32 filled = (u32)mrope_pos3_dev[0];
                        i32 delta = mrope_pos3_dev[1];
                        rot_pos = (blk_pos0 < filled)
                            ? mrope_pos3_dev[4ull + (u64)blk_pos0 * 3ull + (u64)(pair % 3u)]
                            : ((i32)blk_pos0 + delta);
                    }
                    float freq = q4_powf_pos(rope_theta, -2.0f * (float)pair * (1.0f / 64.0f));
                    float sn, cs;
                    q4_sincos_f64((double)rot_pos * (double)freq, sn, cs);
                    y = (d < 32u) ? (y * cs - s_vec[d + 32u] * sn) : (y * cs + s_vec[d - 32u] * sn);
                }
                idx_pooled_k[(u64)blk * 128ull + (u64)d] = y;
                __syncthreads();
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_indexer_block_scores(
    const float* __restrict__ idx_q_rot,
    const float* __restrict__ idx_pooled_k,
    const u32* __restrict__ positions_dev,
    float* __restrict__ block_scores_out,
    u32 num_queries,
    u32 idx_heads,
    u32 start_pos,
    u32 max_blocks_stride,
    u32 pdl
) {
    __shared__ float s_q[4][128];

    pdl_wait(pdl);
    u32 q_idx = blockIdx.y;
    if (q_idx >= num_queries) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 pos = positions_dev ? positions_dev[q_idx] : (start_pos + q_idx);
    u32 n_kv = pos + 1u;
    u32 n_bid = n_kv >> 2;

    u32 tid = threadIdx.x;
    for (u32 i = tid; i < idx_heads * 128u; i += 256u) {
        u32 h = i >> 7;
        u32 d = i & 127u;
        s_q[h][d] = idx_q_rot[((u64)q_idx * (u64)idx_heads + (u64)h) * 128ull + (u64)d];
    }
    __syncthreads();

    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 blk = blockIdx.x * 8u + warp;
    if (blk < max_blocks_stride) {
        if (blk < n_bid) {
            const float4* pk4 = (const float4*)(idx_pooled_k + (u64)blk * 128ull);
            float4 kv = pk4[lane];
            float tot = 0.0f;
            for (u32 h = 0u; h < idx_heads; ++h) {
                const float4* sq4 = (const float4*)(&s_q[h][0]);
                float4 qv = sq4[lane];
                float d = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
#pragma unroll
                for (i32 o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                tot += fmaxf(0.0f, d);
            }
            if (lane == 0u) {
                block_scores_out[(u64)q_idx * (u64)max_blocks_stride + (u64)blk] = tot;
            }
        } else if (lane == 0u) {
            block_scores_out[(u64)q_idx * (u64)max_blocks_stride + (u64)blk] = -QWEN4_INF;
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void qwen4_qsa_indexer_block_scores_q16(
    const float* __restrict__ idx_q_rot,
    const float* __restrict__ idx_pooled_k,
    const u32* __restrict__ positions_dev,
    float* __restrict__ block_scores_out,
    u32 num_queries,
    u32 idx_heads,
    u32 start_pos,
    u32 max_blocks_stride,
    u32 pdl
) {
    __shared__ __align__(16) float s_q[16][4][128];
    __shared__ u32 s_nbid[16];

    pdl_wait(pdl);
    u32 q0 = blockIdx.y * 16u;
    if (q0 >= num_queries) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 q_act = (num_queries - q0 > 16u) ? 16u : (num_queries - q0);
    u32 tid = threadIdx.x;
    if (tid < q_act) {
        u32 pos = positions_dev ? positions_dev[q0 + tid] : (start_pos + q0 + tid);
        s_nbid[tid] = (pos + 1u) >> 2;
    }
    u32 hd = idx_heads * 128u;
    for (u32 qi = 0u; qi < q_act; ++qi) {
        const float* src = idx_q_rot + (u64)(q0 + qi) * (u64)hd;
        for (u32 i = tid; i < hd; i += 256u) {
            s_q[qi][i >> 7][i & 127u] = src[i];
        }
    }
    __syncthreads();

    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 blk_base = blockIdx.x * 64u + warp * 8u;
    u32 max_nbid = 0u;
    for (u32 qi = 0u; qi < q_act; ++qi) {
        if (s_nbid[qi] > max_nbid) max_nbid = s_nbid[qi];
    }
    for (u32 bi = 0u; bi < 8u; ++bi) {
        u32 blk = blk_base + bi;
        if (blk >= max_blocks_stride) break;
        float4 kv = (blk < max_nbid)
            ? ((const float4*)(idx_pooled_k + (u64)blk * 128ull))[lane]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32 qi = 0u; qi < q_act; ++qi) {
            if (blk < s_nbid[qi]) {
                float tot = 0.0f;
                for (u32 h = 0u; h < idx_heads; ++h) {
                    const float4* sq4 = (const float4*)(&s_q[qi][h][0]);
                    float4 qv = sq4[lane];
                    float d = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
#pragma unroll
                    for (i32 o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                    tot += fmaxf(0.0f, d);
                }
                if (lane == 0u) {
                    block_scores_out[(u64)(q0 + qi) * (u64)max_blocks_stride + (u64)blk] = tot;
                }
            } else if (lane == 0u) {
                block_scores_out[(u64)(q0 + qi) * (u64)max_blocks_stride + (u64)blk] = -QWEN4_INF;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_qsa_select_top_blocks(
    const float* __restrict__ block_scores,
    const u32* __restrict__ positions_dev,
    u32* __restrict__ sel_cells_out,
    u32* __restrict__ sel_counts_out,
    u32 num_queries,
    u32 start_pos,
    u32 max_blocks_stride,
    u32 top_k_cells,
    u32 sel_stride,
    u32 pdl
) {
    __shared__ u32 s_hist[256];
    __shared__ u32 s_wsum[8];
    __shared__ u32 s_prefix;
    __shared__ u32 s_thresh_ord;
    __shared__ u32 s_strict_cnt;
    __shared__ u32 s_rem_eq;
    __shared__ u32 s_out_c;

    pdl_wait(pdl);
    u32 q_idx = blockIdx.x;
    if (q_idx >= num_queries) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 pos = positions_dev ? positions_dev[q_idx] : (start_pos + q_idx);
    u32 n_kv = pos + 1u;
    u32 max_width = top_k_cells + 3u;
    u32 n_bid = n_kv >> 2;
    u32 tail_start = n_bid << 2;
    u32 tail_cnt = n_kv - tail_start;
    u32* dst = sel_cells_out + (u64)q_idx * (u64)sel_stride;

    if (n_kv <= max_width) {
        for (u32 c = tid; c < n_kv; c += 256u) {
            dst[c] = c;
        }
        if (tid == 0u) {
            sel_counts_out[q_idx] = n_kv;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 rem_cells = max_width - tail_cnt;
    u32 need_blocks = (rem_cells + 3u) >> 2;
    u32 partial_last = rem_cells & 3u;

    const float* sc = block_scores + (u64)q_idx * (u64)max_blocks_stride;
    auto to_ord = [](float x) -> u32 {
        u32 u = __float_as_uint(x);
        return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    };

    if (tid == 0u) {
        s_prefix = 0u;
        s_thresh_ord = 0u;
    }
    __syncthreads();

    u32 rem_k = need_blocks;
    for (i32 shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();

        u32 pref = s_prefix;
        u32 mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (u32 b = tid; b < n_bid; b += 256u) {
            u32 ord = to_ord(sc[b]);
            if ((ord & mask) == pref) {
                u32 bucket = (ord >> shift) & 0xffu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            u32 acc = 0u;
            u32 chosen = 0u;
            for (i32 bk = 255; bk >= 0; --bk) {
                u32 c = s_hist[bk];
                if (acc + c >= rem_k) {
                    chosen = (u32)bk;
                    rem_k -= acc;
                    break;
                }
                acc += c;
            }
            s_prefix |= (chosen << shift);
            if (shift == 0) {
                s_thresh_ord = s_prefix;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        s_strict_cnt = 0u;
    }
    __syncthreads();

    u32 thresh = s_thresh_ord;
    for (u32 b = tid; b < n_bid; b += 256u) {
        if (to_ord(sc[b]) > thresh) {
            atomicAdd(&s_strict_cnt, 1u);
        }
    }
    __syncthreads();

    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    if (tid == 0u) {
        s_rem_eq = need_blocks - s_strict_cnt;
        s_out_c = 0u;
    }
    __syncthreads();

    for (u32 b0 = 0u; b0 < n_bid; b0 += 256u) {
        u32 rem_eq = s_rem_eq;
        u32 out_base = s_out_c;
        u32 b = b0 + tid;
        bool valid = (b < n_bid);
        u32 ord = valid ? to_ord(sc[b]) : 0u;
        u32 is_gt = (valid && ord > thresh) ? 1u : 0u;
        u32 is_eq = (valid && ord == thresh) ? 1u : 0u;

        u32 inc_eq = is_eq;
#pragma unroll
        for (u32 d = 1u; d < 32u; d <<= 1) {
            u32 n = __shfl_up_sync(0xffffffffu, inc_eq, d);
            if (lane >= d) inc_eq += n;
        }
        if (lane == 31u) s_wsum[warp] = inc_eq;
        __syncthreads();

        u32 eq_wpref = 0u;
        u32 eq_tot = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            u32 sw = s_wsum[w];
            if (w < warp) eq_wpref += sw;
            eq_tot += sw;
        }
        u32 eq_excl = eq_wpref + inc_eq - is_eq;

        u32 emit_n = 0u;
        if (is_gt) {
            emit_n = 4u;
        } else if (is_eq && eq_excl < rem_eq) {
            emit_n = (eq_excl + 1u == rem_eq && partial_last != 0u) ? partial_last : 4u;
        }
        __syncthreads();

        u32 inc_em = emit_n;
#pragma unroll
        for (u32 d = 1u; d < 32u; d <<= 1) {
            u32 n = __shfl_up_sync(0xffffffffu, inc_em, d);
            if (lane >= d) inc_em += n;
        }
        if (lane == 31u) s_wsum[warp] = inc_em;
        __syncthreads();

        u32 em_wpref = 0u;
        u32 em_tot = 0u;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            u32 sw = s_wsum[w];
            if (w < warp) em_wpref += sw;
            em_tot += sw;
        }
        u32 em_excl = em_wpref + inc_em - emit_n;

        if (emit_n > 0u) {
            u32 c0 = b << 2;
            u32 my_off = out_base + em_excl;
            for (u32 j = 0u; j < emit_n; ++j) {
                dst[my_off + j] = c0 + j;
            }
        }
        if (tid == 0u) {
            u32 used_eq = (eq_tot < rem_eq) ? eq_tot : rem_eq;
            s_rem_eq = rem_eq - used_eq;
            s_out_c = out_base + em_tot;
        }
        __syncthreads();
    }

    u32 final_c = s_out_c;
    if (tid < tail_cnt) {
        dst[final_c + tid] = tail_start + tid;
    }
    if (tid == 0u) {
        sel_counts_out[q_idx] = final_c + tail_cnt;
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ void dequant_i8x4_f16x2(u32 w, u32 sc2, u32& out0, u32& out1) {
    u32 u = w ^ 0x80808080u;
    u32 p0 = __byte_perm(u, 0x64006400u, 0x5150u);
    u32 p1 = __byte_perm(u, 0x64006400u, 0x5352u);
    const u32 bias = 0x64806480u;
    u32 d0, d1;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d0) : "r"(p0), "r"(bias));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d1) : "r"(p1), "r"(bias));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out0) : "r"(d0), "r"(sc2));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out1) : "r"(d1), "r"(sc2));
}

extern "C" __global__ __launch_bounds__(128, 2) void qwen4_qsa_indexed_int8_attn_256(
    const u16* __restrict__ q_bf16,
    const u16* __restrict__ gate_bf16,
    const u8* __restrict__ k_cache,
    const u8* __restrict__ v_cache,
    const u32* __restrict__ sel_cells,
    const u32* __restrict__ sel_counts,
    void* __restrict__ out,
    u32 out_bf16,
    u32 num_queries,
    u32 num_q_heads,
    u32 num_kv_heads,
    u64 kv_cell_stride,
    u32 sel_stride,
    float scale,
    u32 pdl
) {
    __shared__ __align__(16) u16 kv_smem[2][32][256];
    __shared__ __align__(16) float4 s_qk_half[2][2][32];

    pdl_wait(pdl);
    u32 q_idx = blockIdx.z;
    u32 kvh = blockIdx.y;
    if (q_idx >= num_queries || kvh >= num_kv_heads) {
        pdl_launch_dependents(pdl);
        return;
    }

    u32 n_sel = sel_counts[q_idx];
    u32 G = num_q_heads / num_kv_heads;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 split_id = warp >> 1;
    u32 d_half = warp & 1u;
    u32 d_base = d_half * 128u;
    u32 row_base = split_id * 16u;
    const float kLog2e = 1.4426950408889634f;
    const u32* q_sel = sel_cells + (u64)q_idx * (u64)sel_stride;
    u32 n_steps = (n_sel + 31u) >> 5;

    if (n_sel == 0u) {
        for (u32 g_base = 0u; g_base < G; g_base += 8u) {
            if (split_id == 0u && (g_base + g) < G) {
                u32 head = kvh * G + g_base + g;
                for (u32 d = d_base + t * 2u; d < d_base + 128u; d += 8u) {
                    st_act(out, ((u64)q_idx * (u64)num_q_heads + (u64)head) * 256ull + (u64)d, 0.0f, out_bf16);
                    st_act(out, ((u64)q_idx * (u64)num_q_heads + (u64)head) * 256ull + (u64)(d + 1u), 0.0f, out_bf16);
                }
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

#pragma unroll 1
    for (u32 g_base = 0u; g_base < G; g_base += 8u) {
        u32 qr = g;
        bool r_ok = (g_base + qr < G);
        u32 head = kvh * G + (r_ok ? (g_base + qr) : 0u);

        u32 qf8[8][4];
#pragma unroll
        for (i32 ks = 0; ks < 8; ++ks) {
            qf8[ks][1] = 0u;
            qf8[ks][3] = 0u;
#pragma unroll
            for (i32 r2 = 0; r2 < 2; ++r2) {
                u32 d = d_base + (u32)(ks * 16) + (t << 1) + ((u32)r2 << 3);
                float vx = 0.0f, vy = 0.0f;
                if (r_ok) {
                    u64 q_off = ((u64)q_idx * (u64)num_q_heads + (u64)head) * 256ull + (u64)d;
                    u32 p2 = *(const u32*)(q_bf16 + q_off);
                    vx = bf16_to_f32((u16)(p2 & 0xffffu)) * scale;
                    vy = bf16_to_f32((u16)(p2 >> 16)) * scale;
                }
                qf8[ks][r2 * 2] = f32x2_to_f16x2(vx, vy);
            }
        }

        float o16[16][2];
#pragma unroll
        for (i32 i = 0; i < 16; ++i) {
            o16[i][0] = 0.0f;
            o16[i][1] = 0.0f;
        }
        float m_st = -QWEN4_INF;
        float l_st = 0.0f;

        bool kv_align16 = ((kv_cell_stride & 15ull) == 0ull);
        for (u32 step = 0u; step < n_steps; ++step) {
            uint4 kw_b[4];
            uint4 vw_b[4];
            u32 ks_b[4];
            u32 vs_b[4];
#pragma unroll
            for (u32 u = 0u; u < 4u; ++u) {
                u32 idx = tid + u * 128u;
                u32 j = idx >> 4;
                u32 d16 = (idx & 15u) << 4;
                u32 si = step * 32u + j;
                if (si < n_sel) {
                    u32 cell = __ldg(q_sel + si);
                    const u8* kc = k_cache + (u64)cell * kv_cell_stride;
                    const u8* vc = v_cache + (u64)cell * kv_cell_stride;
                    if (kv_align16) {
                        kw_b[u] = __ldg((const uint4*)(((const i8*)kc) + (u64)kvh * 256ull + (u64)d16));
                        vw_b[u] = __ldg((const uint4*)(((const i8*)vc) + (u64)kvh * 256ull + (u64)d16));
                    } else {
                        uint2 kw0 = __ldg((const uint2*)(((const i8*)kc) + (u64)kvh * 256ull + (u64)d16));
                        uint2 kw1 = __ldg((const uint2*)(((const i8*)kc) + (u64)kvh * 256ull + (u64)d16 + 8ull));
                        uint2 vw0 = __ldg((const uint2*)(((const i8*)vc) + (u64)kvh * 256ull + (u64)d16));
                        uint2 vw1 = __ldg((const uint2*)(((const i8*)vc) + (u64)kvh * 256ull + (u64)d16 + 8ull));
                        kw_b[u] = make_uint4(kw0.x, kw0.y, kw1.x, kw1.y);
                        vw_b[u] = make_uint4(vw0.x, vw0.y, vw1.x, vw1.y);
                    }
                    const u16* ks_ptr = (const u16*)(kc + (u64)(num_kv_heads * 256u));
                    const u16* vs_ptr = (const u16*)(vc + (u64)(num_kv_heads * 256u));
                    ks_b[u] = (u32)__ldg(ks_ptr + kvh * 4u + (d16 >> 6));
                    vs_b[u] = (u32)__ldg(vs_ptr + kvh * 4u + (d16 >> 6));
                } else {
                    kw_b[u] = make_uint4(0u, 0u, 0u, 0u);
                    vw_b[u] = make_uint4(0u, 0u, 0u, 0u);
                    ks_b[u] = 0u;
                    vs_b[u] = 0u;
                }
            }
#pragma unroll
            for (u32 u = 0u; u < 4u; ++u) {
                u32 idx = tid + u * 128u;
                u32 j = idx >> 4;
                u32 d16 = (idx & 15u) << 4;
                u32 sw_mask = (j & 7u) << 3;
                u32 si = step * 32u + j;
                if (si < n_sel) {
                    u32 ksc2 = (ks_b[u] << 16) | ks_b[u];
                    u32 vsc2 = (vs_b[u] << 16) | vs_b[u];
                    uint4 kf0, kf1, vf0, vf1;
                    dequant_i8x4_f16x2(kw_b[u].x, ksc2, kf0.x, kf0.y);
                    dequant_i8x4_f16x2(kw_b[u].y, ksc2, kf0.z, kf0.w);
                    dequant_i8x4_f16x2(kw_b[u].z, ksc2, kf1.x, kf1.y);
                    dequant_i8x4_f16x2(kw_b[u].w, ksc2, kf1.z, kf1.w);
                    *(uint4*)(&kv_smem[0][j][d16 ^ sw_mask]) = kf0;
                    *(uint4*)(&kv_smem[0][j][(d16 + 8u) ^ sw_mask]) = kf1;

                    dequant_i8x4_f16x2(vw_b[u].x, vsc2, vf0.x, vf0.y);
                    dequant_i8x4_f16x2(vw_b[u].y, vsc2, vf0.z, vf0.w);
                    dequant_i8x4_f16x2(vw_b[u].z, vsc2, vf1.x, vf1.y);
                    dequant_i8x4_f16x2(vw_b[u].w, vsc2, vf1.z, vf1.w);
                    *(uint4*)(&kv_smem[1][j][d16 ^ sw_mask]) = vf0;
                    *(uint4*)(&kv_smem[1][j][(d16 + 8u) ^ sw_mask]) = vf1;
                } else {
                    *(uint4*)(&kv_smem[0][j][d16 ^ sw_mask]) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(&kv_smem[0][j][(d16 + 8u) ^ sw_mask]) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(&kv_smem[1][j][d16 ^ sw_mask]) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(&kv_smem[1][j][(d16 + 8u) ^ sw_mask]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            u32 si_base = step * 32u + row_base;
            float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            if (si_base < n_sel) {
#pragma unroll
                for (i32 ks = 0; ks < 8; ++ks) {
                    u32 b0_r, b1_r, b2_r, b3_r;
                    u32 k_row = row_base + (lane & 7u) + ((lane >> 4) << 3);
                    u32 k_col = (d_base + (u32)(ks * 16) + (((lane >> 3) & 1u) << 3)) ^ ((k_row & 7u) << 3);
                    ldsm_x4(b0_r, b1_r, b2_r, b3_r, &kv_smem[0][k_row][k_col]);
                    mma16816_f32(s[0], qf8[ks], b0_r, b1_r);
                    mma16816_f32(s[1], qf8[ks], b2_r, b3_r);
                }
                s_qk_half[split_id][d_half][lane] = make_float4(s[0][0], s[0][1], s[1][0], s[1][1]);
            }
            __syncthreads();

            if (si_base < n_sel) {
                float4 other = s_qk_half[split_id][d_half ^ 1u][lane];
                s[0][0] += other.x;
                s[0][1] += other.y;
                s[1][0] += other.z;
                s[1][1] += other.w;

                float v[2][2];
                float mx = -QWEN4_INF;
#pragma unroll
                for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (i32 c = 0; c < 2; ++c) {
                        u32 si = si_base + (u32)(nt * 8) + (t << 1) + (u32)c;
                        bool ok = r_ok && (si < n_sel);
                        v[nt][c] = ok ? (s[nt][c] * kLog2e) : -QWEN4_INF;
                        mx = fmaxf(mx, v[nt][c]);
                    }
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                float mn = fmaxf(m_st, mx);
                float corr = (mn == -QWEN4_INF) ? 1.0f : exp2f(m_st - mn);
                float sum = 0.0f;
                float p_val[2][2];
#pragma unroll
                for (i32 nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (i32 c = 0; c < 2; ++c) {
                        float pv = (v[nt][c] > -QWEN4_INF) ? exp2f(v[nt][c] - mn) : 0.0f;
                        p_val[nt][c] = pv;
                        sum += pv;
                    }
                }
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                l_st = l_st * corr + sum;
                m_st = mn;

#pragma unroll
                for (i32 dt = 0; dt < 16; ++dt) {
                    o16[dt][0] *= corr;
                    o16[dt][1] *= corr;
                }

                u32 pf[4];
                pf[0] = f32x2_to_f16x2(p_val[0][0], p_val[0][1]);
                pf[1] = 0u;
                pf[2] = f32x2_to_f16x2(p_val[1][0], p_val[1][1]);
                pf[3] = 0u;

#pragma unroll
                for (i32 dg = 0; dg < 8; ++dg) {
                    u32 vb0, vb1, vb2, vb3;
                    u32 v_row = row_base + (lane & 7u) + (((lane >> 3) & 1u) << 3);
                    u32 v_col = (d_base + (u32)(dg * 16) + ((lane >> 4) << 3)) ^ ((v_row & 7u) << 3);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                                 : "r"(smem_u32(&kv_smem[1][v_row][v_col])));
                    float tmp0[4] = {o16[2 * dg][0], o16[2 * dg][1], 0.0f, 0.0f};
                    float tmp1[4] = {o16[2 * dg + 1][0], o16[2 * dg + 1][1], 0.0f, 0.0f};
                    mma16816_f32(tmp0, pf, vb0, vb1);
                    mma16816_f32(tmp1, pf, vb2, vb3);
                    o16[2 * dg][0] = tmp0[0];
                    o16[2 * dg][1] = tmp0[1];
                    o16[2 * dg + 1][0] = tmp1[0];
                    o16[2 * dg + 1][1] = tmp1[1];
                }
            }
            __syncthreads();
        }

        float* merge_o = (float*)(&kv_smem[0][0][0]);
        float* merge_ml = merge_o + 2048;
        if (split_id == 1u && r_ok) {
            if (d_half == 0u && t == 0u) {
                merge_ml[qr * 2u] = m_st;
                merge_ml[qr * 2u + 1u] = l_st;
            }
#pragma unroll
            for (i32 dt = 0; dt < 16; ++dt) {
                u32 d = d_base + (u32)(dt * 8) + (t << 1);
                *(float2*)(merge_o + qr * 256u + d) = make_float2(o16[dt][0], o16[dt][1]);
            }
        }
        __syncthreads();

        if (split_id == 0u && r_ok) {
            float m1 = merge_ml[qr * 2u];
            float l1 = merge_ml[qr * 2u + 1u];
            float m_all = fmaxf(m_st, m1);
            float c0 = (m_st > -QWEN4_INF && m_all > -QWEN4_INF) ? exp2f(m_st - m_all) : 0.0f;
            float c1 = (m1 > -QWEN4_INF && m_all > -QWEN4_INF) ? exp2f(m1 - m_all) : 0.0f;
            float l_all = l_st * c0 + l1 * c1;
            float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            u64 out_base = ((u64)q_idx * (u64)num_q_heads + (u64)head) * 256ull;
#pragma unroll
            for (i32 dt = 0; dt < 16; ++dt) {
                u32 d = d_base + (u32)(dt * 8) + (t << 1);
                float2 o1 = *(const float2*)(merge_o + qr * 256u + d);
                float y0 = (o16[dt][0] * c0 + o1.x * c1) * inv_l;
                float y1 = (o16[dt][1] * c0 + o1.y * c1) * inv_l;
                if (gate_bf16) {
                    u32 gp = *(const u32*)(gate_bf16 + out_base + (u64)d);
                    y0 *= sigmoid_f(bf16_to_f32((u16)(gp & 0xffffu)));
                    y1 *= sigmoid_f(bf16_to_f32((u16)(gp >> 16)));
                }
                if (out_bf16) {
                    *(u32*)(((u16*)out) + out_base + (u64)d) = f32x2_to_bf16x2(y0, y1);
                } else {
                    *(float2*)(((float*)out) + out_base + (u64)d) = make_float2(y0, y1);
                }
            }
        }
        if (g_base + 8u < G) {
            __syncthreads();
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_logprob_topk16(
    const float* __restrict__ logits,
    float* __restrict__ lp_rows_out,
    u32 num_rows,
    u32 vocab_size,
    u32 top_k,
    u32 lp_stride,
    u32 pdl
) {
    __shared__ float s_wred[8];
    __shared__ float s_max;
    __shared__ float s_lse;
    __shared__ float s_cand_v[256];
    __shared__ i32 s_cand_i[256];
    __shared__ i32 s_picked[16];

    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= num_rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    const float* x = logits + (u64)row * (u64)vocab_size;

    float mx = -QWEN4_INF;
    for (u32 i = tid; i < vocab_size; i += 256u) {
        float v = x[i];
        if (!isnan(v) && v > mx) mx = v;
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0u) s_wred[warp] = mx;
    __syncthreads();
    if (tid == 0u) {
        float gmx = s_wred[0];
#pragma unroll
        for (u32 w = 1u; w < 8u; ++w) gmx = fmaxf(gmx, s_wred[w]);
        s_max = gmx;
    }
    __syncthreads();

    float gmx = s_max;
    float es = 0.0f;
    for (u32 i = tid; i < vocab_size; i += 256u) {
        float v = x[i];
        if (!isnan(v) && isfinite(gmx)) {
            es += expf(v - gmx);
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) es += __shfl_xor_sync(0xffffffffu, es, o);
    if (lane == 0u) s_wred[warp] = es;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
        s_lse = (isfinite(gmx) && tot > 0.0f) ? (gmx + logf(tot)) : 0.0f;
    }
    __syncthreads();

    float* out_row = lp_rows_out + (u64)row * (u64)lp_stride;
    if (tid == 0u) {
        out_row[0] = gmx;
        out_row[1] = s_lse;
    }

    u32 eff_k = (top_k > 16u) ? 16u : top_k;
    for (u32 k = 0u; k < eff_k; ++k) {
        float best_v = -QWEN4_INF;
        i32 best_i = -1;
        for (u32 i = tid; i < vocab_size; i += 256u) {
            bool already = false;
            for (u32 p = 0u; p < k; ++p) {
                if ((i32)i == s_picked[p]) {
                    already = true;
                    break;
                }
            }
            if (already) continue;
            float v = x[i];
            if (!isnan(v) && (best_i < 0 || v > best_v)) {
                best_v = v;
                best_i = (i32)i;
            }
        }
        s_cand_v[tid] = best_v;
        s_cand_i[tid] = best_i;
        __syncthreads();
        if (tid == 0u) {
            float gv = -QWEN4_INF;
            i32 gi = -1;
            for (u32 t = 0u; t < 256u; ++t) {
                i32 ci = s_cand_i[t];
                float cv = s_cand_v[t];
                if (ci >= 0 && (gi < 0 || cv > gv || (cv == gv && ci < gi))) {
                    gv = cv;
                    gi = ci;
                }
            }
            s_picked[k] = gi;
            out_row[2u + 2u * k] = __int_as_float(gi);
            out_row[3u + 2u * k] = (gi >= 0 && isfinite(gv)) ? (gv - s_lse) : -QWEN4_INF;
        }
        __syncthreads();
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_logprob_topk16_part(
    const float* __restrict__ logits,
    float* __restrict__ part_out,
    u32 num_rows,
    u32 vocab_size,
    u32 top_k,
    u32 pdl
) {
    __shared__ float s_wred[8];
    __shared__ i32 s_wi[8];
    __shared__ float s_max;
    __shared__ i32 s_picked_last;

    pdl_wait(pdl);
    u32 part = blockIdx.x;
    u32 row = blockIdx.y;
    if (part >= 64u || row >= num_rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;

    u32 chunk = (vocab_size + 63u) >> 6;
    u32 i_start = part * chunk;
    u32 i_end = (i_start + chunk < vocab_size) ? (i_start + chunk) : vocab_size;
    const float* x = logits + (u64)row * (u64)vocab_size;

    float rv[16];
    float mx = -QWEN4_INF;
#pragma unroll
    for (u32 s = 0u; s < 16u; ++s) {
        u32 idx = i_start + tid + s * 256u;
        float v = (idx < i_end) ? x[idx] : -QWEN4_INF;
        if (isnan(v)) v = -QWEN4_INF;
        rv[s] = v;
        if (idx < i_end && v > mx) mx = v;
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0u) s_wred[warp] = mx;
    __syncthreads();
    if (tid == 0u) {
        float gmx = s_wred[0];
#pragma unroll
        for (u32 w = 1u; w < 8u; ++w) gmx = fmaxf(gmx, s_wred[w]);
        s_max = gmx;
    }
    __syncthreads();

    float gmx = s_max;
    float es = 0.0f;
    if (isfinite(gmx)) {
#pragma unroll
        for (u32 s = 0u; s < 16u; ++s) {
            u32 idx = i_start + tid + s * 256u;
            if (idx < i_end && rv[s] > -QWEN4_INF) {
                es += expf(rv[s] - gmx);
            }
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) es += __shfl_xor_sync(0xffffffffu, es, o);
    if (lane == 0u) s_wred[warp] = es;
    __syncthreads();

    float* dst = part_out + ((u64)row * 64ull + (u64)part) * 34ull;
    if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 8u; ++w) tot += s_wred[w];
        dst[0] = gmx;
        dst[1] = tot;
    }
    __syncthreads();

    u32 eff_k = (top_k > 16u) ? 16u : top_k;
    for (u32 k = 0u; k < eff_k; ++k) {
        float bv = -QWEN4_INF;
        i32 bi = -1;
#pragma unroll
        for (u32 s = 0u; s < 16u; ++s) {
            u32 idx = i_start + tid + s * 256u;
            if (idx < i_end) {
                float v = rv[s];
                if (bi < 0 || v > bv) {
                    bv = v;
                    bi = (i32)idx;
                }
            }
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wred[warp] = bv;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = -QWEN4_INF;
            i32 gi = -1;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w) {
                i32 ci = s_wi[w];
                float cv = s_wred[w];
                if (ci >= 0 && (gi < 0 || cv > gv || (cv == gv && ci < gi))) {
                    gv = cv;
                    gi = ci;
                }
            }
            s_picked_last = gi;
            dst[2u + 2u * k] = __int_as_float(gi);
            dst[3u + 2u * k] = gv;
        }
        __syncthreads();
        i32 picked = s_picked_last;
#pragma unroll
        for (u32 s = 0u; s < 16u; ++s) {
            if ((i32)(i_start + tid + s * 256u) == picked) {
                rv[s] = -QWEN4_INF;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(64) void qwen4_logprob_topk16_reduce(
    const float* __restrict__ part_in,
    float* __restrict__ lp_rows_out,
    u32 num_rows,
    u32 top_k,
    u32 lp_stride,
    u32 pdl
) {
    __shared__ float s_wred[2];
    __shared__ i32 s_wi[2];
    __shared__ u32 s_ws[2];
    __shared__ float s_gmax;
    __shared__ float s_glse;
    __shared__ float s_cv[1024];
    __shared__ i32 s_ci[1024];

    pdl_wait(pdl);
    u32 row = blockIdx.x;
    if (row >= num_rows) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;

    const float* pbase = part_in + (u64)row * 64ull * 34ull;
    const float* my_part = pbase + (u64)tid * 34ull;
    float pmx = my_part[0];
    float pes = my_part[1];

    float mx = pmx;
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0u) s_wred[warp] = mx;
    __syncthreads();
    if (tid == 0u) {
        s_gmax = fmaxf(s_wred[0], s_wred[1]);
    }
    __syncthreads();

    float gmx = s_gmax;
    float es = (isfinite(gmx) && isfinite(pmx) && pes > 0.0f) ? (pes * expf(pmx - gmx)) : 0.0f;
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) es += __shfl_xor_sync(0xffffffffu, es, o);
    if (lane == 0u) s_wred[warp] = es;
    __syncthreads();

    float* out_row = lp_rows_out + (u64)row * (u64)lp_stride;
    if (tid == 0u) {
        float tot = s_wred[0] + s_wred[1];
        float lse = (isfinite(gmx) && tot > 0.0f) ? (gmx + logf(tot)) : 0.0f;
        s_glse = lse;
        out_row[0] = gmx;
        out_row[1] = lse;
    }

    u32 eff_k = (top_k > 16u) ? 16u : top_k;
    for (u32 k = 0u; k < 16u; ++k) {
        u32 slot = tid * 16u + k;
        if (k < eff_k) {
            s_ci[slot] = __float_as_int(my_part[2u + 2u * k]);
            s_cv[slot] = my_part[3u + 2u * k];
        } else {
            s_ci[slot] = -1;
            s_cv[slot] = -QWEN4_INF;
        }
    }
    __syncthreads();

    float glse = s_glse;
    for (u32 k = 0u; k < eff_k; ++k) {
        float bv = -QWEN4_INF;
        i32 bi = -1;
        u32 bslot = 0u;
        for (u32 s = 0u; s < 16u; ++s) {
            u32 slot = tid + s * 64u;
            i32 ci = s_ci[slot];
            float cv = s_cv[slot];
            if (ci >= 0 && (bi < 0 || cv > bv || (cv == bv && ci < bi))) {
                bv = cv;
                bi = ci;
                bslot = slot;
            }
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            i32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
            u32 os = __shfl_xor_sync(0xffffffffu, bslot, o);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
                bslot = os;
            }
        }
        if (lane == 0u) {
            s_wred[warp] = bv;
            s_wi[warp] = bi;
            s_ws[warp] = bslot;
        }
        __syncthreads();
        if (tid == 0u) {
            i32 i0 = s_wi[0], i1 = s_wi[1];
            float v0 = s_wred[0], v1 = s_wred[1];
            bool pick1 = (i1 >= 0) && (i0 < 0 || v1 > v0 || (v1 == v0 && i1 < i0));
            i32 gi = pick1 ? i1 : i0;
            float gv = pick1 ? v1 : v0;
            u32 gs = pick1 ? s_ws[1] : s_ws[0];
            if (gi >= 0) {
                s_ci[gs] = -1;
                s_cv[gs] = -QWEN4_INF;
            }
            out_row[2u + 2u * k] = __int_as_float(gi);
            out_row[3u + 2u * k] = (gi >= 0 && isfinite(gv)) ? (gv - glse) : -QWEN4_INF;
        }
        __syncthreads();
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256) void qwen4_dflash2_candidate_path(
    const float* __restrict__ lp_rows,
    u32 lp_stride,
    u32 top_k,
    const float* __restrict__ h_proj,
    const u16* __restrict__ pred_codebook,
    const u16* __restrict__ succ_codebook,
    u32 rank,
    const u32* __restrict__ anchor_dev,
    u32 default_anchor,
    u32 num_draft,
    u32* __restrict__ out_ids,
    float* __restrict__ out_conf,
    u32 pdl
) {
    __shared__ float s_score[32];
    __shared__ i32 s_prev;

    pdl_wait(pdl);
    u32 seg = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp = tid >> 5;
    u32 warps = blockDim.x >> 5;

    const float* lp_seg = lp_rows + (u64)seg * (u64)num_draft * (u64)lp_stride;
    const float* h_seg = h_proj + (u64)seg * (u64)num_draft * (u64)rank;
    u32* ids_seg = out_ids + (u64)seg * (u64)num_draft;
    float* conf_seg = out_conf + (u64)seg * (u64)num_draft;

    if (tid == 0u) {
        s_prev = anchor_dev ? (i32)anchor_dev[seg] : (i32)default_anchor;
    }
    __syncthreads();

    for (u32 p = 0u; p < num_draft; ++p) {
        const float* row = lp_seg + (u64)p * (u64)lp_stride;
        i32 prev = s_prev;
        for (u32 k = warp; k < top_k && k < 32u; k += warps) {
            i32 cand = __float_as_int(row[2u + 2u * k]);
            float v = 0.0f;
            if (cand >= 0 && prev >= 0 && pred_codebook && succ_codebook) {
                const u16* pr = pred_codebook + (u64)prev * (u64)rank;
                const u16* sr = succ_codebook + (u64)cand * (u64)rank;
                for (u32 i = lane; i < rank; i += 32u) {
                    float ph = __fmul_rn(bf16_to_f32(pr[i]), h_seg[(u64)p * (u64)rank + (u64)i]);
                    v = __fmaf_rn(ph, bf16_to_f32(sr[i]), v);
                }
#pragma unroll
                for (i32 o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lane == 0u) {
                s_score[k] = (cand >= 0) ? (row[3u + 2u * k] + v) : -QWEN4_INF;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            i32 best = -1;
            i32 first_valid = -1;
            float best_s = -QWEN4_INF;
            for (u32 k = 0u; k < top_k && k < 32u; ++k) {
                i32 ck = __float_as_int(row[2u + 2u * k]);
                if (ck < 0) continue;
                if (first_valid < 0) first_valid = (i32)k;
                float sk = s_score[k];
                if (!isnan(sk) && (best < 0 || sk > best_s)) {
                    best = (i32)k;
                    best_s = sk;
                }
            }
            if (first_valid < 0) {
                ids_seg[p] = 0u;
                conf_seg[p] = 0.0f;
                s_prev = -1;
            } else {
                if (best < 0) best = first_valid;
                float z = 0.0f;
                if (isfinite(best_s)) {
                    for (u32 k = 0u; k < top_k && k < 32u; ++k) {
                        if (s_score[k] > -QWEN4_INF) {
                            z += expf(s_score[k] - best_s);
                        }
                    }
                } else {
                    z = 1.0f;
                }
                i32 picked_id = __float_as_int(row[2u + 2u * (u32)best]);
                ids_seg[p] = (u32)picked_id;
                conf_seg[p] = (z > 0.0f) ? (1.0f / z) : 0.0f;
                s_prev = picked_id;
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents(pdl);
}
"#;
