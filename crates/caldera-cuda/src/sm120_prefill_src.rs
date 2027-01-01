pub const SM120_PREFILL_KERNELS_SRC: &str = r#"
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;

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

__device__ __forceinline__ u32 f32x2_to_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ u16 f32x2_to_fp8x2_e4m3(float lo, float hi) {
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float ue8m0_to_f32(u8 u) {
    u32 bits = ((u32)u) << 23;
    if (u == 0u) bits = 0x00400000u;
    if (u == 0xffu) bits = 0u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void fp8x2_to_f32x2(u16 pair, float& f0, float& f1) {
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    u16 h0 = (u16)(h2 & 0xffffu);
    u16 h1 = (u16)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
}

__device__ __forceinline__ u32 sanitize_ue8m0_x4(u32 v) {
    u32 m = v & (v >> 4);
    m &= (m >> 2);
    m &= (m >> 1);
    m &= 0x01010101u;
    return v & ~(m * 0xffu);
}

__device__ __forceinline__ u8 block_scale_e4m3(float amax, float& inv) {
    u8 sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        float ratio = amax * (1.0f / 448.0f);
        u32 bits = __float_as_uint(ratio);
        i32 e = (i32)((bits >> 23) & 0xffu) - 127 + ((bits & 0x7fffffu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (u8)(e + 127);
        inv = (sb == 0u) ? __uint_as_float(0x7f000000u) : __uint_as_float((u32)(254u - (u32)sb) << 23);
    }
    return sb;
}

__device__ __forceinline__ void ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
#else
    (void)dst;
    (void)src;
#endif
}

__device__ __forceinline__ void cp_async16_zfill(void* dst, const void* src, i32 src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
#else
    (void)dst;
    (void)src;
    (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void cta_mbarrier_init(u64* barrier, u32 arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(barrier)), "r"(arrivals) : "memory");
}

__device__ __forceinline__ void cta_mbarrier_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void cta_mbarrier_wait(u64* barrier, u32 phase) {
    const u32 ticks = 0x989680u;
    asm volatile(
        "{\n"
        ".reg .pred done;\n"
        "wait_loop_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
        "@done bra wait_done_%=;\n"
        "bra wait_loop_%=;\n"
        "wait_done_%=:\n"
        "}\n"
        :: "r"(smem_u32(barrier)), "r"(phase), "r"(ticks) : "memory");
}

__device__ __forceinline__ void cta_mbarrier_arrive(u64* barrier) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(barrier)) : "memory");
}

__device__ __forceinline__ void cta_mbarrier_arrive_expect_tx(u64* barrier, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(barrier)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cta_fence_reads_before_refill() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

struct __align__(64) TmaDesc {
    u64 w[16];
};

__device__ __forceinline__ void tma_load_2d(
    void* dst, const TmaDesc* map, i32 c0, i32 c1, u64* barrier
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(barrier)) : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* dst, const TmaDesc* map, i32 c0, i32 c1, i32 c2, u64* barrier
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(barrier)) : "memory");
}

__device__ __forceinline__ u32 mx_e4m3x2_half2(u32 w) {
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((u16)(w & 0xffffu)));
    return h2;
}

__device__ __forceinline__ void mx_s8x4_half2(u32 w, u32& lo, u32& hi) {
    u32 shifted = w ^ 0x80808080u;
    u32 p0 = __byte_perm(shifted, 0x6464u, 0x5140u);
    u32 p1 = __byte_perm(shifted, 0x6464u, 0x5342u);
    const u32 bias = 0x64806480u;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(lo) : "r"(p0), "r"(bias));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(hi) : "r"(p1), "r"(bias));
}

__device__ __forceinline__ void mx_mma_f16_k16(
    float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1, const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
#endif
}

__device__ __forceinline__ void mma_mx_e4m3(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1, u32 sfa, u32 sfb, u16 bid
) {
    const u16 tid = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bid), "h"(tid), "r"(sfb), "h"(bid), "h"(tid));
}

template <int KS>
__device__ __forceinline__ void mma_mx_w4a8(
    float* c, const u32* a, u32 b0, u32 b1, u32 sfa, u32 sfb
) {
    constexpr u16 kBid = (u16)KS;
    constexpr u16 kTid = 0u;
    constexpr u16 sc_byte = 0u;
    constexpr u16 sc_lane = (u16)KS;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(sc_byte), "h"(sc_lane));
}

__device__ __forceinline__ void mma_s8_16832(
    i32 (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ i32 dp4a_s8(i32 a, i32 b, i32 c) {
    i32 d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ void quad_transpose(u32 (&w)[4], i32 q) {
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

__device__ __forceinline__ i32 sw128(i32 row, i32 byte_off) {
    return (row << 7) + (byte_off ^ ((row & 7) << 4));
}

__device__ __forceinline__ void store_mxfp8_4(
    float4 v, i64 r, i64 cols, i32 g, i32 lane, u8* __restrict__ codes, u8* __restrict__ scales
) {
    i32 col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (i32 m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    float inv;
    u8 sb = block_scale_e4m3(amax, inv);
    u16 p0 = f32x2_to_fp8x2_e4m3(v.x * inv, v.y * inv);
    u16 p1 = f32x2_to_fp8x2_e4m3(v.z * inv, v.w * inv);
    *(u32*)(codes + r * cols + col) = (u32)p0 | ((u32)p1 << 16);
    u32 s0 = __shfl_sync(0xffffffffu, (u32)sb, 0);
    u32 s1 = __shfl_sync(0xffffffffu, (u32)sb, 8);
    u32 s2 = __shfl_sync(0xffffffffu, (u32)sb, 16);
    u32 s3 = __shfl_sync(0xffffffffu, (u32)sb, 24);
    if (lane == 0) {
        *(u32*)(scales + r * (cols >> 5) + (g << 2)) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

extern "C" __global__ void mxfp8_quantize_planes_f32(
    const float* __restrict__ x,
    const u32* __restrict__ row_ids,
    u8* __restrict__ codes,
    u8* __restrict__ scales,
    u32 rows,
    u32 cols,
    u32 ld,
    u32 pdl
) {
    pdl_wait(pdl);
    i32 gpr = (i32)(cols >> 7);
    i32 g = (i32)blockIdx.x * (i32)(blockDim.x >> 5) + (i32)(threadIdx.x >> 5);
    i64 r = (i64)blockIdx.y;
    if (r >= (i64)rows || g >= gpr) {
        pdl_launch_dependents(pdl);
        return;
    }
    i32 lane = (i32)(threadIdx.x & 31u);
    i32 col = (g << 7) + (lane << 2);
    i64 src = row_ids ? (i64)row_ids[r] : r;
    float4 v = *(const float4*)(x + src * (i64)ld + col);
    store_mxfp8_4(v, r, (i64)cols, g, lane, codes, scales);
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mxfp8_quantize_planes_bf16(
    const u16* __restrict__ x,
    const u32* __restrict__ row_ids,
    u8* __restrict__ codes,
    u8* __restrict__ scales,
    u32 rows,
    u32 cols,
    u32 ld,
    u32 pdl
) {
    pdl_wait(pdl);
    i32 gpr = (i32)(cols >> 7);
    i32 g = (i32)blockIdx.x * (i32)(blockDim.x >> 5) + (i32)(threadIdx.x >> 5);
    i64 r = (i64)blockIdx.y;
    if (r >= (i64)rows || g >= gpr) {
        pdl_launch_dependents(pdl);
        return;
    }
    i32 lane = (i32)(threadIdx.x & 31u);
    i32 col = (g << 7) + (lane << 2);
    i64 src = row_ids ? (i64)row_ids[r] : r;
    uint2 raw = *(const uint2*)(x + src * (i64)ld + col);
    float4 v = make_float4(
        bf16_to_f32((u16)(raw.x & 0xffffu)),
        bf16_to_f32((u16)(raw.x >> 16)),
        bf16_to_f32((u16)(raw.y & 0xffffu)),
        bf16_to_f32((u16)(raw.y >> 16))
    );
    store_mxfp8_4(v, r, (i64)cols, g, lane, codes, scales);
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void gdp_gate_norm_planes(
    const float* __restrict__ o,
    const float* __restrict__ z,
    const float* __restrict__ norm_weight,
    u8* __restrict__ out_codes,
    u8* __restrict__ out_scales,
    float* __restrict__ out_f32,
    u32 num_tokens,
    u32 n_heads,
    u32 z_stride,
    float eps,
    u32 pdl
) {
    pdl_wait(pdl);
    i32 gpr = (i32)(n_heads >> 1);
    i32 g = (i32)blockIdx.x * (i32)(blockDim.x >> 5) + (i32)(threadIdx.x >> 5);
    i64 r = (i64)blockIdx.y;
    if (r >= (i64)num_tokens || g >= gpr) {
        pdl_launch_dependents(pdl);
        return;
    }
    i32 lane = (i32)(threadIdx.x & 31u);
    i32 cols = (i32)(n_heads << 6);
    i32 col = (g << 7) + (lane << 2);
    i64 o_off = r * (i64)cols + (i64)col;
    i64 z_off = r * (i64)z_stride + (i64)col;
    float4 o4 = *(const float4*)(o + o_off);
    float4 z4 = ((z_stride & 3u) == 0u)
        ? *(const float4*)(z + z_off)
        : make_float4(z[z_off], z[z_off + 1], z[z_off + 2], z[z_off + 3]);
    float4 w4 = __ldg((const float4*)(norm_weight + col));
    auto silu = [](float x) -> float { return x / (1.0f + expf(-x)); };
    float t0 = o4.x * silu(z4.x);
    float t1 = o4.y * silu(z4.y);
    float t2 = o4.z * silu(z4.z);
    float t3 = o4.w * silu(z4.w);
    float sq = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3;
    u32 hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
    for (i32 m = 8; m >= 1; m >>= 1) sq += __shfl_xor_sync(hmask, sq, m);
    float inv = rsqrtf(sq * (1.0f / 64.0f) + eps);
    float4 v = make_float4(t0 * inv * w4.x, t1 * inv * w4.y, t2 * inv * w4.z, t3 * inv * w4.w);
    if (out_f32) {
        *(float4*)(out_f32 + o_off) = v;
    }
    store_mxfp8_4(v, r, (i64)cols, g, lane, out_codes, out_scales);
    pdl_launch_dependents(pdl);
}

struct __align__(64) Mx8DenseTmaArgs {
    TmaDesc tm_act;
    TmaDesc tm_w;
    TmaDesc tm_w_sc;
    const u8* a_scale;
    void* dst;
    u8* relu2_scales;
    u64 ld_dst;
    float relu2_cap;
    i32 ntok;
    i32 n_rows;
    i32 tok_tiles;
    i32 row_tiles;
    i32 group;
    i32 k_tiles;
    i32 tiles;
    i32 bf16;
    i32 wide;
    u32 pdl;
    u32 _pad[3];
};

static_assert(sizeof(Mx8DenseTmaArgs) == 512, "Mx8DenseTmaArgs size mismatch");

template <bool RELU2, bool PAIRS = false>
__device__ __forceinline__ void mx8_dense_tma_impl(
    const Mx8DenseTmaArgs& p, i32 cta, i32 ctas, u8* raw
) {
    static_assert(!(RELU2 && PAIRS), "RELU2 and PAIRS are mutually exclusive");
    constexpr i32 BT = 192;
    constexpr i32 BR = 128;
    constexpr i32 BK = 128;
    constexpr i32 ST = 2;
    constexpr i32 BLK = 132;
    constexpr i32 BW = 144;
    constexpr i32 WT = 3;
    constexpr i32 WR = 4;
    constexpr i32 NT = WT * WR * 32 + 32;
    constexpr i32 WTOK = BT / WT;
    constexpr i32 WROW = BR / WR;
    constexpr i32 MT = WTOK / 16;
    constexpr i32 MR = WROW / 8;
    constexpr i32 ACT = ST * BT * BK;
    constexpr i32 WGT = ST * BR * BW;

    pdl_wait(p.pdl);

    u8* act = raw;
    u8* wt = raw + ACT;
    u64* full = (u64*)(raw + ACT + WGT);
    u64* empty = full + ST;

    auto get_tile = [&](i32 b, i32& row0, i32& tok0) {
        i32 first = (b / (p.group * p.row_tiles)) * p.group;
        i32 gsz = p.tok_tiles - first < p.group ? (p.tok_tiles - first) : p.group;
        i32 in = b - first * p.row_tiles;
        i32 rt = in / gsz;
        i32 tt = first + (in - rt * gsz);
        row0 = rt * BR;
        tok0 = tt * BT;
    };

    if (threadIdx.x == 0u) {
#pragma unroll
        for (i32 s = 0; s < ST; ++s) {
            cta_mbarrier_init(full + s, 1u);
            cta_mbarrier_init(empty + s, (u32)(WT * WR));
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    if ((i32)threadIdx.x >= NT - 32) {
        if ((i32)threadIdx.x == NT - 32) {
            i32 n = 0;
            for (i32 b = cta; b < p.tiles; b += ctas) {
                i32 row0, tok0;
                get_tile(b, row0, tok0);
                for (i32 kt = 0; kt < p.k_tiles; ++kt, ++n) {
                    i32 st = n & 1;
                    cta_mbarrier_wait(empty + st, 1u ^ ((u32)(n >> 1) & 1u));
                    if constexpr (PAIRS) {
                        cta_mbarrier_arrive_expect_tx(full + st, (u32)(BT * BK + 16384 + 512));
                        tma_load_2d(act + st * BT * BK, &p.tm_act, kt * BK, tok0, full + st);
                        tma_load_3d(wt + st * BR * BW, &p.tm_w, 0, kt * 16, row0 >> 4, full + st);
                        tma_load_2d(wt + st * BR * BW + 16384, &p.tm_w_sc, kt * 64, row0 >> 4, full + st);
                    } else {
                        cta_mbarrier_arrive_expect_tx(full + st, (u32)(BT * BK + BR * BW));
                        tma_load_2d(act + st * BT * BK, &p.tm_act, kt * BK, tok0, full + st);
                        tma_load_2d(wt + st * BR * BW, &p.tm_w, (kt * BLK) & ~15, row0, full + st);
                    }
                }
            }
        }
        return;
    }

    i32 tid = (i32)threadIdx.x;
    i32 lane = tid & 31;
    i32 warp = tid >> 5;
    i32 wtk = warp / WR;
    i32 wrw = warp % WR;
    i32 am = lane >> 3;
    i32 a_row = (lane & 7) + ((am & 1) << 3);
    i32 a_col = (am >> 1) * 16;
    i32 g = lane >> 2;
    i32 q = lane & 3;
    i32 sfa_row = ((lane & 1) << 3) | g;
    i32 a_words = p.k_tiles;
    i32 n = 0;

    for (i32 b = cta; b < p.tiles; b += ctas) {
        i32 row0, tok0;
        get_tile(b, row0, tok0);
        i32 tok_a = tok0 + wtk * WTOK + sfa_row;
        const u32* sa_ptr = (const u32*)p.a_scale + (i64)tok_a * a_words;
        i32 sa_live = p.ntok > tok_a ? ((p.ntok - tok_a + 15) / 16) : 0;
        if (sa_live > MT) sa_live = MT;
        u32 sfa_next[MT];
#pragma unroll
        for (i32 mt = 0; mt < MT; ++mt) {
            sfa_next[mt] = (mt < sa_live) ? __ldg(sa_ptr + (i64)mt * 16 * a_words) : 0u;
        }
        float acc[MT][MR][4];
#pragma unroll
        for (i32 mt = 0; mt < MT; ++mt)
#pragma unroll
            for (i32 mr = 0; mr < MR; ++mr)
#pragma unroll
                for (i32 l = 0; l < 4; ++l) acc[mt][mr][l] = 0.0f;

        for (i32 kt = 0; kt < p.k_tiles; ++kt, ++n) {
            i32 st = n & 1;
            u32 sfa[MT];
#pragma unroll
            for (i32 mt = 0; mt < MT; ++mt) {
                sfa[mt] = sfa_next[mt];
                if (kt + 1 < p.k_tiles) {
                    sfa_next[mt] = (mt < sa_live) ? __ldg(sa_ptr + (i64)mt * 16 * a_words + kt + 1) : 0u;
                }
            }
            cta_mbarrier_wait(full + st, (u32)(n >> 1) & 1u);
            const u8* as = act + st * BT * BK;
            const u8* ws = 0;
            u32 sfb[MR];
            if constexpr (PAIRS) {
                const u8* ws_sc = wt + st * BR * BW + 16384;
#pragma unroll
                for (i32 ti = 0; ti < MR / 2; ++ti) {
                    const u8* sp = ws_sc + (wrw * (MR / 2) + ti) * 64 + 2 * g;
                    u32 v0 = (u32)sp[0] | ((u32)sp[16] << 8) | ((u32)sp[32] << 16) | ((u32)sp[48] << 24);
                    u32 v1 = (u32)sp[1] | ((u32)sp[17] << 8) | ((u32)sp[33] << 16) | ((u32)sp[49] << 24);
                    sfb[2 * ti + 0] = sanitize_ue8m0_x4(v0);
                    sfb[2 * ti + 1] = sanitize_ue8m0_x4(v1);
                }
            } else {
                ws = wt + st * BR * BW + (wrw * WROW + g) * BW + ((kt * BLK) & 15);
#pragma unroll
                for (i32 mr = 0; mr < MR; ++mr) {
                    u32 v = *(const u32*)(ws + mr * 8 * BW);
                    sfb[mr] = sanitize_ue8m0_x4(v);
                }
            }

            u32 af[2][MT][4];
            u32 bf[2][MR][2];

            auto load_k = [&](i32 ks, u32 (&a_f)[MT][4], u32 (&b_f)[MR][2]) {
#pragma unroll
                for (i32 mt = 0; mt < MT; ++mt) {
                    ldmatrix_x4(
                        a_f[mt][0], a_f[mt][1], a_f[mt][2], a_f[mt][3],
                        smem_u32(as + sw128(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col))
                    );
                }
                if constexpr (PAIRS) {
                    const u8* ws_cd = wt + st * BR * BW;
#pragma unroll
                    for (i32 ti = 0; ti < MR / 2; ++ti) {
                        const u32* w = (const u32*)(ws_cd + (wrw * (MR / 2) + ti) * 2048 + ks * 512 + 32 * q + 4 * g);
                        u32 w0 = w[0];
                        u32 w1 = w[32];
                        u32 w2 = w[64];
                        u32 w3 = w[96];
                        b_f[2 * ti + 0][0] = __byte_perm(w0, w1, 0x5410u);
                        b_f[2 * ti + 0][1] = __byte_perm(w2, w3, 0x5410u);
                        b_f[2 * ti + 1][0] = __byte_perm(w0, w1, 0x7632u);
                        b_f[2 * ti + 1][1] = __byte_perm(w2, w3, 0x7632u);
                    }
                } else {
#pragma unroll
                    for (i32 mr = 0; mr < MR; ++mr) {
                        const u8* r = ws + mr * 8 * BW + 4 + ks * 32 + 4 * q;
                        b_f[mr][0] = *(const u32*)r;
                        b_f[mr][1] = *(const u32*)(r + 16);
                    }
                }
            };

            load_k(0, af[0], bf[0]);
#pragma unroll
            for (i32 ks = 0; ks < 4; ++ks) {
                i32 slot = ks & 1;
                if (ks + 1 < 4) load_k(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
                for (i32 mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (i32 mr = 0; mr < MR; ++mr) {
                        mma_mx_e4m3(acc[mt][mr], af[slot][mt], bf[slot][mr][0], bf[slot][mr][1],
                                    sfa[mt], sfb[mr], (u16)ks);
                    }
                }
            }
            cta_fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) cta_mbarrier_arrive(empty + st);
        }

        i32 rw = row0 + wrw * WROW;
        if constexpr (RELU2) {
            float cap = p.relu2_cap;
            float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
            i64 F = (i64)p.n_rows;
            i32 blk0 = rw >> 5;
            u8* out_codes = (u8*)p.dst;
#pragma unroll
            for (i32 mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (i32 h = 0; h < 2; ++h) {
                    i32 tk = tok0 + wtk * WTOK + mt * 16 + g + h * 8;
                    bool live = tk < p.ntok;
                    float v[8];
                    float amax = 0.0f;
#pragma unroll
                    for (i32 r = 0; r < 4; ++r) {
#pragma unroll
                        for (i32 e = 0; e < 2; ++e) {
                            float x = acc[mt][r][2 * h + e];
                            float sq = 0.0f;
                            if (x > 0.0f && cap > 0.0f) {
                                float t;
                                asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_cap));
                                float c = cap * t;
                                sq = c * c;
                            }
                            v[2 * r + e] = sq;
                            amax = fmaxf(amax, sq);
                        }
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    float inv;
                    u8 sb = block_scale_e4m3(amax, inv);
                    u32 pp[4];
#pragma unroll
                    for (i32 r = 0; r < 4; ++r) {
                        pp[r] = (u32)f32x2_to_fp8x2_e4m3(v[2 * r] * inv, v[2 * r + 1] * inv);
                    }
                    u32 odd_q = (u32)(q & 1);
                    u32 y01 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[0] : pp[1], 1);
                    u32 r01 = odd_q ? (y01 | (pp[1] << 16)) : (pp[0] | (y01 << 16));
                    u32 y23 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[2] : pp[3], 1);
                    u32 r23 = odd_q ? (y23 | (pp[3] << 16)) : (pp[2] | (y23 << 16));
                    bool hi_q = (q & 2) != 0;
                    u32 got = __shfl_xor_sync(0xffffffffu, hi_q ? r01 : r23, 2);
                    uint2 packed = hi_q ? make_uint2(got, r23) : make_uint2(r01, got);
                    if (live && rw + q * 8 + 7 < p.n_rows) {
                        *(uint2*)(out_codes + (i64)tk * F + rw + q * 8) = packed;
                    }
                    if (live && q == 0 && rw + 32 <= p.n_rows) {
                        p.relu2_scales[(i64)tk * (F >> 5) + blk0] = sb;
                    }
                }
            }
        } else {
#pragma unroll
            for (i32 mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (i32 h = 0; h < 2; ++h) {
                    i32 tk = tok0 + wtk * WTOK + mt * 16 + g + h * 8;
                    if (p.wide) {
                        if (p.bf16) {
#pragma unroll
                            for (i32 j = 0; j < MR; j += 4) {
                                u32 w[4];
#pragma unroll
                                for (i32 i = 0; i < 4; ++i) {
                                    w[i] = f32x2_to_bf16x2(acc[mt][j + i][2 * h], acc[mt][j + i][2 * h + 1]);
                                }
                                quad_transpose(w, q);
                                i32 r = rw + (j + q) * 8;
                                if (tk >= p.ntok || r + 7 >= p.n_rows) continue;
                                *(uint4*)((u16*)p.dst + (i64)tk * (i64)p.ld_dst + r) =
                                    make_uint4(w[0], w[1], w[2], w[3]);
                            }
                        } else {
#pragma unroll
                            for (i32 j = 0; j < MR; j += 2) {
                                bool odd = (q & 1) != 0;
                                float2 v0 = make_float2(acc[mt][j][2 * h], acc[mt][j][2 * h + 1]);
                                float2 v1 = make_float2(acc[mt][j + 1][2 * h], acc[mt][j + 1][2 * h + 1]);
                                float2 send = odd ? v0 : v1;
                                float2 got = make_float2(
                                    __shfl_xor_sync(0xffffffffu, send.x, 1),
                                    __shfl_xor_sync(0xffffffffu, send.y, 1)
                                );
                                float4 o = odd
                                    ? make_float4(got.x, got.y, v1.x, v1.y)
                                    : make_float4(v0.x, v0.y, got.x, got.y);
                                i32 r = rw + (j + (odd ? 1 : 0)) * 8 + 4 * (q >> 1);
                                if (tk >= p.ntok || r + 3 >= p.n_rows) continue;
                                *(float4*)((float*)p.dst + (i64)tk * (i64)p.ld_dst + r) = o;
                            }
                        }
                        continue;
                    }
                    if (tk >= p.ntok) continue;
#pragma unroll
                    for (i32 mr = 0; mr < MR; ++mr) {
                        i32 r = rw + mr * 8 + 2 * q;
                        if (r + 1 < p.n_rows) {
                            if (p.bf16) {
                                u16* dp = (u16*)p.dst + (i64)tk * (i64)p.ld_dst + r;
                                if ((((u64)dp) & 3ull) == 0ull) {
                                    *(u32*)dp = f32x2_to_bf16x2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                                } else {
                                    dp[0] = f32_to_bf16(acc[mt][mr][2 * h]);
                                    dp[1] = f32_to_bf16(acc[mt][mr][2 * h + 1]);
                                }
                            } else {
                                float* dp = (float*)p.dst + (i64)tk * (i64)p.ld_dst + r;
                                if ((((u64)dp) & 7ull) == 0ull) {
                                    *(float2*)dp = make_float2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                                } else {
                                    dp[0] = acc[mt][mr][2 * h];
                                    dp[1] = acc[mt][mr][2 * h + 1];
                                }
                            }
                        } else if (r < p.n_rows) {
                            if (p.bf16) {
                                ((u16*)p.dst)[(i64)tk * (i64)p.ld_dst + r] = f32_to_bf16(acc[mt][mr][2 * h]);
                            } else {
                                ((float*)p.dst)[(i64)tk * (i64)p.ld_dst + r] = acc[mt][mr][2 * h];
                            }
                        }
                    }
                }
            }
        }
    }
    pdl_launch_dependents(p.pdl);
}

extern "C" __global__ __launch_bounds__(416, 1) void mx8_dense_tma(
    const __grid_constant__ Mx8DenseTmaArgs p
) {
    extern __shared__ __align__(1024) u8 raw[];
    mx8_dense_tma_impl<false, false>(p, (i32)blockIdx.x, (i32)gridDim.x, raw);
}

extern "C" __global__ __launch_bounds__(416, 1) void mx8_dense_tma_paired(
    const __grid_constant__ Mx8DenseTmaArgs p
) {
    extern __shared__ __align__(1024) u8 raw[];
    mx8_dense_tma_impl<false, true>(p, (i32)blockIdx.x, (i32)gridDim.x, raw);
}

extern "C" __global__ __launch_bounds__(416, 1) void mx8_dense_tma_relu2(
    const __grid_constant__ Mx8DenseTmaArgs p
) {
    extern __shared__ __align__(1024) u8 raw[];
    mx8_dense_tma_impl<true, false>(p, (i32)blockIdx.x, (i32)gridDim.x, raw);
}

template <bool RELU2, bool PAIRS = false>
__device__ __forceinline__ void mx8_dense_cpasync_impl(
    const u8* __restrict__ a_codes,
    const u8* __restrict__ a_scales,
    const u8* __restrict__ w_src,
    void* __restrict__ dst,
    u8* __restrict__ relu2_scales,
    u64 ld_dst,
    float relu2_cap,
    i32 ntok,
    i32 n_rows,
    i32 k_cols,
    i32 bf16,
    u32 pdl
) {
    constexpr i32 BT = 128;
    constexpr i32 BR = 128;
    constexpr i32 BK = 128;
    constexpr i32 NS = 2;
    constexpr i32 BLK = 132;
    constexpr i32 BW = 144;
    constexpr i32 A_CODE = BT * BK;
    constexpr i32 A_SC = BT * 4;
    constexpr i32 A_STAGE = A_CODE + A_SC;
    constexpr i32 B_STAGE = BR * BW;

    pdl_wait(pdl);

    extern __shared__ __align__(1024) u8 smem[];

    i32 tok_tiles = (ntok + BT - 1) / BT;
    i32 row_tiles = (n_rows + BR - 1) / BR;
    i32 lin = (i32)blockIdx.x;
    i32 group = 8;
    i32 first_g = (lin / (group * row_tiles)) * group;
    i32 gsz = tok_tiles - first_g < group ? (tok_tiles - first_g) : group;
    i32 in_g = lin - first_g * row_tiles;
    i32 rb = in_g / gsz;
    i32 tt = first_g + (in_g - rb * gsz);
    i32 tok0 = tt * BT;
    i32 row0 = rb * BR;
    if (tok0 >= ntok || row0 >= n_rows) {
        pdl_launch_dependents(pdl);
        return;
    }

    i32 nkt = k_cols / BK;
    u64 row_bytes = (u64)nkt * (u64)BLK;
    const u8* w_end = w_src + (u64)n_rows * row_bytes;
    i32 tid = (i32)threadIdx.x;
    i32 lane = tid & 31;
    i32 warp = tid >> 5;
    i32 wm = warp >> 2;
    i32 wn = warp & 3;
    i32 g = lane >> 2;
    i32 q = lane & 3;
    i32 a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    i32 a_col = ((lane >> 4) & 1) * 16;
    i32 sfa_row = ((lane & 1) << 3) | g;

    u32 b_mod16[4];
#pragma unroll
    for (i32 r = 0; r < 4; ++r) {
        i32 gr = row0 + wn * 32 + r * 8 + g;
        i32 gr_cl = gr < n_rows ? gr : (n_rows - 1);
        const u8* base_r = w_src + (u64)gr_cl * row_bytes;
        b_mod16[r] = (u32)(((u64)base_r) & 15ull);
    }

    auto load_stage = [&](i32 st, i32 kt) {
        u8* as = smem + st * A_STAGE;
        u8* bs = smem + NS * A_STAGE + st * B_STAGE;
#pragma unroll
        for (i32 j = 0; j < 4; ++j) {
            i32 i = tid + j * 256;
            i32 r = i >> 3;
            i32 seg = i & 7;
            i32 tk = tok0 + r;
            if (tk < ntok) {
                cp_async16(as + sw128(r, seg << 4), a_codes + (u64)tk * (u64)k_cols + (u64)kt * BK + (seg << 4));
            } else {
                cp_async16_zfill(as + sw128(r, seg << 4), a_codes, 0);
            }
        }
        if (tid < BT) {
            i32 tk = tok0 + tid;
            if (tk < ntok) {
                cp_async4(as + A_CODE + tid * 4, a_scales + (u64)tk * (u64)(k_cols >> 5) + (u64)kt * 4);
            } else {
                *(u32*)(as + A_CODE + tid * 4) = 0u;
            }
        }
        if constexpr (PAIRS) {
            u64 tile_stride = 16ull * row_bytes;
            i32 n_ptiles = n_rows >> 4;
#pragma unroll
            for (i32 j = 0; j < 4; ++j) {
                i32 idx = tid + j * 256;
                i32 tl = idx >> 7;
                i32 part = idx & 127;
                i32 gt = (row0 >> 4) + tl;
                u8* dst_p = bs + tl * 2048 + (part << 4);
                if (gt < n_ptiles) {
                    const u8* src_p = w_src + (u64)gt * tile_stride + (u64)kt * 2048ull + (u64)(part << 4);
                    if ((((u64)src_p) & 15ull) == 0ull) {
                        cp_async16(dst_p, src_p);
                    } else {
                        for (i32 b = 0; b < 16; ++b) dst_p[b] = src_p[b];
                    }
                } else {
                    cp_async16_zfill(dst_p, w_src, 0);
                }
            }
            if (tid < 32) {
                i32 tl = tid >> 2;
                i32 part = tid & 3;
                i32 gt = (row0 >> 4) + tl;
                u8* dst_p = bs + 16384 + tl * 64 + (part << 4);
                if (gt < n_ptiles) {
                    const u8* src_p = w_src + (u64)gt * tile_stride + 16ull * (u64)k_cols + (u64)kt * 64ull + (u64)(part << 4);
                    if ((((u64)src_p) & 15ull) == 0ull) {
                        cp_async16(dst_p, src_p);
                    } else {
                        for (i32 b = 0; b < 16; ++b) dst_p[b] = src_p[b];
                    }
                } else {
                    cp_async16_zfill(dst_p, w_src, 0);
                }
            }
        } else {
            constexpr i32 copies = BW / 16;
            for (i32 i = tid; i < BR * copies; i += 256) {
                i32 r = i / copies;
                i32 part = i - r * copies;
                i32 gr = row0 + r;
                u8* dst_p = bs + r * BW + part * 16;
                if (gr < n_rows) {
                    const u8* src = w_src + (u64)gr * row_bytes + (u64)kt * BLK;
                    const u8* src_al = (const u8*)(((u64)src) & ~15ull);
                    const u8* seg_p = src_al + part * 16;
                    if (seg_p + 16 <= w_end && seg_p >= w_src) {
                        cp_async16(dst_p, seg_p);
                    } else if (seg_p < w_end && seg_p >= w_src) {
                        cp_async16_zfill(dst_p, seg_p, (i32)(w_end - seg_p));
                    } else {
                        cp_async16_zfill(dst_p, w_src, 0);
                    }
                } else {
                    cp_async16_zfill(dst_p, w_src, 0);
                }
            }
        }
        cp_commit();
    };

    float acc[4][4][4];
#pragma unroll
    for (i32 mt = 0; mt < 4; ++mt)
#pragma unroll
        for (i32 r = 0; r < 4; ++r)
#pragma unroll
            for (i32 l = 0; l < 4; ++l) acc[mt][r][l] = 0.0f;

    if (nkt > 0) load_stage(0, 0);

    for (i32 kt = 0; kt < nkt; ++kt) {
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < nkt) load_stage((kt + 1) & 1, kt + 1);

        i32 st = kt & 1;
        const u8* as = smem + st * A_STAGE;
        const u8* bs = smem + NS * A_STAGE + st * B_STAGE;
        const u32* asc = (const u32*)(as + A_CODE);

        u32 sfa[4];
#pragma unroll
        for (i32 mt = 0; mt < 4; ++mt) sfa[mt] = asc[wm * 64 + mt * 16 + sfa_row];

        u32 sfb[4];
        const u8* bp[4];
        if constexpr (PAIRS) {
            const u8* ws_sc = bs + 16384;
#pragma unroll
            for (i32 ti = 0; ti < 2; ++ti) {
                const u8* sp = ws_sc + (wn * 2 + ti) * 64 + 2 * g;
                u32 v0 = (u32)sp[0] | ((u32)sp[16] << 8) | ((u32)sp[32] << 16) | ((u32)sp[48] << 24);
                u32 v1 = (u32)sp[1] | ((u32)sp[17] << 8) | ((u32)sp[33] << 16) | ((u32)sp[49] << 24);
                sfb[2 * ti + 0] = sanitize_ue8m0_x4(v0);
                sfb[2 * ti + 1] = sanitize_ue8m0_x4(v1);
                bp[2 * ti + 0] = 0;
                bp[2 * ti + 1] = 0;
            }
        } else {
#pragma unroll
            for (i32 r = 0; r < 4; ++r) {
                i32 sr = wn * 32 + r * 8 + g;
                i32 pad = (i32)((b_mod16[r] + (u32)(kt * BLK)) & 15u);
                const u8* p = bs + sr * BW + pad;
                bp[r] = p + 4;
                u32 v = *(const u32*)p;
                sfb[r] = sanitize_ue8m0_x4(v);
            }
        }

#pragma unroll
        for (i32 ks = 0; ks < 4; ++ks) {
            u32 af[4][4];
#pragma unroll
            for (i32 mt = 0; mt < 4; ++mt) {
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                            smem_u32(as + sw128(wm * 64 + mt * 16 + a_row, ks * 32 + a_col)));
            }
            if constexpr (PAIRS) {
#pragma unroll
                for (i32 ti = 0; ti < 2; ++ti) {
                    const u32* w = (const u32*)(bs + (wn * 2 + ti) * 2048 + ks * 512 + 32 * q + 4 * g);
                    u32 w0 = w[0];
                    u32 w1 = w[32];
                    u32 w2 = w[64];
                    u32 w3 = w[96];
                    u32 b00 = __byte_perm(w0, w1, 0x5410u);
                    u32 b01 = __byte_perm(w2, w3, 0x5410u);
                    u32 b10 = __byte_perm(w0, w1, 0x7632u);
                    u32 b11 = __byte_perm(w2, w3, 0x7632u);
#pragma unroll
                    for (i32 mt = 0; mt < 4; ++mt) {
                        mma_mx_e4m3(acc[mt][2 * ti + 0], af[mt], b00, b01, sfa[mt], sfb[2 * ti + 0], (u16)ks);
                        mma_mx_e4m3(acc[mt][2 * ti + 1], af[mt], b10, b11, sfa[mt], sfb[2 * ti + 1], (u16)ks);
                    }
                }
            } else {
#pragma unroll
                for (i32 r = 0; r < 4; ++r) {
                    const u8* qp = bp[r] + ks * 32;
                    u32 b0 = *(const u32*)(qp + 4 * q);
                    u32 b1 = *(const u32*)(qp + 16 + 4 * q);
#pragma unroll
                    for (i32 mt = 0; mt < 4; ++mt) {
                        mma_mx_e4m3(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r], (u16)ks);
                    }
                }
            }
        }
    }

    i32 rw = row0 + wn * 32;
    if constexpr (RELU2) {
        float cap = relu2_cap;
        float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
        i64 F = (i64)n_rows;
        i32 blk = rw >> 5;
        u8* out_codes = (u8*)dst;
#pragma unroll
        for (i32 mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (i32 h = 0; h < 2; ++h) {
                i32 tk = tok0 + wm * 64 + mt * 16 + g + h * 8;
                bool live = tk < ntok;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (i32 r = 0; r < 4; ++r) {
#pragma unroll
                    for (i32 e = 0; e < 2; ++e) {
                        float x = acc[mt][r][2 * h + e];
                        float sq = 0.0f;
                        if (x > 0.0f && cap > 0.0f) {
                            float t;
                            asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_cap));
                            float c = cap * t;
                            sq = c * c;
                        }
                        v[2 * r + e] = sq;
                        amax = fmaxf(amax, sq);
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                float inv;
                u8 sb = block_scale_e4m3(amax, inv);
                u32 pp[4];
#pragma unroll
                for (i32 r = 0; r < 4; ++r) {
                    pp[r] = (u32)f32x2_to_fp8x2_e4m3(v[2 * r] * inv, v[2 * r + 1] * inv);
                }
                u32 odd_q = (u32)(q & 1);
                u32 y01 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[0] : pp[1], 1);
                u32 r01 = odd_q ? (y01 | (pp[1] << 16)) : (pp[0] | (y01 << 16));
                u32 y23 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[2] : pp[3], 1);
                u32 r23 = odd_q ? (y23 | (pp[3] << 16)) : (pp[2] | (y23 << 16));
                bool hi_q = (q & 2) != 0;
                u32 got = __shfl_xor_sync(0xffffffffu, hi_q ? r01 : r23, 2);
                uint2 packed = hi_q ? make_uint2(got, r23) : make_uint2(r01, got);
                if (live && rw + q * 8 + 7 < n_rows) {
                    *(uint2*)(out_codes + (i64)tk * F + rw + q * 8) = packed;
                }
                if (live && q == 0 && rw + 32 <= n_rows) {
                    relu2_scales[(i64)tk * (F >> 5) + blk] = sb;
                }
            }
        }
    } else {
#pragma unroll
        for (i32 mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (i32 h = 0; h < 2; ++h) {
                i32 tk = tok0 + wm * 64 + mt * 16 + g + h * 8;
                if (tk >= ntok) continue;
#pragma unroll
                for (i32 r = 0; r < 4; ++r) {
                    i32 col = rw + r * 8 + 2 * q;
                    if (col + 1 < n_rows) {
                        if (bf16) {
                            u16* dp = (u16*)dst + (i64)tk * (i64)ld_dst + col;
                            if ((((u64)dp) & 3ull) == 0ull) {
                                *(u32*)dp = f32x2_to_bf16x2(acc[mt][r][2 * h], acc[mt][r][2 * h + 1]);
                            } else {
                                dp[0] = f32_to_bf16(acc[mt][r][2 * h]);
                                dp[1] = f32_to_bf16(acc[mt][r][2 * h + 1]);
                            }
                        } else {
                            float* dp = (float*)dst + (i64)tk * (i64)ld_dst + col;
                            if ((((u64)dp) & 7ull) == 0ull) {
                                *(float2*)dp = make_float2(acc[mt][r][2 * h], acc[mt][r][2 * h + 1]);
                            } else {
                                dp[0] = acc[mt][r][2 * h];
                                dp[1] = acc[mt][r][2 * h + 1];
                            }
                        }
                    } else if (col < n_rows) {
                        if (bf16) {
                            ((u16*)dst)[(i64)tk * (i64)ld_dst + col] = f32_to_bf16(acc[mt][r][2 * h]);
                        } else {
                            ((float*)dst)[(i64)tk * (i64)ld_dst + col] = acc[mt][r][2 * h];
                        }
                    }
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 1) void mx8_dense_cpasync(
    const u8* __restrict__ a_codes, const u8* __restrict__ a_scales,
    const u8* __restrict__ w_src, void* __restrict__ dst,
    u64 ld_dst, i32 ntok, i32 n_rows, i32 k_cols, i32 bf16, u32 pdl
) {
    mx8_dense_cpasync_impl<false, false>(a_codes, a_scales, w_src, dst, 0, ld_dst, 0.0f, ntok, n_rows, k_cols, bf16, pdl);
}

extern "C" __global__ __launch_bounds__(256, 1) void mx8_dense_cpasync_paired(
    const u8* __restrict__ a_codes, const u8* __restrict__ a_scales,
    const u8* __restrict__ w_src, void* __restrict__ dst,
    u64 ld_dst, i32 ntok, i32 n_rows, i32 k_cols, i32 bf16, u32 pdl
) {
    mx8_dense_cpasync_impl<false, true>(a_codes, a_scales, w_src, dst, 0, ld_dst, 0.0f, ntok, n_rows, k_cols, bf16, pdl);
}

extern "C" __global__ __launch_bounds__(256, 1) void mx8_dense_cpasync_relu2(
    const u8* __restrict__ a_codes, const u8* __restrict__ a_scales,
    const u8* __restrict__ w_src, void* __restrict__ dst, u8* __restrict__ relu2_scales,
    float relu2_cap, i32 ntok, i32 n_rows, i32 k_cols, u32 pdl
) {
    mx8_dense_cpasync_impl<true, false>(a_codes, a_scales, w_src, dst, relu2_scales, (u64)n_rows, relu2_cap, ntok, n_rows, k_cols, 0, pdl);
}

extern "C" __global__ void mxfp4_w4a8_plan_blocks(
    const u32* __restrict__ group_offsets,
    u32 num_groups,
    u32* __restrict__ blk_off,
    u32 block_tokens,
    u32 pdl
) {
    pdl_wait(pdl);
    __shared__ u32 bs[1024];
    u32 j = threadIdx.x;
    u32 cnt = (j < num_groups) ? (group_offsets[j + 1u] - group_offsets[j]) : 0u;
    bs[j] = (cnt + block_tokens - 1u) / block_tokens;
    __syncthreads();
    for (u32 o = 1u; o < blockDim.x; o <<= 1) {
        u32 v = (j >= o) ? bs[j - o] : 0u;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < num_groups) blk_off[j + 1u] = bs[j];
    if (j == 0u) blk_off[0] = 0u;
    pdl_launch_dependents(pdl);
}

struct CmRegs {
    uint4 a;
    uint4 b;
    uint4 sc;
};

__device__ __forceinline__ uint4 ld_nc_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ld_cs_u2(const void* p) {
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void cm_load(
    CmRegs& r, const u8* w_src, i64 w_rows, i32 kt, i32 rb
) {
    i32 t = (i32)threadIdx.x;
    i32 gi = t >> 6;
    i32 m = (t >> 2) & 15;
    i32 part = t & 3;
    u64 gbytes = (u64)w_rows * 17ull;
    u64 cstride = (u64)w_rows >> 1;
    const u8* col = w_src + (u64)(kt * 4 + gi) * gbytes + (u64)w_rows + (u64)rb * 64ull + (u64)part * 16ull;
    r.a = ld_cg_u4(col + (u64)m * cstride);
    r.b = ld_cg_u4(col + (u64)(m + 16) * cstride);
    if (t < 32) {
        r.sc = ld_cg_u4(w_src + (u64)(kt * 4 + (t >> 3)) * gbytes + (u64)rb * 128ull + (u64)(t & 7) * 16ull);
    }
}

__device__ __forceinline__ u32 cm_xpose4(u32 v, i32 base_lane, i32 stride, i32 row_in_4) {
    u32 v0 = __shfl_sync(0xffffffffu, v, base_lane);
    u32 v1 = __shfl_sync(0xffffffffu, v, base_lane + stride);
    u32 v2 = __shfl_sync(0xffffffffu, v, base_lane + 2 * stride);
    u32 v3 = __shfl_sync(0xffffffffu, v, base_lane + 3 * stride);
    u32 sel = 0x0040u + (u32)row_in_4 * 0x0011u;
    return __byte_perm(__byte_perm(v0, v1, sel), __byte_perm(v2, v3, sel), 0x5410u);
}

__device__ __forceinline__ void cm_store(const CmRegs& r, u8* bs) {
    constexpr i32 CM_STRIDE = 76;
    i32 t = (i32)threadIdx.x;
    i32 lane = t & 31;
    i32 gi = t >> 6;
    i32 m = (t >> 2) & 15;
    i32 mg = m >> 2;
    i32 m2 = m & 3;
    i32 part = t & 3;
    i32 row0 = (part >> 1) * 64 + (part & 1) * 16 + m2;
    i32 col_off = 4 + gi * 16 + mg * 4;
    i32 base_lane = lane & ~12;
    u32 A[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    u32 B[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (i32 w = 0; w < 4; ++w) {
        u32 lo = (A[w] & 0x0f0f0f0fu) | ((B[w] & 0x0f0f0f0fu) << 4);
        u32 hi = ((A[w] >> 4) & 0x0f0f0f0fu) | (B[w] & 0xf0f0f0f0u);
        *(u32*)(bs + (row0 + 4 * w) * CM_STRIDE + col_off) = cm_xpose4(lo, base_lane, 4, m2);
        *(u32*)(bs + (row0 + 32 + 4 * w) * CM_STRIDE + col_off) = cm_xpose4(hi, base_lane, 4, m2);
    }
    if (t < 32) {
        u32 S[4] = {r.sc.x, r.sc.y, r.sc.z, r.sc.w};
        i32 gi_s = t >> 3;
        i32 blk_s = t & 7;
#pragma unroll
        for (i32 w = 0; w < 4; ++w) {
            *(u32*)(bs + (blk_s * 16 + 4 * w + gi_s) * CM_STRIDE) = cm_xpose4(S[w], blk_s, 8, gi_s);
        }
    }
}

struct W4A8MoeArgs {
    const u8* a_codes;
    const u8* a_scales;
    const u64* expert_table;
    u64 blob_offset_bytes;
    const u32* group_expert_ids;
    const u32* group_offsets;
    const u32* blk_off;
    const u32* sorted_task_ids;
    const u32* task_token_ids;
    const u32* scatter_tok_ids;
    const float* task_weights;
    void* dst;
    u8* relu2_codes;
    u8* relu2_scales;
    u64 ld_dst;
    float relu2_clamp;
    u32 num_groups;
    u32 num_experts;
    u32 n_rows;
    u32 k_cols;
    u32 row_tiles;
    u32 out_in_sorted_order;
    u32 bf16;
    u32 zero_missing;
    u32 pdl;
    u32 _pad;
};

static_assert(sizeof(W4A8MoeArgs) == 168, "W4A8MoeArgs size mismatch");

template <int KS, int LiveMT, int TILE, bool CM>
__device__ __forceinline__ void w4a8_step_ks(
    float acc[][4][4],
    const u8* as,
    const u8* const bp[4],
    const u32 sfa[LiveMT],
    const u32 sfb[4],
    i32 wm,
    i32 a_row,
    i32 a_col,
    i32 tig
) {
    constexpr i32 B4_BLK = 17;
    u32 af[LiveMT][4];
#pragma unroll
    for (i32 mt = 0; mt < LiveMT; ++mt) {
        ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                    smem_u32(as + sw128(wm * TILE + mt * 16 + a_row, KS * 32 + a_col)));
    }
#pragma unroll
    for (i32 r = 0; r < 4; ++r) {
        u32 x;
        if constexpr (CM) {
            x = *(const u32*)(bp[r] + KS * 16 + 4 * tig);
        } else {
            constexpr i32 kOff = (KS * B4_BLK + 1) & 3;
            const u32* w = (const u32*)(bp[r] + KS * B4_BLK + 1 - kOff + 4 * tig);
            x = kOff ? __funnelshift_r(w[0], w[1], 8 * kOff) : w[0];
        }
        u32 b0 = (x & 0x0f0f0f0fu) << 2;
        u32 b1 = (x >> 2) & 0x3c3c3c3cu;
#pragma unroll
        for (i32 mt = 0; mt < LiveMT; ++mt) {
            mma_mx_w4a8<KS>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
        }
    }
}

template <int LiveMT, int TILE, bool CM>
__device__ __forceinline__ void w4a8_compute_stage(
    float acc[][4][4],
    const u8* as,
    const u8* bs,
    const u32* asc,
    const u32 b_mod16[4],
    i32 kt,
    i32 wm,
    i32 wn,
    i32 group,
    i32 tig,
    i32 a_row,
    i32 a_col,
    i32 sfa_row
) {
    constexpr i32 B4_BLK = 17;
    constexpr i32 B4_ROW = 4 * B4_BLK;
    constexpr i32 B4_STRIDE = 80;
    constexpr i32 CM_STRIDE = 76;
    u32 sfa[LiveMT];
#pragma unroll
    for (i32 mt = 0; mt < LiveMT; ++mt) sfa[mt] = asc[wm * TILE + mt * 16 + sfa_row];

    u32 sfb[4];
    const u8* bp[4];
#pragma unroll
    for (i32 r = 0; r < 4; ++r) {
        i32 sr = wn * 32 + r * 8 + group;
        i32 pad = CM ? 0 : (i32)((b_mod16[r] + (u32)(kt * B4_ROW)) & 15u);
        const u8* p = bs + sr * (CM ? CM_STRIDE : B4_STRIDE) + pad;
        if constexpr (CM) {
            bp[r] = p + 4;
            u32 v = (u32)p[tig];
            sfb[r] = (v == 255u) ? 0u : v;
        } else {
            bp[r] = p;
            u32 v = (u32)p[tig * B4_BLK];
            sfb[r] = (v == 255u) ? 0u : v;
        }
    }

    w4a8_step_ks<0, LiveMT, TILE, CM>(acc, as, bp, sfa, sfb, wm, a_row, a_col, tig);
    w4a8_step_ks<1, LiveMT, TILE, CM>(acc, as, bp, sfa, sfb, wm, a_row, a_col, tig);
    w4a8_step_ks<2, LiveMT, TILE, CM>(acc, as, bp, sfa, sfb, wm, a_row, a_col, tig);
    w4a8_step_ks<3, LiveMT, TILE, CM>(acc, as, bp, sfa, sfb, wm, a_row, a_col, tig);
}

template <int BT, bool GATHER, bool CM>
__device__ __forceinline__ void mxfp4_w4a8_moe_impl(const W4A8MoeArgs& a) {
    constexpr i32 TILE = BT / 2;
    constexpr i32 MT = TILE / 16;
    constexpr i32 BR = 128;
    constexpr i32 BK = 128;
    constexpr i32 NS = 2;
    constexpr i32 B4_BLK = 17;
    constexpr i32 B4_ROW = 4 * B4_BLK;
    constexpr i32 B4_STRIDE = 80;
    constexpr i32 CM_STRIDE = 76;
    constexpr i32 A_CODE = BT * BK;
    constexpr i32 A_SC = BT * 4;
    constexpr i32 A_STAGE = A_CODE + A_SC;
    constexpr i32 B_STAGE = BR * B4_STRIDE;

    pdl_wait(a.pdl);

    extern __shared__ __align__(1024) u8 smem[];
    __shared__ u32 tok_s[BT];

    i32 rt = (i32)a.row_tiles;
    i32 key = (i32)blockIdx.x;
    i32 total_blk = (i32)a.blk_off[a.num_groups];
    if (key >= total_blk * rt) {
        pdl_launch_dependents(a.pdl);
        return;
    }

    i32 lo = 0;
    i32 hi = (i32)a.num_groups;
    while (hi - lo > 1) {
        i32 mid = (lo + hi) >> 1;
        if ((i32)a.blk_off[mid] * rt <= key) lo = mid;
        else hi = mid;
    }
    i32 j = lo;
    i32 nb = (i32)(a.blk_off[j + 1] - a.blk_off[j]);
    i32 local_k = key - (i32)a.blk_off[j] * rt;
    i32 rb = local_k / nb;
    i32 tp = local_k - rb * nb;

    i32 grp_start = (i32)a.group_offsets[j];
    i32 cnt = (i32)a.group_offsets[j + 1] - grp_start;
    i32 first = tp * BT;
    if (first >= cnt) {
        pdl_launch_dependents(a.pdl);
        return;
    }

    u32 eid = a.group_expert_ids ? a.group_expert_ids[j] : (u32)j;
    u64 blob_base = (eid < a.num_experts) ? a.expert_table[eid] : 0ull;
    bool missing = (blob_base == 0ull);

    i32 ntiles = (cnt - first + TILE - 1) / TILE;
    if (ntiles > 2) ntiles = 2;
    i32 brow0 = grp_start + first;

    if constexpr (GATHER) {
        if ((i32)threadIdx.x < ntiles * TILE) {
            i32 slot = brow0 + ((first + (i32)threadIdx.x < cnt) ? (i32)threadIdx.x : 0);
            u32 t_id = a.sorted_task_ids ? a.sorted_task_ids[slot] : (u32)slot;
            tok_s[threadIdx.x] = a.task_token_ids ? a.task_token_ids[t_id] : t_id;
        }
        __syncthreads();
    }

    i32 tid = (i32)threadIdx.x;
    i32 lane = tid & 31;
    i32 warp = tid >> 5;
    i32 wm = warp >> 2;
    i32 wn = warp & 3;
    bool live = wm < ntiles;
    i32 group = lane >> 2;
    i32 tig = lane & 3;
    i32 a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    i32 a_col = ((lane >> 4) & 1) * 16;
    i32 sfa_row = ((lane & 1) << 3) | group;

    bool mt_live[MT];
#pragma unroll
    for (i32 mt = 0; mt < MT; ++mt) {
        mt_live[mt] = (first + wm * TILE + mt * 16) < cnt;
    }

    float acc[MT][4][4];
#pragma unroll
    for (i32 mt = 0; mt < MT; ++mt)
#pragma unroll
        for (i32 r = 0; r < 4; ++r)
#pragma unroll
            for (i32 l = 0; l < 4; ++l) acc[mt][r][l] = 0.0f;

    if (!missing) {
        const u8* w_src = (const u8*)(blob_base + a.blob_offset_bytes);
        i32 nkt = (i32)(a.k_cols / (u32)BK);
        u64 row_bytes = (u64)nkt * (u64)B4_ROW;
        const u8* w_end = w_src + (u64)a.n_rows * row_bytes;

        u32 b_mod16[4];
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            i32 gr = rb * BR + wn * 32 + r * 8 + group;
            i32 gr_cl = gr < (i32)a.n_rows ? gr : ((i32)a.n_rows - 1);
            const u8* base_row = w_src + (u64)gr_cl * row_bytes;
            b_mod16[r] = CM ? 0u : (u32)(((u64)base_row) & 15ull);
        }

        auto load_stage = [&](i32 st, i32 kt) {
            u8* as = smem + st * A_STAGE;
            u8* bs = smem + NS * A_STAGE + st * B_STAGE;
            i32 n_rows_a = ntiles * TILE;
            constexpr i32 a_iters = (BT * 8) / 256;
#pragma unroll
            for (i32 it = 0; it < a_iters; ++it) {
                i32 idx = tid + it * 256;
                if (idx >= n_rows_a * 8) break;
                i32 r = idx >> 3;
                i32 seg = idx & 7;
                i32 src_row = GATHER ? (i32)tok_s[r] : (brow0 + ((first + r < cnt) ? r : 0));
                cp_async16(as + sw128(r, seg << 4),
                           a.a_codes + (u64)src_row * (u64)a.k_cols + (u64)kt * BK + (seg << 4));
            }
            if (tid < n_rows_a) {
                i32 src_row = GATHER ? (i32)tok_s[tid] : (brow0 + ((first + tid < cnt) ? tid : 0));
                cp_async4(as + A_CODE + tid * 4,
                          a.a_scales + (u64)src_row * (u64)(a.k_cols >> 5) + (u64)kt * 4);
            }
            if constexpr (CM) {
                cp_commit();
                return;
            }
            constexpr i32 copies = B4_STRIDE / 16;
            bool fast_b = (rb + 1 < rt);
            if (fast_b) {
#pragma unroll
                for (i32 step = 0; step < 3; ++step) {
                    i32 idx = tid + step * 256;
                    if (idx >= BR * copies) break;
                    i32 row = (idx * 52429) >> 18;
                    i32 part = idx - row * 5;
                    i32 gr = rb * BR + row;
                    const u8* src = w_src + (u64)gr * row_bytes + (u64)kt * B4_ROW;
                    const u8* src_al = (const u8*)(((u64)src) & ~15ull);
                    cp_async16(bs + row * B4_STRIDE + part * 16, src_al + part * 16);
                }
            } else {
                for (i32 idx = tid; idx < BR * copies; idx += 256) {
                    i32 row = (idx * 52429) >> 18;
                    i32 part = idx - row * 5;
                    i32 gr = rb * BR + row;
                    u8* dst_p = bs + row * B4_STRIDE + part * 16;
                    if (gr < (i32)a.n_rows) {
                        const u8* src = w_src + (u64)gr * row_bytes + (u64)kt * B4_ROW;
                        const u8* src_al = (const u8*)(((u64)src) & ~15ull);
                        const u8* seg_p = src_al + part * 16;
                        if (seg_p + 16 <= w_end && seg_p >= w_src) {
                            cp_async16(dst_p, seg_p);
                        } else if (seg_p < w_end && seg_p >= w_src) {
                            cp_async16_zfill(dst_p, seg_p, (i32)(w_end - seg_p));
                        } else {
                            cp_async16_zfill(dst_p, w_src, 0);
                        }
                    } else {
                        cp_async16_zfill(dst_p, w_src, 0);
                    }
                }
            }
            cp_commit();
        };

        if (nkt > 0) load_stage(0, 0);
        i64 w_rows_all = (i64)a.n_rows;
        CmRegs cm;
        if constexpr (CM) {
            if (nkt > 0) {
                cm_load(cm, w_src, w_rows_all, 0, rb);
                cm_store(cm, smem + NS * A_STAGE);
            }
        }

        for (i32 kt = 0; kt < nkt; ++kt) {
            cp_wait<0>();
            __syncthreads();
            if (kt + 1 < nkt) {
                load_stage((kt + 1) & 1, kt + 1);
                if constexpr (CM) cm_load(cm, w_src, w_rows_all, kt + 1, rb);
            }
            if (live) {
                i32 st = kt & 1;
                const u8* as = smem + st * A_STAGE;
                const u8* bs = smem + NS * A_STAGE + st * B_STAGE;
                const u32* asc = (const u32*)(as + A_CODE);

                if constexpr (MT == 2) {
                    if (mt_live[1]) {
                        w4a8_compute_stage<2, TILE, CM>(acc, as, bs, asc, b_mod16, kt, wm, wn, group, tig, a_row, a_col, sfa_row);
                    } else {
                        w4a8_compute_stage<1, TILE, CM>(acc, as, bs, asc, b_mod16, kt, wm, wn, group, tig, a_row, a_col, sfa_row);
                    }
                } else {
                    if (mt_live[2]) {
                        w4a8_compute_stage<3, TILE, CM>(acc, as, bs, asc, b_mod16, kt, wm, wn, group, tig, a_row, a_col, sfa_row);
                    } else if (mt_live[1]) {
                        w4a8_compute_stage<2, TILE, CM>(acc, as, bs, asc, b_mod16, kt, wm, wn, group, tig, a_row, a_col, sfa_row);
                    } else {
                        w4a8_compute_stage<1, TILE, CM>(acc, as, bs, asc, b_mod16, kt, wm, wn, group, tig, a_row, a_col, sfa_row);
                    }
                }
            }
            if constexpr (CM) {
                if (kt + 1 < nkt) cm_store(cm, smem + NS * A_STAGE + ((kt + 1) & 1) * B_STAGE);
            }
        }
    } else if (!a.zero_missing) {
        pdl_launch_dependents(a.pdl);
        return;
    }

    if (!live) {
        pdl_launch_dependents(a.pdl);
        return;
    }

    i32 base_m = wm * TILE + group;
    i32 rw = rb * BR + wn * 32;

    if (a.relu2_codes) {
        float cap = a.relu2_clamp;
        float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
        i64 F = (i64)a.n_rows;
        i32 blk = rw >> 5;
#pragma unroll
        for (i32 mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (i32 h = 0; h < 2; ++h) {
                i32 lr = base_m + mt * 16 + h * 8;
                bool row_live = (first + lr) < cnt;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (i32 r = 0; r < 4; ++r) {
#pragma unroll
                    for (i32 e = 0; e < 2; ++e) {
                        float val = acc[mt][r][2 * h + e];
                        float sq = 0.0f;
                        if (val > 0.0f) {
                            float c = val;
                            if (cap > 0.0f) {
                                float t;
                                asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(val * inv_cap));
                                c = cap * t;
                            }
                            sq = c * c;
                        }
                        v[2 * r + e] = sq;
                        amax = fmaxf(amax, sq);
                    }
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                float inv;
                u8 sb = block_scale_e4m3(amax, inv);
                u32 pp[4];
#pragma unroll
                for (i32 r = 0; r < 4; ++r) {
                    pp[r] = (u32)f32x2_to_fp8x2_e4m3(v[2 * r] * inv, v[2 * r + 1] * inv);
                }
                u32 odd_q = (u32)(tig & 1);
                u32 y01 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[0] : pp[1], 1);
                u32 r01 = odd_q ? (y01 | (pp[1] << 16)) : (pp[0] | (y01 << 16));
                u32 y23 = __shfl_xor_sync(0xffffffffu, odd_q ? pp[2] : pp[3], 1);
                u32 r23 = odd_q ? (y23 | (pp[3] << 16)) : (pp[2] | (y23 << 16));
                bool hi_q = (tig & 2) != 0;
                u32 got = __shfl_xor_sync(0xffffffffu, hi_q ? r01 : r23, 2);
                uint2 packed = hi_q ? make_uint2(got, r23) : make_uint2(r01, got);
                if (row_live) {
                    i32 slot = brow0 + lr;
                    i64 out_row = (!a.out_in_sorted_order && a.sorted_task_ids)
                        ? (i64)a.sorted_task_ids[slot]
                        : (i64)slot;
                    if (rw + tig * 8 + 7 < (i32)a.n_rows) {
                        *(uint2*)(a.relu2_codes + out_row * F + rw + tig * 8) = packed;
                    }
                    if (tig == 0 && rw + 32 <= (i32)a.n_rows) {
                        a.relu2_scales[out_row * (F >> 5) + blk] = sb;
                    }
                }
            }
        }
    } else if (a.scatter_tok_ids) {
        if (!missing) {
#pragma unroll
            for (i32 mt = 0; mt < MT; ++mt) {
                if (!mt_live[mt]) continue;
#pragma unroll
                for (i32 h = 0; h < 2; ++h) {
                    i32 lr = base_m + mt * 16 + h * 8;
                    if (first + lr >= cnt) continue;
                    i32 slot = brow0 + lr;
                    u32 tid_s = a.sorted_task_ids ? a.sorted_task_ids[slot] : (u32)slot;
                    i64 tok = (i64)a.scatter_tok_ids[tid_s];
                    float wt = a.task_weights ? a.task_weights[tid_s] : 1.0f;
                    float* dst_r = (float*)a.dst + tok * (i64)a.ld_dst;
#pragma unroll
                    for (i32 r = 0; r < 4; ++r) {
                        i32 col = rw + r * 8 + 2 * tig;
                        if (col + 1 < (i32)a.n_rows) {
                            atomicAdd(dst_r + col, acc[mt][r][2 * h] * wt);
                            atomicAdd(dst_r + col + 1, acc[mt][r][2 * h + 1] * wt);
                        } else if (col < (i32)a.n_rows) {
                            atomicAdd(dst_r + col, acc[mt][r][2 * h] * wt);
                        }
                    }
                }
            }
        }
    } else {
        bool wide_f32 = (!a.bf16)
            && ((((u64)a.dst) & 15ull) == 0ull)
            && ((a.ld_dst & 3ull) == 0ull)
            && ((a.n_rows & 3u) == 0u);
#pragma unroll
        for (i32 mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (i32 h = 0; h < 2; ++h) {
                i32 lr = base_m + mt * 16 + h * 8;
                bool row_live = (first + lr) < cnt;
                i64 out_row = 0;
                float wt = 1.0f;
                if (row_live) {
                    i32 slot = brow0 + lr;
                    u32 tid_s = a.sorted_task_ids ? a.sorted_task_ids[slot] : (u32)slot;
                    out_row = a.out_in_sorted_order ? (i64)slot : (i64)tid_s;
                    if (a.task_weights) wt = a.task_weights[tid_s];
                }
                if (wide_f32 && a.relu2_clamp <= 0.0f) {
#pragma unroll
                    for (i32 r = 0; r < 4; r += 2) {
                        bool odd = (tig & 1) != 0;
                        float2 v0 = make_float2(acc[mt][r][2 * h] * wt, acc[mt][r][2 * h + 1] * wt);
                        float2 v1 = make_float2(acc[mt][r + 1][2 * h] * wt, acc[mt][r + 1][2 * h + 1] * wt);
                        float2 send = odd ? v0 : v1;
                        float2 got = make_float2(
                            __shfl_xor_sync(0xffffffffu, send.x, 1),
                            __shfl_xor_sync(0xffffffffu, send.y, 1)
                        );
                        float4 o = odd
                            ? make_float4(got.x, got.y, v1.x, v1.y)
                            : make_float4(v0.x, v0.y, got.x, got.y);
                        i32 col = rw + (r + (odd ? 1 : 0)) * 8 + 4 * (tig >> 1);
                        if (row_live && col + 3 < (i32)a.n_rows) {
                            *(float4*)((float*)a.dst + out_row * (i64)a.ld_dst + col) = o;
                        }
                    }
                    continue;
                }
                if (!row_live) continue;
                float cap = a.relu2_clamp;
#pragma unroll
                for (i32 r = 0; r < 4; ++r) {
                    i32 col = rw + r * 8 + 2 * tig;
                    float v0 = acc[mt][r][2 * h];
                    float v1 = acc[mt][r][2 * h + 1];
                    if (cap > 0.0f) {
                        float c0 = fmaxf(cap * tanhf(v0 / cap), 0.0f);
                        float c1 = fmaxf(cap * tanhf(v1 / cap), 0.0f);
                        v0 = c0 * c0;
                        v1 = c1 * c1;
                    }
                    v0 *= wt;
                    v1 *= wt;
                    if (col + 1 < (i32)a.n_rows) {
                        if (a.bf16) {
                            u16* dp = (u16*)a.dst + out_row * (i64)a.ld_dst + col;
                            if ((((u64)dp) & 3ull) == 0ull) {
                                *(u32*)dp = f32x2_to_bf16x2(v0, v1);
                            } else {
                                dp[0] = f32_to_bf16(v0);
                                dp[1] = f32_to_bf16(v1);
                            }
                        } else {
                            float* dp = (float*)a.dst + out_row * (i64)a.ld_dst + col;
                            if ((((u64)dp) & 7ull) == 0ull) {
                                *(float2*)dp = make_float2(v0, v1);
                            } else {
                                dp[0] = v0;
                                dp[1] = v1;
                            }
                        }
                    } else if (col < (i32)a.n_rows) {
                        if (a.bf16) ((u16*)a.dst)[out_row * (i64)a.ld_dst + col] = f32_to_bf16(v0);
                        else ((float*)a.dst)[out_row * (i64)a.ld_dst + col] = v0;
                    }
                }
            }
        }
    }
    pdl_launch_dependents(a.pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_w4a8_moe_64_rm_gather(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<64, true, false>(a);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_w4a8_moe_64_rm_contig(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<64, false, false>(a);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_w4a8_moe_64_cm_gather(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<64, true, true>(a);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_w4a8_moe_64_cm_contig(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<64, false, true>(a);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_w4a8_moe_96_rm_gather(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<96, true, false>(a);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_w4a8_moe_96_rm_contig(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<96, false, false>(a);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_w4a8_moe_96_cm_gather(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<96, true, true>(a);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_w4a8_moe_96_cm_contig(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<96, false, true>(a);
}

struct Q81Block {
    u32 ds;
    i8 qs[32];
};

static_assert(sizeof(Q81Block) == 36, "Q81Block size must be 36");

union VHeadLseUnion {
    struct {
        double s[8][168];
        float m[8][168];
        u32 _pad[64];
    } score;
    struct {
        double ap_s[8][128];
        float ex_m[8][128];
        float ex_s[8][128];
    } rescore;
};

static_assert(sizeof(VHeadLseUnion) == 16384, "VHeadLseUnion must be 16384 bytes");

struct VHeadScratch {
    u32 hist_pair[8][512];
    VHeadLseUnion lse;
    float thr[8];
    float col_max[8];
    float col_min[8];
    u64 exact_best_packed[8];
    float max_abs_err[8];
    float sum_sq_err[8];
    float col_x_hat_sq[8];
    float col_dx_sq[8];
    float col_xs_err_sq[8];
    float max_row_s_sq;
    u32 rescored_cnt[8];
    u32 uncertain_mask;
    u32 done_score;
    u32 done_rescore;
    double approx_sum[8];
    float approx_ref[8];
    u32 _pad[12];
};

static_assert(sizeof(VHeadScratch) == 33280, "VHeadScratch size must be 33280");
#ifndef offsetof
#define offsetof(t, m) __builtin_offsetof(t, m)
#endif
static_assert(offsetof(VHeadScratch, thr) == 32768, "VHeadScratch thr offset must be 32768");
static_assert(offsetof(VHeadScratch, rescored_cnt) == 33092, "VHeadScratch rescored_cnt offset must be 33092");
static_assert(offsetof(VHeadScratch, uncertain_mask) == 33124, "VHeadScratch uncertain_mask offset must be 33124");

__device__ __forceinline__ void atomic_max_f32_nonneg(float* addr, float val) {
    u32* uaddr = (u32*)addr;
    u32 uval = __float_as_uint(val);
    atomicMax(uaddr, uval);
}

__device__ __forceinline__ u32 f32_to_ordered_u32(float v) {
    u32 u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(u32 o) {
    u32 u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ void atomic_max_f32_ordered(u32* addr, float val) {
    atomicMax(addr, f32_to_ordered_u32(val));
}

__device__ __forceinline__ void atomic_min_f32_ordered(u32* addr, float val) {
    atomicMin(addr, f32_to_ordered_u32(val));
}

__device__ __forceinline__ void mx_head_proxy_pack_row_2bit(
    const u8* __restrict__ head_mxfp8,
    u32 row,
    u32 n_rows,
    u32 chunk,
    u32 n_chunks,
    u32 lane,
    u32& lv_packed,
    float& sc_f
) {
    if (row >= n_rows) {
        lv_packed = 0u;
        sc_f = 0.0f;
        return;
    }
    const u8* blk = head_mxfp8 + ((u64)row * (u64)n_chunks + (u64)chunk) * 132ull;
    u32 sub = lane >> 3;
    float d = ue8m0_to_f32(blk[sub]);
    u32 q4 = *(const u32*)(blk + 4u + lane * 4u);
    float w0, w1, w2, w3;
    fp8x2_to_f32x2((u16)(q4 & 0xffffu), w0, w1);
    fp8x2_to_f32x2((u16)(q4 >> 16), w2, w3);
    w0 *= d;
    w1 *= d;
    w2 *= d;
    w3 *= d;

    float amax = fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3)));
#pragma unroll
    for (i32 o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float am = fmaxf(amax, 1e-9f);
    float best_s = am * (1.0f / 1.5f);
    float best_e = __int_as_float(0x7f800000);
#pragma unroll
    for (i32 ti = 0; ti < 6; ++ti) {
        float s = am * (1.0f / 1.5f) * (1.0f - 0.1f * (float)ti);
        float sh = f16_to_f32(f32_to_f16(s));
        float inv_sh = (sh > 0.0f) ? (1.0f / sh) : 0.0f;
        float e = 0.0f;
        if (sh > 0.0f) {
            i32 q0 = (i32)floorf(w0 * inv_sh + 2.0f); q0 = q0 < 0 ? 0 : (q0 > 3 ? 3 : q0);
            i32 q1 = (i32)floorf(w1 * inv_sh + 2.0f); q1 = q1 < 0 ? 0 : (q1 > 3 ? 3 : q1);
            i32 q2 = (i32)floorf(w2 * inv_sh + 2.0f); q2 = q2 < 0 ? 0 : (q2 > 3 ? 3 : q2);
            i32 q3 = (i32)floorf(w3 * inv_sh + 2.0f); q3 = q3 < 0 ? 0 : (q3 > 3 ? 3 : q3);
            float r0 = ((float)q0 - 1.5f) * sh - w0;
            float r1 = ((float)q1 - 1.5f) * sh - w1;
            float r2 = ((float)q2 - 1.5f) * sh - w2;
            float r3 = ((float)q3 - 1.5f) * sh - w3;
            e = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
        } else {
            e = w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3;
        }
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    float sh = f16_to_f32(f32_to_f16(best_s));
    float inv_sh = (sh > 0.0f) ? (1.0f / sh) : 0.0f;
    i32 q0 = (sh > 0.0f) ? (i32)floorf(w0 * inv_sh + 2.0f) : 0; q0 = q0 < 0 ? 0 : (q0 > 3 ? 3 : q0);
    i32 q1 = (sh > 0.0f) ? (i32)floorf(w1 * inv_sh + 2.0f) : 0; q1 = q1 < 0 ? 0 : (q1 > 3 ? 3 : q1);
    i32 q2 = (sh > 0.0f) ? (i32)floorf(w2 * inv_sh + 2.0f) : 0; q2 = q2 < 0 ? 0 : (q2 > 3 ? 3 : q2);
    i32 q3 = (sh > 0.0f) ? (i32)floorf(w3 * inv_sh + 2.0f) : 0; q3 = q3 < 0 ? 0 : (q3 > 3 ? 3 : q3);
    float ww = w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3;
    float wr = w0 * (((float)q0 - 1.5f) * sh)
             + w1 * (((float)q1 - 1.5f) * sh)
             + w2 * (((float)q2 - 1.5f) * sh)
             + w3 * (((float)q3 - 1.5f) * sh);
#pragma unroll
    for (i32 o = 4; o > 0; o >>= 1) {
        ww += __shfl_xor_sync(0xffffffffu, ww, o);
        wr += __shfl_xor_sync(0xffffffffu, wr, o);
    }
    sc_f = (amax > 0.0f && sh > 0.0f) ? ((wr > 0.0f) ? (sh * sqrtf(ww / wr)) : sh) : 0.0f;
    sc_f = fminf(sc_f, 65504.0f);
    float s_chk = f16_to_f32(f32_to_f16(sc_f));
    float dr0 = w0 - ((float)q0 - 1.5f) * s_chk;
    float dr1 = w1 - ((float)q1 - 1.5f) * s_chk;
    float dr2 = w2 - ((float)q2 - 1.5f) * s_chk;
    float dr3 = w3 - ((float)q3 - 1.5f) * s_chk;
    float err_sq = dr0 * dr0 + dr1 * dr1 + dr2 * dr2 + dr3 * dr3;
#pragma unroll
    for (i32 o = 4; o > 0; o >>= 1) {
        err_sq += __shfl_xor_sync(0xffffffffu, err_sq, o);
    }
    if (amax > 0.0f && !(err_sq <= 12.0f * s_chk * s_chk && ww <= 96.0f * s_chk * s_chk)) {
        float req = fmaxf(amax * (1.0f / 2.5f), fmaxf(sqrtf(ww * (1.0f / 95.0f)), 6.0e-8f));
        sc_f = fminf(req, 65504.0f);
        float s_fix = f16_to_f32(f32_to_f16(sc_f));
        if (s_fix < req && sc_f < 65504.0f) {
            sc_f = fminf(req * 1.01f + 6.0e-8f, 65504.0f);
            s_fix = f16_to_f32(f32_to_f16(sc_f));
        }
        float inv_fix = (s_fix > 0.0f) ? (1.0f / s_fix) : 0.0f;
        q0 = (s_fix > 0.0f) ? (i32)floorf(w0 * inv_fix + 2.0f) : 0; q0 = q0 < 0 ? 0 : (q0 > 3 ? 3 : q0);
        q1 = (s_fix > 0.0f) ? (i32)floorf(w1 * inv_fix + 2.0f) : 0; q1 = q1 < 0 ? 0 : (q1 > 3 ? 3 : q1);
        q2 = (s_fix > 0.0f) ? (i32)floorf(w2 * inv_fix + 2.0f) : 0; q2 = q2 < 0 ? 0 : (q2 > 3 ? 3 : q2);
        q3 = (s_fix > 0.0f) ? (i32)floorf(w3 * inv_fix + 2.0f) : 0; q3 = q3 < 0 ? 0 : (q3 > 3 ? 3 : q3);
    }
    lv_packed = (u32)q0 | ((u32)q1 << 8) | ((u32)q2 << 16) | ((u32)q3 << 24);
}

__device__ __forceinline__ void mx_head_proxy_emit_tile_2bit(
    uint4* __restrict__ wq_out,
    uint4* __restrict__ sc_out,
    u64 tc_idx,
    u32 g,
    u32 lane,
    u32 lv0,
    u32 lv1,
    float sc0,
    float sc1
) {
    u32 v = lv0 | (lv1 << 2);
    u32 wp = v | (__shfl_xor_sync(0xffffffffu, v, 4) << 4);
    u32 t = lane & 3u;
    u32 w0 = wp;
    u32 w1 = __shfl_sync(0xffffffffu, wp, 8 + (i32)t);
    u32 w2 = __shfl_sync(0xffffffffu, wp, 16 + (i32)t);
    u32 w3 = __shfl_sync(0xffffffffu, wp, 24 + (i32)t);

    u32 sc_u32 = f32x2_to_f16x2(sc0, sc1);
    u32 s0 = sc_u32;
    u32 s1 = __shfl_sync(0xffffffffu, sc_u32, 8);
    u32 s2 = __shfl_sync(0xffffffffu, sc_u32, 16);
    u32 s3 = __shfl_sync(0xffffffffu, sc_u32, 24);

    if (lane < 4u) {
        wq_out[tc_idx * 32ull + (u64)(g * 4u + lane)] = make_uint4(w0, w1, w2, w3);
    }
    if (lane == 0u) {
        sc_out[tc_idx * 8ull + (u64)g] = make_uint4(s0, s1, s2, s3);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_head_proxy_pack(
    const u8* __restrict__ head_mxfp8,
    uint4* __restrict__ wq_out,
    uint4* __restrict__ sc_out,
    u32 n_rows,
    u32 n_chunks,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 chunk = blockIdx.x;
    u32 tile = blockIdx.y;
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 g = warp;
    u32 row0 = tile * 16u + g;
    u32 row1 = row0 + 8u;

    u32 lv0, lv1;
    float sc0, sc1;
    mx_head_proxy_pack_row_2bit(head_mxfp8, row0, n_rows, chunk, n_chunks, lane, lv0, sc0);
    mx_head_proxy_pack_row_2bit(head_mxfp8, row1, n_rows, chunk, n_chunks, lane, lv1, sc1);

    u64 tc_idx = (u64)tile * (u64)n_chunks + (u64)chunk;
    mx_head_proxy_emit_tile_2bit(wq_out, sc_out, tc_idx, g, lane, lv0, lv1, sc0, sc1);
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_head_proxy_pack_subset(
    const u8* __restrict__ head_mxfp8,
    const u32* __restrict__ vocab_ids,
    uint4* __restrict__ wq_out,
    uint4* __restrict__ sc_out,
    u32 row_offset,
    u32 row_count,
    u32 total_rows,
    u32 full_vocab,
    u32 n_chunks,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 chunk = blockIdx.x;
    u32 n_sub_tiles = (row_count + 15u) >> 4;
    u32 tile = (row_offset >> 4) + blockIdx.y;
    u32 n_total_tiles = (total_rows + 15u) >> 4;
    if (chunk >= n_chunks || blockIdx.y >= n_sub_tiles || tile >= n_total_tiles) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    u32 g = warp;
    u32 sub_row0 = tile * 16u + g;
    u32 sub_row1 = sub_row0 + 8u;
    u32 orig_row0 = (sub_row0 < total_rows) ? __ldg(vocab_ids + sub_row0) : 0xffffffffu;
    u32 orig_row1 = (sub_row1 < total_rows) ? __ldg(vocab_ids + sub_row1) : 0xffffffffu;

    u32 lv0, lv1;
    float sc0, sc1;
    mx_head_proxy_pack_row_2bit(head_mxfp8, orig_row0, full_vocab, chunk, n_chunks, lane, lv0, sc0);
    mx_head_proxy_pack_row_2bit(head_mxfp8, orig_row1, full_vocab, chunk, n_chunks, lane, lv1, sc1);

    u64 tc_idx = (u64)tile * (u64)n_chunks + (u64)chunk;
    mx_head_proxy_emit_tile_2bit(wq_out, sc_out, tc_idx, g, lane, lv0, lv1, sc0, sc1);
    pdl_launch_dependents(pdl);
}

extern "C" __global__ void mx_quantize_x_q8_1_and_reset(
    const float* __restrict__ x,
    Q81Block* __restrict__ out_q,
    VHeadScratch* __restrict__ vs,
    u32 m,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 col = blockIdx.y;
    u32 n_blks = k >> 5;
    u32 tid = threadIdx.x;

    if (vs && blockIdx.x == 0u && col == 0u) {
        for (u32 i = tid; i < 8u * 512u; i += blockDim.x) {
            ((u32*)vs->hist_pair)[i] = 0u;
        }
        if (tid < 8u) {
            vs->thr[tid] = __int_as_float(0xff800000);
            *(u32*)(&vs->col_max[tid]) = f32_to_ordered_u32(__int_as_float(0xff800000));
            *(u32*)(&vs->col_min[tid]) = f32_to_ordered_u32(__int_as_float(0x7f800000));
            vs->exact_best_packed[tid] = ((u64)f32_to_ordered_u32(__int_as_float(0xff800000)) << 32);
            vs->max_abs_err[tid] = 0.0f;
            vs->sum_sq_err[tid] = 0.0f;
            vs->col_x_hat_sq[tid] = 0.0f;
            vs->col_dx_sq[tid] = 0.0f;
            vs->col_xs_err_sq[tid] = 0.0f;
            vs->rescored_cnt[tid] = 0u;
            vs->approx_sum[tid] = 0.0;
            vs->approx_ref[tid] = __int_as_float(0xff800000);
        }
        if (tid == 0u) {
            vs->max_row_s_sq = 0.0f;
            vs->uncertain_mask = 0u;
            vs->done_score = 0u;
            vs->done_rescore = 0u;
        }
    }

    u32 blk = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    u32 lane = tid & 31u;
    if (col < m && blk < n_blks) {
        float v = x[(u64)col * (u64)k + (u64)blk * 32ull + (u64)lane];
        float amax = fabsf(v);
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax * (1.0f / 127.0f);
        float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        i32 qi = __float2int_rn(v * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        i32 qsum = qi;
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        Q81Block* dst = out_q + (u64)col * (u64)n_blks + (u64)blk;
        dst->qs[lane] = (i8)qi;
        if (lane == 0u) {
            dst->ds = f32x2_to_f16x2(d, d * (float)qsum);
        }
    }
    pdl_launch_dependents(pdl);
}

template <int WARPS, int MAX_CH>
__device__ __forceinline__ void mx_screen_p0_impl(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8,
    const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals,
    u32* __restrict__ cand_ids,
    float2* __restrict__ cta_lse,
    u32 n_rows,
    u32 full_vocab,
    u32 n_chunks,
    u32 m,
    u32 pdl
) {
    constexpr i32 THREADS = WARPS * 32;
    constexpr i32 TOPK = 4;
    pdl_wait(pdl);

    u32 n_blks = n_chunks * 4u;
    extern __shared__ __align__(16) u8 smem_raw[];
    float4* xf = (float4*)smem_raw;
    float* red = (float*)(xf + n_blks * 4u);
    float* top_v = red + WARPS * 16 * 9;
    u32* top_i = (u32*)(top_v + 8 * TOPK);

    i32 tid = (i32)threadIdx.x;
    i32 warp = tid >> 5;
    i32 lane = tid & 31;
    i32 g = lane >> 2;
    i32 t = lane & 3;
    u32 n_tiles = (n_rows + 15u) >> 4;

    for (u32 idx = (u32)tid; idx < n_blks * 4u; idx += (u32)THREADS) {
        u32 blk = idx >> 2;
        u32 pair = idx & 3u;
        u32 c0 = pair * 2u;
        u32 c1 = c0 + 1u;
        float d0 = 0.0f, d1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
        if (c0 < m) {
            u32 ds = x_q8[(u64)c0 * (u64)n_blks + (u64)blk].ds;
            d0 = f16_to_f32((u16)(ds & 0xffffu));
            xs0 = -1.5f * f16_to_f32((u16)(ds >> 16));
        }
        if (c1 < m) {
            u32 ds = x_q8[(u64)c1 * (u64)n_blks + (u64)blk].ds;
            d1 = f16_to_f32((u16)(ds & 0xffffu));
            xs1 = -1.5f * f16_to_f32((u16)(ds >> 16));
        }
        xf[idx] = make_float4(d0, d1, xs0, xs1);
    }

    if (tid < 8 * TOPK) {
        top_v[tid] = __int_as_float(0xff800000);
        top_i[tid] = 0u;
    }
    __syncthreads();

    u32 bf0[MAX_CH * 4];
    u32 bf1[MAX_CH * 4];
    i32 my_chunks = 0;
    for (u32 c = (u32)warp; c < n_chunks && my_chunks < MAX_CH; c += (u32)WARPS, ++my_chunks) {
#pragma unroll
        for (i32 k = 0; k < 4; ++k) {
            u32 blk = c * 4u + (u32)k;
            if ((u32)g < m) {
                const i32* q = (const i32*)x_q8[(u64)g * (u64)n_blks + (u64)blk].qs;
                bf0[my_chunks * 4 + k] = (u32)__ldg(q + t);
                bf1[my_chunks * 4 + k] = (u32)__ldg(q + 4 + t);
            } else {
                bf0[my_chunks * 4 + k] = 0u;
                bf1[my_chunks * 4 + k] = 0u;
            }
        }
    }

    u32 tile = blockIdx.x;
    uint4 cw[MAX_CH];
    uint4 cs[MAX_CH];
    if (tile < n_tiles) {
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
            cw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
            cs[ci] = ld_nc_u4(sc + tc * 8ull + (u64)g);
        }
    }

    i32 orow = tid & 15;
    i32 ocol = tid >> 4;
    float min_top = __int_as_float(0xff800000);
    float lse_m = __int_as_float(0xff800000);
    float lse_s = 0.0f;

    for (; tile < n_tiles; tile += gridDim.x) {
        u32 nt = tile + gridDim.x;
        uint4 nw[MAX_CH];
        uint4 ns[MAX_CH];
        if (nt < n_tiles) {
            for (i32 ci = 0; ci < my_chunks; ++ci) {
                u32 c = (u32)warp + (u32)ci * (u32)WARPS;
                u64 tc = (u64)nt * (u64)n_chunks + (u64)c;
                nw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                ns[ci] = ld_nc_u4(sc + tc * 8ull + (u64)g);
            }
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u32 ww[4] = {cw[ci].x, cw[ci].y, cw[ci].z, cw[ci].w};
            u32 ss[4] = {cs[ci].x, cs[ci].y, cs[ci].z, cs[ci].w};
#pragma unroll
            for (i32 k = 0; k < 4; ++k) {
                u32 a[4] = {
                    ww[k] & 0x03030303u,
                    (ww[k] >> 2) & 0x03030303u,
                    (ww[k] >> 4) & 0x03030303u,
                    (ww[k] >> 6) & 0x03030303u
                };
                i32 cc[4];
                mma_s8_16832(cc, a, bf0[ci * 4 + k], bf1[ci * 4 + k]);
                u32 blk = c * 4u + (u32)k;
                float4 f = xf[blk * 4u + (u32)t];
                float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                float s1 = f16_to_f32((u16)(ss[k] >> 16));
                acc[0] = fmaf(s0, fmaf(f.x, (float)cc[0], f.z), acc[0]);
                acc[1] = fmaf(s0, fmaf(f.y, (float)cc[1], f.w), acc[1]);
                acc[2] = fmaf(s1, fmaf(f.x, (float)cc[2], f.z), acc[2]);
                acc[3] = fmaf(s1, fmaf(f.y, (float)cc[3], f.w), acc[3]);
            }
        }

        if (n_chunks > (u32)(WARPS * MAX_CH)) {
            for (u32 c = (u32)warp + (u32)(WARPS * MAX_CH); c < n_chunks; c += (u32)WARPS) {
                u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
                uint4 wqv = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                uint4 scv = ld_nc_u4(sc + tc * 8ull + (u64)g);
                u32 ww[4] = {wqv.x, wqv.y, wqv.z, wqv.w};
                u32 ss[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
                for (i32 k = 0; k < 4; ++k) {
                    u32 blk = c * 4u + (u32)k;
                    u32 b0 = 0u;
                    u32 b1 = 0u;
                    if ((u32)g < m) {
                        const i32* q = (const i32*)x_q8[(u64)g * (u64)n_blks + (u64)blk].qs;
                        b0 = (u32)__ldg(q + t);
                        b1 = (u32)__ldg(q + 4 + t);
                    }
                    u32 a[4] = {
                        ww[k] & 0x03030303u,
                        (ww[k] >> 2) & 0x03030303u,
                        (ww[k] >> 4) & 0x03030303u,
                        (ww[k] >> 6) & 0x03030303u
                    };
                    i32 cc[4];
                    mma_s8_16832(cc, a, b0, b1);
                    float4 f = xf[blk * 4u + (u32)t];
                    float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                    float s1 = f16_to_f32((u16)(ss[k] >> 16));
                    acc[0] = fmaf(s0, fmaf(f.x, (float)cc[0], f.z), acc[0]);
                    acc[1] = fmaf(s0, fmaf(f.y, (float)cc[1], f.w), acc[1]);
                    acc[2] = fmaf(s1, fmaf(f.x, (float)cc[2], f.z), acc[2]);
                    acc[3] = fmaf(s1, fmaf(f.y, (float)cc[3], f.w), acc[3]);
                }
            }
        }

        red[(warp * 16 + g) * 9 + 2 * t] = acc[0];
        red[(warp * 16 + g) * 9 + 2 * t + 1] = acc[1];
        red[(warp * 16 + g + 8) * 9 + 2 * t] = acc[2];
        red[(warp * 16 + g + 8) * 9 + 2 * t + 1] = acc[3];
        __syncthreads();

        if (ocol < (i32)m) {
            u32 hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
            i32 hbase = lane & 16;
            u32 row_id = tile * 16u + (u32)orow;
            bool row_valid = (row_id < n_rows);
            if (row_valid && vocab_ids != nullptr) {
                row_valid = (__ldg(vocab_ids + row_id) < full_vocab);
            }
            float v = __int_as_float(0xff800000);
            if (row_valid) {
                v = red[orow * 9 + ocol];
#pragma unroll
                for (i32 w = 1; w < WARPS; ++w) v += red[(w * 16 + orow) * 9 + ocol];
            }
            float tmax = v;
#pragma unroll
            for (i32 o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, o));
            if (cta_lse) {
                float te = row_valid ? __expf(v - tmax) : 0.0f;
#pragma unroll
                for (i32 o = 8; o > 0; o >>= 1) te += __shfl_xor_sync(hmask, te, o);
                if (orow == 0 && tmax > __int_as_float(0xff800000)) {
                    if (tmax > lse_m) {
                        lse_s = (lse_s > 0.0f ? lse_s * __expf(lse_m - tmax) : 0.0f) + te;
                        lse_m = tmax;
                    } else {
                        lse_s += te * __expf(tmax - lse_m);
                    }
                }
            }
            if (tmax > min_top) {
                for (i32 rep = 0; rep < 2; ++rep) {
                    float bv = v;
                    u32 bi = row_id;
#pragma unroll
                    for (i32 o = 8; o > 0; o >>= 1) {
                        float ov = __shfl_xor_sync(hmask, bv, o);
                        u32 oi = __shfl_xor_sync(hmask, bi, o);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (orow == 0 && bv > top_v[ocol * TOPK + TOPK - 1]) {
                        i32 pos = TOPK - 1;
                        while (pos > 0 && bv > top_v[ocol * TOPK + pos - 1]) {
                            top_v[ocol * TOPK + pos] = top_v[ocol * TOPK + pos - 1];
                            top_i[ocol * TOPK + pos] = top_i[ocol * TOPK + pos - 1];
                            --pos;
                        }
                        top_v[ocol * TOPK + pos] = bv;
                        top_i[ocol * TOPK + pos] = bi;
                    }
                    if (row_id == bi) v = __int_as_float(0xff800000);
                }
                float new_min = (orow == 0) ? top_v[ocol * TOPK + TOPK - 1] : 0.0f;
                min_top = __shfl_sync(hmask, new_min, hbase);
            }
        }
        __syncthreads();

        for (i32 ci = 0; ci < my_chunks; ++ci) {
            cw[ci] = nw[ci];
            cs[ci] = ns[ci];
        }
    }

    if (tid < (i32)m * TOPK) {
        u32 col = (u32)(tid / TOPK);
        u32 k = (u32)(tid % TOPK);
        u64 off = (u64)col * (u64)gridDim.x * (u64)TOPK + (u64)blockIdx.x * (u64)TOPK + (u64)k;
        cand_vals[off] = top_v[col * TOPK + k];
        cand_ids[off] = top_i[col * TOPK + k];
    }
    if (cta_lse && ocol < (i32)m && orow == 0) {
        cta_lse[(u64)ocol * (u64)gridDim.x + (u64)blockIdx.x] = make_float2(lse_m, lse_s);
    }
    pdl_launch_dependents(pdl);
}

template <int WARPS, int MAX_CH>
__device__ __forceinline__ void mx_screen_p0_m1_impl(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8,
    const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals,
    u32* __restrict__ cand_ids,
    float2* __restrict__ cta_lse,
    u32 n_rows,
    u32 full_vocab,
    u32 n_chunks,
    u32 pdl
) {
    constexpr i32 THREADS = WARPS * 32;
    constexpr i32 TOPK = 4;
    pdl_wait(pdl);

    u32 n_blks = n_chunks * 4u;
    extern __shared__ __align__(16) u8 smem_raw[];
    float* xf_d = (float*)smem_raw;
    float* xf_s = xf_d + n_blks;
    float* red = xf_s + n_blks;
    float* top_v = red + 2 * WARPS * 16;
    u32* top_i = (u32*)(top_v + TOPK);

    i32 tid = (i32)threadIdx.x;
    i32 warp = tid >> 5;
    i32 lane = tid & 31;
    i32 g = lane >> 2;
    i32 t = lane & 3;
    u32 n_tiles = (n_rows + 15u) >> 4;

    for (u32 blk = (u32)tid; blk < n_blks; blk += (u32)THREADS) {
        u32 ds = x_q8[blk].ds;
        xf_d[blk] = f16_to_f32((u16)(ds & 0xffffu));
        xf_s[blk] = -1.5f * f16_to_f32((u16)(ds >> 16));
    }
    if (tid < TOPK) {
        top_v[tid] = __int_as_float(0xff800000);
        top_i[tid] = 0u;
    }
    __syncthreads();

    u32 bf0[MAX_CH * 4];
    u32 bf1[MAX_CH * 4];
    i32 my_chunks = 0;
    for (u32 c = (u32)warp; c < n_chunks && my_chunks < MAX_CH; c += (u32)WARPS, ++my_chunks) {
#pragma unroll
        for (i32 k = 0; k < 4; ++k) {
            u32 blk = c * 4u + (u32)k;
            if (g == 0) {
                const i32* q = (const i32*)x_q8[blk].qs;
                bf0[my_chunks * 4 + k] = (u32)__ldg(q + t);
                bf1[my_chunks * 4 + k] = (u32)__ldg(q + 4 + t);
            } else {
                bf0[my_chunks * 4 + k] = 0u;
                bf1[my_chunks * 4 + k] = 0u;
            }
        }
    }

    u32 tile = blockIdx.x;
    uint4 cw[MAX_CH];
    uint4 cs[MAX_CH];
    if (tile < n_tiles) {
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
            cw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
            cs[ci] = ld_nc_u4(sc + tc * 8ull + (u64)g);
        }
    }

    float min_top = __int_as_float(0xff800000);
    float lse_m = __int_as_float(0xff800000);
    float lse_s = 0.0f;
    i32 buf = 0;

    for (; tile < n_tiles; tile += gridDim.x, buf ^= 1) {
        u32 nt = tile + gridDim.x;
        uint4 nw[MAX_CH];
        uint4 ns[MAX_CH];
        if (nt < n_tiles) {
            for (i32 ci = 0; ci < my_chunks; ++ci) {
                u32 c = (u32)warp + (u32)ci * (u32)WARPS;
                u64 tc = (u64)nt * (u64)n_chunks + (u64)c;
                nw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                ns[ci] = ld_nc_u4(sc + tc * 8ull + (u64)g);
            }
        }

        float acc0 = 0.0f;
        float acc2 = 0.0f;
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u32 ww[4] = {cw[ci].x, cw[ci].y, cw[ci].z, cw[ci].w};
            u32 ss[4] = {cs[ci].x, cs[ci].y, cs[ci].z, cs[ci].w};
#pragma unroll
            for (i32 k = 0; k < 4; ++k) {
                u32 a[4] = {
                    ww[k] & 0x03030303u,
                    (ww[k] >> 2) & 0x03030303u,
                    (ww[k] >> 4) & 0x03030303u,
                    (ww[k] >> 6) & 0x03030303u
                };
                i32 cc[4];
                mma_s8_16832(cc, a, bf0[ci * 4 + k], bf1[ci * 4 + k]);
                if (t == 0) {
                    u32 blk = c * 4u + (u32)k;
                    float d0 = xf_d[blk];
                    float xs0 = xf_s[blk];
                    float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                    float s1 = f16_to_f32((u16)(ss[k] >> 16));
                    acc0 = fmaf(s0, fmaf(d0, (float)cc[0], xs0), acc0);
                    acc2 = fmaf(s1, fmaf(d0, (float)cc[2], xs0), acc2);
                }
            }
        }

        if (n_chunks > (u32)(WARPS * MAX_CH)) {
            for (u32 c = (u32)warp + (u32)(WARPS * MAX_CH); c < n_chunks; c += (u32)WARPS) {
                u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
                uint4 wqv = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                uint4 scv = ld_nc_u4(sc + tc * 8ull + (u64)g);
                u32 ww[4] = {wqv.x, wqv.y, wqv.z, wqv.w};
                u32 ss[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
                for (i32 k = 0; k < 4; ++k) {
                    u32 blk = c * 4u + (u32)k;
                    u32 b0 = 0u;
                    u32 b1 = 0u;
                    if (g == 0) {
                        const i32* q = (const i32*)x_q8[blk].qs;
                        b0 = (u32)__ldg(q + t);
                        b1 = (u32)__ldg(q + 4 + t);
                    }
                    u32 a[4] = {
                        ww[k] & 0x03030303u,
                        (ww[k] >> 2) & 0x03030303u,
                        (ww[k] >> 4) & 0x03030303u,
                        (ww[k] >> 6) & 0x03030303u
                    };
                    i32 cc[4];
                    mma_s8_16832(cc, a, b0, b1);
                    if (t == 0) {
                        float d0 = xf_d[blk];
                        float xs0 = xf_s[blk];
                        float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                        float s1 = f16_to_f32((u16)(ss[k] >> 16));
                        acc0 = fmaf(s0, fmaf(d0, (float)cc[0], xs0), acc0);
                        acc2 = fmaf(s1, fmaf(d0, (float)cc[2], xs0), acc2);
                    }
                }
            }
        }

        float* rbuf = red + buf * WARPS * 16;
        if (t == 0) {
            rbuf[warp * 16 + g] = acc0;
            rbuf[warp * 16 + g + 8] = acc2;
        }
        __syncthreads();

        if (tid < 16) {
            u32 row_id = tile * 16u + (u32)tid;
            bool row_valid = (row_id < n_rows);
            if (row_valid && vocab_ids != nullptr) {
                row_valid = (__ldg(vocab_ids + row_id) < full_vocab);
            }
            float v = __int_as_float(0xff800000);
            if (row_valid) {
                v = rbuf[tid];
#pragma unroll
                for (i32 w = 1; w < WARPS; ++w) v += rbuf[w * 16 + tid];
            }
            float tmax = v;
#pragma unroll
            for (i32 o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0x0000ffffu, tmax, o));
            if (cta_lse) {
                float te = row_valid ? __expf(v - tmax) : 0.0f;
#pragma unroll
                for (i32 o = 8; o > 0; o >>= 1) te += __shfl_xor_sync(0x0000ffffu, te, o);
                if (tid == 0 && tmax > __int_as_float(0xff800000)) {
                    if (tmax > lse_m) {
                        lse_s = (lse_s > 0.0f ? lse_s * __expf(lse_m - tmax) : 0.0f) + te;
                        lse_m = tmax;
                    } else {
                        lse_s += te * __expf(tmax - lse_m);
                    }
                }
            }
            if (tmax > min_top) {
                for (i32 rep = 0; rep < 2; ++rep) {
                    float bv = v;
                    u32 bi = row_id;
#pragma unroll
                    for (i32 o = 8; o > 0; o >>= 1) {
                        float ov = __shfl_xor_sync(0x0000ffffu, bv, o);
                        u32 oi = __shfl_xor_sync(0x0000ffffu, bi, o);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (tid == 0 && bv > top_v[TOPK - 1]) {
                        i32 pos = TOPK - 1;
                        while (pos > 0 && bv > top_v[pos - 1]) {
                            top_v[pos] = top_v[pos - 1];
                            top_i[pos] = top_i[pos - 1];
                            --pos;
                        }
                        top_v[pos] = bv;
                        top_i[pos] = bi;
                    }
                    if (row_id == bi) v = __int_as_float(0xff800000);
                }
                float new_min = (tid == 0) ? top_v[TOPK - 1] : 0.0f;
                min_top = __shfl_sync(0x0000ffffu, new_min, 0);
            }
        }

        for (i32 ci = 0; ci < my_chunks; ++ci) {
            cw[ci] = nw[ci];
            cs[ci] = ns[ci];
        }
    }

    __syncthreads();
    if (tid < TOPK) {
        u64 off = (u64)blockIdx.x * (u64)TOPK + (u64)tid;
        cand_vals[off] = top_v[tid];
        cand_ids[off] = top_i[tid];
    }
    if (tid == 0 && cta_lse) {
        cta_lse[blockIdx.x] = make_float2(lse_m, lse_s);
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(192, 2) void mx_screen_p0_m1_w6(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals, u32* __restrict__ cand_ids, float2* __restrict__ cta_lse,
    u32 n_rows, u32 full_vocab, u32 n_chunks, u32 pdl
) {
    mx_screen_p0_m1_impl<6, 4>(wq, sc, x_q8, vocab_ids, cand_vals, cand_ids, cta_lse, n_rows, full_vocab, n_chunks, pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_screen_p0_m1_w8(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals, u32* __restrict__ cand_ids, float2* __restrict__ cta_lse,
    u32 n_rows, u32 full_vocab, u32 n_chunks, u32 pdl
) {
    mx_screen_p0_m1_impl<8, 3>(wq, sc, x_q8, vocab_ids, cand_vals, cand_ids, cta_lse, n_rows, full_vocab, n_chunks, pdl);
}

extern "C" __global__ __launch_bounds__(192, 2) void mx_screen_p0_score_w6(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals, u32* __restrict__ cand_ids, float2* __restrict__ cta_lse,
    u32 n_rows, u32 full_vocab, u32 n_chunks, u32 m, u32 pdl
) {
    mx_screen_p0_impl<6, 4>(wq, sc, x_q8, vocab_ids, cand_vals, cand_ids, cta_lse, n_rows, full_vocab, n_chunks, m, pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_screen_p0_score_w8(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, const u32* __restrict__ vocab_ids,
    float* __restrict__ cand_vals, u32* __restrict__ cand_ids, float2* __restrict__ cta_lse,
    u32 n_rows, u32 full_vocab, u32 n_chunks, u32 m, u32 pdl
) {
    mx_screen_p0_impl<8, 3>(wq, sc, x_q8, vocab_ids, cand_vals, cand_ids, cta_lse, n_rows, full_vocab, n_chunks, m, pdl);
}

__device__ __forceinline__ float exact_mxfp8_dot_warp(
    const u8* __restrict__ w_mxfp8,
    const float* __restrict__ x_row,
    u32 row,
    u32 n_chunks,
    u32 lane,
    u32* __restrict__ my_s,
    bool fast_sup
) {
    const u8* row_ptr = w_mxfp8 + (u64)row * (u64)n_chunks * 132ull;
    float sum = 0.0f;
    u32 sub = lane >> 3;
    if (fast_sup) {
        u32 n_sup = n_chunks >> 2;
        for (u32 sup = 0u; sup < n_sup; ++sup) {
            const u8* sp = row_ptr + (u64)sup * 528ull;
            ((uint4*)my_s)[lane] = ld_nc_u4(sp + (u64)lane * 16ull);
            if (lane == 0u) {
                ((uint4*)my_s)[32u] = ld_nc_u4(sp + 512ull);
            }
            __syncwarp();
#pragma unroll
            for (u32 ci = 0u; ci < 4u; ++ci) {
                u32 c = sup * 4u + ci;
                u32 sc_word = my_s[ci * 33u];
                float d = ue8m0_to_f32((sc_word >> (sub * 8u)) & 0xffu);
                u32 q4 = my_s[ci * 33u + 1u + lane];
                float4 xv = __ldg((const float4*)(x_row + (u64)c * 128ull + (u64)lane * 4ull));
                float w0, w1, w2, w3;
                fp8x2_to_f32x2((u16)(q4 & 0xffffu), w0, w1);
                fp8x2_to_f32x2((u16)(q4 >> 16), w2, w3);
                float part = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
                sum = fmaf(d, part, sum);
            }
            __syncwarp();
        }
    } else {
        for (u32 c = 0u; c < n_chunks; ++c) {
            const u8* blk = row_ptr + (u64)c * 132ull;
            float d = ue8m0_to_f32(__ldg(blk + sub));
            u32 q4 = __ldg((const u32*)(blk + 4u + lane * 4u));
            float4 xv = __ldg((const float4*)(x_row + (u64)c * 128ull + (u64)lane * 4ull));
            float w0, w1, w2, w3;
            fp8x2_to_f32x2((u16)(q4 & 0xffffu), w0, w1);
            fp8x2_to_f32x2((u16)(q4 >> 16), w2, w3);
            float part = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
            sum = fmaf(d, part, sum);
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_screen_exact_block(
    const u8* __restrict__ w_mxfp8,
    const float* __restrict__ x,
    const u32* __restrict__ vocab_ids,
    const float* __restrict__ cand_vals,
    const u32* __restrict__ cand_ids,
    float* __restrict__ blk_vals,
    u32* __restrict__ blk_ids,
    float2* __restrict__ blk_ex_lse,
    float2* __restrict__ blk_ap_lse,
    u32 n_cands,
    u32 n_rows,
    u32 full_vocab,
    u32 n_chunks,
    u32 k,
    u32 pdl
) {
    pdl_wait(pdl);
    __shared__ __align__(16) u32 s_ex[8][132];
    u32 col = blockIdx.y;
    u32 warp = threadIdx.x >> 5;
    u32 lane = threadIdx.x & 31u;
    const float* x_row = x + (u64)col * (u64)k;
    const float* cv = cand_vals + (u64)col * (u64)n_cands;
    const u32* ci = cand_ids + (u64)col * (u64)n_cands;
    bool fast_sup = (((u64)w_mxfp8 & 15ull) == 0ull) && ((n_chunks & 3u) == 0u);
    u32* my_s = s_ex[warp];

    float best_v = __int_as_float(0xff800000);
    u32 best_i = 0xffffffffu;
    float ex_m = __int_as_float(0xff800000);
    float ex_s = 0.0f;
    float ap_m = __int_as_float(0xff800000);
    float ap_s = 0.0f;
    u32 total_warps = gridDim.x * 8u;
    u32 gw = blockIdx.x * 8u + warp;

    for (u32 idx = gw; idx < n_cands; idx += total_warps) {
        float approx = cv[idx];
        u32 row = ci[idx];
        if (approx > __int_as_float(0xff800000) && row < n_rows) {
            u32 orig = (vocab_ids != nullptr) ? __ldg(vocab_ids + row) : row;
            u32 lim = (vocab_ids != nullptr) ? full_vocab : n_rows;
            if (orig < lim) {
                float dot = exact_mxfp8_dot_warp(w_mxfp8, x_row, orig, n_chunks, lane, my_s, fast_sup);
                if (dot > best_v || (dot == best_v && orig < best_i)) {
                    best_v = dot;
                    best_i = orig;
                }
                if (lane == 0u && blk_ex_lse) {
                    if (dot > ex_m) {
                        ex_s = (ex_s > 0.0f ? ex_s * __expf(ex_m - dot) : 0.0f) + 1.0f;
                        ex_m = dot;
                    } else {
                        ex_s += __expf(dot - ex_m);
                    }
                    if (approx > ap_m) {
                        ap_s = (ap_s > 0.0f ? ap_s * __expf(ap_m - approx) : 0.0f) + 1.0f;
                        ap_m = approx;
                    } else {
                        ap_s += __expf(approx - ap_m);
                    }
                }
            }
        }
    }

    __shared__ float sv[8];
    __shared__ u32 si[8];
    __shared__ float sem[8];
    __shared__ float ses[8];
    __shared__ float sam[8];
    __shared__ float sas[8];
    if (lane == 0u) {
        sv[warp] = best_v;
        si[warp] = best_i;
        sem[warp] = ex_m;
        ses[warp] = ex_s;
        sam[warp] = ap_m;
        sas[warp] = ap_s;
    }
    __syncthreads();
    if (warp == 0u) {
        float bv = (lane < 8u) ? sv[lane] : __int_as_float(0xff800000);
        u32 bi = (lane < 8u) ? si[lane] : 0xffffffffu;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float em = (lane < 8u) ? sem[lane] : __int_as_float(0xff800000);
        float am = (lane < 8u) ? sam[lane] : __int_as_float(0xff800000);
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            em = fmaxf(em, __shfl_xor_sync(0xffffffffu, em, o));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        }
        float es = (lane < 8u && ses[lane] > 0.0f) ? (ses[lane] * __expf(sem[lane] - em)) : 0.0f;
        float as_v = (lane < 8u && sas[lane] > 0.0f) ? (sas[lane] * __expf(sam[lane] - am)) : 0.0f;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            es += __shfl_xor_sync(0xffffffffu, es, o);
            as_v += __shfl_xor_sync(0xffffffffu, as_v, o);
        }
        if (lane == 0u) {
            u64 off = (u64)col * (u64)gridDim.x + (u64)blockIdx.x;
            blk_vals[off] = bv;
            blk_ids[off] = bi;
            if (blk_ex_lse) {
                blk_ex_lse[off] = make_float2(em, es);
                blk_ap_lse[off] = make_float2(am, as_v);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(128, 1) void mx_screen_final_reduce(
    const float* __restrict__ blk_vals,
    const u32* __restrict__ blk_ids,
    const float2* __restrict__ cta_lse,
    const float2* __restrict__ blk_ex_lse,
    const float2* __restrict__ blk_ap_lse,
    u32* __restrict__ out_token_ids,
    float* __restrict__ out_values,
    float* __restrict__ out_probs,
    u32 n_blocks,
    u32 n_p0_blocks,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 col = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    const float* bv_ptr = blk_vals + (u64)col * (u64)n_blocks;
    const u32* bi_ptr = blk_ids + (u64)col * (u64)n_blocks;

    float bv = __int_as_float(0xff800000);
    u32 bi = 0xffffffffu;
    for (u32 i = tid; i < n_blocks; i += blockDim.x) {
        float v = bv_ptr[i];
        u32 id = bi_ptr[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[4];
    __shared__ u32 si[4];
    __shared__ float s_rv;
    __shared__ u32 s_ri;
    if (lane == 0u) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0u) {
        float rv = (lane < 4u) ? sv[lane] : __int_as_float(0xff800000);
        u32 ri = (lane < 4u) ? si[lane] : 0xffffffffu;
#pragma unroll
        for (i32 o = 2; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0u) {
            out_token_ids[col] = (ri == 0xffffffffu) ? 0u : ri;
            if (out_values) out_values[col] = rv;
            s_rv = rv;
            s_ri = ri;
        }
    }
    if (out_probs) {
        __syncthreads();
        float best_v = s_rv;
        u32 best_id = s_ri;
        float s_all = 0.0f;
        float s_ex = 0.0f;
        float s_ap = 0.0f;
        if (best_id != 0xffffffffu) {
            const float2* cl = cta_lse + (u64)col * (u64)n_p0_blocks;
            for (u32 i = tid; i < n_p0_blocks; i += blockDim.x) {
                float2 p = cl[i];
                if (p.y > 0.0f) s_all += p.y * __expf(p.x - best_v);
            }
            const float2* el = blk_ex_lse + (u64)col * (u64)n_blocks;
            const float2* al = blk_ap_lse + (u64)col * (u64)n_blocks;
            for (u32 i = tid; i < n_blocks; i += blockDim.x) {
                float2 pe = el[i];
                if (pe.y > 0.0f) s_ex += pe.y * __expf(pe.x - best_v);
                float2 pa = al[i];
                if (pa.y > 0.0f) s_ap += pa.y * __expf(pa.x - best_v);
            }
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) {
            s_all += __shfl_xor_sync(0xffffffffu, s_all, o);
            s_ex += __shfl_xor_sync(0xffffffffu, s_ex, o);
            s_ap += __shfl_xor_sync(0xffffffffu, s_ap, o);
        }
        __shared__ float sa[4];
        __shared__ float se[4];
        __shared__ float sp[4];
        if (lane == 0u) {
            sa[warp] = s_all;
            se[warp] = s_ex;
            sp[warp] = s_ap;
        }
        __syncthreads();
        if (warp == 0u) {
            float ta = (lane < 4u) ? sa[lane] : 0.0f;
            float te = (lane < 4u) ? se[lane] : 0.0f;
            float tp = (lane < 4u) ? sp[lane] : 0.0f;
#pragma unroll
            for (i32 o = 2; o > 0; o >>= 1) {
                ta += __shfl_xor_sync(0xffffffffu, ta, o);
                te += __shfl_xor_sync(0xffffffffu, te, o);
                tp += __shfl_xor_sync(0xffffffffu, tp, o);
            }
            if (lane == 0u) {
                float tail = fmaxf(0.0f, ta - tp);
                float denom = fmaxf(1.0f, te + tail);
                out_probs[col] = (best_id == 0xffffffffu) ? 1.0f : (1.0f / denom);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

template <int WARPS, int MAX_CH>
__device__ __forceinline__ void mx_vhead_score_2bit_impl(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8,
    float* __restrict__ y,
    VHeadScratch* __restrict__ vs,
    u32 n_rows,
    u32 n_chunks,
    u32 m,
    u64 ld_y,
    u32 compute_pmax,
    u32 pdl
) {
    constexpr i32 THREADS = WARPS * 32;
    constexpr i32 VHIST = 1024;
    constexpr float VBIN = 8.0f;
    constexpr i32 VKEEP = 64;
    constexpr i32 VTARGET = 2048;

    pdl_wait(pdl);

    u32 n_blks = n_chunks * 4u;
    extern __shared__ __align__(16) u8 smem_raw[];
    float4* xf = (float4*)smem_raw;
    float* red = (float*)(xf + n_blks * 4u);

    i32 tid = (i32)threadIdx.x;
    i32 warp = tid >> 5;
    i32 lane = tid & 31;
    i32 g = lane >> 2;
    i32 t = lane & 3;
    u32 n_tiles = (n_rows + 15u) >> 4;

    if (blockIdx.x == 0u) {
        u32 total_cb = m * n_blks;
        for (u32 cb = (u32)warp; cb < total_cb; cb += (u32)WARPS) {
            u32 col_i = cb / n_blks;
            u32 blk_i = cb % n_blks;
            const Q81Block& qb = x_q8[(u64)col_i * (u64)n_blks + (u64)blk_i];
            float d_f = f16_to_f32((u16)(qb.ds & 0xffffu));
            float s_f = f16_to_f32((u16)(qb.ds >> 16));
            i32 qv = (i32)qb.qs[lane];
            i32 qsum_i = qv;
            i32 qsq_i = qv * qv;
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) {
                qsum_i += __shfl_xor_sync(0xffffffffu, qsum_i, o);
                qsq_i += __shfl_xor_sync(0xffffffffu, qsq_i, o);
            }
            if (lane == 0) {
                float xh_sq = d_f * d_f * (float)qsq_i;
                float dx_sq = 10.5f * d_f * d_f + 1.0e-10f;
                float xs_diff = s_f - d_f * (float)qsum_i;
                float xs_sq = 2.25f * xs_diff * xs_diff;
                atomicAdd(&vs->col_x_hat_sq[col_i], xh_sq);
                atomicAdd(&vs->col_dx_sq[col_i], dx_sq);
                atomicAdd(&vs->col_xs_err_sq[col_i], xs_sq);
            }
        }
    }

    for (u32 idx = (u32)tid; idx < n_blks * 4u; idx += (u32)THREADS) {
        u32 blk = idx >> 2;
        u32 pair = idx & 3u;
        u32 c0 = pair * 2u;
        u32 c1 = c0 + 1u;
        float d0 = 0.0f, d1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
        if (c0 < m) {
            u32 ds = x_q8[(u64)c0 * (u64)n_blks + (u64)blk].ds;
            d0 = f16_to_f32((u16)(ds & 0xffffu));
            xs0 = -1.5f * f16_to_f32((u16)(ds >> 16));
        }
        if (c1 < m) {
            u32 ds = x_q8[(u64)c1 * (u64)n_blks + (u64)blk].ds;
            d1 = f16_to_f32((u16)(ds & 0xffffu));
            xs1 = -1.5f * f16_to_f32((u16)(ds >> 16));
        }
        xf[idx] = make_float4(d0, d1, xs0, xs1);
    }
    __syncthreads();

    u32 bf0[MAX_CH * 4];
    u32 bf1[MAX_CH * 4];
    i32 my_chunks = 0;
    for (u32 c = (u32)warp; c < n_chunks && my_chunks < MAX_CH; c += (u32)WARPS, ++my_chunks) {
#pragma unroll
        for (i32 k = 0; k < 4; ++k) {
            u32 blk = c * 4u + (u32)k;
            if ((u32)g < m) {
                const i32* q = (const i32*)x_q8[(u64)g * (u64)n_blks + (u64)blk].qs;
                bf0[my_chunks * 4 + k] = (u32)__ldg(q + t);
                bf1[my_chunks * 4 + k] = (u32)__ldg(q + 4 + t);
            } else {
                bf0[my_chunks * 4 + k] = 0u;
                bf1[my_chunks * 4 + k] = 0u;
            }
        }
    }

    u32 tile = blockIdx.x;
    uint4 cw[MAX_CH];
    if (tile < n_tiles) {
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
            cw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
        }
    }

    i32 orow = tid & 15;
    i32 ocol = tid >> 4;
    i32 chunk_sz = (i32)(n_tiles / (u32)VTARGET);
    if (chunk_sz < 1) chunk_sz = 1;
    i32 sub = 0;
    float vmax = __int_as_float(0xff800000);
    float cmax = __int_as_float(0xff800000);
    float cmin = __int_as_float(0x7f800000);
    float max_row_ssq = 0.0f;
    float lse_m = __int_as_float(0xff800000);
    double lse_s = 0.0;

    auto emit_max = [&]() {
        float vm = vmax;
#pragma unroll
        for (i32 o = 8; o > 0; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        if ((lane & 15) == 0 && ocol < (i32)m && vm > __int_as_float(0xff800000)) {
            i32 bin = (i32)floorf(vm * VBIN) + VHIST / 2;
            if (bin < 0) bin = 0;
            if (bin >= VHIST) bin = VHIST - 1;
            atomicAdd(&vs->hist_pair[ocol][bin >> 1], (bin & 1) ? 0x00010000u : 1u);
        }
        vmax = __int_as_float(0xff800000);
    };

    for (; tile < n_tiles; tile += gridDim.x) {
        u32 nt = tile + gridDim.x;
        uint4 nw[MAX_CH];
        if (nt < n_tiles) {
            for (i32 ci = 0; ci < my_chunks; ++ci) {
                u32 c = (u32)warp + (u32)ci * (u32)WARPS;
                u64 tc = (u64)nt * (u64)n_chunks + (u64)c;
                nw[ci] = ld_nc_u4(wq + tc * 32ull + (u64)lane);
            }
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s0_sq = 0.0f;
        float s1_sq = 0.0f;
        for (i32 ci = 0; ci < my_chunks; ++ci) {
            u32 c = (u32)warp + (u32)ci * (u32)WARPS;
            u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
            uint4 scv = ld_nc_u4(sc + tc * 8ull + (u64)g);
            u32 ww[4] = {cw[ci].x, cw[ci].y, cw[ci].z, cw[ci].w};
            u32 ss[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
            for (i32 k = 0; k < 4; ++k) {
                u32 a[4] = {
                    ww[k] & 0x03030303u,
                    (ww[k] >> 2) & 0x03030303u,
                    (ww[k] >> 4) & 0x03030303u,
                    (ww[k] >> 6) & 0x03030303u
                };
                i32 cc[4];
                mma_s8_16832(cc, a, bf0[ci * 4 + k], bf1[ci * 4 + k]);
                u32 blk = c * 4u + (u32)k;
                float4 f = xf[blk * 4u + (u32)t];
                float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                float s1 = f16_to_f32((u16)(ss[k] >> 16));
                acc[0] = fmaf(s0, fmaf(f.x, (float)cc[0], f.z), acc[0]);
                acc[1] = fmaf(s0, fmaf(f.y, (float)cc[1], f.w), acc[1]);
                acc[2] = fmaf(s1, fmaf(f.x, (float)cc[2], f.z), acc[2]);
                acc[3] = fmaf(s1, fmaf(f.y, (float)cc[3], f.w), acc[3]);
                if (t == 0) {
                    s0_sq = fmaf(s0, s0, s0_sq);
                    s1_sq = fmaf(s1, s1, s1_sq);
                }
            }
        }

        if (n_chunks > (u32)(WARPS * MAX_CH)) {
            for (u32 c = (u32)warp + (u32)(WARPS * MAX_CH); c < n_chunks; c += (u32)WARPS) {
                u64 tc = (u64)tile * (u64)n_chunks + (u64)c;
                uint4 wqv = ld_nc_u4(wq + tc * 32ull + (u64)lane);
                uint4 scv = ld_nc_u4(sc + tc * 8ull + (u64)g);
                u32 ww[4] = {wqv.x, wqv.y, wqv.z, wqv.w};
                u32 ss[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
                for (i32 k = 0; k < 4; ++k) {
                    u32 blk = c * 4u + (u32)k;
                    u32 b0 = 0u;
                    u32 b1 = 0u;
                    if ((u32)g < m) {
                        const i32* q = (const i32*)x_q8[(u64)g * (u64)n_blks + (u64)blk].qs;
                        b0 = (u32)__ldg(q + t);
                        b1 = (u32)__ldg(q + 4 + t);
                    }
                    u32 a[4] = {
                        ww[k] & 0x03030303u,
                        (ww[k] >> 2) & 0x03030303u,
                        (ww[k] >> 4) & 0x03030303u,
                        (ww[k] >> 6) & 0x03030303u
                    };
                    i32 cc[4];
                    mma_s8_16832(cc, a, b0, b1);
                    float4 f = xf[blk * 4u + (u32)t];
                    float s0 = f16_to_f32((u16)(ss[k] & 0xffffu));
                    float s1 = f16_to_f32((u16)(ss[k] >> 16));
                    acc[0] = fmaf(s0, fmaf(f.x, (float)cc[0], f.z), acc[0]);
                    acc[1] = fmaf(s0, fmaf(f.y, (float)cc[1], f.w), acc[1]);
                    acc[2] = fmaf(s1, fmaf(f.x, (float)cc[2], f.z), acc[2]);
                    acc[3] = fmaf(s1, fmaf(f.y, (float)cc[3], f.w), acc[3]);
                    if (t == 0) {
                        s0_sq = fmaf(s0, s0, s0_sq);
                        s1_sq = fmaf(s1, s1, s1_sq);
                    }
                }
            }
        }

        red[(warp * 16 + g) * 9 + 2 * t] = acc[0];
        red[(warp * 16 + g) * 9 + 2 * t + 1] = acc[1];
        red[(warp * 16 + g + 8) * 9 + 2 * t] = acc[2];
        red[(warp * 16 + g + 8) * 9 + 2 * t + 1] = acc[3];
        if (t == 0) {
            red[(warp * 16 + g) * 9 + 8] = s0_sq;
            red[(warp * 16 + g + 8) * 9 + 8] = s1_sq;
        }
        __syncthreads();

        if (ocol < (i32)m) {
            u32 row_id = tile * 16u + (u32)orow;
            float tv = __int_as_float(0xff800000);
            if (row_id < n_rows) {
                float v = red[orow * 9 + ocol];
#pragma unroll
                for (i32 w = 1; w < WARPS; ++w) v += red[(w * 16 + orow) * 9 + ocol];
                y[(u64)ocol * ld_y + (u64)row_id] = v;
                vmax = fmaxf(vmax, v);
                cmax = fmaxf(cmax, v);
                cmin = fminf(cmin, v);
                tv = v;
            }
            if (compute_pmax) {
                u32 hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
                float tmax = tv;
#pragma unroll
                for (i32 o = 8; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(hmask, tmax, o));
                if (tmax > __int_as_float(0xff800000)) {
                    float te = (row_id < n_rows) ? expf(tv - tmax) : 0.0f;
#pragma unroll
                    for (i32 o = 8; o > 0; o >>= 1) te += __shfl_xor_sync(hmask, te, o);
                    if (orow == 0) {
                        if (tmax > lse_m) {
                            lse_s = (lse_s > 0.0 ? lse_s * exp((double)lse_m - (double)tmax) : 0.0) + (double)te;
                            lse_m = tmax;
                        } else {
                            lse_s += (double)te * exp((double)tmax - (double)lse_m);
                        }
                    }
                }
            }
        }
        if (tid < 16) {
            u32 row_id = tile * 16u + (u32)tid;
            if (row_id < n_rows) {
                float rsq = red[tid * 9 + 8];
#pragma unroll
                for (i32 w = 1; w < WARPS; ++w) rsq += red[(w * 16 + tid) * 9 + 8];
                max_row_ssq = fmaxf(max_row_ssq, rsq);
            }
        }
        __syncthreads();

        for (i32 ci = 0; ci < my_chunks; ++ci) {
            cw[ci] = nw[ci];
        }
        if (++sub == chunk_sz) {
            emit_max();
            sub = 0;
        }
    }
    if (sub > 0) emit_max();

    float cm = cmax;
    float cn = cmin;
#pragma unroll
    for (i32 o = 8; o > 0; o >>= 1) {
        cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, o));
        cn = fminf(cn, __shfl_xor_sync(0xffffffffu, cn, o));
    }
    if ((lane & 15) == 0 && ocol < (i32)m) {
        if (cm > __int_as_float(0xff800000)) atomic_max_f32_ordered((u32*)&vs->col_max[ocol], cm);
        if (cn < __int_as_float(0x7f800000)) atomic_min_f32_ordered((u32*)&vs->col_min[ocol], cn);
        if (compute_pmax && blockIdx.x < 168u) {
            vs->lse.score.m[ocol][blockIdx.x] = lse_m;
            vs->lse.score.s[ocol][blockIdx.x] = lse_s;
        }
    }
    if (tid < 16) {
        float rss = max_row_ssq;
#pragma unroll
        for (i32 o = 8; o > 0; o >>= 1) rss = fmaxf(rss, __shfl_xor_sync(0x0000ffffu, rss, o));
        if (tid == 0 && rss > 0.0f) atomic_max_f32_nonneg(&vs->max_row_s_sq, rss);
    }

    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = (atomicAdd(&vs->done_score, 1u) == gridDim.x - 1u);
    }
    __syncthreads();
    if (!last) {
        pdl_launch_dependents(pdl);
        return;
    }
    __threadfence();

    for (u32 c = (u32)warp; c < m; c += (u32)WARPS) {
        u32 run = 0u;
        u32 row_v = 0u;
        i32 row = -1;
        for (i32 i = (VHIST / 32) - 1; i >= 0; --i) {
            u32 pw = __ldcg(&vs->hist_pair[c][i * 16 + (lane >> 1)]);
            u32 vi = (lane & 1) ? (pw >> 16) : (pw & 0xffffu);
            u32 ti = __reduce_add_sync(0xffffffffu, vi);
            if (run + ti >= (u32)VKEEP) {
                row = i;
                row_v = vi;
                break;
            }
            run += ti;
        }
        i32 bin = -1;
        if (row >= 0) {
            u32 suf = row_v;
#pragma unroll
            for (i32 o = 1; o < 32; o <<= 1) {
                u32 u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            u32 bm = __ballot_sync(0xffffffffu, run + suf >= (u32)VKEEP);
            bin = row * 32 + 31 - __clz((i32)bm);
        }
        if (lane == 0) {
            float gmax = ordered_u32_to_f32(__ldcg((const u32*)&vs->col_max[c]));
            float gmin = ordered_u32_to_f32(__ldcg((const u32*)&vs->col_min[c]));
            float spread = fmaxf(0.0f, gmax - gmin);
            float delta = (spread < 4.0f) ? fmaxf(0.5f * spread, 1.0f) : 4.0f;
            float base_thr = (bin > 0 && bin < VHIST - 1) ? ((float)(bin - VHIST / 2) / VBIN) : gmax;
            vs->thr[c] = (bin > 0 && bin < VHIST - 1) ? (base_thr - delta) : __int_as_float(0xff800000);
        }
        if (compute_pmax) {
            u32 nb_cta = gridDim.x < 168u ? gridDim.x : 168u;
            float ref_m = __int_as_float(0xff800000);
            for (u32 b = (u32)lane; b < nb_cta; b += 32u) {
                ref_m = fmaxf(ref_m, __ldcg(&vs->lse.score.m[c][b]));
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) ref_m = fmaxf(ref_m, __shfl_xor_sync(0xffffffffu, ref_m, o));
            double tot_s = 0.0;
            if (isfinite(ref_m)) {
                for (u32 b = (u32)lane; b < nb_cta; b += 32u) {
                    float bm = __ldcg(&vs->lse.score.m[c][b]);
                    double bs = __ldcg(&vs->lse.score.s[c][b]);
                    if (bs > 0.0 && isfinite(bm)) {
                        tot_s += bs * exp((double)bm - (double)ref_m);
                    }
                }
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) {
                u32 lo = __double2loint(tot_s);
                u32 hi = __double2hiint(tot_s);
                lo = __shfl_xor_sync(0xffffffffu, lo, o);
                hi = __shfl_xor_sync(0xffffffffu, hi, o);
                tot_s += __hiloint2double(hi, lo);
            }
            if (lane == 0) {
                vs->approx_ref[c] = ref_m;
                vs->approx_sum[c] = tot_s;
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(192, 2) void mx_vhead_score_2bit_w6(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, float* __restrict__ y, VHeadScratch* __restrict__ vs,
    u32 n_rows, u32 n_chunks, u32 m, u64 ld_y, u32 compute_pmax, u32 pdl
) {
    mx_vhead_score_2bit_impl<6, 4>(wq, sc, x_q8, y, vs, n_rows, n_chunks, m, ld_y, compute_pmax, pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_vhead_score_2bit_w8(
    const uint4* __restrict__ wq, const uint4* __restrict__ sc,
    const Q81Block* __restrict__ x_q8, float* __restrict__ y, VHeadScratch* __restrict__ vs,
    u32 n_rows, u32 n_chunks, u32 m, u64 ld_y, u32 compute_pmax, u32 pdl
) {
    mx_vhead_score_2bit_impl<8, 3>(wq, sc, x_q8, y, vs, n_rows, n_chunks, m, ld_y, compute_pmax, pdl);
}

__device__ __forceinline__ double shfl_xor_f64_dev(double v, i32 off) {
    u32 lo = __double2loint(v);
    u32 hi = __double2hiint(v);
    lo = __shfl_xor_sync(0xffffffffu, lo, off);
    hi = __shfl_xor_sync(0xffffffffu, hi, off);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ void mx_rescore_group16(
    const u8* __restrict__ w_mxfp8,
    const u32* __restrict__ x_u32,
    float* __restrict__ y,
    u64 ld_y,
    u32 m,
    u32 k,
    const u32* __restrict__ list,
    u32 grp,
    u32 n_items,
    u32 tid,
    u64 pol,
    float* __restrict__ s_part,
    const float* __restrict__ s_approx_ref,
    bool do_pmax,
    u64& local_best_packed,
    float& local_max_err,
    float& local_sum_sq_err,
    u32& local_cnt,
    double& local_ap_s,
    float& local_ex_m,
    double& local_ex_s
) {
    u32 wp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 wp_lo = wp & 7u;
    u32 wp_hi = wp >> 3;
    u32 nb = k >> 5;
    u32 xwords = nb * 9u;
    u64 rb = (u64)(k >> 7) * 132ull;
    u32 base = grp * 16u;
    u32 ia = base + g;
    u32 ib = ia + 8u;
    u32 row_a = list[ia < n_items ? ia : (n_items - 1u)] & 0x00ffffffu;
    u32 row_b = list[ib < n_items ? ib : (n_items - 1u)] & 0x00ffffffu;
    const u8* wra = w_mxfp8 + (u64)row_a * rb;
    const u8* wrb = w_mxfp8 + (u64)row_b * rb;
    const u32* xg = (g < m) ? (x_u32 + (u64)g * (u64)xwords) : 0;
    const u32* x0 = (2u * t < m) ? (x_u32 + (u64)(2u * t) * (u64)xwords) : 0;
    const u32* x1 = (2u * t + 1u < m) ? (x_u32 + (u64)(2u * t + 1u) * (u64)xwords) : 0;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 steps = (nb + 15u) >> 4;
    for (u32 mi = 0u; mi < steps; ++mi) {
        u32 u = wp + 16u * mi;
        if (u >= nb) break;
        const u8* ba = wra + (u64)(u >> 2) * 132ull;
        const u8* qa = ba + 4u + 32u * (u & 3u) + 4u * t;
        u32 wa0 = ld_stream_ef_u32(qa, pol);
        u32 wa1 = ld_stream_ef_u32(qa + 16u, pol);
        const u8* bb = wrb + (u64)(u >> 2) * 132ull;
        const u8* qb = bb + 4u + 32u * (u & 3u) + 4u * t;
        u32 wb0 = ld_stream_ef_u32(qb, pol);
        u32 wb1 = ld_stream_ef_u32(qb + 16u, pol);
        u32 a0[4] = {
            mx_e4m3x2_half2(wa0),
            mx_e4m3x2_half2(wb0),
            mx_e4m3x2_half2(wa0 >> 16),
            mx_e4m3x2_half2(wb0 >> 16)
        };
        u32 a1[4] = {
            mx_e4m3x2_half2(wa1),
            mx_e4m3x2_half2(wb1),
            mx_e4m3x2_half2(wa1 >> 16),
            mx_e4m3x2_half2(wb1 >> 16)
        };
        float dwa = ue8m0_to_f32(__ldg(ba + (u & 3u)));
        float dwb = ue8m0_to_f32(__ldg(bb + (u & 3u)));
        u32 q0 = xg ? xg[9u * u + 1u + t] : 0u;
        u32 q1 = xg ? xg[9u * u + 5u + t] : 0u;
        float d0 = x0 ? f16_to_f32((u16)(x0[9u * u] & 0xffffu)) : 0.0f;
        float d1 = x1 ? f16_to_f32((u16)(x1[9u * u] & 0xffffu)) : 0.0f;
        u32 b00, b01, b10, b11;
        mx_s8x4_half2(q0, b00, b01);
        mx_s8x4_half2(q1, b10, b11);
        float c[4];
        mx_mma_f16_k16(c, a0, b00, b01, kZero);
        mx_mma_f16_k16(c, a1, b10, b11, c);
        if ((mi & 1u) == 0u) {
            acc0[0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc0[0]);
            acc0[1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc0[1]);
            acc0[2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc0[2]);
            acc0[3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc0[3]);
        } else {
            acc1[0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc1[0]);
            acc1[1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc1[1]);
            acc1[2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc1[2]);
            acc1[3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc1[3]);
        }
    }
#pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        u32 col = 2u * t + (q & 1u);
        u32 row = 8u * (q >> 1) + g;
        s_part[(col * 16u + row) * 17u + wp_hi * 8u + wp_lo] = __fadd_rn(acc0[q], acc1[q]);
    }
    __syncthreads();
    if (tid < 128u) {
        u32 row_l = tid & 15u;
        u32 col = tid >> 4;
        u32 idx = base + row_l;
        if (col < m && idx < n_items) {
            u32 entry = list[idx];
            if ((entry >> 24) & (1u << col)) {
                const float* p = s_part + (col * 16u + row_l) * 17u;
                float wv[8];
#pragma unroll
                for (u32 w = 0u; w < 8u; ++w) wv[w] = __fadd_rn(p[w], p[8u + w]);
                float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
                float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
                float exact = __fadd_rn(r0, r1);
                u32 row = entry & 0x00ffffffu;
                float* yp = y + (u64)col * ld_y + (u64)row;
                float approx = *yp;
                *yp = exact;
                float err = fabsf(exact - approx);
                local_max_err = fmaxf(local_max_err, err);
                local_sum_sq_err += err * err;
                local_cnt += 1u;
                u64 cur_p = ((u64)f32_to_ordered_u32(exact) << 32) | (u64)(0xffffffffu - row);
                if (cur_p > local_best_packed) local_best_packed = cur_p;
                if (do_pmax) {
                    float ref_m = s_approx_ref[col];
                    if (isfinite(ref_m) && isfinite(approx)) {
                        local_ap_s += exp((double)approx - (double)ref_m);
                    }
                    if (isfinite(exact)) {
                        if (exact > local_ex_m) {
                            local_ex_s = (local_ex_s > 0.0 ? local_ex_s * exp((double)local_ex_m - (double)exact) : 0.0) + 1.0;
                            local_ex_m = exact;
                        } else {
                            local_ex_s += exp((double)exact - (double)local_ex_m);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(512, 2) void mx_vhead_rescore_exact(
    const u8* __restrict__ w_mxfp8,
    const Q81Block* __restrict__ x_q8,
    float* __restrict__ y,
    VHeadScratch* __restrict__ vs,
    u32* __restrict__ out_token_ids,
    float* __restrict__ out_pmax,
    u32 n_rows,
    u32 n_chunks,
    u32 m,
    u32 k,
    u64 ld_y,
    u32 pdl
) {
    (void)n_chunks;
    constexpr u32 VLIST = 3072u;
    constexpr u32 STEP = 512u;
    constexpr u32 MAX_CTA_RESCORE = 1024u;

    u64 pol = l2_evict_first_policy();
    pdl_wait(pdl);
    const u32* x_u32 = pdl_coherent((const u32*)x_q8);
    y = pdl_coherent(y);

    __shared__ u32 list[VLIST];
    __shared__ float s_part[8 * 16 * 17];
    __shared__ float thr[8];
    __shared__ float s_approx_ref[8];
    __shared__ u32 count;
    __shared__ u32 cta_cnt[8];
    __shared__ u32 cta_uncertain;

    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    bool do_pmax = (out_pmax != 0);

    if (tid < 8u) {
        thr[tid] = (tid < m) ? __ldcg(&vs->thr[tid]) : __int_as_float(0x7f800000);
        s_approx_ref[tid] = (do_pmax && tid < m) ? __ldcg(&vs->approx_ref[tid]) : __int_as_float(0xff800000);
        cta_cnt[tid] = 0u;
    }
    if (tid == 0u) {
        count = 0u;
        cta_uncertain = 0u;
    }
    __syncthreads();

    u64 local_best_packed = ((u64)f32_to_ordered_u32(__int_as_float(0xff800000)) << 32);
    float local_max_err = 0.0f;
    float local_sum_sq_err = 0.0f;
    u32 local_cnt = 0u;
    double local_ap_s = 0.0;
    float local_ex_m = __int_as_float(0xff800000);
    double local_ex_s = 0.0;

    u32 n4 = (n_rows + 3u) >> 2;
    for (u32 i0 = blockIdx.x * STEP; i0 < n4; i0 += gridDim.x * STEP) {
        u32 r4 = i0 + tid;
        u32 cm0 = 0u, cm1 = 0u, cm2 = 0u, cm3 = 0u;
        u32 skip_mask = cta_uncertain;
        if (r4 < n4) {
            u32 base_r = r4 << 2;
            u32 probe_mask = (i0 == blockIdx.x * STEP && tid == 0u) ? (((1u << m) - 1u) & ~skip_mask) : 0u;
            if (probe_mask != 0u) {
                if (base_r + 0u < n_rows) cm0 |= probe_mask;
                if (base_r + 1u < n_rows) cm1 |= probe_mask;
                if (base_r + 2u < n_rows) cm2 |= probe_mask;
                if (base_r + 3u < n_rows) cm3 |= probe_mask;
            }
            for (u32 col = 0u; col < m; ++col) {
                if (skip_mask & (1u << col)) continue;
                float th = thr[col];
                u32 bit = 1u << col;
                if (base_r + 3u < n_rows) {
                    float4 v = __ldcg((const float4*)(y + (u64)col * ld_y) + r4);
                    if (v.x >= th) cm0 |= bit;
                    if (v.y >= th) cm1 |= bit;
                    if (v.z >= th) cm2 |= bit;
                    if (v.w >= th) cm3 |= bit;
                } else {
                    const float* yc = y + (u64)col * ld_y;
                    if (base_r + 0u < n_rows && yc[base_r + 0u] >= th) cm0 |= bit;
                    if (base_r + 1u < n_rows && yc[base_r + 1u] >= th) cm1 |= bit;
                    if (base_r + 2u < n_rows && yc[base_r + 2u] >= th) cm2 |= bit;
                }
            }
        }
        u32 cnt_t = (cm0 != 0u) + (cm1 != 0u) + (cm2 != 0u) + (cm3 != 0u);
        u32 pre = cnt_t;
#pragma unroll
        for (u32 o = 1u; o < 32u; o <<= 1) {
            u32 u = __shfl_up_sync(0xffffffffu, pre, o);
            if (lane >= o) pre += u;
        }
        u32 wtot = __shfl_sync(0xffffffffu, pre, 31);
        bool full = false;
        if (wtot > 0u) {
            u32 base = 0u;
            if (lane == 31u) base = atomicAdd(&count, wtot);
            base = __shfl_sync(0xffffffffu, base, 31);
            full = (base + wtot > VLIST - 4u * STEP);
            base += pre - cnt_t;
            if (cm0 != 0u && base < VLIST) list[base++] = (cm0 << 24) | (4u * r4 + 0u);
            if (cm1 != 0u && base < VLIST) list[base++] = (cm1 << 24) | (4u * r4 + 1u);
            if (cm2 != 0u && base < VLIST) list[base++] = (cm2 << 24) | (4u * r4 + 2u);
            if (cm3 != 0u && base < VLIST) list[base++] = (cm3 << 24) | (4u * r4 + 3u);
        }
        if (__syncthreads_or(full) || (i0 + gridDim.x * STEP >= n4)) {
            u32 n_items = count;
            if (n_items > VLIST) {
                if (tid == 0u) atomicOr(&cta_uncertain, (1u << m) - 1u);
                n_items = VLIST;
            }
            u32 ng = (n_items + 15u) >> 4;
            for (u32 grp = 0u; grp < ng; ++grp) {
                mx_rescore_group16(
                    w_mxfp8, x_u32, y, ld_y, m, k, list, grp, n_items, tid, pol, s_part, s_approx_ref, do_pmax,
                    local_best_packed, local_max_err, local_sum_sq_err, local_cnt, local_ap_s, local_ex_m, local_ex_s
                );
            }
            if (tid < 128u) {
                u32 hmask = (lane < 16u) ? 0x0000ffffu : 0xffff0000u;
                u32 csum = local_cnt;
#pragma unroll
                for (i32 o = 8; o > 0; o >>= 1) csum += __shfl_xor_sync(hmask, csum, o);
                if ((tid & 15u) == 0u) {
                    u32 col = tid >> 4;
                    cta_cnt[col] = csum;
                    if (col < m && csum > MAX_CTA_RESCORE) {
                        atomicOr(&cta_uncertain, 1u << col);
                    }
                }
            }
            if (tid == 0u) count = 0u;
            __syncthreads();
        }
    }

    if (tid < 128u) {
        u32 hmask = (lane < 16u) ? 0x0000ffffu : 0xffff0000u;
        u32 col = tid >> 4;
        u32 csum = local_cnt;
        float merr = local_max_err;
        float ssq = local_sum_sq_err;
        u64 bp = local_best_packed;
#pragma unroll
        for (i32 o = 8; o > 0; o >>= 1) {
            csum += __shfl_xor_sync(hmask, csum, o);
            merr = fmaxf(merr, __shfl_xor_sync(hmask, merr, o));
            ssq += __shfl_xor_sync(hmask, ssq, o);
            u32 bp_lo = __shfl_xor_sync(hmask, (u32)(bp & 0xffffffffull), o);
            u32 bp_hi = __shfl_xor_sync(hmask, (u32)(bp >> 32), o);
            u64 obp = ((u64)bp_hi << 32) | (u64)bp_lo;
            if (obp > bp) bp = obp;
        }
        double aps = local_ap_s;
        float exm = local_ex_m;
        double exs = local_ex_s;
        if (do_pmax) {
#pragma unroll
            for (i32 o = 8; o > 0; o >>= 1) {
                aps += shfl_xor_f64_dev(aps, o);
                float om = __shfl_xor_sync(hmask, exm, o);
                double os = shfl_xor_f64_dev(exs, o);
                if (om > exm) {
                    exs = (exs > 0.0 ? exs * exp((double)exm - (double)om) : 0.0) + os;
                    exm = om;
                } else if (os > 0.0 && isfinite(om)) {
                    exs += os * exp((double)om - (double)exm);
                }
            }
        }
        if ((tid & 15u) == 0u && col < m) {
            atomicAdd(&vs->rescored_cnt[col], csum);
            atomic_max_f32_nonneg(&vs->max_abs_err[col], merr);
            atomicAdd(&vs->sum_sq_err[col], ssq);
            atomicMax((unsigned long long*)&vs->exact_best_packed[col], (unsigned long long)bp);
            if (cta_uncertain & (1u << col)) {
                atomicOr(&vs->uncertain_mask, 1u << col);
            }
            if (do_pmax && blockIdx.x < 128u) {
                vs->lse.rescore.ap_s[col][blockIdx.x] = aps;
                vs->lse.rescore.ex_m[col][blockIdx.x] = exm;
                vs->lse.rescore.ex_s[col][blockIdx.x] = (float)exs;
            }
        }
    }

    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        last = (atomicAdd(&vs->done_rescore, 1u) == gridDim.x - 1u);
    }
    __syncthreads();
    if (!last) {
        pdl_launch_dependents(pdl);
        return;
    }
    __threadfence();

    if (warp < m) {
        u32 c = warp;
        u64 best_p = (u64)__ldcg((const unsigned long long*)&vs->exact_best_packed[c]);
        float best_ex = ordered_u32_to_f32((u32)(best_p >> 32));
        u32 best_id = 0xffffffffu - (u32)(best_p & 0xffffffffull);
        float th = __ldcg(&vs->thr[c]);
        float merr = __ldcg(&vs->max_abs_err[c]);
        u32 rc = __ldcg(&vs->rescored_cnt[c]);
        u32 um = __ldcg(&vs->uncertain_mask);
        float max_row_s_sq = __ldcg(&vs->max_row_s_sq);
        float xh_sq = __ldcg(&vs->col_x_hat_sq[c]);
        float dx_sq = __ldcg(&vs->col_dx_sq[c]);
        float xs_sq = __ldcg(&vs->col_xs_err_sq[c]);
        float sum_sq = __ldcg(&vs->sum_sq_err[c]);
        float cs_bound = sqrtf(fmaxf(0.0f, max_row_s_sq)) * (
            sqrtf(12.01f * fmaxf(0.0f, xh_sq))
            + sqrtf(96.01f * fmaxf(0.0f, dx_sq))
            + sqrtf(fmaxf(0.0f, xs_sq))
        );
        float sigma_sq = (rc > 0u) ? (sum_sq / (float)rc) : 0.0f;
        float sigma_err = sqrtf(fmaxf(0.0f, sigma_sq));
        float emp_bound = fmaxf(1.5f * merr, 5.5f * sigma_err);
        float err_bound = fminf(cs_bound, emp_bound);
        bool finite_ok = isfinite(best_ex) && isfinite(th) && isfinite(merr) && isfinite(sum_sq)
            && isfinite(max_row_s_sq) && isfinite(xh_sq) && isfinite(dx_sq) && isfinite(xs_sq)
            && isfinite(cs_bound) && isfinite(emp_bound);
        bool emp_ok = (rc >= 64u) && (merr > 0.0f) && (sigma_err > 0.0f) && (best_ex > th + err_bound);
        bool sound = (rc > 0u) && (
            (rc >= n_rows)
            || (finite_ok && ((best_ex > th + cs_bound) || emp_ok))
        );
        double sum_ex = 0.0;
        double sum_ap = 0.0;
        if (do_pmax && sound && ((um & (1u << c)) == 0u)) {
            u32 nb_cta = gridDim.x < 128u ? gridDim.x : 128u;
            for (u32 b = lane; b < nb_cta; b += 32u) {
                sum_ap += __ldcg(&vs->lse.rescore.ap_s[c][b]);
                float bm = __ldcg(&vs->lse.rescore.ex_m[c][b]);
                float bs = __ldcg(&vs->lse.rescore.ex_s[c][b]);
                if (bs > 0.0f && isfinite(bm)) {
                    sum_ex += (double)bs * exp((double)bm - (double)best_ex);
                }
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) {
                sum_ap += shfl_xor_f64_dev(sum_ap, o);
                sum_ex += shfl_xor_f64_dev(sum_ex, o);
            }
        }
        if (lane == 0u) {
            if (!sound) {
                atomicOr(&vs->uncertain_mask, 1u << c);
            } else if ((um & (1u << c)) == 0u) {
                if (out_token_ids) {
                    out_token_ids[c] = best_id;
                }
                if (do_pmax) {
                    float ref_m = vs->approx_ref[c];
                    double tot_ap = vs->approx_sum[c];
                    double tail_ref = (rc >= n_rows) ? 0.0 : fmax(0.0, tot_ap - sum_ap);
                    double tail_ex = (tail_ref > 0.0 && isfinite(ref_m))
                        ? (tail_ref * exp((double)ref_m - (double)best_ex))
                        : 0.0;
                    double denom = sum_ex + tail_ex;
                    out_pmax[c] = (denom > 0.0 && isfinite(denom)) ? (float)(1.0 / denom) : 1.0f;
                }
            }
        }
    }
    __threadfence_block();
    __syncthreads();
    {
        u64 vs_start = ((u64)vs + 127ull) & ~127ull;
        u64 vs_end = ((u64)vs + 32768ull) & ~127ull;
        for (u64 addr = vs_start + (u64)tid * 128ull; addr < vs_end; addr += 512ull * 128ull) {
            l2_discard_128((const void*)addr);
        }
        if (__ldcg(&vs->uncertain_mask) == 0u) {
            u64 q8_start = ((u64)x_u32 + 127ull) & ~127ull;
            u64 q8_end = ((u64)x_u32 + (u64)m * (u64)(k >> 5) * 36ull) & ~127ull;
            for (u64 addr = q8_start + (u64)tid * 128ull; addr < q8_end; addr += 512ull * 128ull) {
                l2_discard_128((const void*)addr);
            }
        }
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_vhead_exact_fallback(
    const u8* __restrict__ w_mxfp8,
    const Q81Block* __restrict__ x_q8,
    float* __restrict__ y,
    const VHeadScratch* __restrict__ vs,
    u32 n_rows,
    u32 n_chunks,
    u32 m,
    u32 k,
    u64 ld_y,
    u32 pdl
) {
    (void)n_chunks;
    u64 pol = l2_evict_first_policy();
    pdl_wait(pdl);
    u32 mask = __ldcg(&vs->uncertain_mask);
    if (mask == 0u) {
        pdl_launch_dependents(pdl);
        return;
    }
    const u32* x_u32 = pdl_coherent((const u32*)x_q8);
    __shared__ float s_part[8 * 16 * 9];
    u32 tid = threadIdx.x;
    u32 wp = tid >> 5;
    u32 lane = tid & 31u;
    u32 g = lane >> 2;
    u32 t = lane & 3u;
    u32 nb = k >> 5;
    u32 xwords = nb * 9u;
    u64 rb = (u64)(k >> 7) * 132ull;
    const u32* xg = (g < m) ? (x_u32 + (u64)g * (u64)xwords) : 0;
    const u32* x0 = (2u * t < m) ? (x_u32 + (u64)(2u * t) * (u64)xwords) : 0;
    const u32* x1 = (2u * t + 1u < m) ? (x_u32 + (u64)(2u * t + 1u) * (u64)xwords) : 0;
    const float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 steps = (nb + 7u) >> 3;

    for (u32 row0 = blockIdx.x * 16u; row0 < n_rows; row0 += gridDim.x * 16u) {
        u32 ra = (row0 + g < n_rows) ? (row0 + g) : (n_rows - 1u);
        u32 rb_idx = (row0 + 8u + g < n_rows) ? (row0 + 8u + g) : (n_rows - 1u);
        const u8* wra = w_mxfp8 + (u64)ra * rb;
        const u8* wrb = w_mxfp8 + (u64)rb_idx * rb;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (u32 mi = 0u; mi < steps; ++mi) {
            u32 u = wp + 8u * mi;
            if (u >= nb) break;
            const u8* ba = wra + (u64)(u >> 2) * 132ull;
            const u8* qa = ba + 4u + 32u * (u & 3u) + 4u * t;
            u32 wa0 = ld_stream_ef_u32(qa, pol);
            u32 wa1 = ld_stream_ef_u32(qa + 16u, pol);
            const u8* bb = wrb + (u64)(u >> 2) * 132ull;
            const u8* qb = bb + 4u + 32u * (u & 3u) + 4u * t;
            u32 wb0 = ld_stream_ef_u32(qb, pol);
            u32 wb1 = ld_stream_ef_u32(qb + 16u, pol);
            u32 a0[4] = {
                mx_e4m3x2_half2(wa0),
                mx_e4m3x2_half2(wb0),
                mx_e4m3x2_half2(wa0 >> 16),
                mx_e4m3x2_half2(wb0 >> 16)
            };
            u32 a1[4] = {
                mx_e4m3x2_half2(wa1),
                mx_e4m3x2_half2(wb1),
                mx_e4m3x2_half2(wa1 >> 16),
                mx_e4m3x2_half2(wb1 >> 16)
            };
            float dwa = ue8m0_to_f32(__ldg(ba + (u & 3u)));
            float dwb = ue8m0_to_f32(__ldg(bb + (u & 3u)));
            u32 q0 = xg ? xg[9u * u + 1u + t] : 0u;
            u32 q1 = xg ? xg[9u * u + 5u + t] : 0u;
            float d0 = x0 ? f16_to_f32((u16)(x0[9u * u] & 0xffffu)) : 0.0f;
            float d1 = x1 ? f16_to_f32((u16)(x1[9u * u] & 0xffffu)) : 0.0f;
            u32 b00, b01, b10, b11;
            mx_s8x4_half2(q0, b00, b01);
            mx_s8x4_half2(q1, b10, b11);
            float c[4];
            mx_mma_f16_k16(c, a0, b00, b01, kZero);
            mx_mma_f16_k16(c, a1, b10, b11, c);
            if ((mi & 1u) == 0u) {
                acc0[0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc0[0]);
                acc0[1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc0[1]);
                acc0[2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc0[2]);
                acc0[3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc0[3]);
            } else {
                acc1[0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc1[0]);
                acc1[1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc1[1]);
                acc1[2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc1[2]);
                acc1[3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc1[3]);
            }
        }
#pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            u32 col = 2u * t + (q & 1u);
            u32 row = 8u * (q >> 1) + g;
            s_part[(col * 16u + row) * 9u + wp] = __fadd_rn(acc0[q], acc1[q]);
        }
        __syncthreads();
        if (tid < 128u) {
            u32 row_l = tid & 15u;
            u32 col = tid >> 4;
            if (col < m && (mask & (1u << col)) && row0 + row_l < n_rows) {
                const float* p = s_part + (col * 16u + row_l) * 9u;
                float r0 = __fadd_rn(__fadd_rn(p[0], p[4]), __fadd_rn(p[2], p[6]));
                float r1 = __fadd_rn(__fadd_rn(p[1], p[5]), __fadd_rn(p[3], p[7]));
                y[(u64)col * ld_y + (u64)(row0 + row_l)] = __fadd_rn(r0, r1);
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents(pdl);
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_vhead_argmax_cols(
    const float* __restrict__ y,
    const VHeadScratch* __restrict__ vs,
    u32* __restrict__ out_token_ids,
    float* __restrict__ out_pmax,
    u32 n_rows,
    u32 m,
    u64 ld_y,
    u32 pdl
) {
    pdl_wait(pdl);
    u32 col = blockIdx.x;
    if (col >= m) {
        pdl_launch_dependents(pdl);
        return;
    }
    if (vs && ((__ldcg(&vs->uncertain_mask) & (1u << col)) == 0u)) {
        pdl_launch_dependents(pdl);
        return;
    }
    const float* row_y = y + (u64)col * ld_y;
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    float bv = __int_as_float(0xff800000);
    u32 bi = 0xffffffffu;
    u32 n4 = n_rows >> 2;
    const float4* row_y4 = (const float4*)row_y;
    for (u32 i = tid; i < n4; i += blockDim.x) {
        float4 v = row_y4[i];
        u32 base = i << 2;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1u < bi)) { bv = v.y; bi = base + 1u; }
        if (v.z > bv || (v.z == bv && base + 2u < bi)) { bv = v.z; bi = base + 2u; }
        if (v.w > bv || (v.w == bv && base + 3u < bi)) { bv = v.w; bi = base + 3u; }
    }
    for (u32 i = (n4 << 2) + tid; i < n_rows; i += blockDim.x) {
        float v = row_y[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ u32 si[8];
    __shared__ float s_best_v;
    __shared__ double s_exp_sum[8];
    if (lane == 0u) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0u) {
        float rv = (lane < 8u) ? sv[lane] : __int_as_float(0xff800000);
        u32 ri = (lane < 8u) ? si[lane] : 0xffffffffu;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0u) {
            s_best_v = rv;
            if (out_token_ids) {
                out_token_ids[col] = (ri == 0xffffffffu) ? 0u : ri;
            }
        }
    }
    if (out_pmax) {
        __syncthreads();
        float row_max = s_best_v;
        if (!isfinite(row_max)) {
            if (tid == 0u) out_pmax[col] = 0.0f;
        } else {
            double lsum = 0.0;
            for (u32 i = tid; i < n4; i += blockDim.x) {
                float4 v = row_y4[i];
                if (isfinite(v.x)) lsum += exp((double)v.x - (double)row_max);
                if (isfinite(v.y)) lsum += exp((double)v.y - (double)row_max);
                if (isfinite(v.z)) lsum += exp((double)v.z - (double)row_max);
                if (isfinite(v.w)) lsum += exp((double)v.w - (double)row_max);
            }
            for (u32 i = (n4 << 2) + tid; i < n_rows; i += blockDim.x) {
                float v = row_y[i];
                if (isfinite(v)) lsum += exp((double)v - (double)row_max);
            }
#pragma unroll
            for (i32 o = 16; o > 0; o >>= 1) lsum += shfl_xor_f64_dev(lsum, o);
            if (lane == 0u) s_exp_sum[warp] = lsum;
            __syncthreads();
            if (warp == 0u) {
                double tot = (lane < 8u) ? s_exp_sum[lane] : 0.0;
#pragma unroll
                for (i32 o = 4; o > 0; o >>= 1) tot += shfl_xor_f64_dev(tot, o);
                if (lane == 0u) {
                    out_pmax[col] = (tot > 0.0 && isfinite(tot)) ? (float)(1.0 / tot) : 1.0f;
                }
            }
        }
    }
    pdl_launch_dependents(pdl);
}

__device__ __forceinline__ double splitmix64_f64_dev(u64 seed, u64 step) {
    u64 z = seed + step * 0x9e3779b97f4a7c15ull + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / (double)(1ull << 53));
}

extern "C" __global__ __launch_bounds__(256, 2) void mx_sample_logits_top64_f32(
    const float* __restrict__ y,
    const VHeadScratch* __restrict__ vs,
    u32* __restrict__ out_token_ids,
    float* __restrict__ out_pmax,
    u32 n_rows,
    u32 m,
    u64 ld_y,
    float temperature,
    float top_p,
    u32 top_k,
    float min_p,
    u64 seed,
    u64 base_step,
    u32 pdl
) {
    constexpr u32 CAP = 1024u;
    pdl_wait(pdl);
    u32 col = blockIdx.x;
    if (col >= m) {
        pdl_launch_dependents(pdl);
        return;
    }
    u32 tid = threadIdx.x;
    u32 warp = tid >> 5;
    u32 lane = tid & 31u;
    if (n_rows == 0u) {
        if (tid == 0u) {
            out_token_ids[col] = 0xffffffffu;
            if (out_pmax != nullptr) out_pmax[col] = 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    __shared__ double c_p[CAP];
    __shared__ float c_val[CAP];
    __shared__ u32 c_id[CAP];
    __shared__ float s_f[8];
    __shared__ u32 s_u[8];
    __shared__ double s_d0[8];
    __shared__ double s_d1[8];
    __shared__ double s_d2[8];
    __shared__ double s_d3[8];
    __shared__ float s_best_val;
    __shared__ u32 s_best_idx;
    __shared__ u32 s_n_finite;
    __shared__ u32 s_total_cand;
    __shared__ float s_tot_raw;
    __shared__ double s_prob_sum;
    __shared__ double s_fast_sum;
    __shared__ double s_exact_sum;
    __shared__ double s_tail_hi;

    const float* row_y = y + (u64)col * ld_y;
    bool aligned4 = (((u64)row_y & 15ull) == 0ull);
    u32 n4 = aligned4 ? (n_rows >> 2) : 0u;
    const float4* row_y4 = (const float4*)row_y;

    float bv = __int_as_float(0xff800000);
    u32 bi = 0xffffffffu;
    u32 local_nan = 0u;
    u32 local_fin = 0u;

    for (u32 i = tid; i < n4; i += 256u) {
        float4 v = row_y4[i];
        u32 base = i << 2;
        if (isnan(v.x) || isnan(v.y) || isnan(v.z) || isnan(v.w)) local_nan = 1u;
        if (isfinite(v.x)) local_fin += 1u;
        if (isfinite(v.y)) local_fin += 1u;
        if (isfinite(v.z)) local_fin += 1u;
        if (isfinite(v.w)) local_fin += 1u;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1u < bi)) { bv = v.y; bi = base + 1u; }
        if (v.z > bv || (v.z == bv && base + 2u < bi)) { bv = v.z; bi = base + 2u; }
        if (v.w > bv || (v.w == bv && base + 3u < bi)) { bv = v.w; bi = base + 3u; }
    }
    for (u32 i = (n4 << 2) + tid; i < n_rows; i += 256u) {
        float v = row_y[i];
        if (isnan(v)) local_nan = 1u;
        if (isfinite(v)) local_fin += 1u;
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }

#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        u32 oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
        local_fin += __shfl_xor_sync(0xffffffffu, local_fin, o);
    }
    if (lane == 0u) {
        s_f[warp] = bv;
        s_u[warp] = bi;
        s_d0[warp] = (double)local_fin;
    }
    bool any_nan = (__syncthreads_or(local_nan != 0u) != 0);
    if (warp == 0u) {
        float rv = (lane < 8u) ? s_f[lane] : __int_as_float(0xff800000);
        u32 ri = (lane < 8u) ? s_u[lane] : 0xffffffffu;
        u32 rf = (lane < 8u) ? (u32)s_d0[lane] : 0u;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            u32 oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
            rf += __shfl_xor_sync(0xffffffffu, rf, o);
        }
        if (lane == 0u) {
            s_best_val = rv;
            s_best_idx = ri;
            s_n_finite = rf;
            s_total_cand = 0u;
        }
    }
    __syncthreads();

    float best_val = s_best_val;
    u32 best_idx = s_best_idx;
    u32 n_finite = s_n_finite;
    if (any_nan || !isfinite(best_val) || best_idx == 0xffffffffu) {
        if (tid == 0u) {
            out_token_ids[col] = 0xffffffffu;
            if (out_pmax != nullptr) out_pmax[col] = 0.0f;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    bool vh_active = (vs != nullptr) && ((__ldcg(&vs->uncertain_mask) & (1u << col)) == 0u);
    u32 vh_rc = vh_active ? __ldcg(&vs->rescored_cnt[col]) : n_rows;
    bool vh_partial = vh_active && (vh_rc < n_rows);
    float vh_thr = __int_as_float(0xff800000);
    float vh_err_bound = 0.0f;
    float vh_safe_thr = __int_as_float(0xff800000);
    if (vh_partial) {
        float th = __ldcg(&vs->thr[col]);
        float merr = __ldcg(&vs->max_abs_err[col]);
        float max_row_s_sq = __ldcg(&vs->max_row_s_sq);
        float xh_sq = __ldcg(&vs->col_x_hat_sq[col]);
        float dx_sq = __ldcg(&vs->col_dx_sq[col]);
        float xs_sq = __ldcg(&vs->col_xs_err_sq[col]);
        float sum_sq = __ldcg(&vs->sum_sq_err[col]);
        float cs_bound = sqrtf(fmaxf(0.0f, max_row_s_sq)) * (
            sqrtf(12.01f * fmaxf(0.0f, xh_sq))
            + sqrtf(96.01f * fmaxf(0.0f, dx_sq))
            + sqrtf(fmaxf(0.0f, xs_sq))
        );
        float sigma_sq = (vh_rc > 0u) ? (sum_sq / (float)vh_rc) : 0.0f;
        float sigma_err = sqrtf(fmaxf(0.0f, sigma_sq));
        float emp_bound = fmaxf(1.5f * merr, 5.5f * sigma_err);
        bool emp_valid = (vh_rc >= 64u) && (merr > 0.0f) && (sigma_err > 0.0f) && isfinite(emp_bound);
        float err_bound = emp_valid ? fminf(cs_bound, emp_bound) : cs_bound;
        bool bound_ok = isfinite(th) && isfinite(cs_bound) && isfinite(err_bound) && (err_bound >= 0.0f);
        vh_thr = bound_ok ? th : __int_as_float(0x7f800000);
        vh_err_bound = bound_ok ? err_bound : __int_as_float(0x7f800000);
        vh_safe_thr = bound_ok ? (th + err_bound) : __int_as_float(0x7f800000);
    }

    if (temperature <= 0.0f) {
        if (vh_partial && best_val <= vh_safe_thr) {
            if (tid == 0u) {
                out_token_ids[col] = 0xffffffffu;
                if (out_pmax != nullptr) out_pmax[col] = 0.0f;
            }
            pdl_launch_dependents(pdl);
            return;
        }
        float cut = best_val - 20.0f;
        float rsum = 0.0f;
        for (u32 i = tid; i < n4; i += 256u) {
            float4 v = row_y4[i];
            if (v.x > cut) rsum += expf(v.x - best_val);
            if (v.y > cut) rsum += expf(v.y - best_val);
            if (v.z > cut) rsum += expf(v.z - best_val);
            if (v.w > cut) rsum += expf(v.w - best_val);
        }
        for (u32 i = (n4 << 2) + tid; i < n_rows; i += 256u) {
            float v = row_y[i];
            if (v > cut) rsum += expf(v - best_val);
        }
#pragma unroll
        for (i32 o = 16; o > 0; o >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
        if (lane == 0u) s_f[warp] = rsum;
        __syncthreads();
        if (warp == 0u) {
            float tr = (lane < 8u) ? s_f[lane] : 0.0f;
#pragma unroll
            for (i32 o = 4; o > 0; o >>= 1) tr += __shfl_xor_sync(0xffffffffu, tr, o);
            if (lane == 0u) {
                float p_max = (tr > 0.0f) ? (1.0f / tr) : 1.0f;
                out_token_ids[col] = best_idx;
                if (out_pmax != nullptr) out_pmax[col] = p_max;
            }
        }
        pdl_launch_dependents(pdl);
        return;
    }

    double inv_t = 1.0 / fmax((double)temperature, 1.0e-6);
    double scaled_max = (double)best_val * inv_t;
    double mp = fmin(fmax((double)min_p, 0.0), 1.0);
    double tp = fmin(fmax((double)top_p, 0.0), 1.0);
    double min_p_cut = (mp > 0.0) ? (log(mp) - 1.0e-9) : -1.0e300;
    double fast_cut = (mp > 0.0) ? fmax(min_p_cut, -30.0) : -14.0;
    double tail_shift = (vh_partial && isfinite(vh_err_bound)) ? (double)vh_err_bound : 0.0;
    double raw_cut_pmax = (double)best_val - 20.5;
    double raw_cut_prob = (double)best_val - 31.0 / inv_t - tail_shift;
    double raw_cut_any = fmin(raw_cut_pmax, raw_cut_prob);

    float rsum = 0.0f;
    double psum = 0.0;
    double fsum = 0.0;
    double esum = 0.0;
    double thi_sum = 0.0;

    auto visit_val = [&](u32 idx, float v) {
        if ((double)v > raw_cut_any && isfinite(v)) {
            float d_raw = v - best_val;
            if (d_raw > -20.0f) {
                rsum += expf(d_raw);
            }
            double d_t = (double)v * inv_t - scaled_max;
            if (d_t > -30.0) {
                double p = exp(d_t);
                psum += p;
                if (!vh_partial || v >= vh_thr) {
                    esum += p;
                }
                if (d_t >= fast_cut) {
                    fsum += p;
                    u32 slot = atomicAdd(&s_total_cand, 1u);
                    if (slot < CAP) {
                        c_id[slot] = idx;
                        c_val[slot] = v;
                        c_p[slot] = p;
                    }
                }
            }
            if (vh_partial && v < vh_thr && isfinite(vh_safe_thr)) {
                double v_hi = (double)v + tail_shift;
                double d_hi = v_hi * inv_t - scaled_max;
                if (d_hi > -30.0) {
                    thi_sum += exp(d_hi);
                }
            }
        }
    };

    for (u32 i = tid; i < n4; i += 256u) {
        float4 v = row_y4[i];
        u32 base = i << 2;
        visit_val(base + 0u, v.x);
        visit_val(base + 1u, v.y);
        visit_val(base + 2u, v.z);
        visit_val(base + 3u, v.w);
    }
    for (u32 i = (n4 << 2) + tid; i < n_rows; i += 256u) {
        visit_val(i, row_y[i]);
    }

#pragma unroll
    for (i32 o = 16; o > 0; o >>= 1) {
        rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
        psum += shfl_xor_f64_dev(psum, o);
        fsum += shfl_xor_f64_dev(fsum, o);
        esum += shfl_xor_f64_dev(esum, o);
        thi_sum += shfl_xor_f64_dev(thi_sum, o);
    }
    if (lane == 0u) {
        s_f[warp] = rsum;
        s_d0[warp] = psum;
        s_d1[warp] = fsum;
        s_d2[warp] = esum;
        s_d3[warp] = thi_sum;
    }
    __syncthreads();

    if (warp == 0u) {
        float tr = (lane < 8u) ? s_f[lane] : 0.0f;
        double tp_sum = (lane < 8u) ? s_d0[lane] : 0.0;
        double tf_sum = (lane < 8u) ? s_d1[lane] : 0.0;
        double te_sum = (lane < 8u) ? s_d2[lane] : 0.0;
        double tt_sum = (lane < 8u) ? s_d3[lane] : 0.0;
#pragma unroll
        for (i32 o = 4; o > 0; o >>= 1) {
            tr += __shfl_xor_sync(0xffffffffu, tr, o);
            tp_sum += shfl_xor_f64_dev(tp_sum, o);
            tf_sum += shfl_xor_f64_dev(tf_sum, o);
            te_sum += shfl_xor_f64_dev(te_sum, o);
            tt_sum += shfl_xor_f64_dev(tt_sum, o);
        }
        if (lane == 0u) {
            s_tot_raw = tr;
            s_prob_sum = tp_sum;
            s_fast_sum = tf_sum;
            s_exact_sum = te_sum;
            s_tail_hi = tt_sum;
        }
    }
    __syncthreads();

    float p_max = (s_tot_raw > 0.0f) ? (1.0f / s_tot_raw) : 1.0f;
    u32 total_cand = s_total_cand;
    double prob_sum = s_prob_sum;
    double fast_sum = s_fast_sum;
    double u_unit = splitmix64_f64_dev(seed, base_step + (u64)col);

    u32 req_k = (top_k < n_finite) ? top_k : n_finite;
    bool top_k_ok = (top_k == 0u) || (total_cand >= req_k);
    bool fast_sufficient = false;
    if (mp > 0.0) {
        fast_sufficient = (fast_cut <= min_p_cut) && (total_cand > 0u);
    } else if (tp < 1.0) {
        fast_sufficient = (fast_sum >= (tp + 1.0e-12) * prob_sum) && (total_cand > 0u);
    } else if (top_k == 0u) {
        fast_sufficient = (fast_sum >= (u_unit + 1.0e-12) * prob_sum) && (total_cand > 0u);
    } else {
        fast_sufficient = top_k_ok && (total_cand > 0u);
    }

    if (total_cand == 0u || total_cand > CAP || !(prob_sum > 0.0) || !isfinite(prob_sum) || !fast_sufficient) {
        if (tid == 0u) {
            out_token_ids[col] = 0xffffffffu;
            if (out_pmax != nullptr) out_pmax[col] = p_max;
        }
        pdl_launch_dependents(pdl);
        return;
    }

    u32 pad_n = 2u;
    while (pad_n < total_cand) pad_n <<= 1;

    double inv_sum = 1.0 / prob_sum;
    for (u32 i = tid; i < total_cand; i += 256u) {
        c_p[i] *= inv_sum;
    }
    for (u32 i = total_cand + tid; i < pad_n; i += 256u) {
        c_p[i] = -1.0;
        c_val[i] = __int_as_float(0xff800000);
        c_id[i] = 0xffffffffu;
    }
    __syncthreads();

    for (u32 sz = 2u; sz <= pad_n; sz <<= 1) {
        for (u32 stride = sz >> 1; stride > 0u; stride >>= 1) {
            for (u32 pair_idx = tid; pair_idx < (pad_n >> 1); pair_idx += 256u) {
                u32 lo = ((pair_idx & ~(stride - 1u)) << 1) | (pair_idx & (stride - 1u));
                u32 hi = lo + stride;
                bool asc_dir = ((lo & sz) != 0u);
                double plo = c_p[lo];
                double phi = c_p[hi];
                u32 ilo = c_id[lo];
                u32 ihi = c_id[hi];
                bool hi_better = (phi > plo) || (phi == plo && ihi < ilo);
                if (hi_better != asc_dir) {
                    c_p[lo] = phi;
                    c_p[hi] = plo;
                    c_id[lo] = ihi;
                    c_id[hi] = ilo;
                    float vlo = c_val[lo];
                    c_val[lo] = c_val[hi];
                    c_val[hi] = vlo;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        u32 keep = total_cand;
        if (top_k > 0u && keep > top_k) {
            keep = top_k;
        }
        u32 keep_after_tk = keep;
        double top_prob = c_p[0];
        if (mp > 0.0) {
            double thresh = top_prob * mp;
            u32 k_mp = keep;
            for (u32 i = 0u; i < keep; ++i) {
                if (c_p[i] < thresh) {
                    k_mp = i;
                    break;
                }
            }
            keep = (k_mp > 1u) ? k_mp : 1u;
        }
        u32 keep_after_mp = keep;
        if (tp < 1.0) {
            double cum = 0.0;
            u32 k_tp = keep;
            for (u32 i = 0u; i < keep; ++i) {
                cum += c_p[i];
                if (cum >= tp) {
                    k_tp = i + 1u;
                    break;
                }
            }
            keep = (k_tp > 1u) ? k_tp : 1u;
        }
        bool vh_ok = true;
        bool pure_temp_done = false;
        u32 pure_temp_tok = 0xffffffffu;
        if (vh_partial) {
            double exact_sum = s_exact_sum;
            double tail_hi = s_tail_hi;
            double psum_lo = exact_sum;
            double psum_hi = exact_sum + tail_hi + (double)n_rows * 1.0e-13;
            if (!isfinite(vh_thr) || !isfinite(vh_safe_thr) || !(psum_lo > 0.0) || !isfinite(psum_hi)) {
                vh_ok = false;
            }
            if (vh_ok && !(top_k == 0u && mp <= 0.0 && tp >= 1.0)) {
                float min_kept_val = c_val[0];
                for (u32 i = 1u; i < keep; ++i) {
                    min_kept_val = fminf(min_kept_val, c_val[i]);
                }
                if (min_kept_val <= vh_safe_thr) {
                    vh_ok = false;
                }
            }
            if (vh_ok && mp > 0.0) {
                double mp_logit_thr = (double)best_val + log(mp) / inv_t;
                bool tk_capped = (top_k > 0u) && (keep_after_mp == keep_after_tk)
                    && (keep_after_tk == top_k) && (c_val[keep_after_mp - 1u] > vh_safe_thr);
                if (!tk_capped && mp_logit_thr <= (double)vh_safe_thr) {
                    vh_ok = false;
                }
            }
            if (vh_ok && tp < 1.0) {
                double target_lo = tp * psum_lo;
                double target_hi = tp * psum_hi;
                double w_cum = 0.0;
                u32 k_lo = keep_after_mp;
                u32 k_hi = keep_after_mp;
                bool hit_lo = false;
                bool hit_hi = false;
                for (u32 i = 0u; i < keep_after_mp; ++i) {
                    if (c_val[i] <= vh_safe_thr) {
                        vh_ok = false;
                        break;
                    }
                    w_cum += c_p[i] * prob_sum;
                    if (!hit_lo && w_cum >= target_lo) {
                        k_lo = (i + 1u > 1u) ? (i + 1u) : 1u;
                        hit_lo = true;
                    }
                    if (!hit_hi && w_cum >= target_hi) {
                        k_hi = (i + 1u > 1u) ? (i + 1u) : 1u;
                        hit_hi = true;
                        break;
                    }
                }
                if (vh_ok) {
                    if (k_lo != k_hi || k_lo != keep) {
                        vh_ok = false;
                    } else if (!hit_hi && mp <= 0.0 && (top_k == 0u || !top_k_ok)) {
                        vh_ok = false;
                    }
                }
            }
            if (vh_ok && top_k == 0u && mp <= 0.0 && tp >= 1.0) {
                double u_lo = u_unit * psum_lo;
                double u_hi = u_unit * psum_hi;
                double w_acc = 0.0;
                u32 pick_lo = 0xffffffffu;
                u32 pick_hi = 0xffffffffu;
                for (u32 i = 0u; i < keep; ++i) {
                    if (c_val[i] <= vh_safe_thr) {
                        break;
                    }
                    w_acc += c_p[i] * prob_sum;
                    if (pick_lo == 0xffffffffu && w_acc >= u_lo) {
                        pick_lo = c_id[i];
                    }
                    if (pick_hi == 0xffffffffu && w_acc >= u_hi) {
                        pick_hi = c_id[i];
                        break;
                    }
                }
                if (pick_lo == 0xffffffffu || pick_lo != pick_hi) {
                    vh_ok = false;
                } else {
                    pure_temp_done = true;
                    pure_temp_tok = pick_lo;
                }
            }
        }
        if (!vh_ok) {
            out_token_ids[col] = 0xffffffffu;
            if (out_pmax != nullptr) out_pmax[col] = p_max;
        } else if (pure_temp_done) {
            out_token_ids[col] = pure_temp_tok;
            if (out_pmax != nullptr) out_pmax[col] = p_max;
        } else {
            double kept_sum = 1.0;
            if (!(top_k == 0u && mp <= 0.0 && tp >= 1.0)) {
                kept_sum = 0.0;
                for (u32 i = 0u; i < keep; ++i) {
                    kept_sum += c_p[i];
                }
            }
            double u = u_unit * kept_sum;
            double acc = 0.0;
            u32 picked = (keep > 0u) ? c_id[keep - 1u] : best_idx;
            for (u32 i = 0u; i < keep; ++i) {
                acc += c_p[i];
                if (acc >= u) {
                    picked = c_id[i];
                    break;
                }
            }
            out_token_ids[col] = picked;
            if (out_pmax != nullptr) out_pmax[col] = p_max;
        }
    }
    pdl_launch_dependents(pdl);
}
"#;
