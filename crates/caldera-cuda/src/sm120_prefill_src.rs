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

__device__ __forceinline__ u8 f32_to_fp8_e4m3_sw(float x) {
    u32 bits = __float_as_uint(x);
    u8 sign = (u8)((bits >> 24) & 0x80u);
    u32 abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return (u8)(sign | 0x7fu);
    float ax = __uint_as_float(abs_bits);
    if (ax >= 448.0f) return (u8)(sign | 0x7eu);
    if (ax < (1.0f / 1024.0f)) return sign;
    if (ax < (1.0f / 64.0f)) {
        u32 m = (u32)__float2int_rn(ax * 512.0f);
        if (m >= 8u) return (u8)(sign | 0x08u);
        return (u8)(sign | (u8)m);
    }
    i32 exp = (i32)((abs_bits >> 23) & 0xffu) - 127;
    u32 mant23 = abs_bits & 0x007fffffu;
    u32 rounded = mant23 + 0x00080000u;
    if ((mant23 & 0x000fffffu) == 0x00080000u && ((mant23 >> 20) & 1u) == 0u) rounded = mant23;
    if (rounded >= 0x00800000u) {
        rounded = 0u;
        exp += 1;
    }
    i32 e4 = exp + 7;
    u32 m3 = (rounded >> 20) & 0x7u;
    if (e4 > 15 || (e4 == 15 && m3 == 7u)) return (u8)(sign | 0x7eu);
    return (u8)(sign | (u8)((e4 << 3) | m3));
}

__device__ __forceinline__ float fp8_e4m3_to_f32_sw(u8 b) {
    u32 sign = ((u32)(b & 0x80u)) << 24;
    u32 exp = (b >> 3) & 0x0fu;
    u32 mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = ((float)mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7fc00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ u16 f32x2_to_fp8x2_e4m3(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
#else
    return (u16)((u16)f32_to_fp8_e4m3_sw(lo) | ((u16)f32_to_fp8_e4m3_sw(hi) << 8));
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(u8 u) {
    u32 bits = ((u32)u) << 23;
    if (u == 0u) bits = 0x00400000u;
    if (u == 0xffu) bits = 0u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void fp8x2_to_f32x2(u16 pair, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    u16 h0 = (u16)(h2 & 0xffffu);
    u16 h1 = (u16)(h2 >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
#else
    f0 = fp8_e4m3_to_f32_sw((u8)(pair & 0xffu));
    f1 = fp8_e4m3_to_f32_sw((u8)(pair >> 8));
#endif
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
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
#endif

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

__device__ __forceinline__ void mma_bf16_16816(
    float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ u32 e2m1x4_to_e4m3x4(u32 raw16) {
    u32 mag = __byte_perm(0x3c383000u, 0x4c484440u, raw16 & 0x7777u);
    u32 dup = __byte_perm(raw16, 0u, 0x1100u);
    return mag | ((dup << 4) & 0x00800080u) | (dup & 0x80008000u);
}

extern "C" __global__ void verify_e2m1x4_to_e4m3x4(
    const u32* __restrict__ in_raw16,
    u32* __restrict__ out_e4m3x4,
    u32 n
) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out_e4m3x4[i] = e2m1x4_to_e4m3x4(in_raw16[i]);
    }
}

__device__ __forceinline__ u32 e4m3x2_to_bf16x2_scaled(u16 pair, u32 ua) {
    if ((u32)(ua - 10u) <= 236u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        u32 h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
        u32 sgn = h2 & 0x80008000u;
        u32 mag = (h2 & 0x7fff7fffu) >> 3;
        u32 d = (ua - 15u) << 7;
        u32 lo = mag & 0xffffu;
        u32 hi = mag >> 16;
        lo = lo ? (lo + d) : 0u;
        hi = hi ? (hi + d) : 0u;
        return sgn | (lo & 0xffffu) | (hi << 16);
#else
        u32 c0 = (u32)(pair & 0xffu);
        u32 c1 = (u32)(pair >> 8);
        u32 sgn = ((c0 & 0x80u) << 8) | ((c1 & 0x80u) << 24);
        u32 m0 = c0 & 0x7fu;
        u32 m1 = c1 & 0x7fu;
        u32 d = (ua - 15u) << 7;
        u32 b0 = (m0 >= 8u)
            ? ((m0 << 4) + 0x400u + d)
            : (m0 ? (((__byte_perm(0x3c383000u, 0x46444240u, m0) & 0xffu) << 4) + d) : 0u);
        u32 b1 = (m1 >= 8u)
            ? ((m1 << 4) + 0x400u + d)
            : (m1 ? (((__byte_perm(0x3c383000u, 0x46444240u, m1) & 0xffu) << 4) + d) : 0u);
        return sgn | (b0 & 0xffffu) | (b1 << 16);
#endif
    }
    if (ua == 255u) return 0u;
    float sc = ue8m0_to_f32((u8)ua);
    float f0, f1;
    fp8x2_to_f32x2(pair, f0, f1);
    return f32x2_to_bf16x2(f0 * sc, f1 * sc);
}

__device__ __forceinline__ void e2m1x4_to_bf16x4_scaled(u32 raw16, u32 sb, u32& b0, u32& b1) {
    if ((u32)(sb - 2u) <= 249u) {
        u32 mag4 = __byte_perm(0x05040200u, 0x09080706u, raw16 & 0x7777u);
        u32 d = (sb - 2u) << 7;
        u32 m0 = (mag4 & 0xffu) << 6;
        u32 m1 = ((mag4 >> 8) & 0xffu) << 6;
        u32 m2 = ((mag4 >> 16) & 0xffu) << 6;
        u32 m3 = (mag4 >> 24) << 6;
        if (m0) m0 += d;
        if (m1) m1 += d;
        if (m2) m2 += d;
        if (m3) m3 += d;
        u32 s01 = ((raw16 << 12) & 0x00008000u) | ((raw16 << 24) & 0x80000000u);
        u32 s23 = ((raw16 << 4) & 0x00008000u) | ((raw16 << 16) & 0x80000000u);
        b0 = s01 | (m0 & 0xffffu) | (m1 << 16);
        b1 = s23 | (m2 & 0xffffu) | (m3 << 16);
        return;
    }
    if (sb == 255u) {
        b0 = 0u;
        b1 = 0u;
        return;
    }
    u32 fp8x4 = e2m1x4_to_e4m3x4(raw16);
    float sc = ue8m0_to_f32((u8)sb);
    float f0, f1, f2, f3;
    fp8x2_to_f32x2((u16)(fp8x4 & 0xffffu), f0, f1);
    fp8x2_to_f32x2((u16)(fp8x4 >> 16), f2, f3);
    b0 = f32x2_to_bf16x2(f0 * sc, f1 * sc);
    b1 = f32x2_to_bf16x2(f2 * sc, f3 * sc);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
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
#endif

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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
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
#endif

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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
        u32 sfa[4];
#pragma unroll
        for (i32 mt = 0; mt < 4; ++mt) sfa[mt] = asc[wm * 64 + mt * 16 + sfa_row];
#else
        (void)sfa_row;
        u32 sfa_g0[4];
        u32 sfa_g8[4];
#pragma unroll
        for (i32 mt = 0; mt < 4; ++mt) {
            sfa_g0[mt] = asc[wm * 64 + mt * 16 + g];
            sfa_g8[mt] = asc[wm * 64 + mt * 16 + g + 8];
        }
#endif

        u32 sfb[4];
        const u8* bp[4];
        if constexpr (PAIRS) {
            const u8* ws_sc = bs + 16384;
#pragma unroll
            for (i32 ti = 0; ti < 2; ++ti) {
                const u8* sp = ws_sc + (wn * 2 + ti) * 64 + 2 * g;
                u32 v0 = (u32)sp[0] | ((u32)sp[16] << 8) | ((u32)sp[32] << 16) | ((u32)sp[48] << 24);
                u32 v1 = (u32)sp[1] | ((u32)sp[17] << 8) | ((u32)sp[33] << 16) | ((u32)sp[49] << 24);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                sfb[2 * ti + 0] = sanitize_ue8m0_x4(v0);
                sfb[2 * ti + 1] = sanitize_ue8m0_x4(v1);
#else
                sfb[2 * ti + 0] = v0;
                sfb[2 * ti + 1] = v1;
#endif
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                sfb[r] = sanitize_ue8m0_x4(v);
#else
                sfb[r] = v;
#endif
            }
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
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
#else
        (void)a_row;
        (void)a_col;
#pragma unroll 1
        for (i32 ks = 0; ks < 4; ++ks) {
            u32 sh = (u32)(ks * 8);
#pragma unroll
            for (i32 kh = 0; kh < 2; ++kh) {
                i32 k_off = ks * 32 + kh * 16;
                u32 af[4][4];
#pragma unroll
                for (i32 mt = 0; mt < 4; ++mt) {
                    i32 r0 = wm * 64 + mt * 16 + g;
                    i32 r8 = r0 + 8;
                    u32 ua0 = (sfa_g0[mt] >> sh) & 0xffu;
                    u32 ua8 = (sfa_g8[mt] >> sh) & 0xffu;
                    af[mt][0] = e4m3x2_to_bf16x2_scaled(*(const u16*)(as + sw128(r0, k_off + 2 * q)), ua0);
                    af[mt][1] = e4m3x2_to_bf16x2_scaled(*(const u16*)(as + sw128(r8, k_off + 2 * q)), ua8);
                    af[mt][2] = e4m3x2_to_bf16x2_scaled(*(const u16*)(as + sw128(r0, k_off + 8 + 2 * q)), ua0);
                    af[mt][3] = e4m3x2_to_bf16x2_scaled(*(const u16*)(as + sw128(r8, k_off + 8 + 2 * q)), ua8);
                }
                u32 bf[4][2];
                if constexpr (PAIRS) {
                    i32 q_off = kh * 64 + (q & 1) * 32 + (q >> 1) * 8;
#pragma unroll
                    for (i32 ti = 0; ti < 2; ++ti) {
                        const u32* w_base = (const u32*)(bs + (wn * 2 + ti) * 2048 + ks * 512 + 4 * g);
                        u32 u0 = w_base[q_off];
                        u32 u1 = w_base[q_off + 16];
                        u32 ub_e = (sfb[2 * ti + 0] >> sh) & 0xffu;
                        u32 ub_o = (sfb[2 * ti + 1] >> sh) & 0xffu;
                        bf[2 * ti + 0][0] = e4m3x2_to_bf16x2_scaled((u16)(u0 & 0xffffu), ub_e);
                        bf[2 * ti + 0][1] = e4m3x2_to_bf16x2_scaled((u16)(u1 & 0xffffu), ub_e);
                        bf[2 * ti + 1][0] = e4m3x2_to_bf16x2_scaled((u16)(u0 >> 16), ub_o);
                        bf[2 * ti + 1][1] = e4m3x2_to_bf16x2_scaled((u16)(u1 >> 16), ub_o);
                    }
                } else {
#pragma unroll
                    for (i32 r = 0; r < 4; ++r) {
                        const u8* qp = bp[r] + k_off;
                        u32 ub = (sfb[r] >> sh) & 0xffu;
                        bf[r][0] = e4m3x2_to_bf16x2_scaled(*(const u16*)(qp + 2 * q), ub);
                        bf[r][1] = e4m3x2_to_bf16x2_scaled(*(const u16*)(qp + 8 + 2 * q), ub);
                    }
                }
#pragma unroll
                for (i32 mt = 0; mt < 4; ++mt) {
#pragma unroll
                    for (i32 r = 0; r < 4; ++r) {
                        mma_bf16_16816(acc[mt][r], af[mt], bf[r][0], bf[r][1]);
                    }
                }
            }
        }
#endif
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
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
#endif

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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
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
#else
    (void)a_row;
    (void)a_col;
    (void)sfa_row;
    u32 sfa_g0[LiveMT];
    u32 sfa_g8[LiveMT];
#pragma unroll
    for (i32 mt = 0; mt < LiveMT; ++mt) {
        sfa_g0[mt] = asc[wm * TILE + mt * 16 + group];
        sfa_g8[mt] = asc[wm * TILE + mt * 16 + group + 8];
    }
    const u8* bp[4];
#pragma unroll
    for (i32 r = 0; r < 4; ++r) {
        i32 sr = wn * 32 + r * 8 + group;
        i32 pad = CM ? 0 : (i32)((b_mod16[r] + (u32)(kt * B4_ROW)) & 15u);
        bp[r] = bs + sr * (CM ? CM_STRIDE : B4_STRIDE) + pad;
    }
#pragma unroll 1
    for (i32 ks = 0; ks < 4; ++ks) {
        u32 sh = (u32)(ks * 8);
        u32 raw_b[4][2];
        u32 sb_r[4];
#pragma unroll
        for (i32 r = 0; r < 4; ++r) {
            u16 lo_pair;
            u16 hi_pair;
            if constexpr (CM) {
                sb_r[r] = (u32)bp[r][ks];
                const u8* cb = bp[r] + 4 + ks * 16;
                lo_pair = *(const u16*)(cb + 2 * tig);
                hi_pair = *(const u16*)(cb + 8 + 2 * tig);
            } else {
                sb_r[r] = (u32)bp[r][ks * B4_BLK];
                const u8* cb = bp[r] + ks * B4_BLK + 1;
                lo_pair = (u16)cb[2 * tig] | ((u16)cb[2 * tig + 1] << 8);
                hi_pair = (u16)cb[8 + 2 * tig] | ((u16)cb[8 + 2 * tig + 1] << 8);
            }
            u32 pair32 = (u32)lo_pair | ((u32)hi_pair << 16);
            u32 ev = pair32 & 0x0f0f0f0fu;
            u32 pk0 = ev | (ev >> 4);
            raw_b[r][0] = (pk0 & 0xffu) | ((pk0 >> 8) & 0xff00u);
            u32 od = (pair32 >> 4) & 0x0f0f0f0fu;
            u32 pk1 = od | (od >> 4);
            raw_b[r][1] = (pk1 & 0xffu) | ((pk1 >> 8) & 0xff00u);
        }
#pragma unroll
        for (i32 kh = 0; kh < 2; ++kh) {
            i32 k_off = ks * 32 + kh * 16;
            u32 af[LiveMT][4];
#pragma unroll
            for (i32 mt = 0; mt < LiveMT; ++mt) {
                i32 r0 = wm * TILE + mt * 16 + group;
                i32 r8 = r0 + 8;
                u32 ua0 = (sfa_g0[mt] >> sh) & 0xffu;
                u32 ua8 = (sfa_g8[mt] >> sh) & 0xffu;
                af[mt][0] = e4m3x2_to_bf16x2_scaled(*(const u16*)(as + sw128(r0, k_off + 2 * tig)), ua0);
                af[mt][1] = e4m3x2_to_bf16x2_scaled(*(const u16*)(as + sw128(r8, k_off + 2 * tig)), ua8);
                af[mt][2] = e4m3x2_to_bf16x2_scaled(*(const u16*)(as + sw128(r0, k_off + 8 + 2 * tig)), ua0);
                af[mt][3] = e4m3x2_to_bf16x2_scaled(*(const u16*)(as + sw128(r8, k_off + 8 + 2 * tig)), ua8);
            }
            u32 bf[4][2];
#pragma unroll
            for (i32 r = 0; r < 4; ++r) {
                e2m1x4_to_bf16x4_scaled(raw_b[r][kh], sb_r[r], bf[r][0], bf[r][1]);
            }
#pragma unroll
            for (i32 mt = 0; mt < LiveMT; ++mt) {
#pragma unroll
                for (i32 r = 0; r < 4; ++r) {
                    mma_bf16_16816(acc[mt][r], af[mt], bf[r][0], bf[r][1]);
                }
            }
        }
    }
#endif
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define W4A8_BT96_MIN_BLOCKS 2
#else
#define W4A8_BT96_MIN_BLOCKS 1
#endif

extern "C" __global__ __launch_bounds__(256, W4A8_BT96_MIN_BLOCKS) void mxfp4_w4a8_moe_96_rm_gather(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<96, true, false>(a);
}

extern "C" __global__ __launch_bounds__(256, W4A8_BT96_MIN_BLOCKS) void mxfp4_w4a8_moe_96_rm_contig(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<96, false, false>(a);
}

extern "C" __global__ __launch_bounds__(256, W4A8_BT96_MIN_BLOCKS) void mxfp4_w4a8_moe_96_cm_gather(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<96, true, true>(a);
}

extern "C" __global__ __launch_bounds__(256, W4A8_BT96_MIN_BLOCKS) void mxfp4_w4a8_moe_96_cm_contig(const W4A8MoeArgs a) {
    mxfp4_w4a8_moe_impl<96, false, true>(a);
}

#undef W4A8_BT96_MIN_BLOCKS

"#;
