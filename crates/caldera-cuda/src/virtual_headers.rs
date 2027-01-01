use std::ffi::{CString, c_char};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualHeader {
    pub name: &'static str,
    pub content: &'static str,
}

pub const PTX_COMMON_CUH: &str = r#"#pragma once

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef short i16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;

__device__ __forceinline__ u32 smem_u32(const void* ptr) {
    return (u32)__cvta_generic_to_shared(ptr);
}

__device__ __forceinline__ void ldmatrix_x2(u32& r0, u32& r1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(dst)), "l"(src));
#else
    (void)dst;
    (void)src;
#endif
}

__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
#else
    (void)dst;
    (void)src;
#endif
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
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

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
"#;

pub const PDL_CUH: &str = r#"#pragma once
#include <caldera/ptx_common.cuh>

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
"#;

pub const FP_CVT_CUH: &str = r#"#pragma once
#include <caldera/ptx_common.cuh>

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    return __uint_as_float(((u32)x) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
#else
    u32 bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (u16)((bits >> 16) | 0x0040u);
    }
    u32 lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (u16)(bits >> 16);
#endif
}

__device__ __forceinline__ u32 f32x2_to_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
#else
    u32 l = (u32)f32_to_bf16(lo);
    u32 h = (u32)f32_to_bf16(hi);
    return l | (h << 16);
#endif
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
#else
    u32 l = (u32)f32_to_f16(lo);
    u32 h = (u32)f32_to_f16(hi);
    return l | (h << 16);
#endif
}

__device__ __forceinline__ float fp8_e4m3_to_f32(u8 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u16 h = (u16)b;
    u32 f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(h));
    u16 f16_lo = (u16)(f16x2 & 0xffffu);
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(f16_lo));
    return out;
#else
    u32 sign = ((u32)(b & 0x80u)) << 24;
    u32 exp = (b >> 3) & 0x0fu;
    u32 mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = ((float)mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7fc00000u);
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
#endif
}

__device__ __forceinline__ u8 f32_to_fp8_e4m3(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u16 fp8x2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, 0f00000000, %1;" : "=h"(fp8x2) : "f"(x));
    return (u8)(fp8x2 & 0xffu);
#else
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
    if ((mant23 & 0x000fffffu) == 0x00080000u && ((mant23 >> 20) & 1u) == 0u) {
        rounded = mant23;
    }
    if (rounded >= 0x00800000u) {
        rounded = 0u;
        exp += 1;
    }
    i32 e4 = exp + 7;
    u32 m3 = (rounded >> 20) & 0x7u;
    if (e4 > 15 || (e4 == 15 && m3 == 7u)) {
        return (u8)(sign | 0x7eu);
    }
    return (u8)(sign | (u8)((e4 << 3) | m3));
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(u8 u) {
    u32 bits = ((u32)u) << 23;
    if (u == 0u) bits = 0x00400000u;
    if (u == 0xffu) bits = 0u;
    return __uint_as_float(bits);
}
"#;

pub const REDUCE_CUH: &str = r#"#pragma once
#include <caldera/ptx_common.cuh>

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* s_warp) {
    u32 tid = threadIdx.x;
    v = warp_reduce_sum(v);
    if ((tid & 31u) == 0u) {
        s_warp[tid >> 5] = v;
    }
    __syncthreads();
    float acc = (tid < 8u) ? s_warp[tid] : 0.0f;
    if (tid < 32u) {
        acc = warp_reduce_sum(acc);
        if (tid == 0u) {
            s_warp[0] = acc;
        }
    }
    __syncthreads();
    return s_warp[0];
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* s_warp) {
    u32 tid = threadIdx.x;
    v = warp_reduce_max(v);
    if ((tid & 31u) == 0u) {
        s_warp[tid >> 5] = v;
    }
    __syncthreads();
    float acc = (tid < 8u) ? s_warp[tid] : -3.402823466e+38f;
    if (tid < 32u) {
        acc = warp_reduce_max(acc);
        if (tid == 0u) {
            s_warp[0] = acc;
        }
    }
    __syncthreads();
    return s_warp[0];
}
"#;

pub const TMA_MBAR_CUH: &str = r#"#pragma once
#include <caldera/ptx_common.cuh>

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbar_init(u32 mbar_smem, u32 arrive_count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_smem), "r"(arrive_count));
}

__device__ __forceinline__ void mbar_arrive_expect_tx(u32 mbar_smem, u32 tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(mbar_smem), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(u32 mbar_smem) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                 :: "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(u32 mbar_smem, u32 phase) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "WAIT_MBAR:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 0x989680;\n"
        "@!p bra WAIT_MBAR;\n"
        "}\n"
        :: "r"(mbar_smem), "r"(phase) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void tma_load_2d(
    u32 dst_smem,
    const void* tmap_ptr,
    i32 c0,
    i32 c1,
    u32 mbar_smem
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst_smem), "l"(tmap_ptr), "r"(c0), "r"(c1), "r"(mbar_smem)
        : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    u32 dst_smem,
    const void* tmap_ptr,
    i32 c0,
    i32 c1,
    i32 c2,
    u32 mbar_smem
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(dst_smem), "l"(tmap_ptr), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_smem)
        : "memory");
}
#endif
"#;

pub const ROPE_MATH_CUH: &str = r#"#pragma once
#include <caldera/ptx_common.cuh>

__device__ __forceinline__ float rope_inv_freq(u32 pair_idx, u32 rotary_dim, float theta) {
    float exp_val = ((float)(2u * pair_idx)) / ((float)rotary_dim);
    return powf(theta, -exp_val);
}

__device__ __forceinline__ void rope_sincos(
    i32 pos,
    u32 pair_idx,
    u32 rotary_dim,
    float theta,
    float& s_out,
    float& c_out
) {
    float angle = ((float)pos) * rope_inv_freq(pair_idx, rotary_dim, theta);
    __sincosf(angle, &s_out, &c_out);
}

__device__ __forceinline__ void rope_rotate_pair(
    float x0,
    float x1,
    float s_val,
    float c_val,
    float& y0,
    float& y1
) {
    y0 = x0 * c_val - x1 * s_val;
    y1 = x0 * s_val + x1 * c_val;
}
"#;

pub const VIRTUAL_HEADERS: [VirtualHeader; 6] = [
    VirtualHeader {
        name: "caldera/ptx_common.cuh",
        content: PTX_COMMON_CUH,
    },
    VirtualHeader {
        name: "caldera/pdl.cuh",
        content: PDL_CUH,
    },
    VirtualHeader {
        name: "caldera/fp_cvt.cuh",
        content: FP_CVT_CUH,
    },
    VirtualHeader {
        name: "caldera/reduce.cuh",
        content: REDUCE_CUH,
    },
    VirtualHeader {
        name: "caldera/tma_mbar.cuh",
        content: TMA_MBAR_CUH,
    },
    VirtualHeader {
        name: "caldera/rope_math.cuh",
        content: ROPE_MATH_CUH,
    },
];

pub fn virtual_headers_digest() -> [u8; 32] {
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    *DIGEST.get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(b"caldera_virtual_headers_v1\0");
        for hdr in &VIRTUAL_HEADERS {
            h.update(hdr.name.as_bytes());
            h.update(b"\0");
            h.update(&(hdr.content.len() as u64).to_le_bytes());
            h.update(hdr.content.as_bytes());
            h.update(b"\0");
        }
        *h.finalize().as_bytes()
    })
}

pub(crate) struct PreparedVirtualHeaders {
    _names: Vec<CString>,
    _contents: Vec<CString>,
    name_ptrs: Vec<*const c_char>,
    content_ptrs: Vec<*const c_char>,
}

unsafe impl Send for PreparedVirtualHeaders {}
unsafe impl Sync for PreparedVirtualHeaders {}

impl PreparedVirtualHeaders {
    pub(crate) fn global() -> &'static Self {
        static PREPARED: OnceLock<PreparedVirtualHeaders> = OnceLock::new();
        PREPARED.get_or_init(|| {
            let mut names = Vec::with_capacity(VIRTUAL_HEADERS.len());
            let mut contents = Vec::with_capacity(VIRTUAL_HEADERS.len());
            for hdr in &VIRTUAL_HEADERS {
                names.push(CString::new(hdr.name).expect("virtual header name has NUL"));
                contents.push(CString::new(hdr.content).expect("virtual header content has NUL"));
            }
            let name_ptrs = names.iter().map(|s| s.as_ptr()).collect();
            let content_ptrs = contents.iter().map(|s| s.as_ptr()).collect();
            Self {
                _names: names,
                _contents: contents,
                name_ptrs,
                content_ptrs,
            }
        })
    }

    pub(crate) fn count(&self) -> i32 {
        self.name_ptrs.len() as i32
    }

    pub(crate) fn header_ptrs(&self) -> *const *const c_char {
        self.content_ptrs.as_ptr()
    }

    pub(crate) fn include_name_ptrs(&self) -> *const *const c_char {
        self.name_ptrs.as_ptr()
    }
}
