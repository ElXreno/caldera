use crate::kernels::{
    MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS, Q5_K_BLOCK_BYTES,
    Q5_K_BLOCK_ELEMS, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
    bf16_dot, bf16_dot_avx2, bf16_dot_scalar, bf16_to_f32, f16_dot, f16_dot_avx2, f16_dot_scalar,
    f16_to_f32, f32_to_bf16, has_avx512_bf16, has_avx512f, mxfp4_dot, q4_k_dot, q5_k_dot, q6_k_dot,
    q8_0_dot,
};
use crate::pool::CpuComputePool;

const GEMM_PARALLEL_MIN_OPS: usize = 16_384;
const IQ4_NL_BLOCK_ELEMS: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuWeightFormat {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    MxFp4,
    Iq4Nl,
}

impl CpuWeightFormat {
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 => Q8_0_BLOCK_ELEMS,
            Self::Q4K => Q4_K_BLOCK_ELEMS,
            Self::Q5K => Q5_K_BLOCK_ELEMS,
            Self::Q6K => Q6_K_BLOCK_ELEMS,
            Self::MxFp4 => MXFP4_BLOCK_ELEMS,
            Self::Iq4Nl => IQ4_NL_BLOCK_ELEMS,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
            Self::Q4K => Q4_K_BLOCK_BYTES,
            Self::Q5K => Q5_K_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
            Self::MxFp4 => MXFP4_BLOCK_BYTES,
            Self::Iq4Nl => IQ4_NL_BLOCK_BYTES,
        }
    }

    pub fn checked_row_bytes(self, cols: usize) -> Option<usize> {
        let be = self.block_elems();
        if !cols.is_multiple_of(be) {
            return None;
        }
        (cols / be).checked_mul(self.block_bytes())
    }

    #[inline]
    pub fn dot_row_f32(self, row_bytes: &[u8], x: &[f32]) -> f32 {
        match self {
            Self::F32 => f32_bytes_dot(row_bytes, x),
            Self::F16 => f16_dot(row_bytes, x),
            Self::Bf16 => bf16_dot(row_bytes, x),
            Self::Q8_0 => q8_0_dot(row_bytes, x),
            Self::Q4K => q4_k_dot(row_bytes, x),
            Self::Q5K => q5_k_dot(row_bytes, x),
            Self::Q6K => q6_k_dot(row_bytes, x),
            Self::MxFp4 => mxfp4_dot(row_bytes, x),
            Self::Iq4Nl => iq4_nl_dot(row_bytes, x),
        }
    }
}

#[derive(Default, Clone)]
pub struct CpuGemmScratch {
    x_bf16: Vec<u16>,
}

impl CpuGemmScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

#[inline]
fn has_avx512_full() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx512f()
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn has_avx2_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx2_fma() && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps_local(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let hi64 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, hi64))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_256_to_128_local(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
    v2: std::arch::x86_64::__m256,
    v3: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let t0 = _mm256_unpacklo_ps(v0, v1);
    let t1 = _mm256_unpackhi_ps(v0, v1);
    let s01 = _mm256_add_ps(t0, t1);
    let t2 = _mm256_unpacklo_ps(v2, v3);
    let t3 = _mm256_unpackhi_ps(v2, v3);
    let s23 = _mm256_add_ps(t2, t3);
    let u0 = _mm256_castpd_ps(_mm256_unpacklo_pd(
        _mm256_castps_pd(s01),
        _mm256_castps_pd(s23),
    ));
    let u1 = _mm256_castpd_ps(_mm256_unpackhi_pd(
        _mm256_castps_pd(s01),
        _mm256_castps_pd(s23),
    ));
    let sum256 = _mm256_add_ps(u0, u1);
    _mm_add_ps(
        _mm256_castps256_ps128(sum256),
        _mm256_extractf128_ps(sum256, 1),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_256_ps_local(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
    v2: std::arch::x86_64::__m256,
    v3: std::arch::x86_64::__m256,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut out = [0.0f32; 4];
    unsafe {
        let sum = hsum4_256_to_128_local(v0, v1, v2, v3);
        _mm_storeu_ps(out.as_mut_ptr(), sum);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512vl")]
#[inline]
unsafe fn hsum4_512_to_128_local(
    v0: std::arch::x86_64::__m512,
    v1: std::arch::x86_64::__m512,
    v2: std::arch::x86_64::__m512,
    v3: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    unsafe {
        let a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps(v0, 1));
        let a1 = _mm256_add_ps(_mm512_castps512_ps256(v1), _mm512_extractf32x8_ps(v1, 1));
        let a2 = _mm256_add_ps(_mm512_castps512_ps256(v2), _mm512_extractf32x8_ps(v2, 1));
        let a3 = _mm256_add_ps(_mm512_castps512_ps256(v3), _mm512_extractf32x8_ps(v3, 1));
        hsum4_256_to_128_local(a0, a1, a2, a3)
    }
}

pub fn f32_bytes_dot_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let chunks = row_bytes.as_chunks::<4>().0;
    let n = chunks.len().min(x.len());
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        a0 += f32::from_le_bytes(chunks[i]) * x[i];
        a1 += f32::from_le_bytes(chunks[i + 1]) * x[i + 1];
        a2 += f32::from_le_bytes(chunks[i + 2]) * x[i + 2];
        a3 += f32::from_le_bytes(chunks[i + 3]) * x[i + 3];
        i += 4;
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    while i < n {
        acc += f32::from_le_bytes(chunks[i]) * x[i];
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn f32_bytes_dot_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = (row_bytes.len() / 4).min(x.len());
    unsafe {
        let wp = row_bytes.as_ptr() as *const f32;
        let xp = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(wp.add(i + 8)),
                _mm256_loadu_ps(xp.add(i + 8)),
                acc1,
            );
            i += 16;
        }
        if i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), acc0);
            i += 8;
        }
        let mut sum = hsum256_ps_local(_mm256_add_ps(acc0, acc1));
        while i < n {
            sum +=
                f32::from_le_bytes(*(row_bytes.as_ptr().add(i * 4) as *const [u8; 4])) * *xp.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn f32_bytes_dot_avx512(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = (row_bytes.len() / 4).min(x.len());
    unsafe {
        let wp = row_bytes.as_ptr() as *const f32;
        let xp = x.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(i)), _mm512_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(wp.add(i + 16)),
                _mm512_loadu_ps(xp.add(i + 16)),
                acc1,
            );
            i += 32;
        }
        if i + 16 <= n {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(i)), _mm512_loadu_ps(xp.add(i)), acc0);
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        while i < n {
            sum +=
                f32::from_le_bytes(*(row_bytes.as_ptr().add(i * 4) as *const [u8; 4])) * *xp.add(i);
            i += 1;
        }
        sum
    }
}

pub fn f32_bytes_dot(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            return unsafe { f32_bytes_dot_avx512(row_bytes, x) };
        }
        if has_avx2_fma() {
            return unsafe { f32_bytes_dot_avx2(row_bytes, x) };
        }
    }
    f32_bytes_dot_scalar(row_bytes, x)
}

pub fn iq4_nl_dot_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let nb = row_bytes.len() / IQ4_NL_BLOCK_BYTES;
    assert!(x.len() >= nb * IQ4_NL_BLOCK_ELEMS);
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &row_bytes[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut s = 0.0f32;
        for j in 0..16 {
            let byte = qs[j];
            s += (KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32) * xb[j];
            s += (KVALUES_IQ4NL[(byte >> 4) as usize] as f32) * xb[j + 16];
        }
        acc += d * s;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn iq4_nl_dot_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let nb = row_bytes.len() / IQ4_NL_BLOCK_BYTES;
    assert!(x.len() >= nb * IQ4_NL_BLOCK_ELEMS);
    unsafe {
        let v_lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let bp0 = row_bytes.as_ptr();
        let xp0 = x.as_ptr();
        for b in 0..nb {
            let bp = bp0.add(b * IQ4_NL_BLOCK_BYTES);
            let d = f16_to_f32(u16::from_le_bytes([*bp, *bp.add(1)]));
            let v_sc = _mm256_set1_ps(d);
            let raw = _mm_loadu_si128(bp.add(2) as *const __m128i);
            let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
            let q_hi = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
            let xp = xp0.add(b * 32);
            let s0 = _mm256_fmadd_ps(
                f2,
                _mm256_loadu_ps(xp.add(16)),
                _mm256_mul_ps(f0, _mm256_loadu_ps(xp)),
            );
            let s1 = _mm256_fmadd_ps(
                f3,
                _mm256_loadu_ps(xp.add(24)),
                _mm256_mul_ps(f1, _mm256_loadu_ps(xp.add(8))),
            );
            acc0 = _mm256_fmadd_ps(s0, v_sc, acc0);
            acc1 = _mm256_fmadd_ps(s1, v_sc, acc1);
        }
        hsum256_ps_local(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn iq4_nl_dot_batch4_avx2(
    row: *const u8,
    row_bytes: usize,
    xs: [*const f32; 4],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let nb = row_bytes / IQ4_NL_BLOCK_BYTES;
    unsafe {
        let v_lut = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        for b in 0..nb {
            let bp = row.add(b * IQ4_NL_BLOCK_BYTES);
            let d = f16_to_f32(u16::from_le_bytes([*bp, *bp.add(1)]));
            let v_sc = _mm256_set1_ps(d);
            let raw = _mm_loadu_si128(bp.add(2) as *const __m128i);
            let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
            let q_hi = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
            let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo)), v_sc);
            let w1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8))),
                v_sc,
            );
            let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi)), v_sc);
            let w3 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8))),
                v_sc,
            );
            let xo = b * 32;
            macro_rules! step_tok {
                ($xp:expr, $acc:ident) => {{
                    let p = $xp.add(xo);
                    $acc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(p), $acc);
                    $acc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p.add(8)), $acc);
                    $acc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p.add(16)), $acc);
                    $acc = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p.add(24)), $acc);
                }};
            }
            step_tok!(xs[0], acc0);
            step_tok!(xs[1], acc1);
            step_tok!(xs[2], acc2);
            step_tok!(xs[3], acc3);
        }
        hsum4_256_ps_local(acc0, acc1, acc2, acc3)
    }
}

pub fn iq4_nl_dot(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { iq4_nl_dot_avx2(row_bytes, x) };
        }
    }
    iq4_nl_dot_scalar(row_bytes, x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "avx512bf16"
)]
unsafe fn convert_f32_row_to_bf16_avx512(src: *const f32, dst: *mut u16, cols: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let mut c = 0usize;
        while c + 32 <= cols {
            let lo = _mm512_loadu_ps(src.add(c));
            let hi = _mm512_loadu_ps(src.add(c + 16));
            let packed: __m512bh = _mm512_cvtne2ps_pbh(hi, lo);
            _mm512_storeu_si512(
                dst.add(c) as *mut __m512i,
                std::mem::transmute::<__m512bh, __m512i>(packed),
            );
            c += 32;
        }
        if c + 16 <= cols {
            let lo = _mm512_loadu_ps(src.add(c));
            let half: __m256bh = _mm512_cvtneps_pbh(lo);
            _mm256_storeu_si256(
                dst.add(c) as *mut __m256i,
                std::mem::transmute::<__m256bh, __m256i>(half),
            );
            c += 16;
        }
        while c < cols {
            *dst.add(c) = f32_to_bf16(*src.add(c));
            c += 1;
        }
    }
}

fn convert_x_to_bf16(
    pool: &CpuComputePool,
    x_flat: &[f32],
    num_tokens: usize,
    cols: usize,
    dst: &mut [u16],
) {
    let total = num_tokens * cols;
    if total == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_bf16() {
        if total >= GEMM_PARALLEL_MIN_OPS && pool.num_threads() > 1 && num_tokens >= 4 {
            let chunk_toks = num_tokens.div_ceil(pool.num_threads() * 2).max(1);
            pool.parallel_chunks_mut(&mut dst[..total], chunk_toks * cols, |_, elem_off, sub| {
                let tok_start = elem_off / cols;
                let n_tok = sub.len() / cols;
                for t in 0..n_tok {
                    unsafe {
                        convert_f32_row_to_bf16_avx512(
                            x_flat.as_ptr().add((tok_start + t) * cols),
                            sub.as_mut_ptr().add(t * cols),
                            cols,
                        );
                    }
                }
            });
        } else {
            for t in 0..num_tokens {
                unsafe {
                    convert_f32_row_to_bf16_avx512(
                        x_flat.as_ptr().add(t * cols),
                        dst.as_mut_ptr().add(t * cols),
                        cols,
                    );
                }
            }
        }
        return;
    }
    for i in 0..total {
        dst[i] = f32_to_bf16(x_flat[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "avx512bf16"
)]
#[inline]
unsafe fn dpbf16_single_slice_avx512(
    w_ptr: *const u8,
    x_ptr: *const u16,
    k0: usize,
    k_end: usize,
) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut k = k0;
        while k + 64 <= k_end {
            let x0: __m512bh =
                std::mem::transmute(_mm512_loadu_si512(x_ptr.add(k) as *const __m512i));
            let w0: __m512bh =
                std::mem::transmute(_mm512_loadu_si512(w_ptr.add(k * 2) as *const __m512i));
            let x1: __m512bh =
                std::mem::transmute(_mm512_loadu_si512(x_ptr.add(k + 32) as *const __m512i));
            let w1: __m512bh =
                std::mem::transmute(_mm512_loadu_si512(w_ptr.add((k + 32) * 2) as *const __m512i));
            acc0 = _mm512_dpbf16_ps(acc0, x0, w0);
            acc1 = _mm512_dpbf16_ps(acc1, x1, w1);
            k += 64;
        }
        if k + 32 <= k_end {
            let x0: __m512bh =
                std::mem::transmute(_mm512_loadu_si512(x_ptr.add(k) as *const __m512i));
            let w0: __m512bh =
                std::mem::transmute(_mm512_loadu_si512(w_ptr.add(k * 2) as *const __m512i));
            acc0 = _mm512_dpbf16_ps(acc0, x0, w0);
            k += 32;
        }
        if k + 16 <= k_end {
            let xh = _mm512_zextsi256_si512(_mm256_loadu_si256(x_ptr.add(k) as *const __m256i));
            let wh = _mm512_zextsi256_si512(_mm256_loadu_si256(w_ptr.add(k * 2) as *const __m256i));
            acc0 = _mm512_dpbf16_ps(
                acc0,
                std::mem::transmute::<__m512i, __m512bh>(xh),
                std::mem::transmute::<__m512i, __m512bh>(wh),
            );
            k += 16;
        }
        let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        while k < k_end {
            let wb = u16::from_le_bytes([*w_ptr.add(k * 2), *w_ptr.add(k * 2 + 1)]);
            sum += bf16_to_f32(*x_ptr.add(k)) * bf16_to_f32(wb);
            k += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "avx512bf16"
)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile_bf16_dpbf16_avx512(
    weights: *const u8,
    row_bytes: usize,
    x_bf16: *const u16,
    cols: usize,
    out: *mut f32,
    out_stride: usize,
    bias: Option<*const f32>,
    m_start: usize,
    m_len: usize,
    r_start: usize,
    r_len: usize,
) {
    use std::arch::x86_64::*;
    if m_len == 0 || r_len == 0 || cols == 0 {
        return;
    }
    const BF16_K_BLOCK_THRESHOLD: usize = 1024;
    const BF16_KC: usize = 512;
    let kc = if cols > BF16_K_BLOCK_THRESHOLD {
        BF16_KC
    } else {
        cols
    };

    unsafe {
        macro_rules! store_or_add_row4 {
            ($dst:expr, $sum_xmm:expr, $b_xmm:expr, $first_k:expr) => {{
                let d_ptr: *mut f32 = $dst;
                let s_val: __m128 = $sum_xmm;
                let v = if $first_k {
                    _mm_add_ps(s_val, $b_xmm)
                } else {
                    _mm_add_ps(_mm_loadu_ps(d_ptr), s_val)
                };
                _mm_storeu_ps(d_ptr, v);
            }};
        }

        let mut k0 = 0usize;
        while k0 < cols {
            let k_end = (k0 + kc).min(cols);
            let first_k = k0 == 0;
            let mut m = 0usize;

            while m + 6 <= m_len {
                let gm = m_start + m;
                let xs = [
                    x_bf16.add(gm * cols),
                    x_bf16.add((gm + 1) * cols),
                    x_bf16.add((gm + 2) * cols),
                    x_bf16.add((gm + 3) * cols),
                    x_bf16.add((gm + 4) * cols),
                    x_bf16.add((gm + 5) * cols),
                ];
                let mut r = 0usize;
                while r + 4 <= r_len {
                    let gr = r_start + r;
                    let w0_p = weights.add(gr * row_bytes);
                    let w1_p = w0_p.add(row_bytes);
                    let w2_p = w1_p.add(row_bytes);
                    let w3_p = w2_p.add(row_bytes);

                    let mut c00 = _mm512_setzero_ps();
                    let mut c01 = _mm512_setzero_ps();
                    let mut c02 = _mm512_setzero_ps();
                    let mut c03 = _mm512_setzero_ps();
                    let mut c10 = _mm512_setzero_ps();
                    let mut c11 = _mm512_setzero_ps();
                    let mut c12 = _mm512_setzero_ps();
                    let mut c13 = _mm512_setzero_ps();
                    let mut c20 = _mm512_setzero_ps();
                    let mut c21 = _mm512_setzero_ps();
                    let mut c22 = _mm512_setzero_ps();
                    let mut c23 = _mm512_setzero_ps();
                    let mut c30 = _mm512_setzero_ps();
                    let mut c31 = _mm512_setzero_ps();
                    let mut c32 = _mm512_setzero_ps();
                    let mut c33 = _mm512_setzero_ps();
                    let mut c40 = _mm512_setzero_ps();
                    let mut c41 = _mm512_setzero_ps();
                    let mut c42 = _mm512_setzero_ps();
                    let mut c43 = _mm512_setzero_ps();
                    let mut c50 = _mm512_setzero_ps();
                    let mut c51 = _mm512_setzero_ps();
                    let mut c52 = _mm512_setzero_ps();
                    let mut c53 = _mm512_setzero_ps();

                    let mut k = k0;
                    while k + 32 <= k_end {
                        let bo = k * 2;
                        let x0: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[0].add(k) as *const __m512i));
                        let x1: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[1].add(k) as *const __m512i));
                        let x2: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[2].add(k) as *const __m512i));
                        let x3: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[3].add(k) as *const __m512i));
                        let x4: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[4].add(k) as *const __m512i));
                        let x5: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[5].add(k) as *const __m512i));

                        let w0: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w0_p.add(bo) as *const __m512i));
                        c00 = _mm512_dpbf16_ps(c00, x0, w0);
                        c10 = _mm512_dpbf16_ps(c10, x1, w0);
                        c20 = _mm512_dpbf16_ps(c20, x2, w0);
                        c30 = _mm512_dpbf16_ps(c30, x3, w0);
                        c40 = _mm512_dpbf16_ps(c40, x4, w0);
                        c50 = _mm512_dpbf16_ps(c50, x5, w0);

                        let w1: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w1_p.add(bo) as *const __m512i));
                        c01 = _mm512_dpbf16_ps(c01, x0, w1);
                        c11 = _mm512_dpbf16_ps(c11, x1, w1);
                        c21 = _mm512_dpbf16_ps(c21, x2, w1);
                        c31 = _mm512_dpbf16_ps(c31, x3, w1);
                        c41 = _mm512_dpbf16_ps(c41, x4, w1);
                        c51 = _mm512_dpbf16_ps(c51, x5, w1);

                        let w2: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w2_p.add(bo) as *const __m512i));
                        c02 = _mm512_dpbf16_ps(c02, x0, w2);
                        c12 = _mm512_dpbf16_ps(c12, x1, w2);
                        c22 = _mm512_dpbf16_ps(c22, x2, w2);
                        c32 = _mm512_dpbf16_ps(c32, x3, w2);
                        c42 = _mm512_dpbf16_ps(c42, x4, w2);
                        c52 = _mm512_dpbf16_ps(c52, x5, w2);

                        let w3: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w3_p.add(bo) as *const __m512i));
                        c03 = _mm512_dpbf16_ps(c03, x0, w3);
                        c13 = _mm512_dpbf16_ps(c13, x1, w3);
                        c23 = _mm512_dpbf16_ps(c23, x2, w3);
                        c33 = _mm512_dpbf16_ps(c33, x3, w3);
                        c43 = _mm512_dpbf16_ps(c43, x4, w3);
                        c53 = _mm512_dpbf16_ps(c53, x5, w3);

                        k += 32;
                    }

                    if k + 16 <= k_end {
                        let bo = k * 2;
                        let x0: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[0].add(k) as *const __m256i),
                        ));
                        let x1: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[1].add(k) as *const __m256i),
                        ));
                        let x2: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[2].add(k) as *const __m256i),
                        ));
                        let x3: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[3].add(k) as *const __m256i),
                        ));
                        let x4: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[4].add(k) as *const __m256i),
                        ));
                        let x5: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[5].add(k) as *const __m256i),
                        ));

                        let w0: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w0_p.add(bo) as *const __m256i),
                        ));
                        c00 = _mm512_dpbf16_ps(c00, x0, w0);
                        c10 = _mm512_dpbf16_ps(c10, x1, w0);
                        c20 = _mm512_dpbf16_ps(c20, x2, w0);
                        c30 = _mm512_dpbf16_ps(c30, x3, w0);
                        c40 = _mm512_dpbf16_ps(c40, x4, w0);
                        c50 = _mm512_dpbf16_ps(c50, x5, w0);

                        let w1: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w1_p.add(bo) as *const __m256i),
                        ));
                        c01 = _mm512_dpbf16_ps(c01, x0, w1);
                        c11 = _mm512_dpbf16_ps(c11, x1, w1);
                        c21 = _mm512_dpbf16_ps(c21, x2, w1);
                        c31 = _mm512_dpbf16_ps(c31, x3, w1);
                        c41 = _mm512_dpbf16_ps(c41, x4, w1);
                        c51 = _mm512_dpbf16_ps(c51, x5, w1);

                        let w2: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w2_p.add(bo) as *const __m256i),
                        ));
                        c02 = _mm512_dpbf16_ps(c02, x0, w2);
                        c12 = _mm512_dpbf16_ps(c12, x1, w2);
                        c22 = _mm512_dpbf16_ps(c22, x2, w2);
                        c32 = _mm512_dpbf16_ps(c32, x3, w2);
                        c42 = _mm512_dpbf16_ps(c42, x4, w2);
                        c52 = _mm512_dpbf16_ps(c52, x5, w2);

                        let w3: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w3_p.add(bo) as *const __m256i),
                        ));
                        c03 = _mm512_dpbf16_ps(c03, x0, w3);
                        c13 = _mm512_dpbf16_ps(c13, x1, w3);
                        c23 = _mm512_dpbf16_ps(c23, x2, w3);
                        c33 = _mm512_dpbf16_ps(c33, x3, w3);
                        c43 = _mm512_dpbf16_ps(c43, x4, w3);
                        c53 = _mm512_dpbf16_ps(c53, x5, w3);

                        k += 16;
                    }

                    let mut sums = [
                        hsum4_512_to_128_local(c00, c01, c02, c03),
                        hsum4_512_to_128_local(c10, c11, c12, c13),
                        hsum4_512_to_128_local(c20, c21, c22, c23),
                        hsum4_512_to_128_local(c30, c31, c32, c33),
                        hsum4_512_to_128_local(c40, c41, c42, c43),
                        hsum4_512_to_128_local(c50, c51, c52, c53),
                    ];

                    while k < k_end {
                        let bo = k * 2;
                        let wv = _mm_set_ps(
                            bf16_to_f32(u16::from_le_bytes([*w3_p.add(bo), *w3_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w2_p.add(bo), *w2_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w1_p.add(bo), *w1_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w0_p.add(bo), *w0_p.add(bo + 1)])),
                        );
                        for ti in 0..6 {
                            let xv = _mm_set1_ps(bf16_to_f32(*xs[ti].add(k)));
                            sums[ti] = _mm_add_ps(sums[ti], _mm_mul_ps(xv, wv));
                        }
                        k += 1;
                    }

                    let b_xmm = match (first_k, bias) {
                        (true, Some(bp)) => _mm_loadu_ps(bp.add(gr)),
                        _ => _mm_setzero_ps(),
                    };
                    for (ti, &row_xmm) in sums.iter().enumerate() {
                        store_or_add_row4!(
                            out.add((gm + ti) * out_stride + gr),
                            row_xmm,
                            b_xmm,
                            first_k
                        );
                    }
                    r += 4;
                }
                while r < r_len {
                    let gr = r_start + r;
                    let wp = weights.add(gr * row_bytes);
                    let bv = if first_k {
                        bias.map_or(0.0, |bp| *bp.add(gr))
                    } else {
                        0.0
                    };
                    for (ti, &xp) in xs.iter().enumerate() {
                        let dst = out.add((gm + ti) * out_stride + gr);
                        let val = dpbf16_single_slice_avx512(wp, xp, k0, k_end);
                        if first_k {
                            *dst = val + bv;
                        } else {
                            *dst += val;
                        }
                    }
                    r += 1;
                }
                m += 6;
            }

            if m + 4 <= m_len {
                let gm = m_start + m;
                let xs = [
                    x_bf16.add(gm * cols),
                    x_bf16.add((gm + 1) * cols),
                    x_bf16.add((gm + 2) * cols),
                    x_bf16.add((gm + 3) * cols),
                ];
                let mut r = 0usize;
                while r + 4 <= r_len {
                    let gr = r_start + r;
                    let w0_p = weights.add(gr * row_bytes);
                    let w1_p = w0_p.add(row_bytes);
                    let w2_p = w1_p.add(row_bytes);
                    let w3_p = w2_p.add(row_bytes);

                    let mut c00 = _mm512_setzero_ps();
                    let mut c01 = _mm512_setzero_ps();
                    let mut c02 = _mm512_setzero_ps();
                    let mut c03 = _mm512_setzero_ps();
                    let mut c10 = _mm512_setzero_ps();
                    let mut c11 = _mm512_setzero_ps();
                    let mut c12 = _mm512_setzero_ps();
                    let mut c13 = _mm512_setzero_ps();
                    let mut c20 = _mm512_setzero_ps();
                    let mut c21 = _mm512_setzero_ps();
                    let mut c22 = _mm512_setzero_ps();
                    let mut c23 = _mm512_setzero_ps();
                    let mut c30 = _mm512_setzero_ps();
                    let mut c31 = _mm512_setzero_ps();
                    let mut c32 = _mm512_setzero_ps();
                    let mut c33 = _mm512_setzero_ps();

                    let mut k = k0;
                    while k + 32 <= k_end {
                        let bo = k * 2;
                        let x0: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[0].add(k) as *const __m512i));
                        let x1: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[1].add(k) as *const __m512i));
                        let x2: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[2].add(k) as *const __m512i));
                        let x3: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[3].add(k) as *const __m512i));

                        let w0: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w0_p.add(bo) as *const __m512i));
                        c00 = _mm512_dpbf16_ps(c00, x0, w0);
                        c10 = _mm512_dpbf16_ps(c10, x1, w0);
                        c20 = _mm512_dpbf16_ps(c20, x2, w0);
                        c30 = _mm512_dpbf16_ps(c30, x3, w0);

                        let w1: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w1_p.add(bo) as *const __m512i));
                        c01 = _mm512_dpbf16_ps(c01, x0, w1);
                        c11 = _mm512_dpbf16_ps(c11, x1, w1);
                        c21 = _mm512_dpbf16_ps(c21, x2, w1);
                        c31 = _mm512_dpbf16_ps(c31, x3, w1);

                        let w2: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w2_p.add(bo) as *const __m512i));
                        c02 = _mm512_dpbf16_ps(c02, x0, w2);
                        c12 = _mm512_dpbf16_ps(c12, x1, w2);
                        c22 = _mm512_dpbf16_ps(c22, x2, w2);
                        c32 = _mm512_dpbf16_ps(c32, x3, w2);

                        let w3: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w3_p.add(bo) as *const __m512i));
                        c03 = _mm512_dpbf16_ps(c03, x0, w3);
                        c13 = _mm512_dpbf16_ps(c13, x1, w3);
                        c23 = _mm512_dpbf16_ps(c23, x2, w3);
                        c33 = _mm512_dpbf16_ps(c33, x3, w3);

                        k += 32;
                    }

                    if k + 16 <= k_end {
                        let bo = k * 2;
                        let x0: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[0].add(k) as *const __m256i),
                        ));
                        let x1: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[1].add(k) as *const __m256i),
                        ));
                        let x2: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[2].add(k) as *const __m256i),
                        ));
                        let x3: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[3].add(k) as *const __m256i),
                        ));

                        let w0: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w0_p.add(bo) as *const __m256i),
                        ));
                        c00 = _mm512_dpbf16_ps(c00, x0, w0);
                        c10 = _mm512_dpbf16_ps(c10, x1, w0);
                        c20 = _mm512_dpbf16_ps(c20, x2, w0);
                        c30 = _mm512_dpbf16_ps(c30, x3, w0);

                        let w1: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w1_p.add(bo) as *const __m256i),
                        ));
                        c01 = _mm512_dpbf16_ps(c01, x0, w1);
                        c11 = _mm512_dpbf16_ps(c11, x1, w1);
                        c21 = _mm512_dpbf16_ps(c21, x2, w1);
                        c31 = _mm512_dpbf16_ps(c31, x3, w1);

                        let w2: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w2_p.add(bo) as *const __m256i),
                        ));
                        c02 = _mm512_dpbf16_ps(c02, x0, w2);
                        c12 = _mm512_dpbf16_ps(c12, x1, w2);
                        c22 = _mm512_dpbf16_ps(c22, x2, w2);
                        c32 = _mm512_dpbf16_ps(c32, x3, w2);

                        let w3: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w3_p.add(bo) as *const __m256i),
                        ));
                        c03 = _mm512_dpbf16_ps(c03, x0, w3);
                        c13 = _mm512_dpbf16_ps(c13, x1, w3);
                        c23 = _mm512_dpbf16_ps(c23, x2, w3);
                        c33 = _mm512_dpbf16_ps(c33, x3, w3);

                        k += 16;
                    }

                    let mut sums = [
                        hsum4_512_to_128_local(c00, c01, c02, c03),
                        hsum4_512_to_128_local(c10, c11, c12, c13),
                        hsum4_512_to_128_local(c20, c21, c22, c23),
                        hsum4_512_to_128_local(c30, c31, c32, c33),
                    ];

                    while k < k_end {
                        let bo = k * 2;
                        let wv = _mm_set_ps(
                            bf16_to_f32(u16::from_le_bytes([*w3_p.add(bo), *w3_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w2_p.add(bo), *w2_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w1_p.add(bo), *w1_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w0_p.add(bo), *w0_p.add(bo + 1)])),
                        );
                        for ti in 0..4 {
                            let xv = _mm_set1_ps(bf16_to_f32(*xs[ti].add(k)));
                            sums[ti] = _mm_add_ps(sums[ti], _mm_mul_ps(xv, wv));
                        }
                        k += 1;
                    }

                    let b_xmm = match (first_k, bias) {
                        (true, Some(bp)) => _mm_loadu_ps(bp.add(gr)),
                        _ => _mm_setzero_ps(),
                    };
                    for (ti, &row_xmm) in sums.iter().enumerate() {
                        store_or_add_row4!(
                            out.add((gm + ti) * out_stride + gr),
                            row_xmm,
                            b_xmm,
                            first_k
                        );
                    }
                    r += 4;
                }
                while r < r_len {
                    let gr = r_start + r;
                    let wp = weights.add(gr * row_bytes);
                    let bv = if first_k {
                        bias.map_or(0.0, |bp| *bp.add(gr))
                    } else {
                        0.0
                    };
                    for (ti, &xp) in xs.iter().enumerate() {
                        let dst = out.add((gm + ti) * out_stride + gr);
                        let val = dpbf16_single_slice_avx512(wp, xp, k0, k_end);
                        if first_k {
                            *dst = val + bv;
                        } else {
                            *dst += val;
                        }
                    }
                    r += 1;
                }
                m += 4;
            }

            if m + 2 <= m_len {
                let gm = m_start + m;
                let xs = [x_bf16.add(gm * cols), x_bf16.add((gm + 1) * cols)];
                let mut r = 0usize;
                while r + 4 <= r_len {
                    let gr = r_start + r;
                    let w0_p = weights.add(gr * row_bytes);
                    let w1_p = w0_p.add(row_bytes);
                    let w2_p = w1_p.add(row_bytes);
                    let w3_p = w2_p.add(row_bytes);

                    let mut c00 = _mm512_setzero_ps();
                    let mut c01 = _mm512_setzero_ps();
                    let mut c02 = _mm512_setzero_ps();
                    let mut c03 = _mm512_setzero_ps();
                    let mut c10 = _mm512_setzero_ps();
                    let mut c11 = _mm512_setzero_ps();
                    let mut c12 = _mm512_setzero_ps();
                    let mut c13 = _mm512_setzero_ps();

                    let mut k = k0;
                    while k + 32 <= k_end {
                        let bo = k * 2;
                        let x0: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[0].add(k) as *const __m512i));
                        let x1: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xs[1].add(k) as *const __m512i));
                        let w0: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w0_p.add(bo) as *const __m512i));
                        let w1: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w1_p.add(bo) as *const __m512i));
                        let w2: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w2_p.add(bo) as *const __m512i));
                        let w3: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(w3_p.add(bo) as *const __m512i));
                        c00 = _mm512_dpbf16_ps(c00, x0, w0);
                        c10 = _mm512_dpbf16_ps(c10, x1, w0);
                        c01 = _mm512_dpbf16_ps(c01, x0, w1);
                        c11 = _mm512_dpbf16_ps(c11, x1, w1);
                        c02 = _mm512_dpbf16_ps(c02, x0, w2);
                        c12 = _mm512_dpbf16_ps(c12, x1, w2);
                        c03 = _mm512_dpbf16_ps(c03, x0, w3);
                        c13 = _mm512_dpbf16_ps(c13, x1, w3);
                        k += 32;
                    }

                    if k + 16 <= k_end {
                        let bo = k * 2;
                        let x0: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[0].add(k) as *const __m256i),
                        ));
                        let x1: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xs[1].add(k) as *const __m256i),
                        ));
                        let w0: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w0_p.add(bo) as *const __m256i),
                        ));
                        let w1: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w1_p.add(bo) as *const __m256i),
                        ));
                        let w2: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w2_p.add(bo) as *const __m256i),
                        ));
                        let w3: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(w3_p.add(bo) as *const __m256i),
                        ));
                        c00 = _mm512_dpbf16_ps(c00, x0, w0);
                        c10 = _mm512_dpbf16_ps(c10, x1, w0);
                        c01 = _mm512_dpbf16_ps(c01, x0, w1);
                        c11 = _mm512_dpbf16_ps(c11, x1, w1);
                        c02 = _mm512_dpbf16_ps(c02, x0, w2);
                        c12 = _mm512_dpbf16_ps(c12, x1, w2);
                        c03 = _mm512_dpbf16_ps(c03, x0, w3);
                        c13 = _mm512_dpbf16_ps(c13, x1, w3);
                        k += 16;
                    }

                    let mut sums = [
                        hsum4_512_to_128_local(c00, c01, c02, c03),
                        hsum4_512_to_128_local(c10, c11, c12, c13),
                    ];

                    while k < k_end {
                        let bo = k * 2;
                        let wv = _mm_set_ps(
                            bf16_to_f32(u16::from_le_bytes([*w3_p.add(bo), *w3_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w2_p.add(bo), *w2_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w1_p.add(bo), *w1_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w0_p.add(bo), *w0_p.add(bo + 1)])),
                        );
                        for ti in 0..2 {
                            let xv = _mm_set1_ps(bf16_to_f32(*xs[ti].add(k)));
                            sums[ti] = _mm_add_ps(sums[ti], _mm_mul_ps(xv, wv));
                        }
                        k += 1;
                    }

                    let b_xmm = match (first_k, bias) {
                        (true, Some(bp)) => _mm_loadu_ps(bp.add(gr)),
                        _ => _mm_setzero_ps(),
                    };
                    for (ti, &row_xmm) in sums.iter().enumerate() {
                        store_or_add_row4!(
                            out.add((gm + ti) * out_stride + gr),
                            row_xmm,
                            b_xmm,
                            first_k
                        );
                    }
                    r += 4;
                }
                while r < r_len {
                    let gr = r_start + r;
                    let wp = weights.add(gr * row_bytes);
                    let bv = if first_k {
                        bias.map_or(0.0, |bp| *bp.add(gr))
                    } else {
                        0.0
                    };
                    for (ti, &xp) in xs.iter().enumerate() {
                        let dst = out.add((gm + ti) * out_stride + gr);
                        let val = dpbf16_single_slice_avx512(wp, xp, k0, k_end);
                        if first_k {
                            *dst = val + bv;
                        } else {
                            *dst += val;
                        }
                    }
                    r += 1;
                }
                m += 2;
            }

            if m < m_len {
                let gm = m_start + m;
                let xp = x_bf16.add(gm * cols);
                let mut r = 0usize;
                while r + 4 <= r_len {
                    let gr = r_start + r;
                    let w0_p = weights.add(gr * row_bytes);
                    let w1_p = w0_p.add(row_bytes);
                    let w2_p = w1_p.add(row_bytes);
                    let w3_p = w2_p.add(row_bytes);

                    let mut c0a = _mm512_setzero_ps();
                    let mut c1a = _mm512_setzero_ps();
                    let mut c2a = _mm512_setzero_ps();
                    let mut c3a = _mm512_setzero_ps();
                    let mut c0b = _mm512_setzero_ps();
                    let mut c1b = _mm512_setzero_ps();
                    let mut c2b = _mm512_setzero_ps();
                    let mut c3b = _mm512_setzero_ps();

                    let mut k = k0;
                    while k + 64 <= k_end {
                        let bo0 = k * 2;
                        let bo1 = (k + 32) * 2;
                        let xa: __m512bh = std::mem::transmute::<__m512i, __m512bh>(
                            _mm512_loadu_si512(xp.add(k) as *const __m512i),
                        );
                        let xb: __m512bh = std::mem::transmute::<__m512i, __m512bh>(
                            _mm512_loadu_si512(xp.add(k + 32) as *const __m512i),
                        );
                        c0a = _mm512_dpbf16_ps(
                            c0a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w0_p.add(bo0) as *const __m512i,
                            )),
                        );
                        c1a = _mm512_dpbf16_ps(
                            c1a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w1_p.add(bo0) as *const __m512i,
                            )),
                        );
                        c2a = _mm512_dpbf16_ps(
                            c2a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w2_p.add(bo0) as *const __m512i,
                            )),
                        );
                        c3a = _mm512_dpbf16_ps(
                            c3a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w3_p.add(bo0) as *const __m512i,
                            )),
                        );
                        c0b = _mm512_dpbf16_ps(
                            c0b,
                            xb,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w0_p.add(bo1) as *const __m512i,
                            )),
                        );
                        c1b = _mm512_dpbf16_ps(
                            c1b,
                            xb,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w1_p.add(bo1) as *const __m512i,
                            )),
                        );
                        c2b = _mm512_dpbf16_ps(
                            c2b,
                            xb,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w2_p.add(bo1) as *const __m512i,
                            )),
                        );
                        c3b = _mm512_dpbf16_ps(
                            c3b,
                            xb,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w3_p.add(bo1) as *const __m512i,
                            )),
                        );
                        k += 64;
                    }
                    if k + 32 <= k_end {
                        let bo = k * 2;
                        let xa: __m512bh =
                            std::mem::transmute(_mm512_loadu_si512(xp.add(k) as *const __m512i));
                        c0a = _mm512_dpbf16_ps(
                            c0a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w0_p.add(bo) as *const __m512i,
                            )),
                        );
                        c1a = _mm512_dpbf16_ps(
                            c1a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w1_p.add(bo) as *const __m512i,
                            )),
                        );
                        c2a = _mm512_dpbf16_ps(
                            c2a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w2_p.add(bo) as *const __m512i,
                            )),
                        );
                        c3a = _mm512_dpbf16_ps(
                            c3a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(
                                w3_p.add(bo) as *const __m512i,
                            )),
                        );
                        k += 32;
                    }
                    if k + 16 <= k_end {
                        let bo = k * 2;
                        let xa: __m512bh = std::mem::transmute(_mm512_zextsi256_si512(
                            _mm256_loadu_si256(xp.add(k) as *const __m256i),
                        ));
                        c0a = _mm512_dpbf16_ps(
                            c0a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_zextsi256_si512(
                                _mm256_loadu_si256(w0_p.add(bo) as *const __m256i),
                            )),
                        );
                        c1a = _mm512_dpbf16_ps(
                            c1a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_zextsi256_si512(
                                _mm256_loadu_si256(w1_p.add(bo) as *const __m256i),
                            )),
                        );
                        c2a = _mm512_dpbf16_ps(
                            c2a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_zextsi256_si512(
                                _mm256_loadu_si256(w2_p.add(bo) as *const __m256i),
                            )),
                        );
                        c3a = _mm512_dpbf16_ps(
                            c3a,
                            xa,
                            std::mem::transmute::<__m512i, __m512bh>(_mm512_zextsi256_si512(
                                _mm256_loadu_si256(w3_p.add(bo) as *const __m256i),
                            )),
                        );
                        k += 16;
                    }

                    let mut sum_xmm = hsum4_512_to_128_local(
                        _mm512_add_ps(c0a, c0b),
                        _mm512_add_ps(c1a, c1b),
                        _mm512_add_ps(c2a, c2b),
                        _mm512_add_ps(c3a, c3b),
                    );
                    while k < k_end {
                        let bo = k * 2;
                        let wv = _mm_set_ps(
                            bf16_to_f32(u16::from_le_bytes([*w3_p.add(bo), *w3_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w2_p.add(bo), *w2_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w1_p.add(bo), *w1_p.add(bo + 1)])),
                            bf16_to_f32(u16::from_le_bytes([*w0_p.add(bo), *w0_p.add(bo + 1)])),
                        );
                        let xv = _mm_set1_ps(bf16_to_f32(*xp.add(k)));
                        sum_xmm = _mm_add_ps(sum_xmm, _mm_mul_ps(xv, wv));
                        k += 1;
                    }

                    let b_xmm = match (first_k, bias) {
                        (true, Some(bp)) => _mm_loadu_ps(bp.add(gr)),
                        _ => _mm_setzero_ps(),
                    };
                    store_or_add_row4!(out.add(gm * out_stride + gr), sum_xmm, b_xmm, first_k);
                    r += 4;
                }
                while r < r_len {
                    let gr = r_start + r;
                    let wp = weights.add(gr * row_bytes);
                    let bv = if first_k {
                        bias.map_or(0.0, |bp| *bp.add(gr))
                    } else {
                        0.0
                    };
                    let dst = out.add(gm * out_stride + gr);
                    let val = dpbf16_single_slice_avx512(wp, xp, k0, k_end);
                    if first_k {
                        *dst = val + bv;
                    } else {
                        *dst += val;
                    }
                    r += 1;
                }
            }

            k0 = k_end;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile_dense_avx512(
    format: CpuWeightFormat,
    weights: *const u8,
    row_bytes: usize,
    x_flat: *const f32,
    cols: usize,
    out: *mut f32,
    out_stride: usize,
    bias: Option<*const f32>,
    m_start: usize,
    m_len: usize,
    r_start: usize,
    r_len: usize,
) {
    use std::arch::x86_64::*;
    if m_len == 0 || r_len == 0 || cols == 0 {
        return;
    }
    const DENSE_KC: usize = 512;
    let kc = if cols > DENSE_KC { DENSE_KC } else { cols };

    unsafe {
        #[inline]
        #[target_feature(
            enable = "avx512f",
            enable = "avx512bw",
            enable = "avx512vl",
            enable = "fma"
        )]
        unsafe fn load_w16(fmt: CpuWeightFormat, wp: *const u8, k: usize) -> __m512 {
            use std::arch::x86_64::*;
            unsafe {
                match fmt {
                    CpuWeightFormat::Bf16 => _mm512_castsi512_ps(_mm512_slli_epi32(
                        _mm512_cvtepu16_epi32(_mm256_loadu_si256(wp.add(k * 2) as *const __m256i)),
                        16,
                    )),
                    CpuWeightFormat::F16 => {
                        _mm512_cvtph_ps(_mm256_loadu_si256(wp.add(k * 2) as *const __m256i))
                    }
                    CpuWeightFormat::F32 => _mm512_loadu_ps(wp.add(k * 4) as *const f32),
                    _ => _mm512_setzero_ps(),
                }
            }
        }

        #[inline(always)]
        unsafe fn load_w_scalar(fmt: CpuWeightFormat, wp: *const u8, k: usize) -> f32 {
            unsafe {
                match fmt {
                    CpuWeightFormat::Bf16 => {
                        bf16_to_f32(u16::from_le_bytes([*wp.add(k * 2), *wp.add(k * 2 + 1)]))
                    }
                    CpuWeightFormat::F16 => {
                        f16_to_f32(u16::from_le_bytes([*wp.add(k * 2), *wp.add(k * 2 + 1)]))
                    }
                    CpuWeightFormat::F32 => f32::from_le_bytes(*(wp.add(k * 4) as *const [u8; 4])),
                    _ => 0.0,
                }
            }
        }

        #[inline]
        #[target_feature(
            enable = "avx512f",
            enable = "avx512bw",
            enable = "avx512vl",
            enable = "fma"
        )]
        unsafe fn dense_single_slice_avx512(
            fmt: CpuWeightFormat,
            wp: *const u8,
            xp: *const f32,
            k0: usize,
            k_end: usize,
        ) -> f32 {
            use std::arch::x86_64::*;
            unsafe {
                let mut acc0 = _mm512_setzero_ps();
                let mut acc1 = _mm512_setzero_ps();
                let mut k = k0;
                while k + 32 <= k_end {
                    acc0 = _mm512_fmadd_ps(load_w16(fmt, wp, k), _mm512_loadu_ps(xp.add(k)), acc0);
                    acc1 = _mm512_fmadd_ps(
                        load_w16(fmt, wp, k + 16),
                        _mm512_loadu_ps(xp.add(k + 16)),
                        acc1,
                    );
                    k += 32;
                }
                if k + 16 <= k_end {
                    acc0 = _mm512_fmadd_ps(load_w16(fmt, wp, k), _mm512_loadu_ps(xp.add(k)), acc0);
                    k += 16;
                }
                let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
                while k < k_end {
                    sum += load_w_scalar(fmt, wp, k) * *xp.add(k);
                    k += 1;
                }
                sum
            }
        }

        macro_rules! store_or_add_row4 {
            ($dst:expr, $sum_xmm:expr, $b_xmm:expr, $first_k:expr) => {{
                let d_ptr: *mut f32 = $dst;
                let s_val: __m128 = $sum_xmm;
                let v = if $first_k {
                    _mm_add_ps(s_val, $b_xmm)
                } else {
                    _mm_add_ps(_mm_loadu_ps(d_ptr), s_val)
                };
                _mm_storeu_ps(d_ptr, v);
            }};
        }

        let mut k0 = 0usize;
        while k0 < cols {
            let k_end = (k0 + kc).min(cols);
            let first_k = k0 == 0;
            let mut m = 0usize;

            while m + 6 <= m_len {
                let gm = m_start + m;
                let xs = [
                    x_flat.add(gm * cols),
                    x_flat.add((gm + 1) * cols),
                    x_flat.add((gm + 2) * cols),
                    x_flat.add((gm + 3) * cols),
                    x_flat.add((gm + 4) * cols),
                    x_flat.add((gm + 5) * cols),
                ];
                let mut r = 0usize;
                while r + 4 <= r_len {
                    let gr = r_start + r;
                    let w0_p = weights.add(gr * row_bytes);
                    let w1_p = w0_p.add(row_bytes);
                    let w2_p = w1_p.add(row_bytes);
                    let w3_p = w2_p.add(row_bytes);

                    let mut c00 = _mm512_setzero_ps();
                    let mut c01 = _mm512_setzero_ps();
                    let mut c02 = _mm512_setzero_ps();
                    let mut c03 = _mm512_setzero_ps();
                    let mut c10 = _mm512_setzero_ps();
                    let mut c11 = _mm512_setzero_ps();
                    let mut c12 = _mm512_setzero_ps();
                    let mut c13 = _mm512_setzero_ps();
                    let mut c20 = _mm512_setzero_ps();
                    let mut c21 = _mm512_setzero_ps();
                    let mut c22 = _mm512_setzero_ps();
                    let mut c23 = _mm512_setzero_ps();
                    let mut c30 = _mm512_setzero_ps();
                    let mut c31 = _mm512_setzero_ps();
                    let mut c32 = _mm512_setzero_ps();
                    let mut c33 = _mm512_setzero_ps();
                    let mut c40 = _mm512_setzero_ps();
                    let mut c41 = _mm512_setzero_ps();
                    let mut c42 = _mm512_setzero_ps();
                    let mut c43 = _mm512_setzero_ps();
                    let mut c50 = _mm512_setzero_ps();
                    let mut c51 = _mm512_setzero_ps();
                    let mut c52 = _mm512_setzero_ps();
                    let mut c53 = _mm512_setzero_ps();

                    let mut k = k0;
                    while k + 16 <= k_end {
                        let x0 = _mm512_loadu_ps(xs[0].add(k));
                        let x1 = _mm512_loadu_ps(xs[1].add(k));
                        let x2 = _mm512_loadu_ps(xs[2].add(k));
                        let x3 = _mm512_loadu_ps(xs[3].add(k));
                        let x4 = _mm512_loadu_ps(xs[4].add(k));
                        let x5 = _mm512_loadu_ps(xs[5].add(k));

                        let w0 = load_w16(format, w0_p, k);
                        c00 = _mm512_fmadd_ps(w0, x0, c00);
                        c10 = _mm512_fmadd_ps(w0, x1, c10);
                        c20 = _mm512_fmadd_ps(w0, x2, c20);
                        c30 = _mm512_fmadd_ps(w0, x3, c30);
                        c40 = _mm512_fmadd_ps(w0, x4, c40);
                        c50 = _mm512_fmadd_ps(w0, x5, c50);

                        let w1 = load_w16(format, w1_p, k);
                        c01 = _mm512_fmadd_ps(w1, x0, c01);
                        c11 = _mm512_fmadd_ps(w1, x1, c11);
                        c21 = _mm512_fmadd_ps(w1, x2, c21);
                        c31 = _mm512_fmadd_ps(w1, x3, c31);
                        c41 = _mm512_fmadd_ps(w1, x4, c41);
                        c51 = _mm512_fmadd_ps(w1, x5, c51);

                        let w2 = load_w16(format, w2_p, k);
                        c02 = _mm512_fmadd_ps(w2, x0, c02);
                        c12 = _mm512_fmadd_ps(w2, x1, c12);
                        c22 = _mm512_fmadd_ps(w2, x2, c22);
                        c32 = _mm512_fmadd_ps(w2, x3, c32);
                        c42 = _mm512_fmadd_ps(w2, x4, c42);
                        c52 = _mm512_fmadd_ps(w2, x5, c52);

                        let w3 = load_w16(format, w3_p, k);
                        c03 = _mm512_fmadd_ps(w3, x0, c03);
                        c13 = _mm512_fmadd_ps(w3, x1, c13);
                        c23 = _mm512_fmadd_ps(w3, x2, c23);
                        c33 = _mm512_fmadd_ps(w3, x3, c33);
                        c43 = _mm512_fmadd_ps(w3, x4, c43);
                        c53 = _mm512_fmadd_ps(w3, x5, c53);

                        k += 16;
                    }

                    let mut sums = [
                        hsum4_512_to_128_local(c00, c01, c02, c03),
                        hsum4_512_to_128_local(c10, c11, c12, c13),
                        hsum4_512_to_128_local(c20, c21, c22, c23),
                        hsum4_512_to_128_local(c30, c31, c32, c33),
                        hsum4_512_to_128_local(c40, c41, c42, c43),
                        hsum4_512_to_128_local(c50, c51, c52, c53),
                    ];

                    while k < k_end {
                        let wv = _mm_set_ps(
                            load_w_scalar(format, w3_p, k),
                            load_w_scalar(format, w2_p, k),
                            load_w_scalar(format, w1_p, k),
                            load_w_scalar(format, w0_p, k),
                        );
                        for ti in 0..6 {
                            let xv = _mm_set1_ps(*xs[ti].add(k));
                            sums[ti] = _mm_add_ps(sums[ti], _mm_mul_ps(xv, wv));
                        }
                        k += 1;
                    }

                    let b_xmm = match (first_k, bias) {
                        (true, Some(bp)) => _mm_loadu_ps(bp.add(gr)),
                        _ => _mm_setzero_ps(),
                    };
                    for (ti, &row_xmm) in sums.iter().enumerate() {
                        store_or_add_row4!(
                            out.add((gm + ti) * out_stride + gr),
                            row_xmm,
                            b_xmm,
                            first_k
                        );
                    }
                    r += 4;
                }
                while r < r_len {
                    let gr = r_start + r;
                    let wp = weights.add(gr * row_bytes);
                    let bv = if first_k {
                        bias.map_or(0.0, |bp| *bp.add(gr))
                    } else {
                        0.0
                    };
                    for (ti, &xp) in xs.iter().enumerate() {
                        let dst = out.add((gm + ti) * out_stride + gr);
                        let val = dense_single_slice_avx512(format, wp, xp, k0, k_end);
                        if first_k {
                            *dst = val + bv;
                        } else {
                            *dst += val;
                        }
                    }
                    r += 1;
                }
                m += 6;
            }

            if m + 4 <= m_len {
                let gm = m_start + m;
                let xs = [
                    x_flat.add(gm * cols),
                    x_flat.add((gm + 1) * cols),
                    x_flat.add((gm + 2) * cols),
                    x_flat.add((gm + 3) * cols),
                ];
                let mut r = 0usize;
                while r + 4 <= r_len {
                    let gr = r_start + r;
                    let w0_p = weights.add(gr * row_bytes);
                    let w1_p = w0_p.add(row_bytes);
                    let w2_p = w1_p.add(row_bytes);
                    let w3_p = w2_p.add(row_bytes);

                    let mut c00 = _mm512_setzero_ps();
                    let mut c01 = _mm512_setzero_ps();
                    let mut c02 = _mm512_setzero_ps();
                    let mut c03 = _mm512_setzero_ps();
                    let mut c10 = _mm512_setzero_ps();
                    let mut c11 = _mm512_setzero_ps();
                    let mut c12 = _mm512_setzero_ps();
                    let mut c13 = _mm512_setzero_ps();
                    let mut c20 = _mm512_setzero_ps();
                    let mut c21 = _mm512_setzero_ps();
                    let mut c22 = _mm512_setzero_ps();
                    let mut c23 = _mm512_setzero_ps();
                    let mut c30 = _mm512_setzero_ps();
                    let mut c31 = _mm512_setzero_ps();
                    let mut c32 = _mm512_setzero_ps();
                    let mut c33 = _mm512_setzero_ps();

                    let mut k = k0;
                    while k + 16 <= k_end {
                        let x0 = _mm512_loadu_ps(xs[0].add(k));
                        let x1 = _mm512_loadu_ps(xs[1].add(k));
                        let x2 = _mm512_loadu_ps(xs[2].add(k));
                        let x3 = _mm512_loadu_ps(xs[3].add(k));

                        let w0 = load_w16(format, w0_p, k);
                        c00 = _mm512_fmadd_ps(w0, x0, c00);
                        c10 = _mm512_fmadd_ps(w0, x1, c10);
                        c20 = _mm512_fmadd_ps(w0, x2, c20);
                        c30 = _mm512_fmadd_ps(w0, x3, c30);

                        let w1 = load_w16(format, w1_p, k);
                        c01 = _mm512_fmadd_ps(w1, x0, c01);
                        c11 = _mm512_fmadd_ps(w1, x1, c11);
                        c21 = _mm512_fmadd_ps(w1, x2, c21);
                        c31 = _mm512_fmadd_ps(w1, x3, c31);

                        let w2 = load_w16(format, w2_p, k);
                        c02 = _mm512_fmadd_ps(w2, x0, c02);
                        c12 = _mm512_fmadd_ps(w2, x1, c12);
                        c22 = _mm512_fmadd_ps(w2, x2, c22);
                        c32 = _mm512_fmadd_ps(w2, x3, c32);

                        let w3 = load_w16(format, w3_p, k);
                        c03 = _mm512_fmadd_ps(w3, x0, c03);
                        c13 = _mm512_fmadd_ps(w3, x1, c13);
                        c23 = _mm512_fmadd_ps(w3, x2, c23);
                        c33 = _mm512_fmadd_ps(w3, x3, c33);

                        k += 16;
                    }

                    let mut sums = [
                        hsum4_512_to_128_local(c00, c01, c02, c03),
                        hsum4_512_to_128_local(c10, c11, c12, c13),
                        hsum4_512_to_128_local(c20, c21, c22, c23),
                        hsum4_512_to_128_local(c30, c31, c32, c33),
                    ];

                    while k < k_end {
                        let wv = _mm_set_ps(
                            load_w_scalar(format, w3_p, k),
                            load_w_scalar(format, w2_p, k),
                            load_w_scalar(format, w1_p, k),
                            load_w_scalar(format, w0_p, k),
                        );
                        for ti in 0..4 {
                            let xv = _mm_set1_ps(*xs[ti].add(k));
                            sums[ti] = _mm_add_ps(sums[ti], _mm_mul_ps(xv, wv));
                        }
                        k += 1;
                    }

                    let b_xmm = match (first_k, bias) {
                        (true, Some(bp)) => _mm_loadu_ps(bp.add(gr)),
                        _ => _mm_setzero_ps(),
                    };
                    for (ti, &row_xmm) in sums.iter().enumerate() {
                        store_or_add_row4!(
                            out.add((gm + ti) * out_stride + gr),
                            row_xmm,
                            b_xmm,
                            first_k
                        );
                    }
                    r += 4;
                }
                while r < r_len {
                    let gr = r_start + r;
                    let wp = weights.add(gr * row_bytes);
                    let bv = if first_k {
                        bias.map_or(0.0, |bp| *bp.add(gr))
                    } else {
                        0.0
                    };
                    for (ti, &xp) in xs.iter().enumerate() {
                        let dst = out.add((gm + ti) * out_stride + gr);
                        let val = dense_single_slice_avx512(format, wp, xp, k0, k_end);
                        if first_k {
                            *dst = val + bv;
                        } else {
                            *dst += val;
                        }
                    }
                    r += 1;
                }
                m += 4;
            }

            if m + 2 <= m_len {
                let gm = m_start + m;
                let xs = [x_flat.add(gm * cols), x_flat.add((gm + 1) * cols)];
                let mut r = 0usize;
                while r + 4 <= r_len {
                    let gr = r_start + r;
                    let w0_p = weights.add(gr * row_bytes);
                    let w1_p = w0_p.add(row_bytes);
                    let w2_p = w1_p.add(row_bytes);
                    let w3_p = w2_p.add(row_bytes);

                    let mut c00 = _mm512_setzero_ps();
                    let mut c01 = _mm512_setzero_ps();
                    let mut c02 = _mm512_setzero_ps();
                    let mut c03 = _mm512_setzero_ps();
                    let mut c10 = _mm512_setzero_ps();
                    let mut c11 = _mm512_setzero_ps();
                    let mut c12 = _mm512_setzero_ps();
                    let mut c13 = _mm512_setzero_ps();

                    let mut k = k0;
                    while k + 16 <= k_end {
                        let x0 = _mm512_loadu_ps(xs[0].add(k));
                        let x1 = _mm512_loadu_ps(xs[1].add(k));
                        let w0 = load_w16(format, w0_p, k);
                        let w1 = load_w16(format, w1_p, k);
                        let w2 = load_w16(format, w2_p, k);
                        let w3 = load_w16(format, w3_p, k);
                        c00 = _mm512_fmadd_ps(w0, x0, c00);
                        c10 = _mm512_fmadd_ps(w0, x1, c10);
                        c01 = _mm512_fmadd_ps(w1, x0, c01);
                        c11 = _mm512_fmadd_ps(w1, x1, c11);
                        c02 = _mm512_fmadd_ps(w2, x0, c02);
                        c12 = _mm512_fmadd_ps(w2, x1, c12);
                        c03 = _mm512_fmadd_ps(w3, x0, c03);
                        c13 = _mm512_fmadd_ps(w3, x1, c13);
                        k += 16;
                    }

                    let mut sums = [
                        hsum4_512_to_128_local(c00, c01, c02, c03),
                        hsum4_512_to_128_local(c10, c11, c12, c13),
                    ];

                    while k < k_end {
                        let wv = _mm_set_ps(
                            load_w_scalar(format, w3_p, k),
                            load_w_scalar(format, w2_p, k),
                            load_w_scalar(format, w1_p, k),
                            load_w_scalar(format, w0_p, k),
                        );
                        for ti in 0..2 {
                            let xv = _mm_set1_ps(*xs[ti].add(k));
                            sums[ti] = _mm_add_ps(sums[ti], _mm_mul_ps(xv, wv));
                        }
                        k += 1;
                    }

                    let b_xmm = match (first_k, bias) {
                        (true, Some(bp)) => _mm_loadu_ps(bp.add(gr)),
                        _ => _mm_setzero_ps(),
                    };
                    for (ti, &row_xmm) in sums.iter().enumerate() {
                        store_or_add_row4!(
                            out.add((gm + ti) * out_stride + gr),
                            row_xmm,
                            b_xmm,
                            first_k
                        );
                    }
                    r += 4;
                }
                while r < r_len {
                    let gr = r_start + r;
                    let wp = weights.add(gr * row_bytes);
                    let bv = if first_k {
                        bias.map_or(0.0, |bp| *bp.add(gr))
                    } else {
                        0.0
                    };
                    for (ti, &xp) in xs.iter().enumerate() {
                        let dst = out.add((gm + ti) * out_stride + gr);
                        let val = dense_single_slice_avx512(format, wp, xp, k0, k_end);
                        if first_k {
                            *dst = val + bv;
                        } else {
                            *dst += val;
                        }
                    }
                    r += 1;
                }
                m += 2;
            }

            if m < m_len {
                let gm = m_start + m;
                let xp = x_flat.add(gm * cols);
                let mut r = 0usize;
                while r + 4 <= r_len {
                    let gr = r_start + r;
                    let w0_p = weights.add(gr * row_bytes);
                    let w1_p = w0_p.add(row_bytes);
                    let w2_p = w1_p.add(row_bytes);
                    let w3_p = w2_p.add(row_bytes);

                    let mut c0a = _mm512_setzero_ps();
                    let mut c1a = _mm512_setzero_ps();
                    let mut c2a = _mm512_setzero_ps();
                    let mut c3a = _mm512_setzero_ps();
                    let mut c0b = _mm512_setzero_ps();
                    let mut c1b = _mm512_setzero_ps();
                    let mut c2b = _mm512_setzero_ps();
                    let mut c3b = _mm512_setzero_ps();

                    let mut k = k0;
                    while k + 32 <= k_end {
                        let xa = _mm512_loadu_ps(xp.add(k));
                        let xb = _mm512_loadu_ps(xp.add(k + 16));
                        c0a = _mm512_fmadd_ps(load_w16(format, w0_p, k), xa, c0a);
                        c1a = _mm512_fmadd_ps(load_w16(format, w1_p, k), xa, c1a);
                        c2a = _mm512_fmadd_ps(load_w16(format, w2_p, k), xa, c2a);
                        c3a = _mm512_fmadd_ps(load_w16(format, w3_p, k), xa, c3a);
                        c0b = _mm512_fmadd_ps(load_w16(format, w0_p, k + 16), xb, c0b);
                        c1b = _mm512_fmadd_ps(load_w16(format, w1_p, k + 16), xb, c1b);
                        c2b = _mm512_fmadd_ps(load_w16(format, w2_p, k + 16), xb, c2b);
                        c3b = _mm512_fmadd_ps(load_w16(format, w3_p, k + 16), xb, c3b);
                        k += 32;
                    }
                    if k + 16 <= k_end {
                        let xa = _mm512_loadu_ps(xp.add(k));
                        c0a = _mm512_fmadd_ps(load_w16(format, w0_p, k), xa, c0a);
                        c1a = _mm512_fmadd_ps(load_w16(format, w1_p, k), xa, c1a);
                        c2a = _mm512_fmadd_ps(load_w16(format, w2_p, k), xa, c2a);
                        c3a = _mm512_fmadd_ps(load_w16(format, w3_p, k), xa, c3a);
                        k += 16;
                    }

                    let mut sum_xmm = hsum4_512_to_128_local(
                        _mm512_add_ps(c0a, c0b),
                        _mm512_add_ps(c1a, c1b),
                        _mm512_add_ps(c2a, c2b),
                        _mm512_add_ps(c3a, c3b),
                    );
                    while k < k_end {
                        let wv = _mm_set_ps(
                            load_w_scalar(format, w3_p, k),
                            load_w_scalar(format, w2_p, k),
                            load_w_scalar(format, w1_p, k),
                            load_w_scalar(format, w0_p, k),
                        );
                        let xv = _mm_set1_ps(*xp.add(k));
                        sum_xmm = _mm_add_ps(sum_xmm, _mm_mul_ps(xv, wv));
                        k += 1;
                    }

                    let b_xmm = match (first_k, bias) {
                        (true, Some(bp)) => _mm_loadu_ps(bp.add(gr)),
                        _ => _mm_setzero_ps(),
                    };
                    store_or_add_row4!(out.add(gm * out_stride + gr), sum_xmm, b_xmm, first_k);
                    r += 4;
                }
                while r < r_len {
                    let gr = r_start + r;
                    let wp = weights.add(gr * row_bytes);
                    let bv = if first_k {
                        bias.map_or(0.0, |bp| *bp.add(gr))
                    } else {
                        0.0
                    };
                    let dst = out.add(gm * out_stride + gr);
                    let val = dense_single_slice_avx512(format, wp, xp, k0, k_end);
                    if first_k {
                        *dst = val + bv;
                    } else {
                        *dst += val;
                    }
                    r += 1;
                }
            }

            k0 = k_end;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile_bf16_or_f32_avx2(
    is_bf16: bool,
    weights: *const u8,
    row_bytes: usize,
    x_flat: *const f32,
    cols: usize,
    out: *mut f32,
    out_stride: usize,
    bias: Option<*const f32>,
    m_start: usize,
    m_len: usize,
    r_start: usize,
    r_len: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn load_w8(is_bf16: bool, wp: *const u8, k: usize) -> __m256 {
            use std::arch::x86_64::*;
            unsafe {
                if is_bf16 {
                    _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(wp.add(k * 2) as *const __m128i)),
                        16,
                    ))
                } else {
                    _mm256_loadu_ps(wp.add(k * 4) as *const f32)
                }
            }
        }

        #[inline]
        unsafe fn load_ws(is_bf16: bool, wp: *const u8, k: usize) -> f32 {
            unsafe {
                if is_bf16 {
                    bf16_to_f32(u16::from_le_bytes([*wp.add(k * 2), *wp.add(k * 2 + 1)]))
                } else {
                    f32::from_le_bytes(*(wp.add(k * 4) as *const [u8; 4]))
                }
            }
        }

        let v_zero = _mm256_setzero_ps();
        let mut m = 0usize;
        while m + 4 <= m_len {
            let gm = m_start + m;
            let xs = [
                x_flat.add(gm * cols),
                x_flat.add((gm + 1) * cols),
                x_flat.add((gm + 2) * cols),
                x_flat.add((gm + 3) * cols),
            ];
            let mut r = 0usize;
            while r + 3 <= r_len {
                let gr = r_start + r;
                let w0_p = weights.add(gr * row_bytes);
                let w1_p = w0_p.add(row_bytes);
                let w2_p = w1_p.add(row_bytes);

                let mut c00 = _mm256_setzero_ps();
                let mut c01 = _mm256_setzero_ps();
                let mut c02 = _mm256_setzero_ps();
                let mut c10 = _mm256_setzero_ps();
                let mut c11 = _mm256_setzero_ps();
                let mut c12 = _mm256_setzero_ps();
                let mut c20 = _mm256_setzero_ps();
                let mut c21 = _mm256_setzero_ps();
                let mut c22 = _mm256_setzero_ps();
                let mut c30 = _mm256_setzero_ps();
                let mut c31 = _mm256_setzero_ps();
                let mut c32 = _mm256_setzero_ps();

                let mut k = 0usize;
                while k + 8 <= cols {
                    let w0 = load_w8(is_bf16, w0_p, k);
                    let w1 = load_w8(is_bf16, w1_p, k);
                    let w2 = load_w8(is_bf16, w2_p, k);

                    let x0 = _mm256_loadu_ps(xs[0].add(k));
                    c00 = _mm256_fmadd_ps(w0, x0, c00);
                    c01 = _mm256_fmadd_ps(w1, x0, c01);
                    c02 = _mm256_fmadd_ps(w2, x0, c02);

                    let x1 = _mm256_loadu_ps(xs[1].add(k));
                    c10 = _mm256_fmadd_ps(w0, x1, c10);
                    c11 = _mm256_fmadd_ps(w1, x1, c11);
                    c12 = _mm256_fmadd_ps(w2, x1, c12);

                    let x2 = _mm256_loadu_ps(xs[2].add(k));
                    c20 = _mm256_fmadd_ps(w0, x2, c20);
                    c21 = _mm256_fmadd_ps(w1, x2, c21);
                    c22 = _mm256_fmadd_ps(w2, x2, c22);

                    let x3 = _mm256_loadu_ps(xs[3].add(k));
                    c30 = _mm256_fmadd_ps(w0, x3, c30);
                    c31 = _mm256_fmadd_ps(w1, x3, c31);
                    c32 = _mm256_fmadd_ps(w2, x3, c32);

                    k += 8;
                }

                let mut sums = [
                    hsum4_256_ps_local(c00, c01, c02, v_zero),
                    hsum4_256_ps_local(c10, c11, c12, v_zero),
                    hsum4_256_ps_local(c20, c21, c22, v_zero),
                    hsum4_256_ps_local(c30, c31, c32, v_zero),
                ];

                while k < cols {
                    let wf0 = load_ws(is_bf16, w0_p, k);
                    let wf1 = load_ws(is_bf16, w1_p, k);
                    let wf2 = load_ws(is_bf16, w2_p, k);
                    for ti in 0..4 {
                        let xv = *xs[ti].add(k);
                        sums[ti][0] += xv * wf0;
                        sums[ti][1] += xv * wf1;
                        sums[ti][2] += xv * wf2;
                    }
                    k += 1;
                }

                let b_vec = match bias {
                    Some(bp) => [*bp.add(gr), *bp.add(gr + 1), *bp.add(gr + 2)],
                    None => [0.0; 3],
                };
                for (ti, row_sum) in sums.iter().enumerate() {
                    let dst = out.add((gm + ti) * out_stride + gr);
                    *dst = row_sum[0] + b_vec[0];
                    *dst.add(1) = row_sum[1] + b_vec[1];
                    *dst.add(2) = row_sum[2] + b_vec[2];
                }
                r += 3;
            }
            while r < r_len {
                let gr = r_start + r;
                let wp = weights.add(gr * row_bytes);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut k = 0usize;
                while k + 8 <= cols {
                    let w = load_w8(is_bf16, wp, k);
                    acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[0].add(k)), acc0);
                    acc1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[1].add(k)), acc1);
                    acc2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[2].add(k)), acc2);
                    acc3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[3].add(k)), acc3);
                    k += 8;
                }
                let mut d = hsum4_256_ps_local(acc0, acc1, acc2, acc3);
                while k < cols {
                    let w = load_ws(is_bf16, wp, k);
                    for ti in 0..4 {
                        d[ti] += w * *xs[ti].add(k);
                    }
                    k += 1;
                }
                let bv = bias.map_or(0.0, |bp| *bp.add(gr));
                for (ti, &val) in d.iter().enumerate() {
                    *out.add((gm + ti) * out_stride + gr) = val + bv;
                }
                r += 1;
            }
            m += 4;
        }
        while m < m_len {
            let gm = m_start + m;
            let x_sl = std::slice::from_raw_parts(x_flat.add(gm * cols), cols);
            let mut r = 0usize;
            while r + 4 <= r_len {
                let gr = r_start + r;
                let w0_p = weights.add(gr * row_bytes);
                let w1_p = w0_p.add(row_bytes);
                let w2_p = w1_p.add(row_bytes);
                let w3_p = w2_p.add(row_bytes);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut k = 0usize;
                let xp = x_sl.as_ptr();
                while k + 8 <= cols {
                    let xv = _mm256_loadu_ps(xp.add(k));
                    acc0 = _mm256_fmadd_ps(load_w8(is_bf16, w0_p, k), xv, acc0);
                    acc1 = _mm256_fmadd_ps(load_w8(is_bf16, w1_p, k), xv, acc1);
                    acc2 = _mm256_fmadd_ps(load_w8(is_bf16, w2_p, k), xv, acc2);
                    acc3 = _mm256_fmadd_ps(load_w8(is_bf16, w3_p, k), xv, acc3);
                    k += 8;
                }
                let mut d = hsum4_256_ps_local(acc0, acc1, acc2, acc3);
                while k < cols {
                    let xv = *xp.add(k);
                    d[0] += load_ws(is_bf16, w0_p, k) * xv;
                    d[1] += load_ws(is_bf16, w1_p, k) * xv;
                    d[2] += load_ws(is_bf16, w2_p, k) * xv;
                    d[3] += load_ws(is_bf16, w3_p, k) * xv;
                    k += 1;
                }
                let dst = out.add(gm * out_stride + gr);
                for (ri, &val) in d.iter().enumerate() {
                    let bv = bias.map_or(0.0, |bp| *bp.add(gr + ri));
                    *dst.add(ri) = val + bv;
                }
                r += 4;
            }
            while r < r_len {
                let gr = r_start + r;
                let row_sl = std::slice::from_raw_parts(weights.add(gr * row_bytes), row_bytes);
                let bv = bias.map_or(0.0, |bp| *bp.add(gr));
                let val = if is_bf16 {
                    bf16_dot_avx2(row_sl, x_sl).unwrap_or_else(|| bf16_dot_scalar(row_sl, x_sl))
                } else {
                    f32_bytes_dot_avx2(row_sl, x_sl)
                };
                *out.add(gm * out_stride + gr) = val + bv;
                r += 1;
            }
            m += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile_f16_avx2(
    weights: *const u8,
    row_bytes: usize,
    x_flat: *const f32,
    cols: usize,
    out: *mut f32,
    out_stride: usize,
    bias: Option<*const f32>,
    m_start: usize,
    m_len: usize,
    r_start: usize,
    r_len: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let v_zero = _mm256_setzero_ps();
        let mut m = 0usize;
        while m + 4 <= m_len {
            let gm = m_start + m;
            let xs = [
                x_flat.add(gm * cols),
                x_flat.add((gm + 1) * cols),
                x_flat.add((gm + 2) * cols),
                x_flat.add((gm + 3) * cols),
            ];
            let mut r = 0usize;
            while r + 3 <= r_len {
                let gr = r_start + r;
                let w0_p = weights.add(gr * row_bytes);
                let w1_p = w0_p.add(row_bytes);
                let w2_p = w1_p.add(row_bytes);

                let mut c00 = _mm256_setzero_ps();
                let mut c01 = _mm256_setzero_ps();
                let mut c02 = _mm256_setzero_ps();
                let mut c10 = _mm256_setzero_ps();
                let mut c11 = _mm256_setzero_ps();
                let mut c12 = _mm256_setzero_ps();
                let mut c20 = _mm256_setzero_ps();
                let mut c21 = _mm256_setzero_ps();
                let mut c22 = _mm256_setzero_ps();
                let mut c30 = _mm256_setzero_ps();
                let mut c31 = _mm256_setzero_ps();
                let mut c32 = _mm256_setzero_ps();

                let mut k = 0usize;
                while k + 8 <= cols {
                    let bo = k * 2;
                    let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w0_p.add(bo) as *const __m128i));
                    let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w1_p.add(bo) as *const __m128i));
                    let w2 = _mm256_cvtph_ps(_mm_loadu_si128(w2_p.add(bo) as *const __m128i));

                    let x0 = _mm256_loadu_ps(xs[0].add(k));
                    c00 = _mm256_fmadd_ps(w0, x0, c00);
                    c01 = _mm256_fmadd_ps(w1, x0, c01);
                    c02 = _mm256_fmadd_ps(w2, x0, c02);

                    let x1 = _mm256_loadu_ps(xs[1].add(k));
                    c10 = _mm256_fmadd_ps(w0, x1, c10);
                    c11 = _mm256_fmadd_ps(w1, x1, c11);
                    c12 = _mm256_fmadd_ps(w2, x1, c12);

                    let x2 = _mm256_loadu_ps(xs[2].add(k));
                    c20 = _mm256_fmadd_ps(w0, x2, c20);
                    c21 = _mm256_fmadd_ps(w1, x2, c21);
                    c22 = _mm256_fmadd_ps(w2, x2, c22);

                    let x3 = _mm256_loadu_ps(xs[3].add(k));
                    c30 = _mm256_fmadd_ps(w0, x3, c30);
                    c31 = _mm256_fmadd_ps(w1, x3, c31);
                    c32 = _mm256_fmadd_ps(w2, x3, c32);

                    k += 8;
                }

                let mut sums = [
                    hsum4_256_ps_local(c00, c01, c02, v_zero),
                    hsum4_256_ps_local(c10, c11, c12, v_zero),
                    hsum4_256_ps_local(c20, c21, c22, v_zero),
                    hsum4_256_ps_local(c30, c31, c32, v_zero),
                ];

                while k < cols {
                    let bo = k * 2;
                    let wf0 = f16_to_f32(u16::from_le_bytes([*w0_p.add(bo), *w0_p.add(bo + 1)]));
                    let wf1 = f16_to_f32(u16::from_le_bytes([*w1_p.add(bo), *w1_p.add(bo + 1)]));
                    let wf2 = f16_to_f32(u16::from_le_bytes([*w2_p.add(bo), *w2_p.add(bo + 1)]));
                    for ti in 0..4 {
                        let xv = *xs[ti].add(k);
                        sums[ti][0] += xv * wf0;
                        sums[ti][1] += xv * wf1;
                        sums[ti][2] += xv * wf2;
                    }
                    k += 1;
                }

                let b_vec = match bias {
                    Some(bp) => [*bp.add(gr), *bp.add(gr + 1), *bp.add(gr + 2)],
                    None => [0.0; 3],
                };
                for (ti, row_sum) in sums.iter().enumerate() {
                    let dst = out.add((gm + ti) * out_stride + gr);
                    *dst = row_sum[0] + b_vec[0];
                    *dst.add(1) = row_sum[1] + b_vec[1];
                    *dst.add(2) = row_sum[2] + b_vec[2];
                }
                r += 3;
            }
            while r < r_len {
                let gr = r_start + r;
                let wp = weights.add(gr * row_bytes);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut k = 0usize;
                while k + 8 <= cols {
                    let w = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(k * 2) as *const __m128i));
                    acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[0].add(k)), acc0);
                    acc1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[1].add(k)), acc1);
                    acc2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[2].add(k)), acc2);
                    acc3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[3].add(k)), acc3);
                    k += 8;
                }
                let mut d = hsum4_256_ps_local(acc0, acc1, acc2, acc3);
                while k < cols {
                    let w = f16_to_f32(u16::from_le_bytes([*wp.add(k * 2), *wp.add(k * 2 + 1)]));
                    for ti in 0..4 {
                        d[ti] += w * *xs[ti].add(k);
                    }
                    k += 1;
                }
                let bv = bias.map_or(0.0, |bp| *bp.add(gr));
                for (ti, &val) in d.iter().enumerate() {
                    *out.add((gm + ti) * out_stride + gr) = val + bv;
                }
                r += 1;
            }
            m += 4;
        }
        while m < m_len {
            let gm = m_start + m;
            let x_sl = std::slice::from_raw_parts(x_flat.add(gm * cols), cols);
            let mut r = 0usize;
            while r + 4 <= r_len {
                let gr = r_start + r;
                let w0_p = weights.add(gr * row_bytes);
                let w1_p = w0_p.add(row_bytes);
                let w2_p = w1_p.add(row_bytes);
                let w3_p = w2_p.add(row_bytes);
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut k = 0usize;
                let xp = x_sl.as_ptr();
                while k + 8 <= cols {
                    let xv = _mm256_loadu_ps(xp.add(k));
                    let bo = k * 2;
                    acc0 = _mm256_fmadd_ps(
                        _mm256_cvtph_ps(_mm_loadu_si128(w0_p.add(bo) as *const __m128i)),
                        xv,
                        acc0,
                    );
                    acc1 = _mm256_fmadd_ps(
                        _mm256_cvtph_ps(_mm_loadu_si128(w1_p.add(bo) as *const __m128i)),
                        xv,
                        acc1,
                    );
                    acc2 = _mm256_fmadd_ps(
                        _mm256_cvtph_ps(_mm_loadu_si128(w2_p.add(bo) as *const __m128i)),
                        xv,
                        acc2,
                    );
                    acc3 = _mm256_fmadd_ps(
                        _mm256_cvtph_ps(_mm_loadu_si128(w3_p.add(bo) as *const __m128i)),
                        xv,
                        acc3,
                    );
                    k += 8;
                }
                let mut d = hsum4_256_ps_local(acc0, acc1, acc2, acc3);
                while k < cols {
                    let xv = *xp.add(k);
                    let bo = k * 2;
                    d[0] += f16_to_f32(u16::from_le_bytes([*w0_p.add(bo), *w0_p.add(bo + 1)])) * xv;
                    d[1] += f16_to_f32(u16::from_le_bytes([*w1_p.add(bo), *w1_p.add(bo + 1)])) * xv;
                    d[2] += f16_to_f32(u16::from_le_bytes([*w2_p.add(bo), *w2_p.add(bo + 1)])) * xv;
                    d[3] += f16_to_f32(u16::from_le_bytes([*w3_p.add(bo), *w3_p.add(bo + 1)])) * xv;
                    k += 1;
                }
                let dst = out.add(gm * out_stride + gr);
                for (ri, &val) in d.iter().enumerate() {
                    let bv = bias.map_or(0.0, |bp| *bp.add(gr + ri));
                    *dst.add(ri) = val + bv;
                }
                r += 4;
            }
            while r < r_len {
                let gr = r_start + r;
                let row_sl = std::slice::from_raw_parts(weights.add(gr * row_bytes), row_bytes);
                let bv = bias.map_or(0.0, |bp| *bp.add(gr));
                let val =
                    f16_dot_avx2(row_sl, x_sl).unwrap_or_else(|| f16_dot_scalar(row_sl, x_sl));
                *out.add(gm * out_stride + gr) = val + bv;
                r += 1;
            }
            m += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile_quant_or_fallback(
    format: CpuWeightFormat,
    weights: *const u8,
    row_bytes: usize,
    x_flat: *const f32,
    cols: usize,
    out: *mut f32,
    out_stride: usize,
    bias: Option<*const f32>,
    m_start: usize,
    m_len: usize,
    r_start: usize,
    r_len: usize,
) {
    unsafe {
        let expert_fmt = match format {
            CpuWeightFormat::MxFp4 => Some(crate::kernels::CpuExpertFormat::MxFp4),
            CpuWeightFormat::Q8_0 => Some(crate::kernels::CpuExpertFormat::Q8_0),
            CpuWeightFormat::Q4K => Some(crate::kernels::CpuExpertFormat::Q4K),
            CpuWeightFormat::Q5K => Some(crate::kernels::CpuExpertFormat::Q5K),
            CpuWeightFormat::Q6K => Some(crate::kernels::CpuExpertFormat::Q6K),
            CpuWeightFormat::Bf16 => Some(crate::kernels::CpuExpertFormat::Bf16),
            CpuWeightFormat::F16 => Some(crate::kernels::CpuExpertFormat::F16),
            CpuWeightFormat::F32 | CpuWeightFormat::Iq4Nl => None,
        };
        if let Some(ef) = expert_fmt {
            crate::kernels::quant_matmul_rows_fast(
                ef,
                weights.add(r_start * row_bytes),
                row_bytes,
                x_flat.add(m_start * cols),
                cols,
                out.add(m_start * out_stride + r_start),
                out_stride,
                m_len,
                r_len,
                1.0,
            );
            if let Some(bp) = bias {
                for m in 0..m_len {
                    let dst = out.add((m_start + m) * out_stride + r_start);
                    for r in 0..r_len {
                        *dst.add(r) += *bp.add(r_start + r);
                    }
                }
            }
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if format == CpuWeightFormat::Iq4Nl && has_avx2_fma() {
            let mut m = 0usize;
            while m < m_len {
                let rem = (m_len - m).min(4);
                let gm = m_start + m;
                if rem >= 2 {
                    let xs = [
                        x_flat.add(gm * cols),
                        x_flat.add((gm + 1) * cols),
                        x_flat.add((gm + 2usize.min(rem - 1)) * cols),
                        x_flat.add((gm + 3usize.min(rem - 1)) * cols),
                    ];
                    for r in 0..r_len {
                        let gr = r_start + r;
                        let dv = iq4_nl_dot_batch4_avx2(weights.add(gr * row_bytes), row_bytes, xs);
                        let bv = bias.map_or(0.0, |bp| *bp.add(gr));
                        for (ti, &val) in dv.iter().enumerate().take(rem) {
                            *out.add((gm + ti) * out_stride + gr) = val + bv;
                        }
                    }
                } else {
                    let x_sl = std::slice::from_raw_parts(x_flat.add(gm * cols), cols);
                    for r in 0..r_len {
                        let gr = r_start + r;
                        let row_sl =
                            std::slice::from_raw_parts(weights.add(gr * row_bytes), row_bytes);
                        let bv = bias.map_or(0.0, |bp| *bp.add(gr));
                        *out.add(gm * out_stride + gr) = iq4_nl_dot_avx2(row_sl, x_sl) + bv;
                    }
                }
                m += rem;
            }
            return;
        }

        for r in 0..r_len {
            let gr = r_start + r;
            let row_sl = std::slice::from_raw_parts(weights.add(gr * row_bytes), row_bytes);
            let bv = bias.map_or(0.0, |bp| *bp.add(gr));
            for m in 0..m_len {
                let gm = m_start + m;
                let x_sl = std::slice::from_raw_parts(x_flat.add(gm * cols), cols);
                *out.add(gm * out_stride + gr) = format.dot_row_f32(row_sl, x_sl) + bv;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_gemm_tile(
    format: CpuWeightFormat,
    weights: *const u8,
    row_bytes: usize,
    x_flat: *const f32,
    x_bf16_opt: Option<*const u16>,
    cols: usize,
    out: *mut f32,
    out_stride: usize,
    bias: Option<*const f32>,
    m_start: usize,
    m_len: usize,
    r_start: usize,
    r_len: usize,
) {
    unsafe {
        #[cfg(target_arch = "x86_64")]
        {
            if format == CpuWeightFormat::Bf16
                && let Some(xb) = x_bf16_opt
                && has_avx512_bf16()
            {
                gemm_tile_bf16_dpbf16_avx512(
                    weights, row_bytes, xb, cols, out, out_stride, bias, m_start, m_len, r_start,
                    r_len,
                );
                return;
            }
            if matches!(
                format,
                CpuWeightFormat::Bf16 | CpuWeightFormat::F16 | CpuWeightFormat::F32
            ) && has_avx512_full()
            {
                gemm_tile_dense_avx512(
                    format, weights, row_bytes, x_flat, cols, out, out_stride, bias, m_start,
                    m_len, r_start, r_len,
                );
                return;
            }
            if format == CpuWeightFormat::Bf16 && has_avx2_fma() {
                gemm_tile_bf16_or_f32_avx2(
                    true, weights, row_bytes, x_flat, cols, out, out_stride, bias, m_start, m_len,
                    r_start, r_len,
                );
                return;
            }
            if format == CpuWeightFormat::F32 && has_avx2_fma() {
                gemm_tile_bf16_or_f32_avx2(
                    false, weights, row_bytes, x_flat, cols, out, out_stride, bias, m_start, m_len,
                    r_start, r_len,
                );
                return;
            }
            if format == CpuWeightFormat::F16 && has_avx2_f16c() {
                gemm_tile_f16_avx2(
                    weights, row_bytes, x_flat, cols, out, out_stride, bias, m_start, m_len,
                    r_start, r_len,
                );
                return;
            }
        }
        let _ = x_bf16_opt;
        gemm_tile_quant_or_fallback(
            format, weights, row_bytes, x_flat, cols, out, out_stride, bias, m_start, m_len,
            r_start, r_len,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_gemm_batch_f32(
    pool: &CpuComputePool,
    format: CpuWeightFormat,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x_flat: &[f32],
    num_tokens: usize,
    out_flat: &mut [f32],
    bias: Option<&[f32]>,
) {
    cpu_gemm_batch_f32_with_scratch(
        pool, format, weights, rows, cols, x_flat, num_tokens, out_flat, bias, None,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_gemm_batch_f32_with_scratch(
    pool: &CpuComputePool,
    format: CpuWeightFormat,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x_flat: &[f32],
    num_tokens: usize,
    out_flat: &mut [f32],
    bias: Option<&[f32]>,
    scratch: Option<&mut CpuGemmScratch>,
) {
    if rows == 0 || cols == 0 || num_tokens == 0 {
        return;
    }
    let row_bytes = format
        .checked_row_bytes(cols)
        .expect("CpuWeightFormat incompatible with cols");
    assert!(weights.len() >= rows * row_bytes);
    assert!(x_flat.len() >= num_tokens * cols);
    assert!(out_flat.len() >= num_tokens * rows);
    if let Some(b) = bias {
        assert!(b.len() >= rows);
    }

    let use_dpbf16 = format == CpuWeightFormat::Bf16 && num_tokens >= 2 && has_avx512_bf16();
    let mut local_bf16 = Vec::new();
    let x_bf16_slice: Option<&[u16]> = if use_dpbf16 {
        let needed = num_tokens * cols;
        let buf = match scratch {
            Some(sc) => {
                if sc.x_bf16.len() < needed {
                    sc.x_bf16.resize(needed, 0);
                }
                &mut sc.x_bf16[..needed]
            }
            None => {
                local_bf16.resize(needed, 0);
                &mut local_bf16[..]
            }
        };
        convert_x_to_bf16(pool, x_flat, num_tokens, cols, buf);
        Some(buf)
    } else {
        None
    };

    let total_ops = rows.saturating_mul(cols).saturating_mul(num_tokens);
    let threads = pool.num_threads();
    let is_dense = matches!(
        format,
        CpuWeightFormat::Bf16 | CpuWeightFormat::F16 | CpuWeightFormat::F32
    );
    let mc = if is_dense {
        48usize
    } else {
        ((98_304 / cols.max(1) / 12) * 12).clamp(12, 96)
    };

    if total_ops < GEMM_PARALLEL_MIN_OPS || threads <= 1 {
        let mut m0 = 0usize;
        while m0 < num_tokens {
            let ml = (num_tokens - m0).min(mc);
            unsafe {
                run_gemm_tile(
                    format,
                    weights.as_ptr(),
                    row_bytes,
                    x_flat.as_ptr(),
                    x_bf16_slice.map(|s| s.as_ptr()),
                    cols,
                    out_flat.as_mut_ptr(),
                    rows,
                    bias.map(|b| b.as_ptr()),
                    m0,
                    ml,
                    0,
                    rows,
                );
            }
            m0 += ml;
        }
        return;
    }

    let m_panels = num_tokens.div_ceil(mc);
    let target_n_tiles = (threads * 4).div_ceil(m_panels).max(1);
    let raw_nc = rows.div_ceil(target_n_tiles);
    let nc = if rows <= 12 {
        rows
    } else {
        raw_nc.div_ceil(12).saturating_mul(12).clamp(12, 60)
    };
    let n_tiles = rows.div_ceil(nc);
    let total_tiles = m_panels * n_tiles;

    #[derive(Clone, Copy)]
    struct GemmPtrs {
        w: *const u8,
        x: *const f32,
        xb: Option<*const u16>,
        out: *mut f32,
        bias: Option<*const f32>,
    }
    unsafe impl Send for GemmPtrs {}
    unsafe impl Sync for GemmPtrs {}

    let ptrs = GemmPtrs {
        w: weights.as_ptr(),
        x: x_flat.as_ptr(),
        xb: x_bf16_slice.map(|s| s.as_ptr()),
        out: out_flat.as_mut_ptr(),
        bias: bias.map(|b| b.as_ptr()),
    };

    pool.parallel_for(total_tiles, move |_, tile_idx| {
        let p = ptrs;
        let mp = tile_idx / n_tiles;
        let nt = tile_idx - mp * n_tiles;
        let m_start = mp * mc;
        let m_len = (num_tokens - m_start).min(mc);
        let r_start = nt * nc;
        let r_len = (rows - r_start).min(nc);
        unsafe {
            run_gemm_tile(
                format, p.w, row_bytes, p.x, p.xb, cols, p.out, rows, p.bias, m_start, m_len,
                r_start, r_len,
            );
        }
    });
}

#[inline]
pub fn f32_dot_simd(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            return unsafe { f32_dot_avx512(a.as_ptr(), b.as_ptr(), n) };
        }
        if has_avx2_fma() {
            return unsafe { f32_dot_avx2(a.as_ptr(), b.as_ptr(), n) };
        }
    }
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn f32_dot_avx512(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(a.add(i + 16)),
                _mm512_loadu_ps(b.add(i + 16)),
                acc1,
            );
            i += 32;
        }
        if i + 16 <= n {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)), acc0);
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        while i < n {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn f32_dot_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 8)),
                _mm256_loadu_ps(b.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 16)),
                _mm256_loadu_ps(b.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.add(i + 24)),
                _mm256_loadu_ps(b.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            i += 8;
        }
        let s01 = _mm256_add_ps(acc0, acc1);
        let s23 = _mm256_add_ps(acc2, acc3);
        let mut sum = hsum256_ps_local(_mm256_add_ps(s01, s23));
        while i < n {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[inline]
pub fn f32_axpy_simd(dst: &mut [f32], src: &[f32], alpha: f32) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            unsafe {
                f32_axpy_avx512(dst.as_mut_ptr(), src.as_ptr(), alpha, n);
            }
            return;
        }
        if has_avx2_fma() {
            unsafe {
                f32_axpy_avx2(dst.as_mut_ptr(), src.as_ptr(), alpha, n);
            }
            return;
        }
    }
    for i in 0..n {
        dst[i] += alpha * src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn f32_axpy_avx512(dst: *mut f32, src: *const f32, alpha: f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let va = _mm512_set1_ps(alpha);
        let mut i = 0usize;
        while i + 32 <= n {
            let d0 = _mm512_loadu_ps(dst.add(i));
            let d1 = _mm512_loadu_ps(dst.add(i + 16));
            _mm512_storeu_ps(
                dst.add(i),
                _mm512_fmadd_ps(va, _mm512_loadu_ps(src.add(i)), d0),
            );
            _mm512_storeu_ps(
                dst.add(i + 16),
                _mm512_fmadd_ps(va, _mm512_loadu_ps(src.add(i + 16)), d1),
            );
            i += 32;
        }
        if i + 16 <= n {
            let d0 = _mm512_loadu_ps(dst.add(i));
            _mm512_storeu_ps(
                dst.add(i),
                _mm512_fmadd_ps(va, _mm512_loadu_ps(src.add(i)), d0),
            );
            i += 16;
        }
        while i < n {
            *dst.add(i) += alpha * *src.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn f32_axpy_avx2(dst: *mut f32, src: *const f32, alpha: f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let va = _mm256_set1_ps(alpha);
        let mut i = 0usize;
        while i + 32 <= n {
            let d0 = _mm256_loadu_ps(dst.add(i));
            let d1 = _mm256_loadu_ps(dst.add(i + 8));
            let d2 = _mm256_loadu_ps(dst.add(i + 16));
            let d3 = _mm256_loadu_ps(dst.add(i + 24));
            _mm256_storeu_ps(
                dst.add(i),
                _mm256_fmadd_ps(va, _mm256_loadu_ps(src.add(i)), d0),
            );
            _mm256_storeu_ps(
                dst.add(i + 8),
                _mm256_fmadd_ps(va, _mm256_loadu_ps(src.add(i + 8)), d1),
            );
            _mm256_storeu_ps(
                dst.add(i + 16),
                _mm256_fmadd_ps(va, _mm256_loadu_ps(src.add(i + 16)), d2),
            );
            _mm256_storeu_ps(
                dst.add(i + 24),
                _mm256_fmadd_ps(va, _mm256_loadu_ps(src.add(i + 24)), d3),
            );
            i += 32;
        }
        while i + 8 <= n {
            let d0 = _mm256_loadu_ps(dst.add(i));
            _mm256_storeu_ps(
                dst.add(i),
                _mm256_fmadd_ps(va, _mm256_loadu_ps(src.add(i)), d0),
            );
            i += 8;
        }
        while i < n {
            *dst.add(i) += alpha * *src.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn f32_scale_add_avx512(dp: *mut f32, beta: f32, sp: *const f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let vb = _mm512_set1_ps(beta);
        let mut i = 0usize;
        while i + 16 <= n {
            let d = _mm512_loadu_ps(dp.add(i));
            let s = _mm512_loadu_ps(sp.add(i));
            _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(d, vb, s));
            i += 16;
        }
        while i < n {
            *dp.add(i) = *dp.add(i) * beta + *sp.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn f32_scale_add_avx2(dp: *mut f32, beta: f32, sp: *const f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let vb = _mm256_set1_ps(beta);
        let mut i = 0usize;
        while i + 8 <= n {
            let d = _mm256_loadu_ps(dp.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(d, vb, s));
            i += 8;
        }
        while i < n {
            *dp.add(i) = *dp.add(i) * beta + *sp.add(i);
            i += 1;
        }
    }
}

#[inline]
fn f32_scale_add_simd(dst: &mut [f32], beta: f32, src: &[f32]) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            unsafe {
                f32_scale_add_avx512(dst.as_mut_ptr(), beta, src.as_ptr(), n);
            }
            return;
        }
        if has_avx2_fma() {
            unsafe {
                f32_scale_add_avx2(dst.as_mut_ptr(), beta, src.as_ptr(), n);
            }
            return;
        }
    }
    for i in 0..n {
        dst[i] = dst[i] * beta + src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn f32_scale_avx512(dp: *mut f32, scale: f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        while i + 16 <= n {
            _mm512_storeu_ps(dp.add(i), _mm512_mul_ps(_mm512_loadu_ps(dp.add(i)), vs));
            i += 16;
        }
        while i < n {
            *dp.add(i) *= scale;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn f32_scale_avx2(dp: *mut f32, scale: f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let vs = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= n {
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i)), vs));
            i += 8;
        }
        while i < n {
            *dp.add(i) *= scale;
            i += 1;
        }
    }
}

#[inline]
fn f32_scale_simd(dst: &mut [f32], scale: f32) {
    let n = dst.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            unsafe {
                f32_scale_avx512(dst.as_mut_ptr(), scale, n);
            }
            return;
        }
        if has_avx2_fma() {
            unsafe {
                f32_scale_avx2(dst.as_mut_ptr(), scale, n);
            }
            return;
        }
    }
    for v in dst.iter_mut() {
        *v *= scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn rmsnorm_scale_row_avx512(
    xp: *const f32,
    wp: *const f32,
    inv: f32,
    op: *mut f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let v_inv = _mm512_set1_ps(inv);
        let mut i = 0usize;
        while i + 32 <= n {
            let xv0 = _mm512_mul_ps(_mm512_loadu_ps(xp.add(i)), v_inv);
            let xv1 = _mm512_mul_ps(_mm512_loadu_ps(xp.add(i + 16)), v_inv);
            _mm512_storeu_ps(op.add(i), _mm512_mul_ps(xv0, _mm512_loadu_ps(wp.add(i))));
            _mm512_storeu_ps(
                op.add(i + 16),
                _mm512_mul_ps(xv1, _mm512_loadu_ps(wp.add(i + 16))),
            );
            i += 32;
        }
        if i + 16 <= n {
            let xv = _mm512_mul_ps(_mm512_loadu_ps(xp.add(i)), v_inv);
            _mm512_storeu_ps(op.add(i), _mm512_mul_ps(xv, _mm512_loadu_ps(wp.add(i))));
            i += 16;
        }
        while i < n {
            *op.add(i) = (*xp.add(i) * inv) * *wp.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rmsnorm_scale_row_avx2(xp: *const f32, wp: *const f32, inv: f32, op: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let v_inv = _mm256_set1_ps(inv);
        let mut i = 0usize;
        while i + 16 <= n {
            let xv0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), v_inv);
            let xv1 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), v_inv);
            _mm256_storeu_ps(op.add(i), _mm256_mul_ps(xv0, _mm256_loadu_ps(wp.add(i))));
            _mm256_storeu_ps(
                op.add(i + 8),
                _mm256_mul_ps(xv1, _mm256_loadu_ps(wp.add(i + 8))),
            );
            i += 16;
        }
        if i + 8 <= n {
            let xv = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), v_inv);
            _mm256_storeu_ps(op.add(i), _mm256_mul_ps(xv, _mm256_loadu_ps(wp.add(i))));
            i += 8;
        }
        while i < n {
            *op.add(i) = (*xp.add(i) * inv) * *wp.add(i);
            i += 1;
        }
    }
}

#[inline]
pub fn rmsnorm_row_f32_simd(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    if n == 0 {
        return;
    }
    let sq = f32_dot_simd(&x[..n], &x[..n]);
    let inv = 1.0f32 / (sq / (n as f32) + eps).sqrt();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            unsafe {
                rmsnorm_scale_row_avx512(x.as_ptr(), w.as_ptr(), inv, out.as_mut_ptr(), n);
            }
            return;
        }
        if has_avx2_fma() {
            unsafe {
                rmsnorm_scale_row_avx2(x.as_ptr(), w.as_ptr(), inv, out.as_mut_ptr(), n);
            }
            return;
        }
    }
    for i in 0..n {
        out[i] = (x[i] * inv) * w[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn add_rmsnorm_row_avx512(
    hp: *mut f32,
    ap: *const f32,
    wp: *const f32,
    eps: f32,
    op: *mut f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            let h0 = _mm512_add_ps(_mm512_loadu_ps(hp.add(i)), _mm512_loadu_ps(ap.add(i)));
            let h1 = _mm512_add_ps(
                _mm512_loadu_ps(hp.add(i + 16)),
                _mm512_loadu_ps(ap.add(i + 16)),
            );
            _mm512_storeu_ps(hp.add(i), h0);
            _mm512_storeu_ps(hp.add(i + 16), h1);
            acc0 = _mm512_fmadd_ps(h0, h0, acc0);
            acc1 = _mm512_fmadd_ps(h1, h1, acc1);
            i += 32;
        }
        if i + 16 <= n {
            let h0 = _mm512_add_ps(_mm512_loadu_ps(hp.add(i)), _mm512_loadu_ps(ap.add(i)));
            _mm512_storeu_ps(hp.add(i), h0);
            acc0 = _mm512_fmadd_ps(h0, h0, acc0);
            i += 16;
        }
        let mut sq = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        while i < n {
            let hv = *hp.add(i) + *ap.add(i);
            *hp.add(i) = hv;
            sq += hv * hv;
            i += 1;
        }
        let inv = 1.0f32 / (sq / (n as f32) + eps).sqrt();
        rmsnorm_scale_row_avx512(hp, wp, inv, op, n);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn add_rmsnorm_row_avx2(
    hp: *mut f32,
    ap: *const f32,
    wp: *const f32,
    eps: f32,
    op: *mut f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            let h0 = _mm256_add_ps(_mm256_loadu_ps(hp.add(i)), _mm256_loadu_ps(ap.add(i)));
            let h1 = _mm256_add_ps(
                _mm256_loadu_ps(hp.add(i + 8)),
                _mm256_loadu_ps(ap.add(i + 8)),
            );
            let h2 = _mm256_add_ps(
                _mm256_loadu_ps(hp.add(i + 16)),
                _mm256_loadu_ps(ap.add(i + 16)),
            );
            let h3 = _mm256_add_ps(
                _mm256_loadu_ps(hp.add(i + 24)),
                _mm256_loadu_ps(ap.add(i + 24)),
            );
            _mm256_storeu_ps(hp.add(i), h0);
            _mm256_storeu_ps(hp.add(i + 8), h1);
            _mm256_storeu_ps(hp.add(i + 16), h2);
            _mm256_storeu_ps(hp.add(i + 24), h3);
            acc0 = _mm256_fmadd_ps(h0, h0, acc0);
            acc1 = _mm256_fmadd_ps(h1, h1, acc1);
            acc2 = _mm256_fmadd_ps(h2, h2, acc2);
            acc3 = _mm256_fmadd_ps(h3, h3, acc3);
            i += 32;
        }
        while i + 8 <= n {
            let h0 = _mm256_add_ps(_mm256_loadu_ps(hp.add(i)), _mm256_loadu_ps(ap.add(i)));
            _mm256_storeu_ps(hp.add(i), h0);
            acc0 = _mm256_fmadd_ps(h0, h0, acc0);
            i += 8;
        }
        let s01 = _mm256_add_ps(acc0, acc1);
        let s23 = _mm256_add_ps(acc2, acc3);
        let mut sq = hsum256_ps_local(_mm256_add_ps(s01, s23));
        while i < n {
            let hv = *hp.add(i) + *ap.add(i);
            *hp.add(i) = hv;
            sq += hv * hv;
            i += 1;
        }
        let inv = 1.0f32 / (sq / (n as f32) + eps).sqrt();
        rmsnorm_scale_row_avx2(hp, wp, inv, op, n);
    }
}

#[inline]
fn add_rmsnorm_row_f32_simd(
    h_row: &mut [f32],
    add_row: &[f32],
    w: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let n = h_row.len().min(add_row.len()).min(w.len()).min(out.len());
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            unsafe {
                add_rmsnorm_row_avx512(
                    h_row.as_mut_ptr(),
                    add_row.as_ptr(),
                    w.as_ptr(),
                    eps,
                    out.as_mut_ptr(),
                    n,
                );
            }
            return;
        }
        if has_avx2_fma() {
            unsafe {
                add_rmsnorm_row_avx2(
                    h_row.as_mut_ptr(),
                    add_row.as_ptr(),
                    w.as_ptr(),
                    eps,
                    out.as_mut_ptr(),
                    n,
                );
            }
            return;
        }
    }
    f32_axpy_simd(&mut h_row[..n], &add_row[..n], 1.0);
    rmsnorm_row_f32_simd(&h_row[..n], &w[..n], eps, &mut out[..n]);
}

pub fn cpu_rmsnorm_batch_f32(
    pool: &CpuComputePool,
    x_flat: &[f32],
    weight: &[f32],
    hidden_size: usize,
    num_tokens: usize,
    eps: f32,
    out_norm: &mut [f32],
) {
    if hidden_size == 0 || num_tokens == 0 {
        return;
    }
    let total = num_tokens * hidden_size;
    assert!(x_flat.len() >= total && out_norm.len() >= total && weight.len() >= hidden_size);
    if total < GEMM_PARALLEL_MIN_OPS || pool.num_threads() <= 1 || num_tokens < 4 {
        for t in 0..num_tokens {
            let s = t * hidden_size;
            rmsnorm_row_f32_simd(
                &x_flat[s..s + hidden_size],
                &weight[..hidden_size],
                eps,
                &mut out_norm[s..s + hidden_size],
            );
        }
        return;
    }
    let chunk_toks = num_tokens.div_ceil(pool.num_threads() * 2).max(1);
    pool.parallel_chunks_mut(
        &mut out_norm[..total],
        chunk_toks * hidden_size,
        |_, elem_off, sub| {
            let n_tok = sub.len() / hidden_size;
            for t in 0..n_tok {
                let src_off = elem_off + t * hidden_size;
                let dst_off = t * hidden_size;
                rmsnorm_row_f32_simd(
                    &x_flat[src_off..src_off + hidden_size],
                    &weight[..hidden_size],
                    eps,
                    &mut sub[dst_off..dst_off + hidden_size],
                );
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_add_rmsnorm_batch_f32(
    pool: &CpuComputePool,
    hidden_flat: &mut [f32],
    add_flat: &[f32],
    weight: &[f32],
    hidden_size: usize,
    num_tokens: usize,
    eps: f32,
    out_norm: &mut [f32],
) {
    if hidden_size == 0 || num_tokens == 0 {
        return;
    }
    let total = num_tokens * hidden_size;
    assert!(
        hidden_flat.len() >= total
            && add_flat.len() >= total
            && out_norm.len() >= total
            && weight.len() >= hidden_size
    );
    if total < GEMM_PARALLEL_MIN_OPS || pool.num_threads() <= 1 || num_tokens < 4 {
        for t in 0..num_tokens {
            let s = t * hidden_size;
            add_rmsnorm_row_f32_simd(
                &mut hidden_flat[s..s + hidden_size],
                &add_flat[s..s + hidden_size],
                &weight[..hidden_size],
                eps,
                &mut out_norm[s..s + hidden_size],
            );
        }
        return;
    }
    #[derive(Clone, Copy)]
    struct DualMutPtr(*mut f32, *mut f32);
    unsafe impl Send for DualMutPtr {}
    unsafe impl Sync for DualMutPtr {}

    let ptrs = DualMutPtr(hidden_flat.as_mut_ptr(), out_norm.as_mut_ptr());
    let chunk_toks = num_tokens.div_ceil(pool.num_threads() * 2).max(1);
    let n_chunks = num_tokens.div_ceil(chunk_toks);
    pool.parallel_for(n_chunks, move |_, ci| {
        let p = ptrs;
        let t_start = ci * chunk_toks;
        let t_len = (num_tokens - t_start).min(chunk_toks);
        for lt in 0..t_len {
            let off = (t_start + lt) * hidden_size;
            let (h_row, out_row) = unsafe {
                (
                    std::slice::from_raw_parts_mut(p.0.add(off), hidden_size),
                    std::slice::from_raw_parts_mut(p.1.add(off), hidden_size),
                )
            };
            add_rmsnorm_row_f32_simd(
                h_row,
                &add_flat[off..off + hidden_size],
                &weight[..hidden_size],
                eps,
                out_row,
            );
        }
    });
}

pub fn cpu_add_inplace_f32(pool: &CpuComputePool, dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    if n == 0 {
        return;
    }
    if n < GEMM_PARALLEL_MIN_OPS || pool.num_threads() <= 1 {
        f32_axpy_simd(&mut dst[..n], &src[..n], 1.0);
        return;
    }
    let chunk = (n.div_ceil(pool.num_threads() * 2)).div_ceil(64) * 64;
    pool.parallel_chunks_mut(&mut dst[..n], chunk.max(64), |_, off, sub| {
        f32_axpy_simd(sub, &src[off..off + sub.len()], 1.0);
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-88.376_26)),
        _mm256_set1_ps(88.376_26),
    );
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);
    let kf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x, log2e,
    ));
    let r = _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, x));
    let c6 = _mm256_set1_ps(1.388_888_9e-3);
    let c5 = _mm256_set1_ps(8.333_334e-3);
    let c4 = _mm256_set1_ps(4.166_666_8e-2);
    let c3 = _mm256_set1_ps(1.666_666_7e-1);
    let c2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let mut p = _mm256_fmadd_ps(c6, r, c5);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);
    let ki = _mm256_max_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(-127));
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(ki, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn exp_ps_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let x = _mm512_min_ps(
        _mm512_max_ps(x, _mm512_set1_ps(-88.376_26)),
        _mm512_set1_ps(88.376_26),
    );
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm512_set1_ps(0.693_145_75);
    let ln2_lo = _mm512_set1_ps(1.428_606_8e-6);
    let kf = _mm512_roundscale_ps::<0>(_mm512_mul_ps(x, log2e));
    let r = _mm512_fnmadd_ps(kf, ln2_lo, _mm512_fnmadd_ps(kf, ln2_hi, x));
    let c6 = _mm512_set1_ps(1.388_888_9e-3);
    let c5 = _mm512_set1_ps(8.333_334e-3);
    let c4 = _mm512_set1_ps(4.166_666_8e-2);
    let c3 = _mm512_set1_ps(1.666_666_7e-1);
    let c2 = _mm512_set1_ps(0.5);
    let one = _mm512_set1_ps(1.0);
    let mut p = _mm512_fmadd_ps(c6, r, c5);
    p = _mm512_fmadd_ps(p, r, c4);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, one);
    p = _mm512_fmadd_ps(p, r, one);
    let ki = _mm512_max_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(-127));
    let pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(ki, _mm512_set1_epi32(127)),
        23,
    ));
    _mm512_mul_ps(p, pow2k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn swiglu_row_avx512(gp: *const f32, up_p: *const f32, op: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let one = _mm512_set1_ps(1.0);
        let neg_zero = _mm512_set1_ps(-0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            let g = _mm512_loadu_ps(gp.add(i));
            let u = _mm512_loadu_ps(up_p.add(i));
            let neg_g = _mm512_castsi512_ps(_mm512_xor_epi32(
                _mm512_castps_si512(g),
                _mm512_castps_si512(neg_zero),
            ));
            let denom = _mm512_add_ps(one, exp_ps_avx512(neg_g));
            let y = _mm512_div_ps(_mm512_mul_ps(g, u), denom);
            _mm512_storeu_ps(op.add(i), y);
            i += 16;
        }
        while i < n {
            let g = *gp.add(i);
            *op.add(i) = (g / (1.0f32 + (-g).exp())) * *up_p.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn swiglu_row_avx2(gp: *const f32, up_p: *const f32, op: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let one = _mm256_set1_ps(1.0);
        let neg_zero = _mm256_set1_ps(-0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let g = _mm256_loadu_ps(gp.add(i));
            let u = _mm256_loadu_ps(up_p.add(i));
            let neg_g = _mm256_xor_ps(g, neg_zero);
            let denom = _mm256_add_ps(one, exp_ps_avx2(neg_g));
            let y = _mm256_div_ps(_mm256_mul_ps(g, u), denom);
            _mm256_storeu_ps(op.add(i), y);
            i += 8;
        }
        while i < n {
            let g = *gp.add(i);
            *op.add(i) = (g / (1.0f32 + (-g).exp())) * *up_p.add(i);
            i += 1;
        }
    }
}

#[inline]
fn swiglu_row_simd(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len().min(up.len()).min(out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            unsafe {
                swiglu_row_avx512(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n);
            }
            return;
        }
        if has_avx2_fma() {
            unsafe {
                swiglu_row_avx2(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n);
            }
            return;
        }
    }
    for i in 0..n {
        let g = gate[i];
        out[i] = (g / (1.0f32 + (-g).exp())) * up[i];
    }
}

pub fn cpu_swiglu_gate_up_f32(
    pool: &CpuComputePool,
    gate_up: &[f32],
    inter: usize,
    num_tokens: usize,
    out: &mut [f32],
) {
    if inter == 0 || num_tokens == 0 {
        return;
    }
    let gu_stride = 2 * inter;
    assert!(gate_up.len() >= num_tokens * gu_stride && out.len() >= num_tokens * inter);
    let total = num_tokens * inter;
    if total < GEMM_PARALLEL_MIN_OPS || pool.num_threads() <= 1 || num_tokens < 2 {
        for t in 0..num_tokens {
            let gu = &gate_up[t * gu_stride..(t + 1) * gu_stride];
            swiglu_row_simd(
                &gu[..inter],
                &gu[inter..],
                &mut out[t * inter..(t + 1) * inter],
            );
        }
        return;
    }
    let chunk_toks = num_tokens.div_ceil(pool.num_threads() * 2).max(1);
    pool.parallel_chunks_mut(&mut out[..total], chunk_toks * inter, |_, elem_off, sub| {
        let tok_start = elem_off / inter;
        let n_tok = sub.len() / inter;
        for t in 0..n_tok {
            let gt = tok_start + t;
            let gu = &gate_up[gt * gu_stride..(gt + 1) * gu_stride];
            swiglu_row_simd(
                &gu[..inter],
                &gu[inter..],
                &mut sub[t * inter..(t + 1) * inter],
            );
        }
    });
}

pub fn cpu_swiglu_separate_f32(pool: &CpuComputePool, gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len().min(up.len()).min(out.len());
    if n == 0 {
        return;
    }
    if n < GEMM_PARALLEL_MIN_OPS || pool.num_threads() <= 1 {
        swiglu_row_simd(&gate[..n], &up[..n], &mut out[..n]);
        return;
    }
    let chunk = (n.div_ceil(pool.num_threads() * 2)).div_ceil(64) * 64;
    pool.parallel_chunks_mut(&mut out[..n], chunk.max(64), |_, off, sub| {
        let len = sub.len();
        swiglu_row_simd(&gate[off..off + len], &up[off..off + len], sub);
    });
}

pub fn precompute_rope_cos_sin_f32(
    inv_freq: &[f64],
    max_pos_inclusive: usize,
    cos_out: &mut Vec<f32>,
    sin_out: &mut Vec<f32>,
) {
    let half = inv_freq.len();
    let count = (max_pos_inclusive + 1) * half;
    cos_out.resize(count, 0.0);
    sin_out.resize(count, 0.0);
    for pos in 0..=max_pos_inclusive {
        let pf = pos as f64;
        let base = pos * half;
        for (i, &freq) in inv_freq.iter().enumerate() {
            let (s, c) = (pf * freq).sin_cos();
            cos_out[base + i] = c as f32;
            sin_out[base + i] = s as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512vl", enable = "fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn head_norm_and_rope_avx512(
    hp: *mut f32,
    nw_opt: Option<*const f32>,
    hd: usize,
    eps: f32,
    cp: *const f32,
    sp: *const f32,
    half: usize,
    interleaved: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        if let Some(nw) = nw_opt {
            let sq = f32_dot_avx512(hp, hp, hd);
            let inv = 1.0f32 / (sq / (hd as f32) + eps).sqrt();
            rmsnorm_scale_row_avx512(hp, nw, inv, hp, hd);
        }
        if interleaved {
            let dup_idx = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
            let mut i = 0usize;
            while i + 8 <= half {
                let c8 = _mm512_castps256_ps512(_mm256_loadu_ps(cp.add(i)));
                let s8 = _mm512_castps256_ps512(_mm256_loadu_ps(sp.add(i)));
                let cv = _mm512_permutexvar_ps(dup_idx, c8);
                let sv = _mm512_permutexvar_ps(dup_idx, s8);
                let x = _mm512_loadu_ps(hp.add(2 * i));
                let x_sw = _mm512_permute_ps::<0b10_11_00_01>(x);
                _mm512_storeu_ps(
                    hp.add(2 * i),
                    _mm512_fmaddsub_ps(x, cv, _mm512_mul_ps(x_sw, sv)),
                );
                i += 8;
            }
            while i < half {
                let c = *cp.add(i);
                let s = *sp.add(i);
                let idx0 = 2 * i;
                let x0 = *hp.add(idx0);
                let x1 = *hp.add(idx0 + 1);
                *hp.add(idx0) = x0 * c - x1 * s;
                *hp.add(idx0 + 1) = x0 * s + x1 * c;
                i += 1;
            }
        } else {
            let mut i = 0usize;
            while i + 16 <= half {
                let c = _mm512_loadu_ps(cp.add(i));
                let s = _mm512_loadu_ps(sp.add(i));
                let x0 = _mm512_loadu_ps(hp.add(i));
                let x1 = _mm512_loadu_ps(hp.add(i + half));
                _mm512_storeu_ps(hp.add(i), _mm512_fmsub_ps(x0, c, _mm512_mul_ps(x1, s)));
                _mm512_storeu_ps(
                    hp.add(i + half),
                    _mm512_fmadd_ps(x0, s, _mm512_mul_ps(x1, c)),
                );
                i += 16;
            }
            while i < half {
                let c = *cp.add(i);
                let s = *sp.add(i);
                let x0 = *hp.add(i);
                let x1 = *hp.add(i + half);
                *hp.add(i) = x0 * c - x1 * s;
                *hp.add(i + half) = x0 * s + x1 * c;
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn head_norm_and_rope_avx2(
    hp: *mut f32,
    nw_opt: Option<*const f32>,
    hd: usize,
    eps: f32,
    cp: *const f32,
    sp: *const f32,
    half: usize,
    interleaved: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        if let Some(nw) = nw_opt {
            let sq = f32_dot_avx2(hp, hp, hd);
            let inv = 1.0f32 / (sq / (hd as f32) + eps).sqrt();
            rmsnorm_scale_row_avx2(hp, nw, inv, hp, hd);
        }
        if interleaved {
            let mut i = 0usize;
            while i + 4 <= half {
                let c4 = _mm_loadu_ps(cp.add(i));
                let s4 = _mm_loadu_ps(sp.add(i));
                let cv = _mm256_set_m128(_mm_unpackhi_ps(c4, c4), _mm_unpacklo_ps(c4, c4));
                let sv = _mm256_set_m128(_mm_unpackhi_ps(s4, s4), _mm_unpacklo_ps(s4, s4));
                let x = _mm256_loadu_ps(hp.add(2 * i));
                let x_sw = _mm256_permute_ps::<0b10_11_00_01>(x);
                _mm256_storeu_ps(
                    hp.add(2 * i),
                    _mm256_fmaddsub_ps(x, cv, _mm256_mul_ps(x_sw, sv)),
                );
                i += 4;
            }
            while i < half {
                let c = *cp.add(i);
                let s = *sp.add(i);
                let idx0 = 2 * i;
                let x0 = *hp.add(idx0);
                let x1 = *hp.add(idx0 + 1);
                *hp.add(idx0) = x0 * c - x1 * s;
                *hp.add(idx0 + 1) = x0 * s + x1 * c;
                i += 1;
            }
        } else {
            let mut i = 0usize;
            while i + 8 <= half {
                let c = _mm256_loadu_ps(cp.add(i));
                let s = _mm256_loadu_ps(sp.add(i));
                let x0 = _mm256_loadu_ps(hp.add(i));
                let x1 = _mm256_loadu_ps(hp.add(i + half));
                _mm256_storeu_ps(hp.add(i), _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s)));
                _mm256_storeu_ps(
                    hp.add(i + half),
                    _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c)),
                );
                i += 8;
            }
            while i < half {
                let c = *cp.add(i);
                let s = *sp.add(i);
                let x0 = *hp.add(i);
                let x1 = *hp.add(i + half);
                *hp.add(i) = x0 * c - x1 * s;
                *hp.add(i + half) = x0 * s + x1 * c;
                i += 1;
            }
        }
    }
}

#[inline]
fn apply_head_norm_and_rope_one(
    head_slice: &mut [f32],
    norm_w: Option<&[f32]>,
    eps: f32,
    cos_row: &[f32],
    sin_row: &[f32],
    interleaved: bool,
) {
    let hd = head_slice.len();
    if hd == 0 {
        return;
    }
    let half = cos_row.len().min(sin_row.len()).min(hd / 2);
    if let Some(nw) = norm_w {
        assert!(nw.len() >= hd);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            unsafe {
                head_norm_and_rope_avx512(
                    head_slice.as_mut_ptr(),
                    norm_w.map(|w| w.as_ptr()),
                    hd,
                    eps,
                    cos_row.as_ptr(),
                    sin_row.as_ptr(),
                    half,
                    interleaved,
                );
            }
            return;
        }
        if has_avx2_fma() {
            unsafe {
                head_norm_and_rope_avx2(
                    head_slice.as_mut_ptr(),
                    norm_w.map(|w| w.as_ptr()),
                    hd,
                    eps,
                    cos_row.as_ptr(),
                    sin_row.as_ptr(),
                    half,
                    interleaved,
                );
            }
            return;
        }
    }
    if let Some(nw) = norm_w {
        let sq = f32_dot_simd(head_slice, head_slice);
        let inv = 1.0f32 / (sq / (hd as f32) + eps).sqrt();
        for i in 0..hd {
            head_slice[i] = (head_slice[i] * inv) * nw[i];
        }
    }
    if interleaved {
        for i in 0..half {
            let c = cos_row[i];
            let s = sin_row[i];
            let idx0 = 2 * i;
            let idx1 = idx0 + 1;
            let x0 = head_slice[idx0];
            let x1 = head_slice[idx1];
            head_slice[idx0] = x0 * c - x1 * s;
            head_slice[idx1] = x0 * s + x1 * c;
        }
    } else {
        for i in 0..half {
            let c = cos_row[i];
            let s = sin_row[i];
            let x0 = head_slice[i];
            let x1 = head_slice[i + half];
            head_slice[i] = x0 * c - x1 * s;
            head_slice[i + half] = x0 * s + x1 * c;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_qknorm_rope_heads_f32(
    pool: &CpuComputePool,
    buf: &mut [f32],
    row_stride: usize,
    col_offset: usize,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    norm_w: Option<&[f32]>,
    eps: f32,
    token_positions: &[usize],
    cos_table: &[f32],
    sin_table: &[f32],
    rotary_half: usize,
    interleaved: bool,
) {
    if num_tokens == 0 || num_heads == 0 || head_dim == 0 {
        return;
    }
    let span = num_heads * head_dim;
    assert!(col_offset + span <= row_stride);
    assert!(buf.len() >= num_tokens * row_stride);
    assert!(token_positions.len() >= num_tokens);
    if let Some(nw) = norm_w {
        assert!(nw.len() >= head_dim);
    }

    let ops = num_tokens * span;
    if ops < GEMM_PARALLEL_MIN_OPS || pool.num_threads() <= 1 || num_tokens < 4 {
        for (t, &pos) in token_positions.iter().enumerate().take(num_tokens) {
            let row = &mut buf[t * row_stride + col_offset..t * row_stride + col_offset + span];
            let cos_row = &cos_table[pos * rotary_half..(pos + 1) * rotary_half];
            let sin_row = &sin_table[pos * rotary_half..(pos + 1) * rotary_half];
            for h in 0..num_heads {
                apply_head_norm_and_rope_one(
                    &mut row[h * head_dim..(h + 1) * head_dim],
                    norm_w,
                    eps,
                    cos_row,
                    sin_row,
                    interleaved,
                );
            }
        }
        return;
    }

    let chunk_toks = num_tokens.div_ceil(pool.num_threads() * 2).max(1);
    pool.parallel_chunks_mut(
        &mut buf[..num_tokens * row_stride],
        chunk_toks * row_stride,
        |_, elem_off, sub| {
            let tok_start = elem_off / row_stride;
            let n_tok = sub.len() / row_stride;
            for lt in 0..n_tok {
                let pos = token_positions[tok_start + lt];
                let row =
                    &mut sub[lt * row_stride + col_offset..lt * row_stride + col_offset + span];
                let cos_row = &cos_table[pos * rotary_half..(pos + 1) * rotary_half];
                let sin_row = &sin_table[pos * rotary_half..(pos + 1) * rotary_half];
                for h in 0..num_heads {
                    apply_head_norm_and_rope_one(
                        &mut row[h * head_dim..(h + 1) * head_dim],
                        norm_w,
                        eps,
                        cos_row,
                        sin_row,
                        interleaved,
                    );
                }
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_qknorm_rope_qkv_f32(
    pool: &CpuComputePool,
    qkv: &mut [f32],
    row_stride: usize,
    num_tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    eps: f32,
    token_positions: &[usize],
    cos_table: &[f32],
    sin_table: &[f32],
    rotary_half: usize,
    interleaved: bool,
) {
    if num_tokens == 0 || head_dim == 0 {
        return;
    }
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    assert!(q_dim + kv_dim <= row_stride);
    assert!(qkv.len() >= num_tokens * row_stride);
    assert!(token_positions.len() >= num_tokens);
    if let Some(qn) = q_norm {
        assert!(qn.len() >= head_dim);
    }
    if let Some(kn) = k_norm {
        assert!(kn.len() >= head_dim);
    }

    let ops = num_tokens * (q_dim + kv_dim);
    if ops < GEMM_PARALLEL_MIN_OPS || pool.num_threads() <= 1 || num_tokens < 2 {
        for (t, &pos) in token_positions.iter().enumerate().take(num_tokens) {
            let row = &mut qkv[t * row_stride..(t + 1) * row_stride];
            let cos_row = &cos_table[pos * rotary_half..(pos + 1) * rotary_half];
            let sin_row = &sin_table[pos * rotary_half..(pos + 1) * rotary_half];
            for h in 0..num_q_heads {
                apply_head_norm_and_rope_one(
                    &mut row[h * head_dim..(h + 1) * head_dim],
                    q_norm,
                    eps,
                    cos_row,
                    sin_row,
                    interleaved,
                );
            }
            for h in 0..num_kv_heads {
                let s = q_dim + h * head_dim;
                apply_head_norm_and_rope_one(
                    &mut row[s..s + head_dim],
                    k_norm,
                    eps,
                    cos_row,
                    sin_row,
                    interleaved,
                );
            }
        }
        return;
    }

    let chunk_toks = num_tokens.div_ceil(pool.num_threads() * 2).max(1);
    pool.parallel_chunks_mut(
        &mut qkv[..num_tokens * row_stride],
        chunk_toks * row_stride,
        |_, elem_off, sub| {
            let tok_start = elem_off / row_stride;
            let n_tok = sub.len() / row_stride;
            for lt in 0..n_tok {
                let pos = token_positions[tok_start + lt];
                let row = &mut sub[lt * row_stride..(lt + 1) * row_stride];
                let cos_row = &cos_table[pos * rotary_half..(pos + 1) * rotary_half];
                let sin_row = &sin_table[pos * rotary_half..(pos + 1) * rotary_half];
                for h in 0..num_q_heads {
                    apply_head_norm_and_rope_one(
                        &mut row[h * head_dim..(h + 1) * head_dim],
                        q_norm,
                        eps,
                        cos_row,
                        sin_row,
                        interleaved,
                    );
                }
                for h in 0..num_kv_heads {
                    let s = q_dim + h * head_dim;
                    apply_head_norm_and_rope_one(
                        &mut row[s..s + head_dim],
                        k_norm,
                        eps,
                        cos_row,
                        sin_row,
                        interleaved,
                    );
                }
            }
        },
    );
}

#[derive(Clone, Copy)]
pub struct VarlenQuerySpec {
    pub q_row_idx: usize,
    pub prefix_end: usize,
    pub seg_start: usize,
    pub seg_end: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_gqa_attention_queries_f32(
    pool: &CpuComputePool,
    q_data: &[f32],
    q_col_off: usize,
    q_stride: usize,
    k_data: &[f32],
    k_col_off: usize,
    k_stride: usize,
    v_data: &[f32],
    v_col_off: usize,
    v_stride: usize,
    queries: &[VarlenQuerySpec],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    out_data: &mut [f32],
) {
    let num_q = queries.len();
    if num_q == 0 || num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return;
    }
    assert_eq!(num_q_heads % num_kv_heads, 0);
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let gqa_ratio = num_q_heads / num_kv_heads;
    assert!(q_col_off + q_dim <= q_stride);
    assert!(k_col_off + kv_dim <= k_stride);
    assert!(v_col_off + kv_dim <= v_stride);
    assert!(out_data.len() >= num_q * q_dim);

    let total_tasks = num_q * num_kv_heads;
    let head_span = gqa_ratio * head_dim;
    if total_tasks <= 1 || pool.num_threads() <= 1 {
        for (qi, spec) in queries.iter().enumerate() {
            let q_tok = &q_data[spec.q_row_idx * q_stride + q_col_off
                ..spec.q_row_idx * q_stride + q_col_off + q_dim];
            let out_tok = &mut out_data[qi * q_dim..(qi + 1) * q_dim];
            let mut ranges = [(0usize, 0usize); 2];
            let n_ranges = if spec.prefix_end > 0 {
                ranges[0] = (0, spec.prefix_end);
                ranges[1] = (spec.seg_start, spec.seg_end);
                2
            } else {
                ranges[0] = (spec.seg_start, spec.seg_end);
                1
            };
            for kvh in 0..num_kv_heads {
                let qh_base = kvh * gqa_ratio;
                online_attn_gqa_subslice(
                    &q_tok[qh_base * head_dim..qh_base * head_dim + head_span],
                    k_data,
                    k_col_off + kvh * head_dim,
                    k_stride,
                    v_data,
                    v_col_off + kvh * head_dim,
                    v_stride,
                    &ranges[..n_ranges],
                    gqa_ratio,
                    head_dim,
                    scale,
                    &mut out_tok[qh_base * head_dim..qh_base * head_dim + head_span],
                );
            }
        }
        return;
    }

    #[derive(Clone, Copy)]
    struct SendOutPtr(*mut f32);
    unsafe impl Send for SendOutPtr {}
    unsafe impl Sync for SendOutPtr {}

    let out_ptr = SendOutPtr(out_data.as_mut_ptr());
    let group_size = (total_tasks / (pool.num_threads() * 8)).clamp(1, 8);
    let num_groups = total_tasks.div_ceil(group_size);

    pool.parallel_for(num_groups, move |_, grp| {
        let op = out_ptr;
        let start = grp * group_size;
        let end = (start + group_size).min(total_tasks);
        for task in start..end {
            let qi = task / num_kv_heads;
            let kvh = task - qi * num_kv_heads;
            let spec = queries[qi];
            let q_tok = &q_data[spec.q_row_idx * q_stride + q_col_off
                ..spec.q_row_idx * q_stride + q_col_off + q_dim];
            let qh_base = kvh * gqa_ratio;
            let sub_out = unsafe {
                std::slice::from_raw_parts_mut(op.0.add(qi * q_dim + qh_base * head_dim), head_span)
            };
            let mut ranges = [(0usize, 0usize); 2];
            let n_ranges = if spec.prefix_end > 0 {
                ranges[0] = (0, spec.prefix_end);
                ranges[1] = (spec.seg_start, spec.seg_end);
                2
            } else {
                ranges[0] = (spec.seg_start, spec.seg_end);
                1
            };
            online_attn_gqa_subslice(
                &q_tok[qh_base * head_dim..qh_base * head_dim + head_span],
                k_data,
                k_col_off + kvh * head_dim,
                k_stride,
                v_data,
                v_col_off + kvh * head_dim,
                v_stride,
                &ranges[..n_ranges],
                gqa_ratio,
                head_dim,
                scale,
                sub_out,
            );
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512vl", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn online_attn_2head_d128_avx512(
    q0: *const f32,
    q1: *const f32,
    k_base: *const f32,
    k_stride: usize,
    v_base: *const f32,
    v_stride: usize,
    ranges: &[(usize, usize)],
    scale: f32,
    o0: *mut f32,
    o1: *mut f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut o0_0 = _mm512_setzero_ps();
        let mut o0_1 = _mm512_setzero_ps();
        let mut o0_2 = _mm512_setzero_ps();
        let mut o0_3 = _mm512_setzero_ps();
        let mut o0_4 = _mm512_setzero_ps();
        let mut o0_5 = _mm512_setzero_ps();
        let mut o0_6 = _mm512_setzero_ps();
        let mut o0_7 = _mm512_setzero_ps();

        let mut o1_0 = _mm512_setzero_ps();
        let mut o1_1 = _mm512_setzero_ps();
        let mut o1_2 = _mm512_setzero_ps();
        let mut o1_3 = _mm512_setzero_ps();
        let mut o1_4 = _mm512_setzero_ps();
        let mut o1_5 = _mm512_setzero_ps();
        let mut o1_6 = _mm512_setzero_ps();
        let mut o1_7 = _mm512_setzero_ps();

        let mut m0 = f32::NEG_INFINITY;
        let mut l0 = 0.0f32;
        let mut m1 = f32::NEG_INFINITY;
        let mut l1 = 0.0f32;
        let v_scale = _mm512_set1_ps(scale);

        macro_rules! qk_4keys_d128 {
            ($kp0:expr, $kp1:expr, $kp2:expr, $kp3:expr, $dst0:expr, $dst1:expr) => {{
                let mut s00 = _mm512_setzero_ps();
                let mut s01 = _mm512_setzero_ps();
                let mut s02 = _mm512_setzero_ps();
                let mut s03 = _mm512_setzero_ps();
                let mut s10 = _mm512_setzero_ps();
                let mut s11 = _mm512_setzero_ps();
                let mut s12 = _mm512_setzero_ps();
                let mut s13 = _mm512_setzero_ps();
                let mut d = 0usize;
                while d < 128 {
                    let vq0 = _mm512_loadu_ps(q0.add(d));
                    let vq1 = _mm512_loadu_ps(q1.add(d));
                    let vk0 = _mm512_loadu_ps($kp0.add(d));
                    let vk1 = _mm512_loadu_ps($kp1.add(d));
                    let vk2 = _mm512_loadu_ps($kp2.add(d));
                    let vk3 = _mm512_loadu_ps($kp3.add(d));
                    s00 = _mm512_fmadd_ps(vq0, vk0, s00);
                    s10 = _mm512_fmadd_ps(vq1, vk0, s10);
                    s01 = _mm512_fmadd_ps(vq0, vk1, s01);
                    s11 = _mm512_fmadd_ps(vq1, vk1, s11);
                    s02 = _mm512_fmadd_ps(vq0, vk2, s02);
                    s12 = _mm512_fmadd_ps(vq1, vk2, s12);
                    s03 = _mm512_fmadd_ps(vq0, vk3, s03);
                    s13 = _mm512_fmadd_ps(vq1, vk3, s13);
                    d += 16;
                }
                _mm_storeu_ps($dst0, hsum4_512_to_128_local(s00, s01, s02, s03));
                _mm_storeu_ps($dst1, hsum4_512_to_128_local(s10, s11, s12, s13));
            }};
        }

        for &(seg_start, seg_end) in ranges {
            let mut kv_t = seg_start;
            while kv_t + 16 <= seg_end {
                let mut sc0 = [0.0f32; 16];
                let mut sc1 = [0.0f32; 16];
                let mut grp = 0usize;
                while grp < 16 {
                    let base_t = kv_t + grp;
                    qk_4keys_d128!(
                        k_base.add(base_t * k_stride),
                        k_base.add((base_t + 1) * k_stride),
                        k_base.add((base_t + 2) * k_stride),
                        k_base.add((base_t + 3) * k_stride),
                        sc0.as_mut_ptr().add(grp),
                        sc1.as_mut_ptr().add(grp)
                    );
                    grp += 4;
                }

                let sv0 = _mm512_mul_ps(_mm512_loadu_ps(sc0.as_ptr()), v_scale);
                let sv1 = _mm512_mul_ps(_mm512_loadu_ps(sc1.as_ptr()), v_scale);

                let m_new0 = m0.max(_mm512_reduce_max_ps(sv0));
                if m_new0 > m0 && l0 > 0.0 {
                    let a0 = (m0 - m_new0).exp();
                    let va0 = _mm512_set1_ps(a0);
                    o0_0 = _mm512_mul_ps(o0_0, va0);
                    o0_1 = _mm512_mul_ps(o0_1, va0);
                    o0_2 = _mm512_mul_ps(o0_2, va0);
                    o0_3 = _mm512_mul_ps(o0_3, va0);
                    o0_4 = _mm512_mul_ps(o0_4, va0);
                    o0_5 = _mm512_mul_ps(o0_5, va0);
                    o0_6 = _mm512_mul_ps(o0_6, va0);
                    o0_7 = _mm512_mul_ps(o0_7, va0);
                    l0 *= a0;
                }
                m0 = m_new0;
                let p0_vec = exp_ps_avx512(_mm512_sub_ps(sv0, _mm512_set1_ps(m0)));
                l0 += _mm512_reduce_add_ps(p0_vec);
                let mut p0_arr = [0.0f32; 16];
                _mm512_storeu_ps(p0_arr.as_mut_ptr(), p0_vec);

                let m_new1 = m1.max(_mm512_reduce_max_ps(sv1));
                if m_new1 > m1 && l1 > 0.0 {
                    let a1 = (m1 - m_new1).exp();
                    let va1 = _mm512_set1_ps(a1);
                    o1_0 = _mm512_mul_ps(o1_0, va1);
                    o1_1 = _mm512_mul_ps(o1_1, va1);
                    o1_2 = _mm512_mul_ps(o1_2, va1);
                    o1_3 = _mm512_mul_ps(o1_3, va1);
                    o1_4 = _mm512_mul_ps(o1_4, va1);
                    o1_5 = _mm512_mul_ps(o1_5, va1);
                    o1_6 = _mm512_mul_ps(o1_6, va1);
                    o1_7 = _mm512_mul_ps(o1_7, va1);
                    l1 *= a1;
                }
                m1 = m_new1;
                let p1_vec = exp_ps_avx512(_mm512_sub_ps(sv1, _mm512_set1_ps(m1)));
                l1 += _mm512_reduce_add_ps(p1_vec);
                let mut p1_arr = [0.0f32; 16];
                _mm512_storeu_ps(p1_arr.as_mut_ptr(), p1_vec);

                for j in 0..16 {
                    let vp0 = _mm512_set1_ps(p0_arr[j]);
                    let vp1 = _mm512_set1_ps(p1_arr[j]);
                    let vp = v_base.add((kv_t + j) * v_stride);
                    let vv0 = _mm512_loadu_ps(vp);
                    let vv1 = _mm512_loadu_ps(vp.add(16));
                    let vv2 = _mm512_loadu_ps(vp.add(32));
                    let vv3 = _mm512_loadu_ps(vp.add(48));
                    let vv4 = _mm512_loadu_ps(vp.add(64));
                    let vv5 = _mm512_loadu_ps(vp.add(80));
                    let vv6 = _mm512_loadu_ps(vp.add(96));
                    let vv7 = _mm512_loadu_ps(vp.add(112));
                    o0_0 = _mm512_fmadd_ps(vp0, vv0, o0_0);
                    o1_0 = _mm512_fmadd_ps(vp1, vv0, o1_0);
                    o0_1 = _mm512_fmadd_ps(vp0, vv1, o0_1);
                    o1_1 = _mm512_fmadd_ps(vp1, vv1, o1_1);
                    o0_2 = _mm512_fmadd_ps(vp0, vv2, o0_2);
                    o1_2 = _mm512_fmadd_ps(vp1, vv2, o1_2);
                    o0_3 = _mm512_fmadd_ps(vp0, vv3, o0_3);
                    o1_3 = _mm512_fmadd_ps(vp1, vv3, o1_3);
                    o0_4 = _mm512_fmadd_ps(vp0, vv4, o0_4);
                    o1_4 = _mm512_fmadd_ps(vp1, vv4, o1_4);
                    o0_5 = _mm512_fmadd_ps(vp0, vv5, o0_5);
                    o1_5 = _mm512_fmadd_ps(vp1, vv5, o1_5);
                    o0_6 = _mm512_fmadd_ps(vp0, vv6, o0_6);
                    o1_6 = _mm512_fmadd_ps(vp1, vv6, o1_6);
                    o0_7 = _mm512_fmadd_ps(vp0, vv7, o0_7);
                    o1_7 = _mm512_fmadd_ps(vp1, vv7, o1_7);
                }

                kv_t += 16;
            }

            if kv_t < seg_end {
                let rem = seg_end - kv_t;
                let mut sc0 = [f32::NEG_INFINITY; 16];
                let mut sc1 = [f32::NEG_INFINITY; 16];
                let mut j = 0usize;
                while j + 4 <= rem {
                    let base_t = kv_t + j;
                    qk_4keys_d128!(
                        k_base.add(base_t * k_stride),
                        k_base.add((base_t + 1) * k_stride),
                        k_base.add((base_t + 2) * k_stride),
                        k_base.add((base_t + 3) * k_stride),
                        sc0.as_mut_ptr().add(j),
                        sc1.as_mut_ptr().add(j)
                    );
                    j += 4;
                }
                while j < rem {
                    let kp = k_base.add((kv_t + j) * k_stride);
                    let mut a0 = _mm512_setzero_ps();
                    let mut b0 = _mm512_setzero_ps();
                    let mut a1 = _mm512_setzero_ps();
                    let mut b1 = _mm512_setzero_ps();
                    let mut d = 0usize;
                    while d < 128 {
                        let ka = _mm512_loadu_ps(kp.add(d));
                        let kb = _mm512_loadu_ps(kp.add(d + 16));
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(d)), ka, a0);
                        b0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(d + 16)), kb, b0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.add(d)), ka, a1);
                        b1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.add(d + 16)), kb, b1);
                        d += 32;
                    }
                    sc0[j] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
                    sc1[j] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
                    j += 1;
                }
                for idx in 0..rem {
                    sc0[idx] *= scale;
                    sc1[idx] *= scale;
                }
                let mask: __mmask16 = (1u16 << rem) - 1;
                let sv0 = _mm512_loadu_ps(sc0.as_ptr());
                let sv1 = _mm512_loadu_ps(sc1.as_ptr());

                let m_new0 = m0.max(_mm512_reduce_max_ps(sv0));
                if m_new0 > m0 && l0 > 0.0 {
                    let a0 = (m0 - m_new0).exp();
                    let va0 = _mm512_set1_ps(a0);
                    o0_0 = _mm512_mul_ps(o0_0, va0);
                    o0_1 = _mm512_mul_ps(o0_1, va0);
                    o0_2 = _mm512_mul_ps(o0_2, va0);
                    o0_3 = _mm512_mul_ps(o0_3, va0);
                    o0_4 = _mm512_mul_ps(o0_4, va0);
                    o0_5 = _mm512_mul_ps(o0_5, va0);
                    o0_6 = _mm512_mul_ps(o0_6, va0);
                    o0_7 = _mm512_mul_ps(o0_7, va0);
                    l0 *= a0;
                }
                m0 = m_new0;
                let p0_vec = _mm512_maskz_mov_ps(
                    mask,
                    exp_ps_avx512(_mm512_sub_ps(sv0, _mm512_set1_ps(m0))),
                );
                l0 += _mm512_reduce_add_ps(p0_vec);
                let mut p0_arr = [0.0f32; 16];
                _mm512_storeu_ps(p0_arr.as_mut_ptr(), p0_vec);

                let m_new1 = m1.max(_mm512_reduce_max_ps(sv1));
                if m_new1 > m1 && l1 > 0.0 {
                    let a1 = (m1 - m_new1).exp();
                    let va1 = _mm512_set1_ps(a1);
                    o1_0 = _mm512_mul_ps(o1_0, va1);
                    o1_1 = _mm512_mul_ps(o1_1, va1);
                    o1_2 = _mm512_mul_ps(o1_2, va1);
                    o1_3 = _mm512_mul_ps(o1_3, va1);
                    o1_4 = _mm512_mul_ps(o1_4, va1);
                    o1_5 = _mm512_mul_ps(o1_5, va1);
                    o1_6 = _mm512_mul_ps(o1_6, va1);
                    o1_7 = _mm512_mul_ps(o1_7, va1);
                    l1 *= a1;
                }
                m1 = m_new1;
                let p1_vec = _mm512_maskz_mov_ps(
                    mask,
                    exp_ps_avx512(_mm512_sub_ps(sv1, _mm512_set1_ps(m1))),
                );
                l1 += _mm512_reduce_add_ps(p1_vec);
                let mut p1_arr = [0.0f32; 16];
                _mm512_storeu_ps(p1_arr.as_mut_ptr(), p1_vec);

                for idx in 0..rem {
                    let vp0 = _mm512_set1_ps(p0_arr[idx]);
                    let vp1 = _mm512_set1_ps(p1_arr[idx]);
                    let vp = v_base.add((kv_t + idx) * v_stride);
                    let vv0 = _mm512_loadu_ps(vp);
                    let vv1 = _mm512_loadu_ps(vp.add(16));
                    let vv2 = _mm512_loadu_ps(vp.add(32));
                    let vv3 = _mm512_loadu_ps(vp.add(48));
                    let vv4 = _mm512_loadu_ps(vp.add(64));
                    let vv5 = _mm512_loadu_ps(vp.add(80));
                    let vv6 = _mm512_loadu_ps(vp.add(96));
                    let vv7 = _mm512_loadu_ps(vp.add(112));
                    o0_0 = _mm512_fmadd_ps(vp0, vv0, o0_0);
                    o1_0 = _mm512_fmadd_ps(vp1, vv0, o1_0);
                    o0_1 = _mm512_fmadd_ps(vp0, vv1, o0_1);
                    o1_1 = _mm512_fmadd_ps(vp1, vv1, o1_1);
                    o0_2 = _mm512_fmadd_ps(vp0, vv2, o0_2);
                    o1_2 = _mm512_fmadd_ps(vp1, vv2, o1_2);
                    o0_3 = _mm512_fmadd_ps(vp0, vv3, o0_3);
                    o1_3 = _mm512_fmadd_ps(vp1, vv3, o1_3);
                    o0_4 = _mm512_fmadd_ps(vp0, vv4, o0_4);
                    o1_4 = _mm512_fmadd_ps(vp1, vv4, o1_4);
                    o0_5 = _mm512_fmadd_ps(vp0, vv5, o0_5);
                    o1_5 = _mm512_fmadd_ps(vp1, vv5, o1_5);
                    o0_6 = _mm512_fmadd_ps(vp0, vv6, o0_6);
                    o1_6 = _mm512_fmadd_ps(vp1, vv6, o1_6);
                    o0_7 = _mm512_fmadd_ps(vp0, vv7, o0_7);
                    o1_7 = _mm512_fmadd_ps(vp1, vv7, o1_7);
                }
            }
        }

        let inv0 = _mm512_set1_ps(if l0 > 0.0 { 1.0f32 / l0 } else { 0.0 });
        _mm512_storeu_ps(o0, _mm512_mul_ps(o0_0, inv0));
        _mm512_storeu_ps(o0.add(16), _mm512_mul_ps(o0_1, inv0));
        _mm512_storeu_ps(o0.add(32), _mm512_mul_ps(o0_2, inv0));
        _mm512_storeu_ps(o0.add(48), _mm512_mul_ps(o0_3, inv0));
        _mm512_storeu_ps(o0.add(64), _mm512_mul_ps(o0_4, inv0));
        _mm512_storeu_ps(o0.add(80), _mm512_mul_ps(o0_5, inv0));
        _mm512_storeu_ps(o0.add(96), _mm512_mul_ps(o0_6, inv0));
        _mm512_storeu_ps(o0.add(112), _mm512_mul_ps(o0_7, inv0));

        let inv1 = _mm512_set1_ps(if l1 > 0.0 { 1.0f32 / l1 } else { 0.0 });
        _mm512_storeu_ps(o1, _mm512_mul_ps(o1_0, inv1));
        _mm512_storeu_ps(o1.add(16), _mm512_mul_ps(o1_1, inv1));
        _mm512_storeu_ps(o1.add(32), _mm512_mul_ps(o1_2, inv1));
        _mm512_storeu_ps(o1.add(48), _mm512_mul_ps(o1_3, inv1));
        _mm512_storeu_ps(o1.add(64), _mm512_mul_ps(o1_4, inv1));
        _mm512_storeu_ps(o1.add(80), _mm512_mul_ps(o1_5, inv1));
        _mm512_storeu_ps(o1.add(96), _mm512_mul_ps(o1_6, inv1));
        _mm512_storeu_ps(o1.add(112), _mm512_mul_ps(o1_7, inv1));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512vl", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn online_attn_1head_d128_avx512(
    qp: *const f32,
    k_base: *const f32,
    k_stride: usize,
    v_base: *const f32,
    v_stride: usize,
    ranges: &[(usize, usize)],
    scale: f32,
    op: *mut f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let q0 = _mm512_loadu_ps(qp);
        let q1 = _mm512_loadu_ps(qp.add(16));
        let q2 = _mm512_loadu_ps(qp.add(32));
        let q3 = _mm512_loadu_ps(qp.add(48));
        let q4 = _mm512_loadu_ps(qp.add(64));
        let q5 = _mm512_loadu_ps(qp.add(80));
        let q6 = _mm512_loadu_ps(qp.add(96));
        let q7 = _mm512_loadu_ps(qp.add(112));

        let mut o0 = _mm512_setzero_ps();
        let mut o1 = _mm512_setzero_ps();
        let mut o2 = _mm512_setzero_ps();
        let mut o3 = _mm512_setzero_ps();
        let mut o4 = _mm512_setzero_ps();
        let mut o5 = _mm512_setzero_ps();
        let mut o6 = _mm512_setzero_ps();
        let mut o7 = _mm512_setzero_ps();

        let mut m_run = f32::NEG_INFINITY;
        let mut l_run = 0.0f32;
        let v_scale = _mm512_set1_ps(scale);

        macro_rules! dot_1key_reg {
            ($kp:expr) => {{
                let a0 = _mm512_fmadd_ps(
                    q4,
                    _mm512_loadu_ps($kp.add(64)),
                    _mm512_mul_ps(q0, _mm512_loadu_ps($kp)),
                );
                let a1 = _mm512_fmadd_ps(
                    q5,
                    _mm512_loadu_ps($kp.add(80)),
                    _mm512_mul_ps(q1, _mm512_loadu_ps($kp.add(16))),
                );
                let a2 = _mm512_fmadd_ps(
                    q6,
                    _mm512_loadu_ps($kp.add(96)),
                    _mm512_mul_ps(q2, _mm512_loadu_ps($kp.add(32))),
                );
                let a3 = _mm512_fmadd_ps(
                    q7,
                    _mm512_loadu_ps($kp.add(112)),
                    _mm512_mul_ps(q3, _mm512_loadu_ps($kp.add(48))),
                );
                _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3))
            }};
        }

        for &(seg_start, seg_end) in ranges {
            let mut kv_t = seg_start;
            while kv_t < seg_end {
                let blk_len = (seg_end - kv_t).min(16);
                let mut sc = [f32::NEG_INFINITY; 16];
                let mut j = 0usize;
                while j + 4 <= blk_len {
                    let bt = kv_t + j;
                    let s0 = dot_1key_reg!(k_base.add(bt * k_stride));
                    let s1 = dot_1key_reg!(k_base.add((bt + 1) * k_stride));
                    let s2 = dot_1key_reg!(k_base.add((bt + 2) * k_stride));
                    let s3 = dot_1key_reg!(k_base.add((bt + 3) * k_stride));
                    _mm_storeu_ps(
                        sc.as_mut_ptr().add(j),
                        hsum4_512_to_128_local(s0, s1, s2, s3),
                    );
                    j += 4;
                }
                while j < blk_len {
                    let s0 = dot_1key_reg!(k_base.add((kv_t + j) * k_stride));
                    sc[j] = _mm512_reduce_add_ps(s0);
                    j += 1;
                }

                let mask: __mmask16 = if blk_len == 16 {
                    0xffff
                } else {
                    (1u16 << blk_len) - 1
                };
                let sv = if blk_len == 16 {
                    _mm512_mul_ps(_mm512_loadu_ps(sc.as_ptr()), v_scale)
                } else {
                    for slot in sc.iter_mut().take(blk_len) {
                        *slot *= scale;
                    }
                    _mm512_loadu_ps(sc.as_ptr())
                };

                let m_new = m_run.max(_mm512_reduce_max_ps(sv));
                if m_new > m_run && l_run > 0.0 {
                    let a = (m_run - m_new).exp();
                    let va = _mm512_set1_ps(a);
                    o0 = _mm512_mul_ps(o0, va);
                    o1 = _mm512_mul_ps(o1, va);
                    o2 = _mm512_mul_ps(o2, va);
                    o3 = _mm512_mul_ps(o3, va);
                    o4 = _mm512_mul_ps(o4, va);
                    o5 = _mm512_mul_ps(o5, va);
                    o6 = _mm512_mul_ps(o6, va);
                    o7 = _mm512_mul_ps(o7, va);
                    l_run *= a;
                }
                m_run = m_new;
                let p_raw = exp_ps_avx512(_mm512_sub_ps(sv, _mm512_set1_ps(m_run)));
                let p_vec = if blk_len == 16 {
                    p_raw
                } else {
                    _mm512_maskz_mov_ps(mask, p_raw)
                };
                l_run += _mm512_reduce_add_ps(p_vec);
                let mut p_arr = [0.0f32; 16];
                _mm512_storeu_ps(p_arr.as_mut_ptr(), p_vec);

                for (idx, &pw) in p_arr.iter().enumerate().take(blk_len) {
                    let vp_s = _mm512_set1_ps(pw);
                    let vp = v_base.add((kv_t + idx) * v_stride);
                    o0 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp), o0);
                    o1 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(16)), o1);
                    o2 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(32)), o2);
                    o3 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(48)), o3);
                    o4 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(64)), o4);
                    o5 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(80)), o5);
                    o6 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(96)), o6);
                    o7 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(112)), o7);
                }

                kv_t += blk_len;
            }
        }

        let inv = _mm512_set1_ps(if l_run > 0.0 { 1.0f32 / l_run } else { 0.0 });
        _mm512_storeu_ps(op, _mm512_mul_ps(o0, inv));
        _mm512_storeu_ps(op.add(16), _mm512_mul_ps(o1, inv));
        _mm512_storeu_ps(op.add(32), _mm512_mul_ps(o2, inv));
        _mm512_storeu_ps(op.add(48), _mm512_mul_ps(o3, inv));
        _mm512_storeu_ps(op.add(64), _mm512_mul_ps(o4, inv));
        _mm512_storeu_ps(op.add(80), _mm512_mul_ps(o5, inv));
        _mm512_storeu_ps(op.add(96), _mm512_mul_ps(o6, inv));
        _mm512_storeu_ps(op.add(112), _mm512_mul_ps(o7, inv));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512vl", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn online_attn_gqa_subslice_avx512(
    q_ptr: *const f32,
    k_base: *const f32,
    k_stride: usize,
    v_base: *const f32,
    v_stride: usize,
    ranges: &[(usize, usize)],
    gqa_ratio: usize,
    head_dim: usize,
    scale: f32,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        if head_dim == 128 {
            let mut g = 0usize;
            while g + 2 <= gqa_ratio {
                online_attn_2head_d128_avx512(
                    q_ptr.add(g * 128),
                    q_ptr.add((g + 1) * 128),
                    k_base,
                    k_stride,
                    v_base,
                    v_stride,
                    ranges,
                    scale,
                    out_ptr.add(g * 128),
                    out_ptr.add((g + 1) * 128),
                );
                g += 2;
            }
            if g < gqa_ratio {
                online_attn_1head_d128_avx512(
                    q_ptr.add(g * 128),
                    k_base,
                    k_stride,
                    v_base,
                    v_stride,
                    ranges,
                    scale,
                    out_ptr.add(g * 128),
                );
            }
            return;
        }

        let mut g = 0usize;
        while g + 2 <= gqa_ratio {
            let q0 = q_ptr.add(g * head_dim);
            let q1 = q_ptr.add((g + 1) * head_dim);
            let o0 = out_ptr.add(g * head_dim);
            let o1 = out_ptr.add((g + 1) * head_dim);
            std::slice::from_raw_parts_mut(o0, head_dim * 2).fill(0.0);

            let mut m0 = f32::NEG_INFINITY;
            let mut l0 = 0.0f32;
            let mut m1 = f32::NEG_INFINITY;
            let mut l1 = 0.0f32;

            for &(seg_start, seg_end) in ranges {
                let mut kv_t = seg_start;
                while kv_t < seg_end {
                    let blk_len = (seg_end - kv_t).min(16);
                    let mut sc0 = [f32::NEG_INFINITY; 16];
                    let mut sc1 = [f32::NEG_INFINITY; 16];
                    let mut j = 0usize;
                    while j + 4 <= blk_len {
                        let bt = kv_t + j;
                        let kp0 = k_base.add(bt * k_stride);
                        let kp1 = k_base.add((bt + 1) * k_stride);
                        let kp2 = k_base.add((bt + 2) * k_stride);
                        let kp3 = k_base.add((bt + 3) * k_stride);
                        let mut s00 = _mm512_setzero_ps();
                        let mut s01 = _mm512_setzero_ps();
                        let mut s02 = _mm512_setzero_ps();
                        let mut s03 = _mm512_setzero_ps();
                        let mut s10 = _mm512_setzero_ps();
                        let mut s11 = _mm512_setzero_ps();
                        let mut s12 = _mm512_setzero_ps();
                        let mut s13 = _mm512_setzero_ps();
                        let mut d = 0usize;
                        while d + 16 <= head_dim {
                            let vq0 = _mm512_loadu_ps(q0.add(d));
                            let vq1 = _mm512_loadu_ps(q1.add(d));
                            let vk0 = _mm512_loadu_ps(kp0.add(d));
                            let vk1 = _mm512_loadu_ps(kp1.add(d));
                            let vk2 = _mm512_loadu_ps(kp2.add(d));
                            let vk3 = _mm512_loadu_ps(kp3.add(d));
                            s00 = _mm512_fmadd_ps(vq0, vk0, s00);
                            s10 = _mm512_fmadd_ps(vq1, vk0, s10);
                            s01 = _mm512_fmadd_ps(vq0, vk1, s01);
                            s11 = _mm512_fmadd_ps(vq1, vk1, s11);
                            s02 = _mm512_fmadd_ps(vq0, vk2, s02);
                            s12 = _mm512_fmadd_ps(vq1, vk2, s12);
                            s03 = _mm512_fmadd_ps(vq0, vk3, s03);
                            s13 = _mm512_fmadd_ps(vq1, vk3, s13);
                            d += 16;
                        }
                        let mut r0 = hsum4_512_to_128_local(s00, s01, s02, s03);
                        let mut r1 = hsum4_512_to_128_local(s10, s11, s12, s13);
                        while d < head_dim {
                            let kv = _mm_set_ps(*kp3.add(d), *kp2.add(d), *kp1.add(d), *kp0.add(d));
                            r0 = _mm_add_ps(r0, _mm_mul_ps(_mm_set1_ps(*q0.add(d)), kv));
                            r1 = _mm_add_ps(r1, _mm_mul_ps(_mm_set1_ps(*q1.add(d)), kv));
                            d += 1;
                        }
                        _mm_storeu_ps(sc0.as_mut_ptr().add(j), r0);
                        _mm_storeu_ps(sc1.as_mut_ptr().add(j), r1);
                        j += 4;
                    }
                    while j < blk_len {
                        let kp = k_base.add((kv_t + j) * k_stride);
                        sc0[j] = f32_dot_avx512(q0, kp, head_dim);
                        sc1[j] = f32_dot_avx512(q1, kp, head_dim);
                        j += 1;
                    }
                    for idx in 0..blk_len {
                        sc0[idx] *= scale;
                        sc1[idx] *= scale;
                    }

                    let mask: __mmask16 = if blk_len == 16 {
                        0xffff
                    } else {
                        (1u16 << blk_len) - 1
                    };
                    let sv0 = _mm512_loadu_ps(sc0.as_ptr());
                    let sv1 = _mm512_loadu_ps(sc1.as_ptr());

                    let m_new0 = m0.max(_mm512_reduce_max_ps(sv0));
                    let a0 = if m_new0 > m0 {
                        if l0 > 0.0 { (m0 - m_new0).exp() } else { 0.0 }
                    } else {
                        1.0
                    };
                    m0 = m_new0;
                    let p0_raw = exp_ps_avx512(_mm512_sub_ps(sv0, _mm512_set1_ps(m0)));
                    let p0_vec = if blk_len == 16 {
                        p0_raw
                    } else {
                        _mm512_maskz_mov_ps(mask, p0_raw)
                    };
                    l0 = l0 * a0 + _mm512_reduce_add_ps(p0_vec);
                    let mut p0_arr = [0.0f32; 16];
                    _mm512_storeu_ps(p0_arr.as_mut_ptr(), p0_vec);

                    let m_new1 = m1.max(_mm512_reduce_max_ps(sv1));
                    let a1 = if m_new1 > m1 {
                        if l1 > 0.0 { (m1 - m_new1).exp() } else { 0.0 }
                    } else {
                        1.0
                    };
                    m1 = m_new1;
                    let p1_raw = exp_ps_avx512(_mm512_sub_ps(sv1, _mm512_set1_ps(m1)));
                    let p1_vec = if blk_len == 16 {
                        p1_raw
                    } else {
                        _mm512_maskz_mov_ps(mask, p1_raw)
                    };
                    l1 = l1 * a1 + _mm512_reduce_add_ps(p1_vec);
                    let mut p1_arr = [0.0f32; 16];
                    _mm512_storeu_ps(p1_arr.as_mut_ptr(), p1_vec);

                    let va0 = _mm512_set1_ps(a0);
                    let va1 = _mm512_set1_ps(a1);
                    let mut d = 0usize;
                    while d + 64 <= head_dim {
                        let mut u0_0 = _mm512_mul_ps(_mm512_loadu_ps(o0.add(d)), va0);
                        let mut u0_1 = _mm512_mul_ps(_mm512_loadu_ps(o0.add(d + 16)), va0);
                        let mut u0_2 = _mm512_mul_ps(_mm512_loadu_ps(o0.add(d + 32)), va0);
                        let mut u0_3 = _mm512_mul_ps(_mm512_loadu_ps(o0.add(d + 48)), va0);
                        let mut u1_0 = _mm512_mul_ps(_mm512_loadu_ps(o1.add(d)), va1);
                        let mut u1_1 = _mm512_mul_ps(_mm512_loadu_ps(o1.add(d + 16)), va1);
                        let mut u1_2 = _mm512_mul_ps(_mm512_loadu_ps(o1.add(d + 32)), va1);
                        let mut u1_3 = _mm512_mul_ps(_mm512_loadu_ps(o1.add(d + 48)), va1);
                        for idx in 0..blk_len {
                            let vp0 = _mm512_set1_ps(p0_arr[idx]);
                            let vp1 = _mm512_set1_ps(p1_arr[idx]);
                            let vp = v_base.add((kv_t + idx) * v_stride + d);
                            let vv0 = _mm512_loadu_ps(vp);
                            let vv1 = _mm512_loadu_ps(vp.add(16));
                            let vv2 = _mm512_loadu_ps(vp.add(32));
                            let vv3 = _mm512_loadu_ps(vp.add(48));
                            u0_0 = _mm512_fmadd_ps(vp0, vv0, u0_0);
                            u1_0 = _mm512_fmadd_ps(vp1, vv0, u1_0);
                            u0_1 = _mm512_fmadd_ps(vp0, vv1, u0_1);
                            u1_1 = _mm512_fmadd_ps(vp1, vv1, u1_1);
                            u0_2 = _mm512_fmadd_ps(vp0, vv2, u0_2);
                            u1_2 = _mm512_fmadd_ps(vp1, vv2, u1_2);
                            u0_3 = _mm512_fmadd_ps(vp0, vv3, u0_3);
                            u1_3 = _mm512_fmadd_ps(vp1, vv3, u1_3);
                        }
                        _mm512_storeu_ps(o0.add(d), u0_0);
                        _mm512_storeu_ps(o0.add(d + 16), u0_1);
                        _mm512_storeu_ps(o0.add(d + 32), u0_2);
                        _mm512_storeu_ps(o0.add(d + 48), u0_3);
                        _mm512_storeu_ps(o1.add(d), u1_0);
                        _mm512_storeu_ps(o1.add(d + 16), u1_1);
                        _mm512_storeu_ps(o1.add(d + 32), u1_2);
                        _mm512_storeu_ps(o1.add(d + 48), u1_3);
                        d += 64;
                    }
                    while d + 16 <= head_dim {
                        let mut u0 = _mm512_mul_ps(_mm512_loadu_ps(o0.add(d)), va0);
                        let mut u1 = _mm512_mul_ps(_mm512_loadu_ps(o1.add(d)), va1);
                        for idx in 0..blk_len {
                            let vp0 = _mm512_set1_ps(p0_arr[idx]);
                            let vp1 = _mm512_set1_ps(p1_arr[idx]);
                            let vv = _mm512_loadu_ps(v_base.add((kv_t + idx) * v_stride + d));
                            u0 = _mm512_fmadd_ps(vp0, vv, u0);
                            u1 = _mm512_fmadd_ps(vp1, vv, u1);
                        }
                        _mm512_storeu_ps(o0.add(d), u0);
                        _mm512_storeu_ps(o1.add(d), u1);
                        d += 16;
                    }
                    while d < head_dim {
                        let mut u0 = *o0.add(d) * a0;
                        let mut u1 = *o1.add(d) * a1;
                        for idx in 0..blk_len {
                            let vv = *v_base.add((kv_t + idx) * v_stride + d);
                            u0 += p0_arr[idx] * vv;
                            u1 += p1_arr[idx] * vv;
                        }
                        *o0.add(d) = u0;
                        *o1.add(d) = u1;
                        d += 1;
                    }

                    kv_t += blk_len;
                }
            }

            f32_scale_avx512(o0, if l0 > 0.0 { 1.0f32 / l0 } else { 0.0 }, head_dim);
            f32_scale_avx512(o1, if l1 > 0.0 { 1.0f32 / l1 } else { 0.0 }, head_dim);
            g += 2;
        }

        if g < gqa_ratio {
            let qp = q_ptr.add(g * head_dim);
            let op = out_ptr.add(g * head_dim);
            std::slice::from_raw_parts_mut(op, head_dim).fill(0.0);
            let mut m_run = f32::NEG_INFINITY;
            let mut l_run = 0.0f32;

            for &(seg_start, seg_end) in ranges {
                let mut kv_t = seg_start;
                while kv_t < seg_end {
                    let blk_len = (seg_end - kv_t).min(16);
                    let mut sc = [f32::NEG_INFINITY; 16];
                    for (idx, slot) in sc.iter_mut().enumerate().take(blk_len) {
                        *slot = f32_dot_avx512(qp, k_base.add((kv_t + idx) * k_stride), head_dim)
                            * scale;
                    }
                    let mask: __mmask16 = if blk_len == 16 {
                        0xffff
                    } else {
                        (1u16 << blk_len) - 1
                    };
                    let sv = _mm512_loadu_ps(sc.as_ptr());
                    let m_new = m_run.max(_mm512_reduce_max_ps(sv));
                    let alpha = if m_new > m_run {
                        if l_run > 0.0 {
                            (m_run - m_new).exp()
                        } else {
                            0.0
                        }
                    } else {
                        1.0
                    };
                    m_run = m_new;
                    let p_raw = exp_ps_avx512(_mm512_sub_ps(sv, _mm512_set1_ps(m_run)));
                    let p_vec = if blk_len == 16 {
                        p_raw
                    } else {
                        _mm512_maskz_mov_ps(mask, p_raw)
                    };
                    l_run = l_run * alpha + _mm512_reduce_add_ps(p_vec);
                    let mut p_arr = [0.0f32; 16];
                    _mm512_storeu_ps(p_arr.as_mut_ptr(), p_vec);

                    let va = _mm512_set1_ps(alpha);
                    let mut d = 0usize;
                    while d + 64 <= head_dim {
                        let mut u0 = _mm512_mul_ps(_mm512_loadu_ps(op.add(d)), va);
                        let mut u1 = _mm512_mul_ps(_mm512_loadu_ps(op.add(d + 16)), va);
                        let mut u2 = _mm512_mul_ps(_mm512_loadu_ps(op.add(d + 32)), va);
                        let mut u3 = _mm512_mul_ps(_mm512_loadu_ps(op.add(d + 48)), va);
                        for (idx, &pw) in p_arr.iter().enumerate().take(blk_len) {
                            let vp_s = _mm512_set1_ps(pw);
                            let vp = v_base.add((kv_t + idx) * v_stride + d);
                            u0 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp), u0);
                            u1 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(16)), u1);
                            u2 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(32)), u2);
                            u3 = _mm512_fmadd_ps(vp_s, _mm512_loadu_ps(vp.add(48)), u3);
                        }
                        _mm512_storeu_ps(op.add(d), u0);
                        _mm512_storeu_ps(op.add(d + 16), u1);
                        _mm512_storeu_ps(op.add(d + 32), u2);
                        _mm512_storeu_ps(op.add(d + 48), u3);
                        d += 64;
                    }
                    while d + 16 <= head_dim {
                        let mut u0 = _mm512_mul_ps(_mm512_loadu_ps(op.add(d)), va);
                        for (idx, &pw) in p_arr.iter().enumerate().take(blk_len) {
                            let vp_s = _mm512_set1_ps(pw);
                            u0 = _mm512_fmadd_ps(
                                vp_s,
                                _mm512_loadu_ps(v_base.add((kv_t + idx) * v_stride + d)),
                                u0,
                            );
                        }
                        _mm512_storeu_ps(op.add(d), u0);
                        d += 16;
                    }
                    while d < head_dim {
                        let mut u0 = *op.add(d) * alpha;
                        for (idx, &pw) in p_arr.iter().enumerate().take(blk_len) {
                            u0 += pw * *v_base.add((kv_t + idx) * v_stride + d);
                        }
                        *op.add(d) = u0;
                        d += 1;
                    }

                    kv_t += blk_len;
                }
            }

            f32_scale_avx512(op, if l_run > 0.0 { 1.0f32 / l_run } else { 0.0 }, head_dim);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn online_attn_gqa_subslice_avx2(
    q_ptr: *const f32,
    k_base: *const f32,
    k_stride: usize,
    v_base: *const f32,
    v_stride: usize,
    ranges: &[(usize, usize)],
    gqa_ratio: usize,
    head_dim: usize,
    scale: f32,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut g = 0usize;
        while g + 2 <= gqa_ratio {
            let q0 = q_ptr.add(g * head_dim);
            let q1 = q_ptr.add((g + 1) * head_dim);
            let o0 = out_ptr.add(g * head_dim);
            let o1 = out_ptr.add((g + 1) * head_dim);
            std::slice::from_raw_parts_mut(o0, head_dim * 2).fill(0.0);

            let mut m0 = f32::NEG_INFINITY;
            let mut l0 = 0.0f32;
            let mut m1 = f32::NEG_INFINITY;
            let mut l1 = 0.0f32;

            for &(seg_start, seg_end) in ranges {
                let mut kv_t = seg_start;
                while kv_t < seg_end {
                    let blk_len = (seg_end - kv_t).min(16);
                    let mut sc0 = [f32::NEG_INFINITY; 16];
                    let mut sc1 = [f32::NEG_INFINITY; 16];
                    let mut j = 0usize;
                    while j + 4 <= blk_len {
                        let bt = kv_t + j;
                        let kp0 = k_base.add(bt * k_stride);
                        let kp1 = k_base.add((bt + 1) * k_stride);
                        let kp2 = k_base.add((bt + 2) * k_stride);
                        let kp3 = k_base.add((bt + 3) * k_stride);
                        let mut s00 = _mm256_setzero_ps();
                        let mut s01 = _mm256_setzero_ps();
                        let mut s02 = _mm256_setzero_ps();
                        let mut s03 = _mm256_setzero_ps();
                        let mut s10 = _mm256_setzero_ps();
                        let mut s11 = _mm256_setzero_ps();
                        let mut s12 = _mm256_setzero_ps();
                        let mut s13 = _mm256_setzero_ps();
                        let mut d = 0usize;
                        while d + 8 <= head_dim {
                            let vq0 = _mm256_loadu_ps(q0.add(d));
                            let vq1 = _mm256_loadu_ps(q1.add(d));
                            let vk0 = _mm256_loadu_ps(kp0.add(d));
                            let vk1 = _mm256_loadu_ps(kp1.add(d));
                            let vk2 = _mm256_loadu_ps(kp2.add(d));
                            let vk3 = _mm256_loadu_ps(kp3.add(d));
                            s00 = _mm256_fmadd_ps(vq0, vk0, s00);
                            s10 = _mm256_fmadd_ps(vq1, vk0, s10);
                            s01 = _mm256_fmadd_ps(vq0, vk1, s01);
                            s11 = _mm256_fmadd_ps(vq1, vk1, s11);
                            s02 = _mm256_fmadd_ps(vq0, vk2, s02);
                            s12 = _mm256_fmadd_ps(vq1, vk2, s12);
                            s03 = _mm256_fmadd_ps(vq0, vk3, s03);
                            s13 = _mm256_fmadd_ps(vq1, vk3, s13);
                            d += 8;
                        }
                        let mut r0 = hsum4_256_to_128_local(s00, s01, s02, s03);
                        let mut r1 = hsum4_256_to_128_local(s10, s11, s12, s13);
                        while d < head_dim {
                            let kv = _mm_set_ps(*kp3.add(d), *kp2.add(d), *kp1.add(d), *kp0.add(d));
                            r0 = _mm_add_ps(r0, _mm_mul_ps(_mm_set1_ps(*q0.add(d)), kv));
                            r1 = _mm_add_ps(r1, _mm_mul_ps(_mm_set1_ps(*q1.add(d)), kv));
                            d += 1;
                        }
                        _mm_storeu_ps(sc0.as_mut_ptr().add(j), r0);
                        _mm_storeu_ps(sc1.as_mut_ptr().add(j), r1);
                        j += 4;
                    }
                    while j < blk_len {
                        let kp = k_base.add((kv_t + j) * k_stride);
                        sc0[j] = f32_dot_avx2(q0, kp, head_dim);
                        sc1[j] = f32_dot_avx2(q1, kp, head_dim);
                        j += 1;
                    }

                    let mut blk_max0 = m0;
                    let mut blk_max1 = m1;
                    for idx in 0..blk_len {
                        sc0[idx] *= scale;
                        sc1[idx] *= scale;
                        blk_max0 = blk_max0.max(sc0[idx]);
                        blk_max1 = blk_max1.max(sc1[idx]);
                    }

                    let a0 = if blk_max0 > m0 {
                        if l0 > 0.0 { (m0 - blk_max0).exp() } else { 0.0 }
                    } else {
                        1.0
                    };
                    m0 = blk_max0;
                    let vm0 = _mm256_set1_ps(m0);
                    let mut p0_arr = [0.0f32; 16];
                    _mm256_storeu_ps(
                        p0_arr.as_mut_ptr(),
                        exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc0.as_ptr()), vm0)),
                    );
                    if blk_len > 8 {
                        _mm256_storeu_ps(
                            p0_arr.as_mut_ptr().add(8),
                            exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc0.as_ptr().add(8)), vm0)),
                        );
                    }
                    let mut p0_sum = 0.0f32;
                    for &pw in p0_arr.iter().take(blk_len) {
                        p0_sum += pw;
                    }
                    l0 = l0 * a0 + p0_sum;

                    let a1 = if blk_max1 > m1 {
                        if l1 > 0.0 { (m1 - blk_max1).exp() } else { 0.0 }
                    } else {
                        1.0
                    };
                    m1 = blk_max1;
                    let vm1 = _mm256_set1_ps(m1);
                    let mut p1_arr = [0.0f32; 16];
                    _mm256_storeu_ps(
                        p1_arr.as_mut_ptr(),
                        exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc1.as_ptr()), vm1)),
                    );
                    if blk_len > 8 {
                        _mm256_storeu_ps(
                            p1_arr.as_mut_ptr().add(8),
                            exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc1.as_ptr().add(8)), vm1)),
                        );
                    }
                    let mut p1_sum = 0.0f32;
                    for &pw in p1_arr.iter().take(blk_len) {
                        p1_sum += pw;
                    }
                    l1 = l1 * a1 + p1_sum;

                    let va0 = _mm256_set1_ps(a0);
                    let va1 = _mm256_set1_ps(a1);
                    let mut d = 0usize;
                    while d + 32 <= head_dim {
                        let mut u0_0 = _mm256_mul_ps(_mm256_loadu_ps(o0.add(d)), va0);
                        let mut u0_1 = _mm256_mul_ps(_mm256_loadu_ps(o0.add(d + 8)), va0);
                        let mut u0_2 = _mm256_mul_ps(_mm256_loadu_ps(o0.add(d + 16)), va0);
                        let mut u0_3 = _mm256_mul_ps(_mm256_loadu_ps(o0.add(d + 24)), va0);
                        let mut u1_0 = _mm256_mul_ps(_mm256_loadu_ps(o1.add(d)), va1);
                        let mut u1_1 = _mm256_mul_ps(_mm256_loadu_ps(o1.add(d + 8)), va1);
                        let mut u1_2 = _mm256_mul_ps(_mm256_loadu_ps(o1.add(d + 16)), va1);
                        let mut u1_3 = _mm256_mul_ps(_mm256_loadu_ps(o1.add(d + 24)), va1);
                        for idx in 0..blk_len {
                            let vp0 = _mm256_set1_ps(p0_arr[idx]);
                            let vp1 = _mm256_set1_ps(p1_arr[idx]);
                            let vp = v_base.add((kv_t + idx) * v_stride + d);
                            let vv0 = _mm256_loadu_ps(vp);
                            let vv1 = _mm256_loadu_ps(vp.add(8));
                            let vv2 = _mm256_loadu_ps(vp.add(16));
                            let vv3 = _mm256_loadu_ps(vp.add(24));
                            u0_0 = _mm256_fmadd_ps(vp0, vv0, u0_0);
                            u1_0 = _mm256_fmadd_ps(vp1, vv0, u1_0);
                            u0_1 = _mm256_fmadd_ps(vp0, vv1, u0_1);
                            u1_1 = _mm256_fmadd_ps(vp1, vv1, u1_1);
                            u0_2 = _mm256_fmadd_ps(vp0, vv2, u0_2);
                            u1_2 = _mm256_fmadd_ps(vp1, vv2, u1_2);
                            u0_3 = _mm256_fmadd_ps(vp0, vv3, u0_3);
                            u1_3 = _mm256_fmadd_ps(vp1, vv3, u1_3);
                        }
                        _mm256_storeu_ps(o0.add(d), u0_0);
                        _mm256_storeu_ps(o0.add(d + 8), u0_1);
                        _mm256_storeu_ps(o0.add(d + 16), u0_2);
                        _mm256_storeu_ps(o0.add(d + 24), u0_3);
                        _mm256_storeu_ps(o1.add(d), u1_0);
                        _mm256_storeu_ps(o1.add(d + 8), u1_1);
                        _mm256_storeu_ps(o1.add(d + 16), u1_2);
                        _mm256_storeu_ps(o1.add(d + 24), u1_3);
                        d += 32;
                    }
                    while d + 8 <= head_dim {
                        let mut u0 = _mm256_mul_ps(_mm256_loadu_ps(o0.add(d)), va0);
                        let mut u1 = _mm256_mul_ps(_mm256_loadu_ps(o1.add(d)), va1);
                        for idx in 0..blk_len {
                            let vp0 = _mm256_set1_ps(p0_arr[idx]);
                            let vp1 = _mm256_set1_ps(p1_arr[idx]);
                            let vv = _mm256_loadu_ps(v_base.add((kv_t + idx) * v_stride + d));
                            u0 = _mm256_fmadd_ps(vp0, vv, u0);
                            u1 = _mm256_fmadd_ps(vp1, vv, u1);
                        }
                        _mm256_storeu_ps(o0.add(d), u0);
                        _mm256_storeu_ps(o1.add(d), u1);
                        d += 8;
                    }
                    while d < head_dim {
                        let mut u0 = *o0.add(d) * a0;
                        let mut u1 = *o1.add(d) * a1;
                        for idx in 0..blk_len {
                            let vv = *v_base.add((kv_t + idx) * v_stride + d);
                            u0 += p0_arr[idx] * vv;
                            u1 += p1_arr[idx] * vv;
                        }
                        *o0.add(d) = u0;
                        *o1.add(d) = u1;
                        d += 1;
                    }

                    kv_t += blk_len;
                }
            }

            f32_scale_avx2(o0, if l0 > 0.0 { 1.0f32 / l0 } else { 0.0 }, head_dim);
            f32_scale_avx2(o1, if l1 > 0.0 { 1.0f32 / l1 } else { 0.0 }, head_dim);
            g += 2;
        }

        if g < gqa_ratio {
            let qp = q_ptr.add(g * head_dim);
            let op = out_ptr.add(g * head_dim);
            std::slice::from_raw_parts_mut(op, head_dim).fill(0.0);
            let mut m_run = f32::NEG_INFINITY;
            let mut l_run = 0.0f32;

            for &(seg_start, seg_end) in ranges {
                let mut kv_t = seg_start;
                while kv_t < seg_end {
                    let blk_len = (seg_end - kv_t).min(16);
                    let mut sc = [f32::NEG_INFINITY; 16];
                    let mut j = 0usize;
                    while j + 4 <= blk_len {
                        let bt = kv_t + j;
                        let kp0 = k_base.add(bt * k_stride);
                        let kp1 = k_base.add((bt + 1) * k_stride);
                        let kp2 = k_base.add((bt + 2) * k_stride);
                        let kp3 = k_base.add((bt + 3) * k_stride);
                        let mut s0 = _mm256_setzero_ps();
                        let mut s1 = _mm256_setzero_ps();
                        let mut s2 = _mm256_setzero_ps();
                        let mut s3 = _mm256_setzero_ps();
                        let mut d = 0usize;
                        while d + 8 <= head_dim {
                            let vq = _mm256_loadu_ps(qp.add(d));
                            s0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(kp0.add(d)), s0);
                            s1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(kp1.add(d)), s1);
                            s2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(kp2.add(d)), s2);
                            s3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(kp3.add(d)), s3);
                            d += 8;
                        }
                        let mut r = hsum4_256_to_128_local(s0, s1, s2, s3);
                        while d < head_dim {
                            let kv = _mm_set_ps(*kp3.add(d), *kp2.add(d), *kp1.add(d), *kp0.add(d));
                            r = _mm_add_ps(r, _mm_mul_ps(_mm_set1_ps(*qp.add(d)), kv));
                            d += 1;
                        }
                        _mm_storeu_ps(sc.as_mut_ptr().add(j), r);
                        j += 4;
                    }
                    while j < blk_len {
                        sc[j] = f32_dot_avx2(qp, k_base.add((kv_t + j) * k_stride), head_dim);
                        j += 1;
                    }

                    let mut blk_max = m_run;
                    for slot in sc.iter_mut().take(blk_len) {
                        *slot *= scale;
                        blk_max = blk_max.max(*slot);
                    }
                    let alpha = if blk_max > m_run {
                        if l_run > 0.0 {
                            (m_run - blk_max).exp()
                        } else {
                            0.0
                        }
                    } else {
                        1.0
                    };
                    m_run = blk_max;
                    let vm = _mm256_set1_ps(m_run);
                    let mut p_arr = [0.0f32; 16];
                    _mm256_storeu_ps(
                        p_arr.as_mut_ptr(),
                        exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc.as_ptr()), vm)),
                    );
                    if blk_len > 8 {
                        _mm256_storeu_ps(
                            p_arr.as_mut_ptr().add(8),
                            exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(sc.as_ptr().add(8)), vm)),
                        );
                    }
                    let mut p_sum = 0.0f32;
                    for &pw in p_arr.iter().take(blk_len) {
                        p_sum += pw;
                    }
                    l_run = l_run * alpha + p_sum;

                    let va = _mm256_set1_ps(alpha);
                    let mut d = 0usize;
                    while d + 32 <= head_dim {
                        let mut u0 = _mm256_mul_ps(_mm256_loadu_ps(op.add(d)), va);
                        let mut u1 = _mm256_mul_ps(_mm256_loadu_ps(op.add(d + 8)), va);
                        let mut u2 = _mm256_mul_ps(_mm256_loadu_ps(op.add(d + 16)), va);
                        let mut u3 = _mm256_mul_ps(_mm256_loadu_ps(op.add(d + 24)), va);
                        for (idx, &pw) in p_arr.iter().enumerate().take(blk_len) {
                            let vp_s = _mm256_set1_ps(pw);
                            let vp = v_base.add((kv_t + idx) * v_stride + d);
                            u0 = _mm256_fmadd_ps(vp_s, _mm256_loadu_ps(vp), u0);
                            u1 = _mm256_fmadd_ps(vp_s, _mm256_loadu_ps(vp.add(8)), u1);
                            u2 = _mm256_fmadd_ps(vp_s, _mm256_loadu_ps(vp.add(16)), u2);
                            u3 = _mm256_fmadd_ps(vp_s, _mm256_loadu_ps(vp.add(24)), u3);
                        }
                        _mm256_storeu_ps(op.add(d), u0);
                        _mm256_storeu_ps(op.add(d + 8), u1);
                        _mm256_storeu_ps(op.add(d + 16), u2);
                        _mm256_storeu_ps(op.add(d + 24), u3);
                        d += 32;
                    }
                    while d + 8 <= head_dim {
                        let mut u0 = _mm256_mul_ps(_mm256_loadu_ps(op.add(d)), va);
                        for (idx, &pw) in p_arr.iter().enumerate().take(blk_len) {
                            let vp_s = _mm256_set1_ps(pw);
                            u0 = _mm256_fmadd_ps(
                                vp_s,
                                _mm256_loadu_ps(v_base.add((kv_t + idx) * v_stride + d)),
                                u0,
                            );
                        }
                        _mm256_storeu_ps(op.add(d), u0);
                        d += 8;
                    }
                    while d < head_dim {
                        let mut u0 = *op.add(d) * alpha;
                        for (idx, &pw) in p_arr.iter().enumerate().take(blk_len) {
                            u0 += pw * *v_base.add((kv_t + idx) * v_stride + d);
                        }
                        *op.add(d) = u0;
                        d += 1;
                    }

                    kv_t += blk_len;
                }
            }

            f32_scale_avx2(op, if l_run > 0.0 { 1.0f32 / l_run } else { 0.0 }, head_dim);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn online_attn_gqa_subslice(
    q_sub: &[f32],
    k_data: &[f32],
    k_col: usize,
    k_stride: usize,
    v_data: &[f32],
    v_col: usize,
    v_stride: usize,
    ranges: &[(usize, usize)],
    gqa_ratio: usize,
    head_dim: usize,
    scale: f32,
    out_sub: &mut [f32],
) {
    let total_hd = gqa_ratio * head_dim;
    assert!(q_sub.len() >= total_hd && out_sub.len() >= total_hd);
    let mut has_non_empty = false;
    for &(seg_start, seg_end) in ranges {
        if seg_end > seg_start {
            has_non_empty = true;
            let last = seg_end - 1;
            assert!(last * k_stride + k_col + head_dim <= k_data.len());
            assert!(last * v_stride + v_col + head_dim <= v_data.len());
        }
    }
    if !has_non_empty {
        out_sub[..total_hd].fill(0.0);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_full() {
            unsafe {
                online_attn_gqa_subslice_avx512(
                    q_sub.as_ptr(),
                    k_data.as_ptr().add(k_col),
                    k_stride,
                    v_data.as_ptr().add(v_col),
                    v_stride,
                    ranges,
                    gqa_ratio,
                    head_dim,
                    scale,
                    out_sub.as_mut_ptr(),
                );
            }
            return;
        }
        if has_avx2_fma() {
            unsafe {
                online_attn_gqa_subslice_avx2(
                    q_sub.as_ptr(),
                    k_data.as_ptr().add(k_col),
                    k_stride,
                    v_data.as_ptr().add(v_col),
                    v_stride,
                    ranges,
                    gqa_ratio,
                    head_dim,
                    scale,
                    out_sub.as_mut_ptr(),
                );
            }
            return;
        }
    }

    out_sub[..total_hd].fill(0.0);
    let mut g_off = 0usize;
    while g_off < gqa_ratio {
        let g_cnt = (gqa_ratio - g_off).min(8);
        let mut m_arr = [f32::NEG_INFINITY; 8];
        let mut l_arr = [0.0f32; 8];

        for &(seg_start, seg_end) in ranges {
            for kv_t in seg_start..seg_end {
                let k_sl = &k_data[kv_t * k_stride + k_col..kv_t * k_stride + k_col + head_dim];
                let v_sl = &v_data[kv_t * v_stride + v_col..kv_t * v_stride + v_col + head_dim];
                for g in 0..g_cnt {
                    let h_idx = g_off + g;
                    let q_sl = &q_sub[h_idx * head_dim..(h_idx + 1) * head_dim];
                    let out_sl = &mut out_sub[h_idx * head_dim..(h_idx + 1) * head_dim];
                    let s = f32_dot_simd(q_sl, k_sl) * scale;
                    let m_old = m_arr[g];
                    if s > m_old {
                        let alpha = if l_arr[g] > 0.0 {
                            (m_old - s).exp()
                        } else {
                            0.0
                        };
                        m_arr[g] = s;
                        l_arr[g] = l_arr[g] * alpha + 1.0;
                        if alpha == 0.0 {
                            out_sl.copy_from_slice(v_sl);
                        } else {
                            f32_scale_add_simd(out_sl, alpha, v_sl);
                        }
                    } else {
                        let diff = s - m_old;
                        if diff > -88.0 {
                            let p = diff.exp();
                            l_arr[g] += p;
                            f32_axpy_simd(out_sl, v_sl, p);
                        }
                    }
                }
            }
        }

        for (g, &li) in l_arr.iter().enumerate().take(g_cnt) {
            let h_idx = g_off + g;
            let out_sl = &mut out_sub[h_idx * head_dim..(h_idx + 1) * head_dim];
            let inv_l = if li > 0.0 { 1.0f32 / li } else { 0.0 };
            f32_scale_simd(out_sl, inv_l);
        }
        g_off += g_cnt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{f32_to_f16, q4_k_dot_scalar, q5_k_dot_scalar, q6_k_dot_scalar};
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    fn lcg_f32(seed: &mut u64, scale: f32) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*seed >> 32) as u32 as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn make_f32_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| lcg_f32(seed, scale)).collect()
    }

    fn pack_k4_scales(sc_q: &[u8; 8], m_q: &[u8; 8]) -> [u8; 12] {
        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = sc_q[j] & 63;
            scales[j + 4] = m_q[j] & 63;
        }
        for j in 4..8 {
            scales[j + 4] = (sc_q[j] & 0x0f) | ((m_q[j] & 0x0f) << 4);
            scales[j - 4] |= (sc_q[j] >> 4) << 6;
            scales[j] |= (m_q[j] >> 4) << 6;
        }
        scales
    }

    fn encode_weights_for_test(
        seed: &mut u64,
        rows: usize,
        cols: usize,
        fmt: CpuWeightFormat,
    ) -> Vec<u8> {
        match fmt {
            CpuWeightFormat::F32 => {
                let mut out = Vec::with_capacity(rows * cols * 4);
                for _ in 0..rows * cols {
                    out.extend_from_slice(&lcg_f32(seed, 0.5).to_le_bytes());
                }
                out
            }
            CpuWeightFormat::F16 => {
                let mut out = Vec::with_capacity(rows * cols * 2);
                for _ in 0..rows * cols {
                    out.extend_from_slice(&f32_to_f16(lcg_f32(seed, 0.5)).to_le_bytes());
                }
                out
            }
            CpuWeightFormat::Bf16 => {
                let mut out = Vec::with_capacity(rows * cols * 2);
                for _ in 0..rows * cols {
                    out.extend_from_slice(&f32_to_bf16(lcg_f32(seed, 0.5)).to_le_bytes());
                }
                out
            }
            CpuWeightFormat::MxFp4 => {
                let nb = cols / MXFP4_BLOCK_ELEMS;
                let mut out = vec![0u8; rows * nb * MXFP4_BLOCK_BYTES];
                for r in 0..rows {
                    for b in 0..nb {
                        let base = (r * nb + b) * MXFP4_BLOCK_BYTES;
                        out[base] = 122 + ((r + b) % 7) as u8;
                        for i in 0..16 {
                            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                            out[base + 1 + i] = (*seed >> 40) as u8;
                        }
                    }
                }
                out
            }
            CpuWeightFormat::Q8_0 => {
                let nb = cols / Q8_0_BLOCK_ELEMS;
                let mut out = vec![0u8; rows * nb * Q8_0_BLOCK_BYTES];
                for r in 0..rows {
                    for b in 0..nb {
                        let base = (r * nb + b) * Q8_0_BLOCK_BYTES;
                        let d = f32_to_f16(0.02 + ((r + b) % 5) as f32 * 0.01).to_le_bytes();
                        out[base] = d[0];
                        out[base + 1] = d[1];
                        for i in 0..32 {
                            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                            out[base + 2 + i] = (*seed >> 40) as u8;
                        }
                    }
                }
                out
            }
            CpuWeightFormat::Iq4Nl => {
                let nb = cols / IQ4_NL_BLOCK_ELEMS;
                let mut out = vec![0u8; rows * nb * IQ4_NL_BLOCK_BYTES];
                for r in 0..rows {
                    for b in 0..nb {
                        let base = (r * nb + b) * IQ4_NL_BLOCK_BYTES;
                        let d = f32_to_f16(0.01 + ((r + b) % 4) as f32 * 0.005).to_le_bytes();
                        out[base] = d[0];
                        out[base + 1] = d[1];
                        for i in 0..16 {
                            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                            out[base + 2 + i] = (*seed >> 40) as u8;
                        }
                    }
                }
                out
            }
            CpuWeightFormat::Q4K => {
                let nb = cols / Q4_K_BLOCK_ELEMS;
                let mut out = Vec::with_capacity(rows * nb * Q4_K_BLOCK_BYTES);
                for r in 0..rows {
                    for b in 0..nb {
                        let d = f32_to_f16(0.02 + ((r + b) % 3) as f32 * 0.01).to_le_bytes();
                        let dm = f32_to_f16(0.01 + ((r + b) % 2) as f32 * 0.005).to_le_bytes();
                        let mut sc = [0u8; 8];
                        let mut mq = [0u8; 8];
                        for j in 0..8 {
                            sc[j] = ((r + b + j * 5) % 60 + 1) as u8;
                            mq[j] = ((r * 3 + b + j * 7) % 50) as u8;
                        }
                        out.extend_from_slice(&d);
                        out.extend_from_slice(&dm);
                        out.extend_from_slice(&pack_k4_scales(&sc, &mq));
                        for _ in 0..128 {
                            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                            out.push((*seed >> 40) as u8);
                        }
                    }
                }
                out
            }
            CpuWeightFormat::Q5K => {
                let nb = cols / Q5_K_BLOCK_ELEMS;
                let mut out = Vec::with_capacity(rows * nb * Q5_K_BLOCK_BYTES);
                for r in 0..rows {
                    for b in 0..nb {
                        let d = f32_to_f16(0.015 + ((r + b) % 3) as f32 * 0.005).to_le_bytes();
                        let dm = f32_to_f16(0.01 + ((r + b) % 2) as f32 * 0.004).to_le_bytes();
                        let mut sc = [0u8; 8];
                        let mut mq = [0u8; 8];
                        for j in 0..8 {
                            sc[j] = ((r + b + j * 3) % 60 + 1) as u8;
                            mq[j] = ((r * 2 + b + j * 5) % 45) as u8;
                        }
                        out.extend_from_slice(&d);
                        out.extend_from_slice(&dm);
                        out.extend_from_slice(&pack_k4_scales(&sc, &mq));
                        for _ in 0..(32 + 128) {
                            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                            out.push((*seed >> 40) as u8);
                        }
                    }
                }
                out
            }
            CpuWeightFormat::Q6K => {
                let nb = cols / Q6_K_BLOCK_ELEMS;
                let mut out = Vec::with_capacity(rows * nb * Q6_K_BLOCK_BYTES);
                for r in 0..rows {
                    for b in 0..nb {
                        for _ in 0..(128 + 64) {
                            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                            out.push((*seed >> 40) as u8);
                        }
                        for j in 0..16 {
                            let sc = (((r * 7 + b * 3 + j * 5) % 80) as i32 - 40) as i8;
                            out.push(sc as u8);
                        }
                        let d = f32_to_f16(0.01 + ((r + b) % 4) as f32 * 0.004).to_le_bytes();
                        out.extend_from_slice(&d);
                    }
                }
                out
            }
        }
    }

    fn scalar_dot_for_test(fmt: CpuWeightFormat, row: &[u8], x: &[f32], use_bf16_x: bool) -> f32 {
        match fmt {
            CpuWeightFormat::F32 => f32_bytes_dot_scalar(row, x),
            CpuWeightFormat::F16 => f16_dot_scalar(row, x),
            CpuWeightFormat::Bf16 => {
                if use_bf16_x {
                    let n = row.len() / 2;
                    let mut acc = 0.0f32;
                    for i in 0..n {
                        let wb = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]);
                        let xb = f32_to_bf16(x[i]);
                        acc += bf16_to_f32(wb) * bf16_to_f32(xb);
                    }
                    acc
                } else {
                    bf16_dot_scalar(row, x)
                }
            }
            CpuWeightFormat::Q8_0 => crate::kernels::q8_0_dot_scalar(row, x),
            CpuWeightFormat::Q4K => q4_k_dot_scalar(row, x),
            CpuWeightFormat::Q5K => q5_k_dot_scalar(row, x),
            CpuWeightFormat::Q6K => q6_k_dot_scalar(row, x),
            CpuWeightFormat::MxFp4 => crate::kernels::mxfp4_dot_scalar(row, x),
            CpuWeightFormat::Iq4Nl => iq4_nl_dot_scalar(row, x),
        }
    }

    #[test]
    fn compute_pool_concurrency_and_futex_idle_sleep() {
        let pool = CpuComputePool::with_cores(vec![0, 1, 2, 3]);
        assert_eq!(pool.num_threads(), 4);
        assert_eq!(pool.worker_count(), 3);

        let sum = AtomicUsize::new(0);
        pool.parallel_for(257, |slot, idx| {
            assert!(slot < 4);
            sum.fetch_add(idx + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 257 * 258 / 2);

        let mapped = pool.parallel_map(73, |i| (i * 7 + 3) as u64);
        assert_eq!(mapped.len(), 73);
        for (i, &v) in mapped.iter().enumerate() {
            assert_eq!(v, (i * 7 + 3) as u64);
        }

        let mut buf = vec![0u32; 199];
        pool.parallel_chunks_mut(&mut buf, 17, |_, start, sub| {
            for (i, slot) in sub.iter_mut().enumerate() {
                *slot = (start + i + 10) as u32;
            }
        });
        for (i, &v) in buf.iter().enumerate() {
            assert_eq!(v, (i + 10) as u32);
        }

        let deadline = std::time::Instant::now() + Duration::from_millis(300);
        while pool.sleeping_workers() < pool.worker_count() {
            assert!(
                std::time::Instant::now() < deadline,
                "CpuComputePool workers failed to enter futex sleep: {}/{}",
                pool.sleeping_workers(),
                pool.worker_count()
            );
            thread::sleep(Duration::from_millis(2));
        }
        thread::sleep(Duration::from_millis(10));
        assert_eq!(pool.sleeping_workers(), pool.worker_count());

        for tid in pool.worker_tids() {
            assert!(tid > 0);
            let stat = fs::read_to_string(format!("/proc/self/task/{tid}/stat")).unwrap();
            let after = stat.rsplit_once(')').unwrap().1;
            let state = after.split_whitespace().next().unwrap();
            assert_eq!(state, "S", "worker tid {tid} expected sleeping state S");
        }

        let mapped_after_wake = pool.parallel_map(31, |i| i * 3);
        for (i, &v) in mapped_after_wake.iter().enumerate() {
            assert_eq!(v, i * 3);
        }
    }

    #[test]
    fn tiled_gemm_dense_formats_odd_and_prime_shapes_parity() {
        let pool = CpuComputePool::with_cores(vec![0, 1, 2, 3]);
        let mut scratch = CpuGemmScratch::new();
        let mut seed = 0x1234_5678_9abc_def0u64;

        for fmt in [
            CpuWeightFormat::Bf16,
            CpuWeightFormat::F16,
            CpuWeightFormat::F32,
        ] {
            for &cols in &[1usize, 7, 15, 16, 17, 31, 32, 33, 48, 49, 64, 65, 257, 519] {
                for &rows in &[1usize, 2, 3, 4, 5, 11, 25, 53] {
                    let weights = encode_weights_for_test(&mut seed, rows, cols, fmt);
                    let rb = fmt.checked_row_bytes(cols).unwrap();
                    let bias = make_f32_vec(&mut seed, rows, 0.25);
                    for &m in &[1usize, 2, 3, 4, 5, 6, 7, 13, 29, 97] {
                        let x = make_f32_vec(&mut seed, m * cols, 0.7);
                        let use_bias = ((m + rows + cols) & 1) == 0;
                        let bias_opt = use_bias.then_some(bias.as_slice());
                        let mut out = vec![0.0f32; m * rows];
                        cpu_gemm_batch_f32_with_scratch(
                            &pool,
                            fmt,
                            &weights,
                            rows,
                            cols,
                            &x,
                            m,
                            &mut out,
                            bias_opt,
                            Some(&mut scratch),
                        );
                        let bf16_x = fmt == CpuWeightFormat::Bf16 && m >= 2 && has_avx512_bf16();
                        for ti in 0..m {
                            let xt = &x[ti * cols..(ti + 1) * cols];
                            for r in 0..rows {
                                let wr = &weights[r * rb..(r + 1) * rb];
                                let exp = scalar_dot_for_test(fmt, wr, xt, bf16_x)
                                    + if use_bias { bias[r] } else { 0.0 };
                                let got = out[ti * rows + r];
                                let diff = (exp - got).abs();
                                assert!(
                                    diff < 1e-3,
                                    "dense {fmt:?} m={m} n={rows} k={cols} ti={ti} r={r} exp={exp} got={got} diff={diff}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_gemm_quantized_formats_odd_m_n_shapes_parity() {
        let pool = CpuComputePool::with_cores(vec![0, 1, 2, 3]);
        let mut seed = 0xfeed_face_cafe_babeu64;

        for (fmt, cols_list) in [
            (CpuWeightFormat::Q8_0, &[32usize, 96, 288][..]),
            (CpuWeightFormat::MxFp4, &[32usize, 96, 288][..]),
            (CpuWeightFormat::Iq4Nl, &[32usize, 96, 288][..]),
            (CpuWeightFormat::Q4K, &[256usize, 512][..]),
            (CpuWeightFormat::Q5K, &[256usize, 512][..]),
            (CpuWeightFormat::Q6K, &[256usize, 512][..]),
        ] {
            for &cols in cols_list {
                for &rows in &[1usize, 3, 5, 13, 51] {
                    let weights = encode_weights_for_test(&mut seed, rows, cols, fmt);
                    let rb = fmt.checked_row_bytes(cols).unwrap();
                    let bias = make_f32_vec(&mut seed, rows, 0.1);
                    for &m in &[1usize, 2, 3, 4, 5, 7, 19, 50] {
                        let x = make_f32_vec(&mut seed, m * cols, 0.6);
                        let mut out = vec![0.0f32; m * rows];
                        cpu_gemm_batch_f32(
                            &pool,
                            fmt,
                            &weights,
                            rows,
                            cols,
                            &x,
                            m,
                            &mut out,
                            Some(&bias),
                        );
                        for ti in 0..m {
                            let xt = &x[ti * cols..(ti + 1) * cols];
                            for r in 0..rows {
                                let wr = &weights[r * rb..(r + 1) * rb];
                                let exp = scalar_dot_for_test(fmt, wr, xt, false) + bias[r];
                                let got = out[ti * rows + r];
                                let diff = (exp - got).abs();
                                assert!(
                                    diff < 2e-3,
                                    "quant {fmt:?} m={m} n={rows} k={cols} ti={ti} r={r} exp={exp} got={got} diff={diff}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simd_swiglu_rmsnorm_and_varlen_prefix_attention_parity() {
        let pool = CpuComputePool::with_cores(vec![0, 1, 2, 3]);
        let mut seed = 0x7788_99aa_bbcc_ddeeu64;

        let inter = 311usize;
        let m = 29usize;
        let gate_up = make_f32_vec(&mut seed, m * 2 * inter, 12.0);
        let mut sw_out = vec![0.0f32; m * inter];
        cpu_swiglu_gate_up_f32(&pool, &gate_up, inter, m, &mut sw_out);
        for t in 0..m {
            for c in 0..inter {
                let g = gate_up[t * 2 * inter + c];
                let u = gate_up[t * 2 * inter + inter + c];
                let exp = (g / (1.0f32 + (-g).exp())) * u;
                let got = sw_out[t * inter + c];
                let tol = 1e-5 * exp.abs().max(1.0);
                assert!(
                    (exp - got).abs() <= tol,
                    "swiglu mismatch g={g} u={u} exp={exp} got={got}"
                );
            }
        }

        let num_q_heads = 6usize;
        let num_kv_heads = 2usize;
        let hd = 64usize;
        let qd = num_q_heads * hd;
        let kvd = num_kv_heads * hd;
        let qkv_d = qd + 2 * kvd;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let prefix = make_f32_vec(&mut seed, 5 * qkv_d, 0.5);
        let doc0_suf = make_f32_vec(&mut seed, 4 * qkv_d, 0.5);
        let doc1_suf = make_f32_vec(&mut seed, 6 * qkv_d, 0.5);

        let mut packed = Vec::new();
        packed.extend_from_slice(&prefix);
        packed.extend_from_slice(&doc0_suf);
        packed.extend_from_slice(&doc1_suf);
        let total_toks = 5 + 4 + 6;

        let mut specs = Vec::with_capacity(total_toks);
        for t in 0..5 {
            specs.push(VarlenQuerySpec {
                q_row_idx: t,
                prefix_end: 0,
                seg_start: 0,
                seg_end: t + 1,
            });
        }
        for j in 0..4 {
            specs.push(VarlenQuerySpec {
                q_row_idx: 5 + j,
                prefix_end: 5,
                seg_start: 5,
                seg_end: 5 + j + 1,
            });
        }
        for j in 0..6 {
            specs.push(VarlenQuerySpec {
                q_row_idx: 9 + j,
                prefix_end: 5,
                seg_start: 9,
                seg_end: 9 + j + 1,
            });
        }

        let mut attn_out = vec![0.0f32; total_toks * qd];
        cpu_gqa_attention_queries_f32(
            &pool,
            &packed,
            0,
            qkv_d,
            &packed,
            qd,
            qkv_d,
            &packed,
            qd + kvd,
            qkv_d,
            &specs,
            num_q_heads,
            num_kv_heads,
            hd,
            scale,
            &mut attn_out,
        );

        let check_doc = |suf: &[f32], suf_off: usize, suf_len: usize| {
            let mut full_doc = Vec::with_capacity((5 + suf_len) * qkv_d);
            full_doc.extend_from_slice(&prefix);
            full_doc.extend_from_slice(suf);
            let doc_len = 5 + suf_len;
            for t in 0..doc_len {
                let packed_t = if t < 5 { t } else { suf_off + (t - 5) };
                for qh in 0..num_q_heads {
                    let kvh = qh / 3;
                    let q_sl = &full_doc[t * qkv_d + qh * hd..t * qkv_d + (qh + 1) * hd];
                    let mut scores = vec![0.0f32; t + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for kv_t in 0..=t {
                        let k_sl = &full_doc
                            [kv_t * qkv_d + qd + kvh * hd..kv_t * qkv_d + qd + (kvh + 1) * hd];
                        let s: f32 =
                            q_sl.iter().zip(k_sl).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                        max_s = max_s.max(s);
                        scores[kv_t] = s;
                    }
                    let mut sum_p = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_p += *s;
                    }
                    for d in 0..hd {
                        let mut exp_v = 0.0f32;
                        for (kv_t, &p) in scores.iter().enumerate() {
                            let v_val = full_doc[kv_t * qkv_d + qd + kvd + kvh * hd + d];
                            exp_v += (p / sum_p) * v_val;
                        }
                        let got_v = attn_out[packed_t * qd + qh * hd + d];
                        assert!(
                            (exp_v - got_v).abs() < 1e-5,
                            "attn mismatch t={t} qh={qh} d={d} exp={exp_v} got={got_v}"
                        );
                    }
                }
            }
        };
        check_doc(&doc0_suf, 5, 4);
        check_doc(&doc1_suf, 9, 6);
    }

    #[test]
    fn rmsnorm_row_f32_simd_short_w_and_short_out_never_oob() {
        let mut out1 = [0.0f32; 1];
        rmsnorm_row_f32_simd(&[1.0; 16], &[1.0], 1e-5, &mut out1);
        let exp1 = 1.0f32 / (1.0f32 + 1e-5).sqrt();
        assert!((out1[0] - exp1).abs() < 1e-6);

        let mut seed = 0x4242_1337_cafe_f00du64;
        let x = make_f32_vec(&mut seed, 67, 1.5);
        let w = make_f32_vec(&mut seed, 67, 0.8);
        let eps = 1e-5f32;

        for &(xn, wn, on) in &[
            (67usize, 5usize, 67usize),
            (67, 67, 7),
            (19, 67, 67),
            (67, 17, 13),
            (33, 33, 33),
            (0, 16, 16),
            (16, 0, 16),
            (16, 16, 0),
        ] {
            let n = xn.min(wn).min(on);
            let mut out = vec![-99.0f32; on];
            rmsnorm_row_f32_simd(&x[..xn], &w[..wn], eps, &mut out);
            if n > 0 {
                let sq: f32 = x[..n].iter().map(|&v| v * v).sum();
                let inv = 1.0f32 / (sq / (n as f32) + eps).sqrt();
                for i in 0..n {
                    let exp = (x[i] * inv) * w[i];
                    assert!(
                        (out[i] - exp).abs() < 1e-5,
                        "rmsnorm mismatch n={n} i={i} exp={exp} got={}",
                        out[i]
                    );
                }
            }
            for &tail in &out[n..] {
                assert_eq!(tail, -99.0);
            }
        }
    }

    #[test]
    fn k_blocked_gemm_bf16_f16_f32_odd_m_n_and_large_k_parity() {
        let pool = CpuComputePool::with_cores(vec![0, 1, 2, 3]);
        let mut scratch = CpuGemmScratch::new();
        let mut seed = 0x9988_7766_5544_3322u64;

        for fmt in [
            CpuWeightFormat::Bf16,
            CpuWeightFormat::F16,
            CpuWeightFormat::F32,
        ] {
            for &cols in &[16usize, 33, 512, 1024, 2048, 3072] {
                let rb = fmt.checked_row_bytes(cols).unwrap();
                let max_rows = 96usize;
                let max_m = 64usize;
                let weights_all = encode_weights_for_test(&mut seed, max_rows, cols, fmt);
                let bias_all = make_f32_vec(&mut seed, max_rows, 0.25);
                let x_all = make_f32_vec(&mut seed, max_m * cols, 0.5);

                for &rows in &[1usize, 3, 4, 5, 17, 96] {
                    let weights = &weights_all[..rows * rb];
                    let bias = &bias_all[..rows];
                    for &m in &[1usize, 2, 3, 4, 5, 6, 7, 13, 64] {
                        let x = &x_all[..m * cols];
                        let use_bias = ((m + rows + cols) & 1) == 0;
                        let bias_opt = use_bias.then_some(bias);
                        let mut out = vec![-77.0f32; m * rows];
                        cpu_gemm_batch_f32_with_scratch(
                            &pool,
                            fmt,
                            weights,
                            rows,
                            cols,
                            x,
                            m,
                            &mut out,
                            bias_opt,
                            Some(&mut scratch),
                        );
                        let bf16_x = fmt == CpuWeightFormat::Bf16 && m >= 2 && has_avx512_bf16();
                        let tol = if fmt == CpuWeightFormat::Bf16 {
                            2e-2f32
                        } else {
                            1e-3f32
                        };
                        for ti in 0..m {
                            let xt = &x[ti * cols..(ti + 1) * cols];
                            for r in 0..rows {
                                let wr = &weights[r * rb..(r + 1) * rb];
                                let bv = if use_bias { bias[r] } else { 0.0 };
                                let exp_exact = scalar_dot_for_test(fmt, wr, xt, false) + bv;
                                let exp_mode = scalar_dot_for_test(fmt, wr, xt, bf16_x) + bv;
                                let got = out[ti * rows + r];
                                assert!(
                                    (exp_exact - got).abs() < tol && (exp_mode - got).abs() < 1e-3,
                                    "kblock {fmt:?} m={m} n={rows} k={cols} ti={ti} r={r} exp_exact={exp_exact} exp_mode={exp_mode} got={got}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn blocked_gqa_flash_attention_and_qknorm_rope_parity() {
        let pool1 = CpuComputePool::with_cores(vec![0]);
        let pool4 = CpuComputePool::with_cores(vec![0, 1, 2, 3]);
        let mut seed = 0x5152_5354_5556_5758u64;

        for &hd in &[64usize, 128, 72] {
            let scale = 1.0f32 / (hd as f32).sqrt();
            let n_kvh = 2usize;
            for &gqa_ratio in &[1usize, 2, 3, 4] {
                let n_qh = n_kvh * gqa_ratio;
                let qd = n_qh * hd;
                let kvd = n_kvh * hd;
                let stride = qd + 2 * kvd;

                for &(prefix_len, seq_len) in &[
                    (0usize, 1usize),
                    (0, 5),
                    (0, 15),
                    (0, 16),
                    (0, 17),
                    (5, 16),
                    (17, 128),
                    (19, 535),
                ] {
                    let gap = if prefix_len > 0 { 3usize } else { 0usize };
                    let total_rows = prefix_len + gap + seq_len;
                    let qkv = make_f32_vec(&mut seed, total_rows * stride, 0.45);
                    let seg_start = prefix_len + gap;
                    let seg_end = seg_start + seq_len;

                    let mut query_indices = vec![seg_end - 1];
                    if seq_len >= 4 {
                        query_indices.push(seg_start);
                        query_indices.push(seg_start + seq_len / 2);
                    }
                    if prefix_len > 0 {
                        query_indices.push(prefix_len - 1);
                    }

                    let specs: Vec<VarlenQuerySpec> = query_indices
                        .iter()
                        .map(|&row| {
                            if row < prefix_len {
                                VarlenQuerySpec {
                                    q_row_idx: row,
                                    prefix_end: 0,
                                    seg_start: 0,
                                    seg_end: row + 1,
                                }
                            } else {
                                VarlenQuerySpec {
                                    q_row_idx: row,
                                    prefix_end: prefix_len,
                                    seg_start,
                                    seg_end: row + 1,
                                }
                            }
                        })
                        .collect();

                    let mut out1 = vec![0.0f32; specs.len() * qd];
                    let mut out4 = vec![0.0f32; specs.len() * qd];
                    cpu_gqa_attention_queries_f32(
                        &pool1,
                        &qkv,
                        0,
                        stride,
                        &qkv,
                        qd,
                        stride,
                        &qkv,
                        qd + kvd,
                        stride,
                        &specs,
                        n_qh,
                        n_kvh,
                        hd,
                        scale,
                        &mut out1,
                    );
                    cpu_gqa_attention_queries_f32(
                        &pool4,
                        &qkv,
                        0,
                        stride,
                        &qkv,
                        qd,
                        stride,
                        &qkv,
                        qd + kvd,
                        stride,
                        &specs,
                        n_qh,
                        n_kvh,
                        hd,
                        scale,
                        &mut out4,
                    );

                    for (qi, spec) in specs.iter().enumerate() {
                        let mut kv_rows = Vec::new();
                        if spec.prefix_end > 0 {
                            kv_rows.extend(0..spec.prefix_end);
                        }
                        kv_rows.extend(spec.seg_start..spec.seg_end);

                        for qh in 0..n_qh {
                            let kvh = qh / gqa_ratio;
                            let q_sl = &qkv[spec.q_row_idx * stride + qh * hd
                                ..spec.q_row_idx * stride + (qh + 1) * hd];
                            let mut max_s = f32::NEG_INFINITY;
                            let mut scores = Vec::with_capacity(kv_rows.len());
                            for &kt in &kv_rows {
                                let k_sl = &qkv[kt * stride + qd + kvh * hd
                                    ..kt * stride + qd + (kvh + 1) * hd];
                                let s = q_sl
                                    .iter()
                                    .zip(k_sl)
                                    .map(|(&a, &b)| (a as f64) * (b as f64))
                                    .sum::<f64>() as f32
                                    * scale;
                                max_s = max_s.max(s);
                                scores.push(s);
                            }
                            let mut sum_p = 0.0f64;
                            let probs: Vec<f64> = scores
                                .iter()
                                .map(|&s| {
                                    let p = ((s - max_s) as f64).exp();
                                    sum_p += p;
                                    p
                                })
                                .collect();
                            for d in 0..hd {
                                let mut exp_v = 0.0f64;
                                for (idx, &kt) in kv_rows.iter().enumerate() {
                                    let vv = qkv[kt * stride + qd + kvd + kvh * hd + d] as f64;
                                    exp_v += (probs[idx] / sum_p) * vv;
                                }
                                let exp_f32 = exp_v as f32;
                                let g1 = out1[qi * qd + qh * hd + d];
                                let g4 = out4[qi * qd + qh * hd + d];
                                assert!(
                                    (exp_f32 - g1).abs() < 1e-5 && (exp_f32 - g4).abs() < 1e-5,
                                    "flash attn hd={hd} gqa={gqa_ratio} pre={prefix_len} seq={seq_len} qi={qi} qh={qh} d={d} exp={exp_f32} g1={g1} g4={g4}"
                                );
                            }
                        }
                    }
                }
            }
        }

        for &hd in &[64usize, 128, 70] {
            let half = hd / 2;
            let inv_freq: Vec<f64> = (0..half)
                .map(|i| 10000.0f64.powf(-2.0 * (i as f64) / (hd as f64)))
                .collect();
            let mut cos_t = Vec::new();
            let mut sin_t = Vec::new();
            precompute_rope_cos_sin_f32(&inv_freq, 16, &mut cos_t, &mut sin_t);
            let n_toks = 9usize;
            let n_qh = 4usize;
            let n_kvh = 2usize;
            let stride = (n_qh + 2 * n_kvh) * hd;
            let positions: Vec<usize> = (0..n_toks).map(|i| (i * 3) % 17).collect();
            let qn = make_f32_vec(&mut seed, hd, 1.0);
            let kn = make_f32_vec(&mut seed, hd, 1.0);

            for interleaved in [false, true] {
                for use_norm in [false, true] {
                    let orig = make_f32_vec(&mut seed, n_toks * stride, 0.8);
                    let mut fast = orig.clone();
                    cpu_qknorm_rope_qkv_f32(
                        &pool4,
                        &mut fast,
                        stride,
                        n_toks,
                        n_qh,
                        n_kvh,
                        hd,
                        use_norm.then_some(qn.as_slice()),
                        use_norm.then_some(kn.as_slice()),
                        1e-6,
                        &positions,
                        &cos_t,
                        &sin_t,
                        half,
                        interleaved,
                    );
                    let mut exp = orig.clone();
                    for (t, &pos) in positions.iter().enumerate() {
                        let row = &mut exp[t * stride..(t + 1) * stride];
                        let cr = &cos_t[pos * half..(pos + 1) * half];
                        let sr = &sin_t[pos * half..(pos + 1) * half];
                        for h in 0..(n_qh + n_kvh) {
                            let sl = &mut row[h * hd..(h + 1) * hd];
                            if use_norm {
                                let nw = if h < n_qh { &qn } else { &kn };
                                let sq: f32 = sl.iter().map(|&v| v * v).sum();
                                let inv = 1.0f32 / (sq / (hd as f32) + 1e-6).sqrt();
                                for i in 0..hd {
                                    sl[i] = (sl[i] * inv) * nw[i];
                                }
                            }
                            if interleaved {
                                for i in 0..half {
                                    let x0 = sl[2 * i];
                                    let x1 = sl[2 * i + 1];
                                    sl[2 * i] = x0 * cr[i] - x1 * sr[i];
                                    sl[2 * i + 1] = x0 * sr[i] + x1 * cr[i];
                                }
                            } else {
                                for i in 0..half {
                                    let x0 = sl[i];
                                    let x1 = sl[i + half];
                                    sl[i] = x0 * cr[i] - x1 * sr[i];
                                    sl[i + half] = x0 * sr[i] + x1 * cr[i];
                                }
                            }
                        }
                    }
                    for (i, (&g, &e)) in fast.iter().zip(exp.iter()).enumerate() {
                        assert!(
                            (g - e).abs() < 1e-5,
                            "rope mismatch hd={hd} inter={interleaved} norm={use_norm} i={i} got={g} exp={e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gqa_attention_empty_kv_ranges_zeroes_output_safely() {
        let pool = CpuComputePool::with_cores(vec![0]);
        let q = [1.0f32; 32];
        let mut out = [7.5f32; 32];
        let specs = [VarlenQuerySpec {
            q_row_idx: 0,
            prefix_end: 0,
            seg_start: 0,
            seg_end: 0,
        }];
        cpu_gqa_attention_queries_f32(
            &pool,
            &q,
            0,
            32,
            &[],
            0,
            32,
            &[],
            0,
            32,
            &specs,
            2,
            2,
            16,
            0.25,
            &mut out,
        );
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    #[should_panic]
    fn gqa_attention_panics_on_unaligned_head_counts() {
        let pool = CpuComputePool::with_cores(vec![0]);
        let q = vec![0.0f32; 5 * 16];
        let kv = vec![0.0f32; 2 * 16];
        let mut out = vec![0.0f32; 5 * 16];
        let specs = [VarlenQuerySpec {
            q_row_idx: 0,
            prefix_end: 0,
            seg_start: 0,
            seg_end: 1,
        }];
        cpu_gqa_attention_queries_f32(
            &pool, &q, 0, 80, &kv, 0, 32, &kv, 0, 32, &specs, 5, 2, 16, 0.25, &mut out,
        );
    }

    #[test]
    fn compute_pool_caldera_cpu_threads_cap_and_invalid_env() {
        use crate::pool::{is_hypervisor, parse_cpu_threads_cap};

        assert_eq!(parse_cpu_threads_cap(None), None);
        assert_eq!(parse_cpu_threads_cap(Some("")), None);
        assert_eq!(parse_cpu_threads_cap(Some("0")), None);
        assert_eq!(parse_cpu_threads_cap(Some("-4")), None);
        assert_eq!(parse_cpu_threads_cap(Some("invalid")), None);
        assert_eq!(parse_cpu_threads_cap(Some(" 8 ")), Some(8));
        assert_eq!(is_hypervisor(), is_hypervisor());

        struct EnvGuard(Option<String>);
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                unsafe {
                    match &self.0 {
                        Some(v) => std::env::set_var("CALDERA_CPU_THREADS", v),
                        None => std::env::remove_var("CALDERA_CPU_THREADS"),
                    }
                }
            }
        }
        let _guard = EnvGuard(std::env::var("CALDERA_CPU_THREADS").ok());
        let allowed_len = caldera_hal::allowed_cpu_set().len().max(1);

        unsafe {
            std::env::set_var("CALDERA_CPU_THREADS", "1");
        }
        let p1 = CpuComputePool::from_allowed_cpus();
        assert_eq!(p1.num_threads(), 1);
        assert_eq!(p1.worker_count(), 0);
        assert_eq!(p1.parallel_map(17, |i| i + 5), (5..22).collect::<Vec<_>>());

        if allowed_len >= 2 {
            unsafe {
                std::env::set_var("CALDERA_CPU_THREADS", "2");
            }
            let p2 = CpuComputePool::for_allowed_cpus();
            assert_eq!(p2.num_threads(), 2);
            assert_eq!(p2.worker_count(), 1);
            assert_eq!(p2.worker_tids().len(), 1);
            assert_eq!(
                p2.parallel_map(33, |i| i * 2),
                (0..33).map(|i| i * 2).collect::<Vec<_>>()
            );
        }

        for bad in ["0", "", "not_a_number", "-1"] {
            unsafe {
                std::env::set_var("CALDERA_CPU_THREADS", bad);
            }
            let pb = CpuComputePool::from_allowed_cpus();
            assert_eq!(pb.num_threads(), allowed_len);
        }

        unsafe {
            std::env::set_var("CALDERA_CPU_THREADS", "99999");
        }
        let pmax = CpuComputePool::from_allowed_cpus();
        assert_eq!(pmax.num_threads(), allowed_len);
    }
}
