use crate::CpuError;

pub const MXFP4_BLOCK_ELEMS: usize = 32;
pub const MXFP4_BLOCK_BYTES: usize = 17;
pub const Q8_0_BLOCK_ELEMS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q4_K_BLOCK_ELEMS: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q5_K_BLOCK_ELEMS: usize = 256;
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q6_K_BLOCK_ELEMS: usize = 256;
pub const Q6_K_BLOCK_BYTES: usize = 210;

pub const MISTRAL5_MOE_LATENT_DIM: usize = 768;
pub const MISTRAL5_MOE_HIDDEN_DIM: usize = 4096;
pub const MISTRAL5_MOE_CLAMP: f32 = 16.0;
pub const MISTRAL5_EXPERT_UP_BYTES: usize =
    MISTRAL5_MOE_HIDDEN_DIM * (MISTRAL5_MOE_LATENT_DIM / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
pub const MISTRAL5_EXPERT_DOWN_BYTES: usize =
    MISTRAL5_MOE_LATENT_DIM * (MISTRAL5_MOE_HIDDEN_DIM / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
pub const MISTRAL5_EXPERT_BLOB_BYTES: usize = MISTRAL5_EXPERT_UP_BYTES + MISTRAL5_EXPERT_DOWN_BYTES;

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const fn build_e8m0_half_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    lut[0] = f32::from_bits(0x0020_0000);
    let mut i = 1usize;
    while i < 255 {
        lut[i] = f32::from_bits((i as u32) << 23) * 0.5;
        i += 1;
    }
    lut[255] = f32::NAN;
    lut
}

static E8M0_HALF_LUT: [f32; 256] = build_e8m0_half_lut();

#[inline]
pub fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000)
    } else if e == 255 {
        f32::NAN
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127u32 - 14u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 0x1f {
        let f32_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7f80_0000 | f32_mant);
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        let q = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7c00 | q;
    }
    let unb = exp - 127 + 15;
    if unb >= 31 {
        return sign | 0x7c00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - unb);
        let round = (m + 0x0000_1000 + ((m >> 13) & 1)) >> 13;
        return sign | (round as u16);
    }
    let round = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if (round & 0x0080_0000) != 0 {
        let next_exp = unb + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((unb as u16) << 10) | ((round >> 13) as u16)
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

#[inline]
pub fn relu2_clamped(z: f32, clamp: f32) -> f32 {
    if z <= 0.0 || clamp <= 0.0 {
        return 0.0;
    }
    let u = z / clamp;
    let t = if u <= 3.0 {
        let u2 = u * u;
        let num = u * (135135.0 + u2 * (17325.0 + u2 * (378.0 + u2)));
        let den = 135135.0 + u2 * (62370.0 + u2 * (3150.0 + 28.0 * u2));
        num / den
    } else if u >= 9.02 {
        1.0
    } else {
        u.tanh()
    };
    let v = clamp * t;
    v * v
}

pub fn has_avxvnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avxvnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn has_avx512f() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub(crate) fn has_avx512_base() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx512_base() && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn has_avx512_bf16() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx512_base() && std::arch::is_x86_feature_detected!("avx512bf16")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hsum512_ps(v: std::arch::x86_64::__m512) -> f32 {
    std::arch::x86_64::_mm512_reduce_add_ps(v)
}

pub fn mxfp4_dot_scalar(blocks: &[u8], x: &[f32]) -> f32 {
    let n_blocks = blocks.len() / MXFP4_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * MXFP4_BLOCK_ELEMS);
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let base = b * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(blocks[base]);
        let xb = &x[b * MXFP4_BLOCK_ELEMS..(b + 1) * MXFP4_BLOCK_ELEMS];
        let mut block_acc = 0.0f32;
        for i in 0..16 {
            let byte = blocks[base + 1 + i];
            let lo = E2M1_LUT[(byte & 0x0f) as usize];
            let hi = E2M1_LUT[(byte >> 4) as usize];
            block_acc += lo * xb[i];
            block_acc += hi * xb[i + 16];
        }
        acc += block_acc * scale;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mxfp4_dot_avx2_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / MXFP4_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * MXFP4_BLOCK_ELEMS);
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let bp0 = blocks.as_ptr();
        let xp0 = x.as_ptr();
        let lut_ptr = E8M0_HALF_LUT.as_ptr();
        for b in 0..n_blocks {
            let bp = bp0.add(b * MXFP4_BLOCK_BYTES);
            let v_scale = _mm256_broadcast_ss(&*lut_ptr.add(*bp as usize));
            let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
            let lo_nib = _mm_and_si128(raw, v_mask);
            let hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask);
            let q_lo = _mm_shuffle_epi8(v_lut, lo_nib);
            let q_hi = _mm_shuffle_epi8(v_lut, hi_nib);
            let xp = xp0.add(b * MXFP4_BLOCK_ELEMS);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));

            let b0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xp));
            let b1 = _mm256_mul_ps(f1, _mm256_loadu_ps(xp.add(8)));
            let b0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp.add(16)), b0);
            let b1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp.add(24)), b1);

            acc0 = _mm256_fmadd_ps(b0, v_scale, acc0);
            acc1 = _mm256_fmadd_ps(b1, v_scale, acc1);
        }
        hsum256_ps(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_256_ps(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
    v2: std::arch::x86_64::__m256,
    v3: std::arch::x86_64::__m256,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let h01 = _mm256_hadd_ps(v0, v1);
    let h23 = _mm256_hadd_ps(v2, v3);
    let s = _mm256_hadd_ps(h01, h23);
    let lo = _mm256_castps256_ps128(s);
    let hi = _mm256_extractf128_ps(s, 1);
    let sum = _mm_add_ps(lo, hi);
    let mut out = [0.0f32; 4];
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), sum);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn mxfp4_matvec_rows_avx2_inner(
    weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
    clamp: f32,
    weight_scale: f32,
    apply_relu2: bool,
) {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * MXFP4_BLOCK_ELEMS);
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let xp0 = x.as_ptr();
        let lut_ptr = E8M0_HALF_LUT.as_ptr();

        let mut r = 0usize;
        while r + 4 <= n_rows {
            let p0_base = weights.add(r * row_bytes);
            let p1_base = p0_base.add(row_bytes);
            let p2_base = p1_base.add(row_bytes);
            let p3_base = p2_base.add(row_bytes);

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();

            if n_blocks <= 32 && r + 8 <= n_rows {
                let pf_next = weights.add((r + 4) * row_bytes);
                _mm_prefetch(pf_next as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_next.add(row_bytes) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_next.add(row_bytes * 2) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pf_next.add(row_bytes * 3) as *const i8, _MM_HINT_T0);
            }
            let mut off = 0usize;
            for b in 0..n_blocks {
                let xp = xp0.add(b * MXFP4_BLOCK_ELEMS);
                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let x2 = _mm256_loadu_ps(xp.add(16));
                let x3 = _mm256_loadu_ps(xp.add(24));

                if (b & 3) == 0 && b + 8 < n_blocks {
                    let pf = off + 8 * MXFP4_BLOCK_BYTES;
                    _mm_prefetch(p0_base.add(pf) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p1_base.add(pf) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p2_base.add(pf) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p3_base.add(pf) as *const i8, _MM_HINT_T0);
                }

                macro_rules! step_row {
                    ($base:expr, $acc:ident) => {{
                        let bp = $base.add(off);
                        let v_sc = _mm256_broadcast_ss(&*lut_ptr.add(*bp as usize));
                        let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
                        let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                        let q_hi =
                            _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
                        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
                        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
                        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
                        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
                        let s0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
                        let s1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
                        $acc = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), v_sc, $acc);
                    }};
                }

                step_row!(p0_base, acc0);
                step_row!(p1_base, acc1);
                step_row!(p2_base, acc2);
                step_row!(p3_base, acc3);
                off += MXFP4_BLOCK_BYTES;
            }

            let d = hsum4_256_ps(acc0, acc1, acc2, acc3);
            if apply_relu2 {
                *out.add(r) = relu2_clamped(d[0], clamp);
                *out.add(r + 1) = relu2_clamped(d[1], clamp);
                *out.add(r + 2) = relu2_clamped(d[2], clamp);
                *out.add(r + 3) = relu2_clamped(d[3], clamp);
            } else {
                *out.add(r) = d[0] * weight_scale;
                *out.add(r + 1) = d[1] * weight_scale;
                *out.add(r + 2) = d[2] * weight_scale;
                *out.add(r + 3) = d[3] * weight_scale;
            }
            r += 4;
        }

        while r < n_rows {
            let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
            let d = mxfp4_dot_avx2_inner(row, x);
            *out.add(r) = if apply_relu2 {
                relu2_clamped(d, clamp)
            } else {
                d * weight_scale
            };
            r += 1;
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
unsafe fn mxfp4_dot_avx512_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / MXFP4_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * MXFP4_BLOCK_ELEMS);
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let mut acc = _mm512_setzero_ps();
        let bp0 = blocks.as_ptr();
        let xp0 = x.as_ptr();
        let lut_ptr = E8M0_HALF_LUT.as_ptr();
        for b in 0..n_blocks {
            let bp = bp0.add(b * MXFP4_BLOCK_BYTES);
            let v_scale = _mm512_set1_ps(*lut_ptr.add(*bp as usize));
            let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
            let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
            let q_hi = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
            let xp = xp0.add(b * MXFP4_BLOCK_ELEMS);
            let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
            let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
            let prod = _mm512_fmadd_ps(
                f_hi,
                _mm512_loadu_ps(xp.add(16)),
                _mm512_mul_ps(f_lo, _mm512_loadu_ps(xp)),
            );
            acc = _mm512_fmadd_ps(prod, v_scale, acc);
        }
        hsum512_ps(acc)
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
unsafe fn mxfp4_matvec_rows_avx512_inner(
    weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
    clamp: f32,
    weight_scale: f32,
    apply_relu2: bool,
) {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * MXFP4_BLOCK_ELEMS);
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let xp0 = x.as_ptr();
        let lut_ptr = E8M0_HALF_LUT.as_ptr();

        let mut r = 0usize;
        while r + 4 <= n_rows {
            let p0_base = weights.add(r * row_bytes);
            let p1_base = p0_base.add(row_bytes);
            let p2_base = p1_base.add(row_bytes);
            let p3_base = p2_base.add(row_bytes);

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();

            let mut off = 0usize;
            for b in 0..n_blocks {
                let xp = xp0.add(b * MXFP4_BLOCK_ELEMS);
                let x_lo = _mm512_loadu_ps(xp);
                let x_hi = _mm512_loadu_ps(xp.add(16));

                macro_rules! step_row512 {
                    ($base:expr, $acc:ident) => {{
                        let bp = $base.add(off);
                        let v_sc = _mm512_set1_ps(*lut_ptr.add(*bp as usize));
                        let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
                        let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                        let q_hi =
                            _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
                        let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
                        let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
                        let prod = _mm512_fmadd_ps(f_hi, x_hi, _mm512_mul_ps(f_lo, x_lo));
                        $acc = _mm512_fmadd_ps(prod, v_sc, $acc);
                    }};
                }

                step_row512!(p0_base, acc0);
                step_row512!(p1_base, acc1);
                step_row512!(p2_base, acc2);
                step_row512!(p3_base, acc3);
                off += MXFP4_BLOCK_BYTES;
            }

            let d = [
                hsum512_ps(acc0),
                hsum512_ps(acc1),
                hsum512_ps(acc2),
                hsum512_ps(acc3),
            ];
            for (k, &dv) in d.iter().enumerate() {
                *out.add(r + k) = if apply_relu2 {
                    relu2_clamped(dv, clamp)
                } else {
                    dv * weight_scale
                };
            }
            r += 4;
        }

        while r < n_rows {
            let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
            let d = mxfp4_dot_avx512_inner(row, x);
            *out.add(r) = if apply_relu2 {
                relu2_clamped(d, clamp)
            } else {
                d * weight_scale
            };
            r += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mxfp4_matvec_rows_fast(
    weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
    clamp: f32,
    weight_scale: f32,
    apply_relu2: bool,
) {
    if n_rows == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            unsafe {
                mxfp4_matvec_rows_avx512_inner(
                    weights,
                    row_bytes,
                    x,
                    out,
                    n_rows,
                    clamp,
                    weight_scale,
                    apply_relu2,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                mxfp4_matvec_rows_avx2_inner(
                    weights,
                    row_bytes,
                    x,
                    out,
                    n_rows,
                    clamp,
                    weight_scale,
                    apply_relu2,
                );
            }
            return;
        }
    }
    for r in 0..n_rows {
        let row = unsafe { std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes) };
        let d = mxfp4_dot_scalar(row, x);
        unsafe {
            *out.add(r) = if apply_relu2 {
                relu2_clamped(d, clamp)
            } else {
                d * weight_scale
            };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mxfp4_matmul_rows_avx2_inner(
    weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
    clamp: f32,
    weight_scale: f32,
    apply_relu2: bool,
) {
    use std::arch::x86_64::*;
    if n_rows == 0 || batch == 0 {
        return;
    }
    let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let lut_ptr = E8M0_HALF_LUT.as_ptr();
        let v_zero = _mm256_setzero_ps();

        let mut r_base = 0usize;
        while r_base < n_rows {
            let r_end = (r_base + 4).min(n_rows);
            let mut t_base = 0usize;
            while t_base < batch {
                let rem = batch - t_base;
                if rem >= 4 {
                    let x0_base = x_base.add(t_base * x_stride);
                    let x1_base = x_base.add((t_base + 1) * x_stride);
                    let x2_base = x_base.add((t_base + 2) * x_stride);
                    let x3_base = x_base.add((t_base + 3) * x_stride);
                    for r in r_base..r_end {
                        let p_base = weights.add(r * row_bytes);
                        if n_blocks <= 32 && r + 2 < n_rows {
                            let pn = weights.add((r + 2) * row_bytes);
                            _mm_prefetch(pn as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn.wrapping_add(128) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn.wrapping_add(256) as *const i8, _MM_HINT_T0);
                        }
                        let mut acc0 = _mm256_setzero_ps();
                        let mut acc1 = _mm256_setzero_ps();
                        let mut acc2 = _mm256_setzero_ps();
                        let mut acc3 = _mm256_setzero_ps();
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            if (b & 3) == 0 && b + 8 < n_blocks {
                                _mm_prefetch(
                                    p_base.add(off + 8 * MXFP4_BLOCK_BYTES) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            let bp = p_base.add(off);
                            let v_sc = _mm256_broadcast_ss(&*lut_ptr.add(*bp as usize));
                            let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
                            let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                            let q_hi = _mm_shuffle_epi8(
                                v_lut,
                                _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask),
                            );
                            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
                            let f1 =
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
                            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
                            let f3 =
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            macro_rules! step_tok {
                                ($xb:expr, $acc:ident) => {{
                                    let xp = $xb.add(x_off);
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
                                    $acc = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), v_sc, $acc);
                                }};
                            }
                            step_tok!(x0_base, acc0);
                            step_tok!(x1_base, acc1);
                            step_tok!(x2_base, acc2);
                            step_tok!(x3_base, acc3);
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d = hsum4_256_ps(acc0, acc1, acc2, acc3);
                        for (ti, &dv) in d.iter().enumerate() {
                            *out_base.add((t_base + ti) * out_stride + r) = if apply_relu2 {
                                relu2_clamped(dv, clamp)
                            } else {
                                dv * weight_scale
                            };
                        }
                    }
                    t_base += 4;
                } else if rem == 3 {
                    let x0_base = x_base.add(t_base * x_stride);
                    let x1_base = x_base.add((t_base + 1) * x_stride);
                    let x2_base = x_base.add((t_base + 2) * x_stride);
                    for r in r_base..r_end {
                        let p_base = weights.add(r * row_bytes);
                        if n_blocks <= 32 && r + 2 < n_rows {
                            let pn = weights.add((r + 2) * row_bytes);
                            _mm_prefetch(pn as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn.wrapping_add(128) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn.wrapping_add(256) as *const i8, _MM_HINT_T0);
                        }
                        let mut acc0 = _mm256_setzero_ps();
                        let mut acc1 = _mm256_setzero_ps();
                        let mut acc2 = _mm256_setzero_ps();
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            if (b & 3) == 0 && b + 8 < n_blocks {
                                _mm_prefetch(
                                    p_base.add(off + 8 * MXFP4_BLOCK_BYTES) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            let bp = p_base.add(off);
                            let v_sc = _mm256_broadcast_ss(&*lut_ptr.add(*bp as usize));
                            let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
                            let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                            let q_hi = _mm_shuffle_epi8(
                                v_lut,
                                _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask),
                            );
                            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
                            let f1 =
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
                            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
                            let f3 =
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            macro_rules! step_tok {
                                ($xb:expr, $acc:ident) => {{
                                    let xp = $xb.add(x_off);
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
                                    $acc = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), v_sc, $acc);
                                }};
                            }
                            step_tok!(x0_base, acc0);
                            step_tok!(x1_base, acc1);
                            step_tok!(x2_base, acc2);
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d = hsum4_256_ps(acc0, acc1, acc2, v_zero);
                        for (ti, &dv) in d.iter().take(3).enumerate() {
                            *out_base.add((t_base + ti) * out_stride + r) = if apply_relu2 {
                                relu2_clamped(dv, clamp)
                            } else {
                                dv * weight_scale
                            };
                        }
                    }
                    t_base += 3;
                } else if rem == 2 {
                    let x0_base = x_base.add(t_base * x_stride);
                    let x1_base = x_base.add((t_base + 1) * x_stride);
                    let mut r = r_base;
                    while r + 2 <= r_end {
                        let p0_base = weights.add(r * row_bytes);
                        let p1_base = p0_base.add(row_bytes);
                        if n_blocks <= 32 && r + 4 <= n_rows {
                            let pn0 = weights.add((r + 2) * row_bytes);
                            let pn1 = pn0.add(row_bytes);
                            _mm_prefetch(pn0 as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn0.wrapping_add(128) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn1 as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn1.wrapping_add(128) as *const i8, _MM_HINT_T0);
                        }
                        let mut acc00 = _mm256_setzero_ps();
                        let mut acc01 = _mm256_setzero_ps();
                        let mut acc10 = _mm256_setzero_ps();
                        let mut acc11 = _mm256_setzero_ps();
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            if (b & 3) == 0 && b + 8 < n_blocks {
                                let pf = off + 8 * MXFP4_BLOCK_BYTES;
                                _mm_prefetch(p0_base.add(pf) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(p1_base.add(pf) as *const i8, _MM_HINT_T0);
                            }
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            let xp0 = x0_base.add(x_off);
                            let xp1 = x1_base.add(x_off);
                            let x0_0 = _mm256_loadu_ps(xp0);
                            let x0_1 = _mm256_loadu_ps(xp0.add(8));
                            let x0_2 = _mm256_loadu_ps(xp0.add(16));
                            let x0_3 = _mm256_loadu_ps(xp0.add(24));
                            let x1_0 = _mm256_loadu_ps(xp1);
                            let x1_1 = _mm256_loadu_ps(xp1.add(8));
                            let x1_2 = _mm256_loadu_ps(xp1.add(16));
                            let x1_3 = _mm256_loadu_ps(xp1.add(24));
                            macro_rules! step_row2 {
                                ($pb:expr, $a0:ident, $a1:ident) => {{
                                    let bp = $pb.add(off);
                                    let v_sc = _mm256_broadcast_ss(&*lut_ptr.add(*bp as usize));
                                    let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
                                    let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                                    let q_hi = _mm_shuffle_epi8(
                                        v_lut,
                                        _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask),
                                    );
                                    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
                                    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                        _mm_srli_si128(q_lo, 8),
                                    ));
                                    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
                                    let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                        _mm_srli_si128(q_hi, 8),
                                    ));
                                    let s00 = _mm256_fmadd_ps(f2, x0_2, _mm256_mul_ps(f0, x0_0));
                                    let s01 = _mm256_fmadd_ps(f3, x0_3, _mm256_mul_ps(f1, x0_1));
                                    $a0 = _mm256_fmadd_ps(_mm256_add_ps(s00, s01), v_sc, $a0);
                                    let s10 = _mm256_fmadd_ps(f2, x1_2, _mm256_mul_ps(f0, x1_0));
                                    let s11 = _mm256_fmadd_ps(f3, x1_3, _mm256_mul_ps(f1, x1_1));
                                    $a1 = _mm256_fmadd_ps(_mm256_add_ps(s10, s11), v_sc, $a1);
                                }};
                            }
                            step_row2!(p0_base, acc00, acc01);
                            step_row2!(p1_base, acc10, acc11);
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d = hsum4_256_ps(acc00, acc01, acc10, acc11);
                        if apply_relu2 {
                            *out_base.add(t_base * out_stride + r) = relu2_clamped(d[0], clamp);
                            *out_base.add((t_base + 1) * out_stride + r) =
                                relu2_clamped(d[1], clamp);
                            *out_base.add(t_base * out_stride + r + 1) = relu2_clamped(d[2], clamp);
                            *out_base.add((t_base + 1) * out_stride + r + 1) =
                                relu2_clamped(d[3], clamp);
                        } else {
                            *out_base.add(t_base * out_stride + r) = d[0] * weight_scale;
                            *out_base.add((t_base + 1) * out_stride + r) = d[1] * weight_scale;
                            *out_base.add(t_base * out_stride + r + 1) = d[2] * weight_scale;
                            *out_base.add((t_base + 1) * out_stride + r + 1) = d[3] * weight_scale;
                        }
                        r += 2;
                    }
                    while r < r_end {
                        let p_base = weights.add(r * row_bytes);
                        let mut acc0 = _mm256_setzero_ps();
                        let mut acc1 = _mm256_setzero_ps();
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            let bp = p_base.add(off);
                            let v_sc = _mm256_broadcast_ss(&*lut_ptr.add(*bp as usize));
                            let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
                            let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                            let q_hi = _mm_shuffle_epi8(
                                v_lut,
                                _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask),
                            );
                            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
                            let f1 =
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
                            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
                            let f3 =
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            let xp0 = x0_base.add(x_off);
                            let s00 = _mm256_fmadd_ps(
                                f2,
                                _mm256_loadu_ps(xp0.add(16)),
                                _mm256_mul_ps(f0, _mm256_loadu_ps(xp0)),
                            );
                            let s01 = _mm256_fmadd_ps(
                                f3,
                                _mm256_loadu_ps(xp0.add(24)),
                                _mm256_mul_ps(f1, _mm256_loadu_ps(xp0.add(8))),
                            );
                            acc0 = _mm256_fmadd_ps(_mm256_add_ps(s00, s01), v_sc, acc0);
                            let xp1 = x1_base.add(x_off);
                            let s10 = _mm256_fmadd_ps(
                                f2,
                                _mm256_loadu_ps(xp1.add(16)),
                                _mm256_mul_ps(f0, _mm256_loadu_ps(xp1)),
                            );
                            let s11 = _mm256_fmadd_ps(
                                f3,
                                _mm256_loadu_ps(xp1.add(24)),
                                _mm256_mul_ps(f1, _mm256_loadu_ps(xp1.add(8))),
                            );
                            acc1 = _mm256_fmadd_ps(_mm256_add_ps(s10, s11), v_sc, acc1);
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d = hsum4_256_ps(acc0, acc1, v_zero, v_zero);
                        for (ti, &dv) in d.iter().take(2).enumerate() {
                            *out_base.add((t_base + ti) * out_stride + r) = if apply_relu2 {
                                relu2_clamped(dv, clamp)
                            } else {
                                dv * weight_scale
                            };
                        }
                        r += 1;
                    }
                    t_base += 2;
                } else {
                    let x_slice = std::slice::from_raw_parts(
                        x_base.add(t_base * x_stride),
                        n_blocks * MXFP4_BLOCK_ELEMS,
                    );
                    mxfp4_matvec_rows_avx2_inner(
                        weights.add(r_base * row_bytes),
                        row_bytes,
                        x_slice,
                        out_base.add(t_base * out_stride + r_base),
                        r_end - r_base,
                        clamp,
                        weight_scale,
                        apply_relu2,
                    );
                    t_base += 1;
                }
            }
            r_base = r_end;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512vl")]
#[inline]
unsafe fn hsum4_512_ps(
    v0: std::arch::x86_64::__m512,
    v1: std::arch::x86_64::__m512,
    v2: std::arch::x86_64::__m512,
    v3: std::arch::x86_64::__m512,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let fold = |v: __m512| -> __m256 {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
        _mm256_add_ps(lo, hi)
    };
    unsafe { hsum4_256_ps(fold(v0), fold(v1), fold(v2), fold(v3)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mxfp4_matmul_rows_avx512_inner(
    weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
    clamp: f32,
    weight_scale: f32,
    apply_relu2: bool,
) {
    use std::arch::x86_64::*;
    if n_rows == 0 || batch == 0 {
        return;
    }
    let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let lut_ptr = E8M0_HALF_LUT.as_ptr();
        let v_zero = _mm512_setzero_ps();

        macro_rules! decode_blk512 {
            ($bp:expr) => {{
                let bp_cur = $bp;
                let v_sc = _mm512_set1_ps(*lut_ptr.add(*bp_cur as usize));
                let raw = _mm_loadu_si128(bp_cur.add(1) as *const __m128i);
                let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                let q_hi = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
                let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
                let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
                (v_sc, f_lo, f_hi)
            }};
        }

        macro_rules! store_row_tokens {
            ($r_idx:expr, $t0:expr, $d:expr, $cnt:expr) => {{
                for (ti, &dv) in $d.iter().take($cnt).enumerate() {
                    *out_base.add(($t0 + ti) * out_stride + $r_idx) = if apply_relu2 {
                        relu2_clamped(dv, clamp)
                    } else {
                        dv * weight_scale
                    };
                }
            }};
        }

        let mut r_base = 0usize;
        while r_base < n_rows {
            let r_end = (r_base + 4).min(n_rows);
            let mut t_base = 0usize;
            while t_base < batch {
                let rem = batch - t_base;
                if rem >= 4 {
                    let x0_base = x_base.add(t_base * x_stride);
                    let x1_base = x_base.add((t_base + 1) * x_stride);
                    let x2_base = x_base.add((t_base + 2) * x_stride);
                    let x3_base = x_base.add((t_base + 3) * x_stride);
                    let mut r = r_base;
                    while r + 2 <= r_end {
                        let p0_base = weights.add(r * row_bytes);
                        let p1_base = p0_base.add(row_bytes);
                        if n_blocks <= 32 && r + 4 <= n_rows {
                            let pn0 = weights.add((r + 2) * row_bytes);
                            let pn1 = pn0.add(row_bytes);
                            _mm_prefetch(pn0 as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn0.wrapping_add(128) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn0.wrapping_add(256) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn1 as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn1.wrapping_add(128) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn1.wrapping_add(256) as *const i8, _MM_HINT_T0);
                        }
                        let mut acc00 = v_zero;
                        let mut acc01 = v_zero;
                        let mut acc02 = v_zero;
                        let mut acc03 = v_zero;
                        let mut acc10 = v_zero;
                        let mut acc11 = v_zero;
                        let mut acc12 = v_zero;
                        let mut acc13 = v_zero;
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            if (b & 3) == 0 && b + 8 < n_blocks {
                                let pf = off + 8 * MXFP4_BLOCK_BYTES;
                                _mm_prefetch(p0_base.add(pf) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(p1_base.add(pf) as *const i8, _MM_HINT_T0);
                            }
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            let x0_lo = _mm512_loadu_ps(x0_base.add(x_off));
                            let x0_hi = _mm512_loadu_ps(x0_base.add(x_off + 16));
                            let x1_lo = _mm512_loadu_ps(x1_base.add(x_off));
                            let x1_hi = _mm512_loadu_ps(x1_base.add(x_off + 16));
                            let x2_lo = _mm512_loadu_ps(x2_base.add(x_off));
                            let x2_hi = _mm512_loadu_ps(x2_base.add(x_off + 16));
                            let x3_lo = _mm512_loadu_ps(x3_base.add(x_off));
                            let x3_hi = _mm512_loadu_ps(x3_base.add(x_off + 16));

                            let (sc0, f0_lo, f0_hi) = decode_blk512!(p0_base.add(off));
                            acc00 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f0_hi, x0_hi, _mm512_mul_ps(f0_lo, x0_lo)),
                                sc0,
                                acc00,
                            );
                            acc01 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f0_hi, x1_hi, _mm512_mul_ps(f0_lo, x1_lo)),
                                sc0,
                                acc01,
                            );
                            acc02 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f0_hi, x2_hi, _mm512_mul_ps(f0_lo, x2_lo)),
                                sc0,
                                acc02,
                            );
                            acc03 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f0_hi, x3_hi, _mm512_mul_ps(f0_lo, x3_lo)),
                                sc0,
                                acc03,
                            );

                            let (sc1, f1_lo, f1_hi) = decode_blk512!(p1_base.add(off));
                            acc10 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f1_hi, x0_hi, _mm512_mul_ps(f1_lo, x0_lo)),
                                sc1,
                                acc10,
                            );
                            acc11 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f1_hi, x1_hi, _mm512_mul_ps(f1_lo, x1_lo)),
                                sc1,
                                acc11,
                            );
                            acc12 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f1_hi, x2_hi, _mm512_mul_ps(f1_lo, x2_lo)),
                                sc1,
                                acc12,
                            );
                            acc13 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f1_hi, x3_hi, _mm512_mul_ps(f1_lo, x3_lo)),
                                sc1,
                                acc13,
                            );
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d0 = hsum4_512_ps(acc00, acc01, acc02, acc03);
                        let d1 = hsum4_512_ps(acc10, acc11, acc12, acc13);
                        store_row_tokens!(r, t_base, d0, 4);
                        store_row_tokens!(r + 1, t_base, d1, 4);
                        r += 2;
                    }
                    while r < r_end {
                        let p_base = weights.add(r * row_bytes);
                        let mut acc0 = v_zero;
                        let mut acc1 = v_zero;
                        let mut acc2 = v_zero;
                        let mut acc3 = v_zero;
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            if (b & 3) == 0 && b + 8 < n_blocks {
                                _mm_prefetch(
                                    p_base.add(off + 8 * MXFP4_BLOCK_BYTES) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            let (sc, f_lo, f_hi) = decode_blk512!(p_base.add(off));
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            macro_rules! step_tok4 {
                                ($xb:expr, $acc:ident) => {{
                                    let xp = $xb.add(x_off);
                                    let prod = _mm512_fmadd_ps(
                                        f_hi,
                                        _mm512_loadu_ps(xp.add(16)),
                                        _mm512_mul_ps(f_lo, _mm512_loadu_ps(xp)),
                                    );
                                    $acc = _mm512_fmadd_ps(prod, sc, $acc);
                                }};
                            }
                            step_tok4!(x0_base, acc0);
                            step_tok4!(x1_base, acc1);
                            step_tok4!(x2_base, acc2);
                            step_tok4!(x3_base, acc3);
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d = hsum4_512_ps(acc0, acc1, acc2, acc3);
                        store_row_tokens!(r, t_base, d, 4);
                        r += 1;
                    }
                    t_base += 4;
                } else if rem == 3 {
                    let x0_base = x_base.add(t_base * x_stride);
                    let x1_base = x_base.add((t_base + 1) * x_stride);
                    let x2_base = x_base.add((t_base + 2) * x_stride);
                    let mut r = r_base;
                    while r + 2 <= r_end {
                        let p0_base = weights.add(r * row_bytes);
                        let p1_base = p0_base.add(row_bytes);
                        if n_blocks <= 32 && r + 4 <= n_rows {
                            let pn0 = weights.add((r + 2) * row_bytes);
                            let pn1 = pn0.add(row_bytes);
                            _mm_prefetch(pn0 as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn0.wrapping_add(128) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn0.wrapping_add(256) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn1 as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn1.wrapping_add(128) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pn1.wrapping_add(256) as *const i8, _MM_HINT_T0);
                        }
                        let mut acc00 = v_zero;
                        let mut acc01 = v_zero;
                        let mut acc02 = v_zero;
                        let mut acc10 = v_zero;
                        let mut acc11 = v_zero;
                        let mut acc12 = v_zero;
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            if (b & 3) == 0 && b + 8 < n_blocks {
                                let pf = off + 8 * MXFP4_BLOCK_BYTES;
                                _mm_prefetch(p0_base.add(pf) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(p1_base.add(pf) as *const i8, _MM_HINT_T0);
                            }
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            let x0_lo = _mm512_loadu_ps(x0_base.add(x_off));
                            let x0_hi = _mm512_loadu_ps(x0_base.add(x_off + 16));
                            let x1_lo = _mm512_loadu_ps(x1_base.add(x_off));
                            let x1_hi = _mm512_loadu_ps(x1_base.add(x_off + 16));
                            let x2_lo = _mm512_loadu_ps(x2_base.add(x_off));
                            let x2_hi = _mm512_loadu_ps(x2_base.add(x_off + 16));

                            let (sc0, f0_lo, f0_hi) = decode_blk512!(p0_base.add(off));
                            acc00 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f0_hi, x0_hi, _mm512_mul_ps(f0_lo, x0_lo)),
                                sc0,
                                acc00,
                            );
                            acc01 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f0_hi, x1_hi, _mm512_mul_ps(f0_lo, x1_lo)),
                                sc0,
                                acc01,
                            );
                            acc02 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f0_hi, x2_hi, _mm512_mul_ps(f0_lo, x2_lo)),
                                sc0,
                                acc02,
                            );

                            let (sc1, f1_lo, f1_hi) = decode_blk512!(p1_base.add(off));
                            acc10 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f1_hi, x0_hi, _mm512_mul_ps(f1_lo, x0_lo)),
                                sc1,
                                acc10,
                            );
                            acc11 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f1_hi, x1_hi, _mm512_mul_ps(f1_lo, x1_lo)),
                                sc1,
                                acc11,
                            );
                            acc12 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f1_hi, x2_hi, _mm512_mul_ps(f1_lo, x2_lo)),
                                sc1,
                                acc12,
                            );
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d0 = hsum4_512_ps(acc00, acc01, acc02, v_zero);
                        let d1 = hsum4_512_ps(acc10, acc11, acc12, v_zero);
                        store_row_tokens!(r, t_base, d0, 3);
                        store_row_tokens!(r + 1, t_base, d1, 3);
                        r += 2;
                    }
                    while r < r_end {
                        let p_base = weights.add(r * row_bytes);
                        let mut acc0 = v_zero;
                        let mut acc1 = v_zero;
                        let mut acc2 = v_zero;
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            if (b & 3) == 0 && b + 8 < n_blocks {
                                _mm_prefetch(
                                    p_base.add(off + 8 * MXFP4_BLOCK_BYTES) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            let (sc, f_lo, f_hi) = decode_blk512!(p_base.add(off));
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            macro_rules! step_tok3 {
                                ($xb:expr, $acc:ident) => {{
                                    let xp = $xb.add(x_off);
                                    let prod = _mm512_fmadd_ps(
                                        f_hi,
                                        _mm512_loadu_ps(xp.add(16)),
                                        _mm512_mul_ps(f_lo, _mm512_loadu_ps(xp)),
                                    );
                                    $acc = _mm512_fmadd_ps(prod, sc, $acc);
                                }};
                            }
                            step_tok3!(x0_base, acc0);
                            step_tok3!(x1_base, acc1);
                            step_tok3!(x2_base, acc2);
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d = hsum4_512_ps(acc0, acc1, acc2, v_zero);
                        store_row_tokens!(r, t_base, d, 3);
                        r += 1;
                    }
                    t_base += 3;
                } else if rem == 2 {
                    let x0_base = x_base.add(t_base * x_stride);
                    let x1_base = x_base.add((t_base + 1) * x_stride);
                    let mut r = r_base;
                    while r + 4 <= r_end {
                        let p0_base = weights.add(r * row_bytes);
                        let p1_base = p0_base.add(row_bytes);
                        let p2_base = p1_base.add(row_bytes);
                        let p3_base = p2_base.add(row_bytes);
                        if n_blocks <= 32 && r + 8 <= n_rows {
                            let pf_next = weights.add((r + 4) * row_bytes);
                            _mm_prefetch(pf_next as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pf_next.add(row_bytes) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pf_next.add(row_bytes * 2) as *const i8, _MM_HINT_T0);
                            _mm_prefetch(pf_next.add(row_bytes * 3) as *const i8, _MM_HINT_T0);
                        }
                        let mut acc00 = v_zero;
                        let mut acc01 = v_zero;
                        let mut acc10 = v_zero;
                        let mut acc11 = v_zero;
                        let mut acc20 = v_zero;
                        let mut acc21 = v_zero;
                        let mut acc30 = v_zero;
                        let mut acc31 = v_zero;
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            if (b & 3) == 0 && b + 8 < n_blocks {
                                let pf = off + 8 * MXFP4_BLOCK_BYTES;
                                _mm_prefetch(p0_base.add(pf) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(p1_base.add(pf) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(p2_base.add(pf) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(p3_base.add(pf) as *const i8, _MM_HINT_T0);
                            }
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            let x0_lo = _mm512_loadu_ps(x0_base.add(x_off));
                            let x0_hi = _mm512_loadu_ps(x0_base.add(x_off + 16));
                            let x1_lo = _mm512_loadu_ps(x1_base.add(x_off));
                            let x1_hi = _mm512_loadu_ps(x1_base.add(x_off + 16));
                            macro_rules! step_row_b2 {
                                ($pb:expr, $a0:ident, $a1:ident) => {{
                                    let (sc, f_lo, f_hi) = decode_blk512!($pb.add(off));
                                    $a0 = _mm512_fmadd_ps(
                                        _mm512_fmadd_ps(f_hi, x0_hi, _mm512_mul_ps(f_lo, x0_lo)),
                                        sc,
                                        $a0,
                                    );
                                    $a1 = _mm512_fmadd_ps(
                                        _mm512_fmadd_ps(f_hi, x1_hi, _mm512_mul_ps(f_lo, x1_lo)),
                                        sc,
                                        $a1,
                                    );
                                }};
                            }
                            step_row_b2!(p0_base, acc00, acc01);
                            step_row_b2!(p1_base, acc10, acc11);
                            step_row_b2!(p2_base, acc20, acc21);
                            step_row_b2!(p3_base, acc30, acc31);
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d01 = hsum4_512_ps(acc00, acc01, acc10, acc11);
                        let d23 = hsum4_512_ps(acc20, acc21, acc30, acc31);
                        store_row_tokens!(r, t_base, [d01[0], d01[1]], 2);
                        store_row_tokens!(r + 1, t_base, [d01[2], d01[3]], 2);
                        store_row_tokens!(r + 2, t_base, [d23[0], d23[1]], 2);
                        store_row_tokens!(r + 3, t_base, [d23[2], d23[3]], 2);
                        r += 4;
                    }
                    while r + 2 <= r_end {
                        let p0_base = weights.add(r * row_bytes);
                        let p1_base = p0_base.add(row_bytes);
                        let mut acc00 = v_zero;
                        let mut acc01 = v_zero;
                        let mut acc10 = v_zero;
                        let mut acc11 = v_zero;
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            let x0_lo = _mm512_loadu_ps(x0_base.add(x_off));
                            let x0_hi = _mm512_loadu_ps(x0_base.add(x_off + 16));
                            let x1_lo = _mm512_loadu_ps(x1_base.add(x_off));
                            let x1_hi = _mm512_loadu_ps(x1_base.add(x_off + 16));
                            let (sc0, f0_lo, f0_hi) = decode_blk512!(p0_base.add(off));
                            acc00 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f0_hi, x0_hi, _mm512_mul_ps(f0_lo, x0_lo)),
                                sc0,
                                acc00,
                            );
                            acc01 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f0_hi, x1_hi, _mm512_mul_ps(f0_lo, x1_lo)),
                                sc0,
                                acc01,
                            );
                            let (sc1, f1_lo, f1_hi) = decode_blk512!(p1_base.add(off));
                            acc10 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f1_hi, x0_hi, _mm512_mul_ps(f1_lo, x0_lo)),
                                sc1,
                                acc10,
                            );
                            acc11 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(f1_hi, x1_hi, _mm512_mul_ps(f1_lo, x1_lo)),
                                sc1,
                                acc11,
                            );
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d = hsum4_512_ps(acc00, acc01, acc10, acc11);
                        store_row_tokens!(r, t_base, [d[0], d[1]], 2);
                        store_row_tokens!(r + 1, t_base, [d[2], d[3]], 2);
                        r += 2;
                    }
                    while r < r_end {
                        let p_base = weights.add(r * row_bytes);
                        let mut acc0 = v_zero;
                        let mut acc1 = v_zero;
                        let mut off = 0usize;
                        for b in 0..n_blocks {
                            let (sc, f_lo, f_hi) = decode_blk512!(p_base.add(off));
                            let x_off = b * MXFP4_BLOCK_ELEMS;
                            let xp0 = x0_base.add(x_off);
                            let xp1 = x1_base.add(x_off);
                            acc0 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(
                                    f_hi,
                                    _mm512_loadu_ps(xp0.add(16)),
                                    _mm512_mul_ps(f_lo, _mm512_loadu_ps(xp0)),
                                ),
                                sc,
                                acc0,
                            );
                            acc1 = _mm512_fmadd_ps(
                                _mm512_fmadd_ps(
                                    f_hi,
                                    _mm512_loadu_ps(xp1.add(16)),
                                    _mm512_mul_ps(f_lo, _mm512_loadu_ps(xp1)),
                                ),
                                sc,
                                acc1,
                            );
                            off += MXFP4_BLOCK_BYTES;
                        }
                        let d = hsum4_512_ps(acc0, acc1, v_zero, v_zero);
                        store_row_tokens!(r, t_base, d, 2);
                        r += 1;
                    }
                    t_base += 2;
                } else {
                    let x_slice = std::slice::from_raw_parts(
                        x_base.add(t_base * x_stride),
                        n_blocks * MXFP4_BLOCK_ELEMS,
                    );
                    mxfp4_matvec_rows_avx512_inner(
                        weights.add(r_base * row_bytes),
                        row_bytes,
                        x_slice,
                        out_base.add(t_base * out_stride + r_base),
                        r_end - r_base,
                        clamp,
                        weight_scale,
                        apply_relu2,
                    );
                    t_base += 1;
                }
            }
            r_base = r_end;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mxfp4_matmul_rows_fast(
    weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
    clamp: f32,
    weight_scale: f32,
    apply_relu2: bool,
) {
    if n_rows == 0 || batch == 0 {
        return;
    }
    if batch == 1 {
        let x = unsafe {
            std::slice::from_raw_parts(x_base, (row_bytes / MXFP4_BLOCK_BYTES) * MXFP4_BLOCK_ELEMS)
        };
        mxfp4_matvec_rows_fast(
            weights,
            row_bytes,
            x,
            out_base,
            n_rows,
            clamp,
            weight_scale,
            apply_relu2,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            unsafe {
                mxfp4_matmul_rows_avx512_inner(
                    weights,
                    row_bytes,
                    x_base,
                    x_stride,
                    out_base,
                    out_stride,
                    batch,
                    n_rows,
                    clamp,
                    weight_scale,
                    apply_relu2,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                mxfp4_matmul_rows_avx2_inner(
                    weights,
                    row_bytes,
                    x_base,
                    x_stride,
                    out_base,
                    out_stride,
                    batch,
                    n_rows,
                    clamp,
                    weight_scale,
                    apply_relu2,
                );
            }
            return;
        }
    }
    let cols = (row_bytes / MXFP4_BLOCK_BYTES) * MXFP4_BLOCK_ELEMS;
    for t in 0..batch {
        let x = unsafe { std::slice::from_raw_parts(x_base.add(t * x_stride), cols) };
        for r in 0..n_rows {
            let row = unsafe { std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes) };
            let d = mxfp4_dot_scalar(row, x);
            unsafe {
                *out_base.add(t * out_stride + r) = if apply_relu2 {
                    relu2_clamped(d, clamp)
                } else {
                    d * weight_scale
                };
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct PackedQ28Input {
    x0: Vec<[u8; 32]>,
    x1: Vec<[u8; 32]>,
    x2: Vec<[u8; 32]>,
    x3_u8: Vec<[u8; 32]>,
    scales: Vec<f32>,
    all_finite: bool,
}

impl PackedQ28Input {
    pub(crate) fn pack(x: &[f32], n_blocks: usize) -> Self {
        assert!(x.len() >= n_blocks * 32);
        let mut x0 = vec![[0u8; 32]; n_blocks];
        let mut x1 = vec![[0u8; 32]; n_blocks];
        let mut x2 = vec![[0u8; 32]; n_blocks];
        let mut x3_u8 = vec![[64u8; 32]; n_blocks];
        let mut scales = vec![0.0f32; n_blocks];
        let mut all_finite = true;
        for b in 0..n_blocks {
            let xb = &x[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            let mut finite = true;
            for &v in xb {
                if !v.is_finite() {
                    finite = false;
                    break;
                }
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            if !finite {
                all_finite = false;
                scales[b] = f32::NAN;
                continue;
            }
            if amax == 0.0 {
                scales[b] = 0.0;
                continue;
            }
            let s_x = amax / 134_217_728.0f32;
            let inv_s_x = 134_217_728.0f64 / (amax as f64);
            scales[b] = s_x;
            for i in 0..32 {
                let q = ((xb[i] as f64) * inv_s_x)
                    .round_ties_even()
                    .clamp(-134_217_728.0, 134_217_728.0) as i32;
                x0[b][i] = (q & 0x7f) as u8;
                x1[b][i] = ((q >> 7) & 0x7f) as u8;
                x2[b][i] = ((q >> 14) & 0x7f) as u8;
                x3_u8[b][i] = ((q >> 21) + 64) as u8;
            }
        }
        Self {
            x0,
            x1,
            x2,
            x3_u8,
            scales,
            all_finite,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
#[inline]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let s128 = _mm_add_epi32(lo, hi);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn mxfp4_dot_packed_avxvnni_inner(blocks: &[u8], packed: &PackedQ28Input) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / MXFP4_BLOCK_BYTES;
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut128 = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_lut = _mm256_broadcastsi128_si256(v_lut128);
        let v_mask128 = _mm_set1_epi8(0x0f);
        let v_ones = _mm256_set1_epi8(1);
        let zero = _mm256_setzero_si256();
        let mut acc = 0.0f64;
        for b in 0..n_blocks {
            let base = b * MXFP4_BLOCK_BYTES;
            let scale = e8m0_to_f32(*blocks.get_unchecked(base));
            let s_x = *packed.scales.get_unchecked(b);
            let raw = _mm_loadu_si128(blocks.as_ptr().add(base + 1) as *const __m128i);
            let lo_nib = _mm_and_si128(raw, v_mask128);
            let hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask128);
            let nibs = _mm256_set_m128i(hi_nib, lo_nib);
            let w_i8 = _mm256_shuffle_epi8(v_lut, nibs);

            let x0 = _mm256_loadu_si256(packed.x0.get_unchecked(b).as_ptr() as *const __m256i);
            let x1 = _mm256_loadu_si256(packed.x1.get_unchecked(b).as_ptr() as *const __m256i);
            let x2 = _mm256_loadu_si256(packed.x2.get_unchecked(b).as_ptr() as *const __m256i);
            let x3 = _mm256_loadu_si256(packed.x3_u8.get_unchecked(b).as_ptr() as *const __m256i);

            let v0 = _mm256_dpbusd_avx_epi32(zero, x0, w_i8);
            let v1 = _mm256_dpbusd_avx_epi32(zero, x1, w_i8);
            let v2 = _mm256_dpbusd_avx_epi32(zero, x2, w_i8);
            let v3_biased = _mm256_dpbusd_avx_epi32(zero, x3, w_i8);
            let vw = _mm256_dpbusd_avx_epi32(zero, v_ones, w_i8);
            let v3 = _mm256_sub_epi32(v3_biased, _mm256_slli_epi32(vw, 6));

            let hi = _mm256_add_epi32(_mm256_slli_epi32(v3, 7), v2);
            let lo = _mm256_add_epi32(_mm256_slli_epi32(v1, 7), v0);
            let shi = hsum256_epi32(hi) as f64;
            let slo = hsum256_epi32(lo) as f64;
            acc += (shi * 16384.0f64 + slo) * (0.5f64 * scale as f64 * s_x as f64);
        }
        acc as f32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn mxfp4_dot_avxvnni_inner(blocks: &[u8], x: &[f32]) -> f32 {
    let n_blocks = blocks.len() / MXFP4_BLOCK_BYTES;
    let packed = PackedQ28Input::pack(x, n_blocks);
    if !packed.all_finite {
        return mxfp4_dot_scalar(blocks, x);
    }
    unsafe { mxfp4_dot_packed_avxvnni_inner(blocks, &packed) }
}

pub fn mxfp4_dot_avx2(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Some(unsafe { mxfp4_dot_avx2_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn mxfp4_dot_avxvnni(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avxvnni")
        {
            return Some(unsafe { mxfp4_dot_avxvnni_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn mxfp4_dot_avx512(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return Some(unsafe { mxfp4_dot_avx512_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn mxfp4_dot(blocks: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return unsafe { mxfp4_dot_avx512_inner(blocks, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { mxfp4_dot_avx2_inner(blocks, x) };
        }
    }
    mxfp4_dot_scalar(blocks, x)
}

pub fn q8_0_dot_scalar(blocks: &[u8], x: &[f32]) -> f32 {
    let n_blocks = blocks.len() / Q8_0_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q8_0_BLOCK_ELEMS);
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let base = b * Q8_0_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([blocks[base], blocks[base + 1]]));
        let xb = &x[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        let mut block_acc = 0.0f32;
        for i in 0..Q8_0_BLOCK_ELEMS {
            let q = blocks[base + 2 + i] as i8 as f32;
            block_acc += q * xb[i];
        }
        acc += d * block_acc;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q8_0_dot_avx2_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / Q8_0_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q8_0_BLOCK_ELEMS);
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for b in 0..n_blocks {
            let base = b * Q8_0_BLOCK_BYTES;
            let bp = blocks.as_ptr().add(base);
            let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
            let v_scale = _mm256_set1_ps(f16_to_f32(d_bits));
            let q_lo = _mm_loadu_si128(bp.add(2) as *const __m128i);
            let q_hi = _mm_loadu_si128(bp.add(18) as *const __m128i);
            let xp = x.as_ptr().add(b * Q8_0_BLOCK_ELEMS);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));

            let b0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xp));
            let b1 = _mm256_mul_ps(f1, _mm256_loadu_ps(xp.add(8)));
            let b0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp.add(16)), b0);
            let b1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp.add(24)), b1);

            acc0 = _mm256_fmadd_ps(b0, v_scale, acc0);
            acc1 = _mm256_fmadd_ps(b1, v_scale, acc1);
        }
        hsum256_ps(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn q8_0_dot_avxvnni_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / Q8_0_BLOCK_BYTES;
    let packed = PackedQ28Input::pack(x, n_blocks);
    if !packed.all_finite {
        return q8_0_dot_scalar(blocks, x);
    }
    unsafe {
        let v_ones = _mm256_set1_epi8(1);
        let zero = _mm256_setzero_si256();
        let mut acc = 0.0f64;
        for b in 0..n_blocks {
            let base = b * Q8_0_BLOCK_BYTES;
            let bp = blocks.as_ptr().add(base);
            let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
            let d = f16_to_f32(d_bits);
            let s_x = *packed.scales.get_unchecked(b);
            let w_i8 = _mm256_loadu_si256(bp.add(2) as *const __m256i);

            let x0 = _mm256_loadu_si256(packed.x0.get_unchecked(b).as_ptr() as *const __m256i);
            let x1 = _mm256_loadu_si256(packed.x1.get_unchecked(b).as_ptr() as *const __m256i);
            let x2 = _mm256_loadu_si256(packed.x2.get_unchecked(b).as_ptr() as *const __m256i);
            let x3 = _mm256_loadu_si256(packed.x3_u8.get_unchecked(b).as_ptr() as *const __m256i);

            let v0 = _mm256_dpbusd_avx_epi32(zero, x0, w_i8);
            let v1 = _mm256_dpbusd_avx_epi32(zero, x1, w_i8);
            let v2 = _mm256_dpbusd_avx_epi32(zero, x2, w_i8);
            let v3_biased = _mm256_dpbusd_avx_epi32(zero, x3, w_i8);
            let vw = _mm256_dpbusd_avx_epi32(zero, v_ones, w_i8);
            let v3 = _mm256_sub_epi32(v3_biased, _mm256_slli_epi32(vw, 6));
            let hi = _mm256_add_epi32(_mm256_slli_epi32(v3, 7), v2);
            let lo = _mm256_add_epi32(_mm256_slli_epi32(v1, 7), v0);
            let shi = hsum256_epi32(hi) as f64;
            let slo = hsum256_epi32(lo) as f64;
            acc += (shi * 16384.0f64 + slo) * (d as f64 * s_x as f64);
        }
        acc as f32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
unsafe fn q8_0_dot_avx512_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / Q8_0_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q8_0_BLOCK_ELEMS);
    unsafe {
        let mut acc = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let base = b * Q8_0_BLOCK_BYTES;
            let bp = blocks.as_ptr().add(base);
            let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
            let v_scale = _mm512_set1_ps(f16_to_f32(d_bits));
            let q_lo = _mm_loadu_si128(bp.add(2) as *const __m128i);
            let q_hi = _mm_loadu_si128(bp.add(18) as *const __m128i);
            let xp = x.as_ptr().add(b * Q8_0_BLOCK_ELEMS);
            let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
            let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
            let prod = _mm512_fmadd_ps(
                f_hi,
                _mm512_loadu_ps(xp.add(16)),
                _mm512_mul_ps(f_lo, _mm512_loadu_ps(xp)),
            );
            acc = _mm512_fmadd_ps(prod, v_scale, acc);
        }
        hsum512_ps(acc)
    }
}

pub fn q8_0_dot_avx512(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return Some(unsafe { q8_0_dot_avx512_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn q8_0_dot_avx2(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Some(unsafe { q8_0_dot_avx2_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn q8_0_dot_avxvnni(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avxvnni")
        {
            return Some(unsafe { q8_0_dot_avxvnni_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn q8_0_dot(blocks: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return unsafe { q8_0_dot_avx512_inner(blocks, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("avxvnni") {
                return unsafe { q8_0_dot_avxvnni_inner(blocks, x) };
            }
            return unsafe { q8_0_dot_avx2_inner(blocks, x) };
        }
    }
    q8_0_dot_scalar(blocks, x)
}

pub fn bf16_dot_scalar(weights: &[u8], x: &[f32]) -> f32 {
    let n = weights.len() / 2;
    assert!(x.len() >= n);
    let mut acc = 0.0f32;
    for i in 0..n {
        let bits = u16::from_le_bytes([weights[i * 2], weights[i * 2 + 1]]);
        acc += bf16_to_f32(bits) * x[i];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn bf16_dot_avx2_inner(weights: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = weights.len() / 2;
    assert!(x.len() >= n);
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let wp = weights.as_ptr();
        let xp = x.as_ptr();
        while i + 16 <= n {
            let v0_16 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
            let v1_16 = _mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i);
            let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v0_16), 16));
            let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v1_16), 16));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
            i += 16;
        }
        while i + 8 <= n {
            let v0_16 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
            let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v0_16), 16));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
            i += 8;
        }
        let mut total = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
            total += bf16_to_f32(bits) * *xp.add(i);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
unsafe fn bf16_dot_avx512_inner(weights: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = weights.len() / 2;
    assert!(x.len() >= n);
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut i = 0usize;
        let wp = weights.as_ptr();
        let xp = x.as_ptr();
        while i + 32 <= n {
            let v0 = _mm256_loadu_si256(wp.add(i * 2) as *const __m256i);
            let v1 = _mm256_loadu_si256(wp.add((i + 16) * 2) as *const __m256i);
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v0), 16));
            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v1), 16));
            acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(i + 16)), acc1);
            i += 32;
        }
        while i + 16 <= n {
            let v0 = _mm256_loadu_si256(wp.add(i * 2) as *const __m256i);
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v0), 16));
            acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp.add(i)), acc0);
            i += 16;
        }
        let mut total = hsum512_ps(_mm512_add_ps(acc0, acc1));
        while i < n {
            let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
            total += bf16_to_f32(bits) * *xp.add(i);
            i += 1;
        }
        total
    }
}

pub fn bf16_dot_avx2(weights: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Some(unsafe { bf16_dot_avx2_inner(weights, x) });
        }
    }
    let _ = (weights, x);
    None
}

pub fn bf16_dot_avx512(weights: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return Some(unsafe { bf16_dot_avx512_inner(weights, x) });
        }
    }
    let _ = (weights, x);
    None
}

pub fn bf16_dot(weights: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return unsafe { bf16_dot_avx512_inner(weights, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { bf16_dot_avx2_inner(weights, x) };
        }
    }
    bf16_dot_scalar(weights, x)
}

pub fn f16_dot_scalar(weights: &[u8], x: &[f32]) -> f32 {
    let n = weights.len() / 2;
    assert!(x.len() >= n);
    let mut acc = 0.0f32;
    for i in 0..n {
        let bits = u16::from_le_bytes([weights[i * 2], weights[i * 2 + 1]]);
        acc += f16_to_f32(bits) * x[i];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn f16_dot_avx2_inner(weights: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = weights.len() / 2;
    assert!(x.len() >= n);
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        let wp = weights.as_ptr();
        let xp = x.as_ptr();
        while i + 16 <= n {
            let h0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
            let h1 = _mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i);
            let w0 = _mm256_cvtph_ps(h0);
            let w1 = _mm256_cvtph_ps(h1);
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
            i += 16;
        }
        while i + 8 <= n {
            let h0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
            let w0 = _mm256_cvtph_ps(h0);
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
            i += 8;
        }
        let mut total = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
            total += f16_to_f32(bits) * *xp.add(i);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
unsafe fn f16_dot_avx512_inner(weights: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = weights.len() / 2;
    assert!(x.len() >= n);
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut i = 0usize;
        let wp = weights.as_ptr();
        let xp = x.as_ptr();
        while i + 32 <= n {
            let h0 = _mm256_loadu_si256(wp.add(i * 2) as *const __m256i);
            let h1 = _mm256_loadu_si256(wp.add((i + 16) * 2) as *const __m256i);
            let w0 = _mm512_cvtph_ps(h0);
            let w1 = _mm512_cvtph_ps(h1);
            acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xp.add(i + 16)), acc1);
            i += 32;
        }
        while i + 16 <= n {
            let h0 = _mm256_loadu_si256(wp.add(i * 2) as *const __m256i);
            let w0 = _mm512_cvtph_ps(h0);
            acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xp.add(i)), acc0);
            i += 16;
        }
        let mut total = hsum512_ps(_mm512_add_ps(acc0, acc1));
        while i < n {
            let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
            total += f16_to_f32(bits) * *xp.add(i);
            i += 1;
        }
        total
    }
}

pub fn f16_dot_avx2(weights: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return Some(unsafe { f16_dot_avx2_inner(weights, x) });
        }
    }
    let _ = (weights, x);
    None
}

pub fn f16_dot_avx512(weights: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return Some(unsafe { f16_dot_avx512_inner(weights, x) });
        }
    }
    let _ = (weights, x);
    None
}

pub fn f16_dot(weights: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return unsafe { f16_dot_avx512_inner(weights, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { f16_dot_avx2_inner(weights, x) };
        }
    }
    f16_dot_scalar(weights, x)
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn q4_k_dot_scalar(blocks: &[u8], x: &[f32]) -> f32 {
    let n_blocks = blocks.len() / Q4_K_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q4_K_BLOCK_ELEMS);
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &blocks[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let xb = &x[b * Q4_K_BLOCK_ELEMS..(b + 1) * Q4_K_BLOCK_ELEMS];
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
            let x_chunk = &xb[chunk * 64..(chunk + 1) * 64];
            for l in 0..32 {
                let q_lo = (q_chunk[l] & 0x0f) as f32;
                let q_hi = (q_chunk[l] >> 4) as f32;
                acc += (d1 * q_lo - min1) * x_chunk[l];
                acc += (d2 * q_hi - min2) * x_chunk[32 + l];
            }
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q4_k_dot_avx2_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / Q4_K_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q4_K_BLOCK_ELEMS);
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for b in 0..n_blocks {
            let blk = &blocks[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xp_base = x.as_ptr().add(b * Q4_K_BLOCK_ELEMS);
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                let vd1 = _mm256_set1_ps(d * (sc1 as f32));
                let vm1 = _mm256_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm256_set1_ps(d * (sc2 as f32));
                let vm2 = _mm256_set1_ps(dmin * (m2 as f32));

                let raw = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let n_lo = _mm256_and_si256(raw, mask_0f);
                let n_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);

                let lo_128_0 = _mm256_castsi256_si128(n_lo);
                let lo_128_1 = _mm256_extracti128_si256(n_lo, 1);
                let hi_128_0 = _mm256_castsi256_si128(n_hi);
                let hi_128_1 = _mm256_extracti128_si256(n_hi, 1);

                let xp = xp_base.add(chunk * 64);

                let qf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_128_0));
                let qf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_128_0, 8)));
                let qf2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_128_1));
                let qf3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_128_1, 8)));

                acc0 = _mm256_fmadd_ps(_mm256_fmsub_ps(vd1, qf0, vm1), _mm256_loadu_ps(xp), acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd1, qf1, vm1),
                    _mm256_loadu_ps(xp.add(8)),
                    acc1,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd1, qf2, vm1),
                    _mm256_loadu_ps(xp.add(16)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd1, qf3, vm1),
                    _mm256_loadu_ps(xp.add(24)),
                    acc1,
                );

                let qf4 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_128_0));
                let qf5 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_128_0, 8)));
                let qf6 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_128_1));
                let qf7 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_128_1, 8)));

                acc0 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd2, qf4, vm2),
                    _mm256_loadu_ps(xp.add(32)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd2, qf5, vm2),
                    _mm256_loadu_ps(xp.add(40)),
                    acc1,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd2, qf6, vm2),
                    _mm256_loadu_ps(xp.add(48)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd2, qf7, vm2),
                    _mm256_loadu_ps(xp.add(56)),
                    acc1,
                );
            }
        }
        hsum256_ps(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
unsafe fn q4_k_dot_avx512_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / Q4_K_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q4_K_BLOCK_ELEMS);
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let blk = &blocks[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xp_base = x.as_ptr().add(b * Q4_K_BLOCK_ELEMS);
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                let vd1 = _mm512_set1_ps(d * (sc1 as f32));
                let vm1 = _mm512_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm512_set1_ps(d * (sc2 as f32));
                let vm2 = _mm512_set1_ps(dmin * (m2 as f32));

                let raw = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let n_lo = _mm256_and_si256(raw, mask_0f);
                let n_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);

                let xp = xp_base.add(chunk * 64);

                let qf0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_lo)));
                let qf1 =
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(n_lo, 1)));
                let qf2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_hi)));
                let qf3 =
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(n_hi, 1)));

                acc0 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, qf0, vm1), _mm512_loadu_ps(xp), acc0);
                acc1 = _mm512_fmadd_ps(
                    _mm512_fmsub_ps(vd1, qf1, vm1),
                    _mm512_loadu_ps(xp.add(16)),
                    acc1,
                );
                acc0 = _mm512_fmadd_ps(
                    _mm512_fmsub_ps(vd2, qf2, vm2),
                    _mm512_loadu_ps(xp.add(32)),
                    acc0,
                );
                acc1 = _mm512_fmadd_ps(
                    _mm512_fmsub_ps(vd2, qf3, vm2),
                    _mm512_loadu_ps(xp.add(48)),
                    acc1,
                );
            }
        }
        hsum512_ps(_mm512_add_ps(acc0, acc1))
    }
}

pub fn q4_k_dot_avx2(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Some(unsafe { q4_k_dot_avx2_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn q4_k_dot_avx512(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return Some(unsafe { q4_k_dot_avx512_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn q4_k_dot(blocks: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return unsafe { q4_k_dot_avx512_inner(blocks, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { q4_k_dot_avx2_inner(blocks, x) };
        }
    }
    q4_k_dot_scalar(blocks, x)
}

pub fn q5_k_dot_scalar(blocks: &[u8], x: &[f32]) -> f32 {
    let n_blocks = blocks.len() / Q5_K_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q5_K_BLOCK_ELEMS);
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &blocks[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let xb = &x[b * Q5_K_BLOCK_ELEMS..(b + 1) * Q5_K_BLOCK_ELEMS];
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
            let x_chunk = &xb[chunk * 64..(chunk + 1) * 64];
            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16.0 } else { 0.0 };
                let h2 = if (qh[l] & u2) != 0 { 16.0 } else { 0.0 };
                let q_lo = ((q_chunk[l] & 0x0f) as f32) + h1;
                let q_hi = ((q_chunk[l] >> 4) as f32) + h2;
                acc += (d1 * q_lo - min1) * x_chunk[l];
                acc += (d2 * q_hi - min2) * x_chunk[32 + l];
            }
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q5_k_high_bits_avx2(
    v_qh: std::arch::x86_64::__m256i,
    chunk: usize,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let mask_10 = _mm256_set1_epi8(0x10);
    match chunk {
        0 => (
            _mm256_and_si256(_mm256_slli_epi16(v_qh, 4), mask_10),
            _mm256_and_si256(_mm256_slli_epi16(v_qh, 3), mask_10),
        ),
        1 => (
            _mm256_and_si256(_mm256_slli_epi16(v_qh, 2), mask_10),
            _mm256_and_si256(_mm256_slli_epi16(v_qh, 1), mask_10),
        ),
        2 => (
            _mm256_and_si256(v_qh, mask_10),
            _mm256_and_si256(_mm256_srli_epi16(v_qh, 1), mask_10),
        ),
        _ => (
            _mm256_and_si256(_mm256_srli_epi16(v_qh, 2), mask_10),
            _mm256_and_si256(_mm256_srli_epi16(v_qh, 3), mask_10),
        ),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q5_k_dot_avx2_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / Q5_K_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q5_K_BLOCK_ELEMS);
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for b in 0..n_blocks {
            let blk = &blocks[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let v_qh = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
            let qs_ptr = blk.as_ptr().add(48);
            let xp_base = x.as_ptr().add(b * Q5_K_BLOCK_ELEMS);
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                let vd1 = _mm256_set1_ps(d * (sc1 as f32));
                let vm1 = _mm256_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm256_set1_ps(d * (sc2 as f32));
                let vm2 = _mm256_set1_ps(dmin * (m2 as f32));

                let raw = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let (h_lo, h_hi) = q5_k_high_bits_avx2(v_qh, chunk);
                let n_lo = _mm256_or_si256(_mm256_and_si256(raw, mask_0f), h_lo);
                let n_hi =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f), h_hi);

                let lo_128_0 = _mm256_castsi256_si128(n_lo);
                let lo_128_1 = _mm256_extracti128_si256(n_lo, 1);
                let hi_128_0 = _mm256_castsi256_si128(n_hi);
                let hi_128_1 = _mm256_extracti128_si256(n_hi, 1);

                let xp = xp_base.add(chunk * 64);

                let qf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_128_0));
                let qf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_128_0, 8)));
                let qf2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_128_1));
                let qf3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_128_1, 8)));

                acc0 = _mm256_fmadd_ps(_mm256_fmsub_ps(vd1, qf0, vm1), _mm256_loadu_ps(xp), acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd1, qf1, vm1),
                    _mm256_loadu_ps(xp.add(8)),
                    acc1,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd1, qf2, vm1),
                    _mm256_loadu_ps(xp.add(16)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd1, qf3, vm1),
                    _mm256_loadu_ps(xp.add(24)),
                    acc1,
                );

                let qf4 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_128_0));
                let qf5 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_128_0, 8)));
                let qf6 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_128_1));
                let qf7 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_128_1, 8)));

                acc0 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd2, qf4, vm2),
                    _mm256_loadu_ps(xp.add(32)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd2, qf5, vm2),
                    _mm256_loadu_ps(xp.add(40)),
                    acc1,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd2, qf6, vm2),
                    _mm256_loadu_ps(xp.add(48)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_fmsub_ps(vd2, qf7, vm2),
                    _mm256_loadu_ps(xp.add(56)),
                    acc1,
                );
            }
        }
        hsum256_ps(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
unsafe fn q5_k_dot_avx512_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / Q5_K_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q5_K_BLOCK_ELEMS);
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let blk = &blocks[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let v_qh = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
            let qs_ptr = blk.as_ptr().add(48);
            let xp_base = x.as_ptr().add(b * Q5_K_BLOCK_ELEMS);
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                let vd1 = _mm512_set1_ps(d * (sc1 as f32));
                let vm1 = _mm512_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm512_set1_ps(d * (sc2 as f32));
                let vm2 = _mm512_set1_ps(dmin * (m2 as f32));

                let raw = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let (h_lo, h_hi) = q5_k_high_bits_avx2(v_qh, chunk);
                let n_lo = _mm256_or_si256(_mm256_and_si256(raw, mask_0f), h_lo);
                let n_hi =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f), h_hi);

                let xp = xp_base.add(chunk * 64);

                let qf0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_lo)));
                let qf1 =
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(n_lo, 1)));
                let qf2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_hi)));
                let qf3 =
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(n_hi, 1)));

                acc0 = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, qf0, vm1), _mm512_loadu_ps(xp), acc0);
                acc1 = _mm512_fmadd_ps(
                    _mm512_fmsub_ps(vd1, qf1, vm1),
                    _mm512_loadu_ps(xp.add(16)),
                    acc1,
                );
                acc0 = _mm512_fmadd_ps(
                    _mm512_fmsub_ps(vd2, qf2, vm2),
                    _mm512_loadu_ps(xp.add(32)),
                    acc0,
                );
                acc1 = _mm512_fmadd_ps(
                    _mm512_fmsub_ps(vd2, qf3, vm2),
                    _mm512_loadu_ps(xp.add(48)),
                    acc1,
                );
            }
        }
        hsum512_ps(_mm512_add_ps(acc0, acc1))
    }
}

pub fn q5_k_dot_avx2(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Some(unsafe { q5_k_dot_avx2_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn q5_k_dot_avx512(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return Some(unsafe { q5_k_dot_avx512_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn q5_k_dot(blocks: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return unsafe { q5_k_dot_avx512_inner(blocks, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { q5_k_dot_avx2_inner(blocks, x) };
        }
    }
    q5_k_dot_scalar(blocks, x)
}

pub fn q6_k_dot_scalar(blocks: &[u8], x: &[f32]) -> f32 {
    let n_blocks = blocks.len() / Q6_K_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q6_K_BLOCK_ELEMS);
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &blocks[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let xb = &x[b * Q6_K_BLOCK_ELEMS..(b + 1) * Q6_K_BLOCK_ELEMS];
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let x_h = &xb[half * 128..(half + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 3) << 4)) as i32 - 32) as f32;
                let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32) as f32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32) as f32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32) as f32;
                acc += d * (sc_h[is] as i8 as f32) * q1 * x_h[l];
                acc += d * (sc_h[is + 2] as i8 as f32) * q2 * x_h[l + 32];
                acc += d * (sc_h[is + 4] as i8 as f32) * q3 * x_h[l + 64];
                acc += d * (sc_h[is + 6] as i8 as f32) * q4 * x_h[l + 96];
            }
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q6_k_dot_avx2_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / Q6_K_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q6_K_BLOCK_ELEMS);
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mask_30 = _mm256_set1_epi8(0x30);
        let bias_32 = _mm256_set1_epi8(32);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for b in 0..n_blocks {
            let blk = &blocks[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            let bp = blk.as_ptr();
            let xp_base = x.as_ptr().add(b * Q6_K_BLOCK_ELEMS);
            for half in 0..2 {
                let ql0 = _mm256_loadu_si256(bp.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(bp.add(half * 64 + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(bp.add(128 + half * 32) as *const __m256i);
                let sc = &blk[192 + half * 8..192 + (half + 1) * 8];
                let xp = xp_base.add(half * 128);

                let q1 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql0, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_30),
                    ),
                    bias_32,
                );
                let q2 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_30),
                    ),
                    bias_32,
                );
                let q3 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                        _mm256_and_si256(qhv, mask_30),
                    ),
                    bias_32,
                );
                let q4 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_30),
                    ),
                    bias_32,
                );

                macro_rules! accum_q6_32 {
                    ($qv:expr, $sc_lo:expr, $sc_hi:expr, $x_off:expr) => {{
                        let lo128 = _mm256_castsi256_si128($qv);
                        let hi128 = _mm256_extracti128_si256($qv, 1);
                        let v_sc0 = _mm256_set1_ps(d * ($sc_lo as i8 as f32));
                        let v_sc1 = _mm256_set1_ps(d * ($sc_hi as i8 as f32));
                        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
                        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
                        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
                        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));
                        let p0 = _mm256_fmadd_ps(
                            f1,
                            _mm256_loadu_ps(xp.add($x_off + 8)),
                            _mm256_mul_ps(f0, _mm256_loadu_ps(xp.add($x_off))),
                        );
                        let p1 = _mm256_fmadd_ps(
                            f3,
                            _mm256_loadu_ps(xp.add($x_off + 24)),
                            _mm256_mul_ps(f2, _mm256_loadu_ps(xp.add($x_off + 16))),
                        );
                        acc0 = _mm256_fmadd_ps(p0, v_sc0, acc0);
                        acc1 = _mm256_fmadd_ps(p1, v_sc1, acc1);
                    }};
                }

                accum_q6_32!(q1, sc[0], sc[1], 0);
                accum_q6_32!(q2, sc[2], sc[3], 32);
                accum_q6_32!(q3, sc[4], sc[5], 64);
                accum_q6_32!(q4, sc[6], sc[7], 96);
            }
        }
        hsum256_ps(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
unsafe fn q6_k_dot_avx512_inner(blocks: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = blocks.len() / Q6_K_BLOCK_BYTES;
    assert!(x.len() >= n_blocks * Q6_K_BLOCK_ELEMS);
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mask_30 = _mm256_set1_epi8(0x30);
        let bias_32 = _mm256_set1_epi8(32);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let blk = &blocks[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            let bp = blk.as_ptr();
            let xp_base = x.as_ptr().add(b * Q6_K_BLOCK_ELEMS);
            for half in 0..2 {
                let ql0 = _mm256_loadu_si256(bp.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(bp.add(half * 64 + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(bp.add(128 + half * 32) as *const __m256i);
                let sc = &blk[192 + half * 8..192 + (half + 1) * 8];
                let xp = xp_base.add(half * 128);

                let q1 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql0, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_30),
                    ),
                    bias_32,
                );
                let q2 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_30),
                    ),
                    bias_32,
                );
                let q3 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                        _mm256_and_si256(qhv, mask_30),
                    ),
                    bias_32,
                );
                let q4 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_30),
                    ),
                    bias_32,
                );

                macro_rules! accum_q6_512 {
                    ($qv:expr, $sc_lo:expr, $sc_hi:expr, $x_off:expr) => {{
                        let lo128 = _mm256_castsi256_si128($qv);
                        let hi128 = _mm256_extracti128_si256($qv, 1);
                        let v_sc0 = _mm512_set1_ps(d * ($sc_lo as i8 as f32));
                        let v_sc1 = _mm512_set1_ps(d * ($sc_hi as i8 as f32));
                        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo128));
                        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi128));
                        acc0 = _mm512_fmadd_ps(
                            _mm512_mul_ps(f0, _mm512_loadu_ps(xp.add($x_off))),
                            v_sc0,
                            acc0,
                        );
                        acc1 = _mm512_fmadd_ps(
                            _mm512_mul_ps(f1, _mm512_loadu_ps(xp.add($x_off + 16))),
                            v_sc1,
                            acc1,
                        );
                    }};
                }

                accum_q6_512!(q1, sc[0], sc[1], 0);
                accum_q6_512!(q2, sc[2], sc[3], 32);
                accum_q6_512!(q3, sc[4], sc[5], 64);
                accum_q6_512!(q4, sc[6], sc[7], 96);
            }
        }
        hsum512_ps(_mm512_add_ps(acc0, acc1))
    }
}

pub fn q6_k_dot_avx2(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Some(unsafe { q6_k_dot_avx2_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn q6_k_dot_avx512(blocks: &[u8], x: &[f32]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return Some(unsafe { q6_k_dot_avx512_inner(blocks, x) });
        }
    }
    let _ = (blocks, x);
    None
}

pub fn q6_k_dot(blocks: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            return unsafe { q6_k_dot_avx512_inner(blocks, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { q6_k_dot_avx2_inner(blocks, x) };
        }
    }
    q6_k_dot_scalar(blocks, x)
}

pub fn dequant_q8_0_row(row_bytes: &[u8], out: &mut [f32]) -> Result<(), CpuError> {
    if !out.len().is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(CpuError::InvalidDimensions(format!(
            "q8_0 dequant len {} must be a multiple of {Q8_0_BLOCK_ELEMS}",
            out.len()
        )));
    }
    let n_blocks = out.len() / Q8_0_BLOCK_ELEMS;
    let expected = n_blocks * Q8_0_BLOCK_BYTES;
    if row_bytes.len() != expected {
        return Err(CpuError::InvalidDimensions(format!(
            "q8_0 row bytes {} != expected {expected}",
            row_bytes.len()
        )));
    }
    for b in 0..n_blocks {
        let base = b * Q8_0_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([row_bytes[base], row_bytes[base + 1]]));
        let dst = &mut out[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        for i in 0..Q8_0_BLOCK_ELEMS {
            dst[i] = d * (row_bytes[base + 2 + i] as i8 as f32);
        }
    }
    Ok(())
}

pub fn dequant_q4_k_row(row_bytes: &[u8], out: &mut [f32]) -> Result<(), CpuError> {
    if !out.len().is_multiple_of(Q4_K_BLOCK_ELEMS) {
        return Err(CpuError::InvalidDimensions(format!(
            "q4_k dequant len {} must be a multiple of {Q4_K_BLOCK_ELEMS}",
            out.len()
        )));
    }
    let n_blocks = out.len() / Q4_K_BLOCK_ELEMS;
    let expected = n_blocks * Q4_K_BLOCK_BYTES;
    if row_bytes.len() != expected {
        return Err(CpuError::InvalidDimensions(format!(
            "q4_k row bytes {} != expected {expected}",
            row_bytes.len()
        )));
    }
    for b in 0..n_blocks {
        let blk = &row_bytes[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let dst = &mut out[b * Q4_K_BLOCK_ELEMS..(b + 1) * Q4_K_BLOCK_ELEMS];
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
            let dst_chunk = &mut dst[chunk * 64..(chunk + 1) * 64];
            for l in 0..32 {
                dst_chunk[l] = d1 * ((q_chunk[l] & 0x0f) as f32) - min1;
                dst_chunk[32 + l] = d2 * ((q_chunk[l] >> 4) as f32) - min2;
            }
        }
    }
    Ok(())
}

pub fn dequant_q5_k_row(row_bytes: &[u8], out: &mut [f32]) -> Result<(), CpuError> {
    if !out.len().is_multiple_of(Q5_K_BLOCK_ELEMS) {
        return Err(CpuError::InvalidDimensions(format!(
            "q5_k dequant len {} must be a multiple of {Q5_K_BLOCK_ELEMS}",
            out.len()
        )));
    }
    let n_blocks = out.len() / Q5_K_BLOCK_ELEMS;
    let expected = n_blocks * Q5_K_BLOCK_BYTES;
    if row_bytes.len() != expected {
        return Err(CpuError::InvalidDimensions(format!(
            "q5_k row bytes {} != expected {expected}",
            row_bytes.len()
        )));
    }
    for b in 0..n_blocks {
        let blk = &row_bytes[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let dst = &mut out[b * Q5_K_BLOCK_ELEMS..(b + 1) * Q5_K_BLOCK_ELEMS];
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q_chunk = &qs[chunk * 32..(chunk + 1) * 32];
            let dst_chunk = &mut dst[chunk * 64..(chunk + 1) * 64];
            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16.0 } else { 0.0 };
                let h2 = if (qh[l] & u2) != 0 { 16.0 } else { 0.0 };
                dst_chunk[l] = d1 * (((q_chunk[l] & 0x0f) as f32) + h1) - min1;
                dst_chunk[32 + l] = d2 * (((q_chunk[l] >> 4) as f32) + h2) - min2;
            }
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
    Ok(())
}

pub fn dequant_q6_k_row(row_bytes: &[u8], out: &mut [f32]) -> Result<(), CpuError> {
    if !out.len().is_multiple_of(Q6_K_BLOCK_ELEMS) {
        return Err(CpuError::InvalidDimensions(format!(
            "q6_k dequant len {} must be a multiple of {Q6_K_BLOCK_ELEMS}",
            out.len()
        )));
    }
    let n_blocks = out.len() / Q6_K_BLOCK_ELEMS;
    let expected = n_blocks * Q6_K_BLOCK_BYTES;
    if row_bytes.len() != expected {
        return Err(CpuError::InvalidDimensions(format!(
            "q6_k row bytes {} != expected {expected}",
            row_bytes.len()
        )));
    }
    for b in 0..n_blocks {
        let blk = &row_bytes[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let dst = &mut out[b * Q6_K_BLOCK_ELEMS..(b + 1) * Q6_K_BLOCK_ELEMS];
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let dst_h = &mut dst[half * 128..(half + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 3) << 4)) as i32 - 32) as f32;
                let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32) as f32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32) as f32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32) as f32;
                dst_h[l] = d * (sc_h[is] as i8 as f32) * q1;
                dst_h[l + 32] = d * (sc_h[is + 2] as i8 as f32) * q2;
                dst_h[l + 64] = d * (sc_h[is + 4] as i8 as f32) * q3;
                dst_h[l + 96] = d * (sc_h[is + 6] as i8 as f32) * q4;
            }
        }
    }
    Ok(())
}

pub fn cpu_matvec_parallel<F>(
    weights: &[u8],
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    dot_fn: F,
) -> Result<(), CpuError>
where
    F: Fn(&[u8], &[f32]) -> f32 + Sync,
{
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("cpu_matvec_parallel size overflow".into()))?;
    if out.len() != rows || weights.len() != expected {
        return Err(CpuError::InvalidDimensions(format!(
            "cpu_matvec_parallel mismatch: rows={rows} row_bytes={row_bytes} weights={} (expected {expected}) out={}",
            weights.len(),
            out.len()
        )));
    }
    if rows == 0 {
        return Ok(());
    }
    let allowed = caldera_hal::allowed_cpu_set();
    let max_workers = if allowed.is_empty() { 1 } else { allowed.len() };
    let n_threads = if rows < 32 {
        1
    } else {
        max_workers.min(rows.div_ceil(16)).max(1)
    };
    if n_threads <= 1 {
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &weights[r * row_bytes..(r + 1) * row_bytes];
            *slot = dot_fn(row, x);
        }
        return Ok(());
    }

    #[derive(Clone, Copy)]
    struct SendOutPtr(*mut f32);
    unsafe impl Send for SendOutPtr {}
    unsafe impl Sync for SendOutPtr {}

    let out_ptr = SendOutPtr(out.as_mut_ptr());
    let next_row = std::sync::atomic::AtomicUsize::new(0);
    let chunk = (rows / (n_threads * 4)).clamp(1, 32);
    let dot_ref = &dot_fn;
    let next_ref = &next_row;

    let run_worker = |out_p: SendOutPtr| {
        loop {
            let start = next_ref.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
            if start >= rows {
                break;
            }
            let end = (start + chunk).min(rows);
            for r in start..end {
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                let v = dot_ref(row, x);
                unsafe {
                    *out_p.0.add(r) = v;
                }
            }
        }
    };

    std::thread::scope(|scope| {
        for &core_id in allowed.iter().skip(1).take(n_threads - 1) {
            scope.spawn(move || {
                let _ = caldera_hal::pin_current_thread(&[core_id]);
                run_worker(out_ptr);
            });
        }
        let _guard = if let Some(&c0) = allowed.first() {
            Some(caldera_hal::ThreadAffinityGuard::pin(&[c0]))
        } else {
            None
        };
        run_worker(out_ptr);
    });
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let hi64 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, hi64))
}

pub fn matvec_mxfp4_scalar(
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), CpuError> {
    if !cols.is_multiple_of(MXFP4_BLOCK_ELEMS) {
        return Err(CpuError::InvalidDimensions(format!(
            "mxfp4 cols {cols} must be a multiple of {MXFP4_BLOCK_ELEMS}"
        )));
    }
    let row_bytes = (cols / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
    if x.len() != cols || out.len() != rows || weights.len() != rows * row_bytes {
        return Err(CpuError::InvalidDimensions(format!(
            "mxfp4 shape mismatch: rows={rows} cols={cols} weights={} x={} out={}",
            weights.len(),
            x.len(),
            out.len()
        )));
    }
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        *slot = mxfp4_dot_scalar(row, x);
    }
    Ok(())
}

pub fn matvec_q8_0_scalar(
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), CpuError> {
    if !cols.is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(CpuError::InvalidDimensions(format!(
            "q8_0 cols {cols} must be a multiple of {Q8_0_BLOCK_ELEMS}"
        )));
    }
    let row_bytes = (cols / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
    if x.len() != cols || out.len() != rows || weights.len() != rows * row_bytes {
        return Err(CpuError::InvalidDimensions(format!(
            "q8_0 shape mismatch: rows={rows} cols={cols} weights={} x={} out={}",
            weights.len(),
            x.len(),
            out.len()
        )));
    }
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        *slot = q8_0_dot_scalar(row, x);
    }
    Ok(())
}

pub fn matvec_bf16_scalar(
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), CpuError> {
    let row_bytes = cols * 2;
    if x.len() != cols || out.len() != rows || weights.len() != rows * row_bytes {
        return Err(CpuError::InvalidDimensions(format!(
            "bf16 shape mismatch: rows={rows} cols={cols} weights={} x={} out={}",
            weights.len(),
            x.len(),
            out.len()
        )));
    }
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        *slot = bf16_dot_scalar(row, x);
    }
    Ok(())
}

fn validate_moe_dims(
    up_weights: &[u8],
    down_weights: &[u8],
    lat: &[f32],
    out: &[f32],
    latent_dim: usize,
    hidden_dim: usize,
) -> Result<(usize, usize), CpuError> {
    if !latent_dim.is_multiple_of(MXFP4_BLOCK_ELEMS)
        || !hidden_dim.is_multiple_of(MXFP4_BLOCK_ELEMS)
    {
        return Err(CpuError::InvalidDimensions(format!(
            "moe dims latent={latent_dim} hidden={hidden_dim} must be multiples of {MXFP4_BLOCK_ELEMS}"
        )));
    }
    let up_row_bytes = (latent_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
    let down_row_bytes = (hidden_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
    let expected_up = hidden_dim
        .checked_mul(up_row_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("up weight size overflow".into()))?;
    let expected_down = latent_dim
        .checked_mul(down_row_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("down weight size overflow".into()))?;
    if lat.len() != latent_dim
        || out.len() != latent_dim
        || up_weights.len() != expected_up
        || down_weights.len() != expected_down
    {
        return Err(CpuError::InvalidDimensions(format!(
            "moe shape mismatch: latent={latent_dim} hidden={hidden_dim} up={} (exp {expected_up}) down={} (exp {expected_down}) lat={} out={}",
            up_weights.len(),
            down_weights.len(),
            lat.len(),
            out.len()
        )));
    }
    Ok((up_row_bytes, down_row_bytes))
}

pub fn mxfp4_moe_expert_f32_scalar(
    up_weights: &[u8],
    down_weights: &[u8],
    lat: &[f32],
    out: &mut [f32],
    latent_dim: usize,
    hidden_dim: usize,
    clamp: f32,
) -> Result<(), CpuError> {
    let (up_row_bytes, down_row_bytes) =
        validate_moe_dims(up_weights, down_weights, lat, out, latent_dim, hidden_dim)?;
    let mut hidden = vec![0.0f32; hidden_dim];
    for (r, h) in hidden.iter_mut().enumerate() {
        let row = &up_weights[r * up_row_bytes..(r + 1) * up_row_bytes];
        *h = relu2_clamped(mxfp4_dot_scalar(row, lat), clamp);
    }
    for (c, slot) in out.iter_mut().enumerate() {
        let row = &down_weights[c * down_row_bytes..(c + 1) * down_row_bytes];
        *slot = mxfp4_dot_scalar(row, &hidden);
    }
    Ok(())
}

pub fn mxfp4_moe_expert_f32(
    up_weights: &[u8],
    down_weights: &[u8],
    lat: &[f32],
    out: &mut [f32],
    latent_dim: usize,
    hidden_dim: usize,
    clamp: f32,
) -> Result<(), CpuError> {
    let (up_row_bytes, down_row_bytes) =
        validate_moe_dims(up_weights, down_weights, lat, out, latent_dim, hidden_dim)?;
    let mut hidden = vec![0.0f32; hidden_dim];
    mxfp4_matvec_rows_fast(
        up_weights.as_ptr(),
        up_row_bytes,
        lat,
        hidden.as_mut_ptr(),
        hidden_dim,
        clamp,
        1.0,
        true,
    );
    mxfp4_matvec_rows_fast(
        down_weights.as_ptr(),
        down_row_bytes,
        &hidden,
        out.as_mut_ptr(),
        latent_dim,
        0.0,
        1.0,
        false,
    );
    Ok(())
}

pub fn mxfp4_moe_expert_blob_f32(
    blob: &[u8],
    lat: &[f32],
    out: &mut [f32],
) -> Result<(), CpuError> {
    if blob.len() < MISTRAL5_EXPERT_BLOB_BYTES {
        return Err(CpuError::InvalidDimensions(format!(
            "expert blob {} smaller than required {}",
            blob.len(),
            MISTRAL5_EXPERT_BLOB_BYTES
        )));
    }
    let (up_weights, rest) = blob.split_at(MISTRAL5_EXPERT_UP_BYTES);
    let down_weights = &rest[..MISTRAL5_EXPERT_DOWN_BYTES];
    mxfp4_moe_expert_f32(
        up_weights,
        down_weights,
        lat,
        out,
        MISTRAL5_MOE_LATENT_DIM,
        MISTRAL5_MOE_HIDDEN_DIM,
        MISTRAL5_MOE_CLAMP,
    )
}

pub const MXFP4_SPARSE_DOWN_MAX_DIM: usize = 16_384;

pub const fn mxfp4_sparse_down_fits(n_embd: usize, n_ff: usize) -> bool {
    n_embd > 0
        && n_ff > 0
        && n_embd.is_multiple_of(64)
        && n_ff.is_multiple_of(32)
        && n_embd <= MXFP4_SPARSE_DOWN_MAX_DIM
        && n_ff <= MXFP4_SPARSE_DOWN_MAX_DIM
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_16x16_u8(
    r: [std::arch::x86_64::__m128i; 16],
) -> [std::arch::x86_64::__m128i; 16] {
    use std::arch::x86_64::*;
    let t1 = [
        _mm_unpacklo_epi8(r[0], r[1]),
        _mm_unpackhi_epi8(r[0], r[1]),
        _mm_unpacklo_epi8(r[2], r[3]),
        _mm_unpackhi_epi8(r[2], r[3]),
        _mm_unpacklo_epi8(r[4], r[5]),
        _mm_unpackhi_epi8(r[4], r[5]),
        _mm_unpacklo_epi8(r[6], r[7]),
        _mm_unpackhi_epi8(r[6], r[7]),
        _mm_unpacklo_epi8(r[8], r[9]),
        _mm_unpackhi_epi8(r[8], r[9]),
        _mm_unpacklo_epi8(r[10], r[11]),
        _mm_unpackhi_epi8(r[10], r[11]),
        _mm_unpacklo_epi8(r[12], r[13]),
        _mm_unpackhi_epi8(r[12], r[13]),
        _mm_unpacklo_epi8(r[14], r[15]),
        _mm_unpackhi_epi8(r[14], r[15]),
    ];
    let t2 = [
        _mm_unpacklo_epi16(t1[0], t1[2]),
        _mm_unpackhi_epi16(t1[0], t1[2]),
        _mm_unpacklo_epi16(t1[1], t1[3]),
        _mm_unpackhi_epi16(t1[1], t1[3]),
        _mm_unpacklo_epi16(t1[4], t1[6]),
        _mm_unpackhi_epi16(t1[4], t1[6]),
        _mm_unpacklo_epi16(t1[5], t1[7]),
        _mm_unpackhi_epi16(t1[5], t1[7]),
        _mm_unpacklo_epi16(t1[8], t1[10]),
        _mm_unpackhi_epi16(t1[8], t1[10]),
        _mm_unpacklo_epi16(t1[9], t1[11]),
        _mm_unpackhi_epi16(t1[9], t1[11]),
        _mm_unpacklo_epi16(t1[12], t1[14]),
        _mm_unpackhi_epi16(t1[12], t1[14]),
        _mm_unpacklo_epi16(t1[13], t1[15]),
        _mm_unpackhi_epi16(t1[13], t1[15]),
    ];
    let t3 = [
        _mm_unpacklo_epi32(t2[0], t2[4]),
        _mm_unpackhi_epi32(t2[0], t2[4]),
        _mm_unpacklo_epi32(t2[1], t2[5]),
        _mm_unpackhi_epi32(t2[1], t2[5]),
        _mm_unpacklo_epi32(t2[2], t2[6]),
        _mm_unpackhi_epi32(t2[2], t2[6]),
        _mm_unpacklo_epi32(t2[3], t2[7]),
        _mm_unpackhi_epi32(t2[3], t2[7]),
        _mm_unpacklo_epi32(t2[8], t2[12]),
        _mm_unpackhi_epi32(t2[8], t2[12]),
        _mm_unpacklo_epi32(t2[9], t2[13]),
        _mm_unpackhi_epi32(t2[9], t2[13]),
        _mm_unpacklo_epi32(t2[10], t2[14]),
        _mm_unpackhi_epi32(t2[10], t2[14]),
        _mm_unpacklo_epi32(t2[11], t2[15]),
        _mm_unpackhi_epi32(t2[11], t2[15]),
    ];
    [
        _mm_unpacklo_epi64(t3[0], t3[8]),
        _mm_unpackhi_epi64(t3[0], t3[8]),
        _mm_unpacklo_epi64(t3[1], t3[9]),
        _mm_unpackhi_epi64(t3[1], t3[9]),
        _mm_unpacklo_epi64(t3[2], t3[10]),
        _mm_unpackhi_epi64(t3[2], t3[10]),
        _mm_unpacklo_epi64(t3[3], t3[11]),
        _mm_unpackhi_epi64(t3[3], t3[11]),
        _mm_unpacklo_epi64(t3[4], t3[12]),
        _mm_unpackhi_epi64(t3[4], t3[12]),
        _mm_unpacklo_epi64(t3[5], t3[13]),
        _mm_unpackhi_epi64(t3[5], t3[13]),
        _mm_unpacklo_epi64(t3[6], t3[14]),
        _mm_unpackhi_epi64(t3[6], t3[14]),
        _mm_unpacklo_epi64(t3[7], t3[15]),
        _mm_unpackhi_epi64(t3[7], t3[15]),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn permute_down_colmajor_avx2(src: *const u8, dst: *mut u8, n_embd: usize, n_ff: usize) {
    use std::arch::x86_64::*;
    let n_groups = n_ff / 32;
    let n_chunks = n_embd / 64;
    let group_bytes = n_embd * MXFP4_BLOCK_BYTES;
    let col_stride = n_embd >> 1;
    let row_bytes = n_groups * MXFP4_BLOCK_BYTES;
    let m0f = _mm_set1_epi8(0x0f);
    let mf0 = _mm_set1_epi8(-16i8);
    unsafe {
        for ch in 0..n_chunks {
            let r_lo_base = ch * 64;
            let r_hi_base = r_lo_base + 32;
            let ch_off = ch * 32;
            for cg in 0..n_groups {
                let g_dst = dst.add(cg * group_bytes);
                let cg_off = cg * MXFP4_BLOCK_BYTES;
                for k in 0..64 {
                    *g_dst.add(r_lo_base + k) = *src.add((r_lo_base + k) * row_bytes + cg_off);
                }
                let cols = g_dst.add(n_embd);
                for half in 0..2 {
                    let k_base = half * 16;
                    let mut a = [_mm_setzero_si128(); 16];
                    let mut b = [_mm_setzero_si128(); 16];
                    for i in 0..16 {
                        let k = k_base + i;
                        let b_lo = src.add((r_lo_base + k) * row_bytes + cg_off + 1);
                        let b_hi = src.add((r_hi_base + k) * row_bytes + cg_off + 1);
                        let vlo = _mm_loadu_si128(b_lo as *const __m128i);
                        let vhi = _mm_loadu_si128(b_hi as *const __m128i);
                        let lo_a = _mm_and_si128(vlo, m0f);
                        let hi_a = _mm_slli_epi16(_mm_and_si128(vhi, m0f), 4);
                        a[i] = _mm_or_si128(lo_a, hi_a);
                        let lo_b = _mm_and_si128(_mm_srli_epi16(vlo, 4), m0f);
                        let hi_b = _mm_and_si128(vhi, mf0);
                        b[i] = _mm_or_si128(lo_b, hi_b);
                    }
                    let at = transpose_16x16_u8(a);
                    let bt = transpose_16x16_u8(b);
                    for m in 0..16 {
                        _mm_storeu_si128(
                            cols.add(m * col_stride + ch_off + k_base) as *mut __m128i,
                            at[m],
                        );
                        _mm_storeu_si128(
                            cols.add((m + 16) * col_stride + ch_off + k_base) as *mut __m128i,
                            bt[m],
                        );
                    }
                }
            }
        }
    }
}

fn permute_down_colmajor_scalar(src: &[u8], dst: &mut [u8], n_embd: usize, n_ff: usize) {
    let n_groups = n_ff / 32;
    let n_chunks = n_embd / 64;
    let group_bytes = n_embd * MXFP4_BLOCK_BYTES;
    let col_stride = n_embd >> 1;
    let row_bytes = n_groups * MXFP4_BLOCK_BYTES;
    for cg in 0..n_groups {
        let g_dst = &mut dst[cg * group_bytes..(cg + 1) * group_bytes];
        let cg_off = cg * MXFP4_BLOCK_BYTES;
        for r in 0..n_embd {
            g_dst[r] = src[r * row_bytes + cg_off];
        }
        let cols = &mut g_dst[n_embd..];
        for ch in 0..n_chunks {
            let r_lo_base = ch * 64;
            let r_hi_base = r_lo_base + 32;
            let ch_off = ch * 32;
            for k in 0..32 {
                let b_lo = &src[(r_lo_base + k) * row_bytes + cg_off + 1..];
                let b_hi = &src[(r_hi_base + k) * row_bytes + cg_off + 1..];
                for m in 0..16 {
                    let vlo = b_lo[m];
                    let vhi = b_hi[m];
                    cols[m * col_stride + ch_off + k] = (vlo & 0x0f) | ((vhi & 0x0f) << 4);
                    cols[(m + 16) * col_stride + ch_off + k] = ((vlo >> 4) & 0x0f) | (vhi & 0xf0);
                }
            }
        }
    }
}

pub fn mxfp4_permute_down_colmajor_into(
    src: &[u8],
    dst: &mut [u8],
    n_embd: usize,
    n_ff: usize,
) -> Result<(), CpuError> {
    if !mxfp4_sparse_down_fits(n_embd, n_ff) {
        return Err(CpuError::InvalidDimensions(format!(
            "mxfp4 colmajor dims n_embd={n_embd} n_ff={n_ff} invalid"
        )));
    }
    let total = n_embd * (n_ff / 32) * MXFP4_BLOCK_BYTES;
    if src.len() < total || dst.len() < total {
        return Err(CpuError::InvalidDimensions(format!(
            "mxfp4 colmajor buf len src={} dst={} need={total}",
            src.len(),
            dst.len()
        )));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                permute_down_colmajor_avx2(src.as_ptr(), dst.as_mut_ptr(), n_embd, n_ff);
            }
            return Ok(());
        }
    }
    permute_down_colmajor_scalar(src, dst, n_embd, n_ff);
    Ok(())
}

pub fn mxfp4_permute_down_colmajor(down_blob: &mut [u8], n_embd: usize, n_ff: usize) {
    if !mxfp4_sparse_down_fits(n_embd, n_ff) {
        return;
    }
    let total = n_embd * (n_ff / 32) * MXFP4_BLOCK_BYTES;
    if down_blob.len() < total {
        return;
    }
    std::thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|cell| {
        let mut tmp = cell.borrow_mut();
        if tmp.len() < total {
            tmp.resize(total, 0);
        }
        tmp[..total].copy_from_slice(&down_blob[..total]);
        let _ =
            mxfp4_permute_down_colmajor_into(&tmp[..total], &mut down_blob[..total], n_embd, n_ff);
    });
}

pub fn mxfp4_unpermute_down_rowmajor(down_blob: &mut [u8], n_embd: usize, n_ff: usize) {
    if !mxfp4_sparse_down_fits(n_embd, n_ff) {
        return;
    }
    let n_groups = n_ff / 32;
    let n_chunks = n_embd / 64;
    let total = n_embd * n_groups * MXFP4_BLOCK_BYTES;
    if down_blob.len() < total {
        return;
    }
    let group_bytes = n_embd * MXFP4_BLOCK_BYTES;
    let col_stride = n_embd >> 1;
    let row_bytes = n_groups * MXFP4_BLOCK_BYTES;
    let src = down_blob[..total].to_vec();
    for cg in 0..n_groups {
        let g_src = &src[cg * group_bytes..(cg + 1) * group_bytes];
        let cg_off = cg * MXFP4_BLOCK_BYTES;
        for r in 0..n_embd {
            down_blob[r * row_bytes + cg_off] = g_src[r];
        }
        let cols = &g_src[n_embd..];
        for ch in 0..n_chunks {
            let r_lo_base = ch * 64;
            let r_hi_base = r_lo_base + 32;
            let ch_off = ch * 32;
            for k in 0..32 {
                for m in 0..16 {
                    let c_lo = cols[m * col_stride + ch_off + k];
                    let c_hi = cols[(m + 16) * col_stride + ch_off + k];
                    down_blob[(r_lo_base + k) * row_bytes + cg_off + 1 + m] =
                        (c_lo & 0x0f) | ((c_hi & 0x0f) << 4);
                    down_blob[(r_hi_base + k) * row_bytes + cg_off + 1 + m] =
                        ((c_lo >> 4) & 0x0f) | (c_hi & 0xf0);
                }
            }
        }
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct Q8Block {
    pub q: [i8; 32],
    pub seed: [i32; 8],
    pub scale: f32,
    pub _pad: [f32; 7],
}

impl Default for Q8Block {
    fn default() -> Self {
        Self {
            q: [0; 32],
            seed: [0; 8],
            scale: 0.0,
            _pad: [0.0; 7],
        }
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct Q8Block4 {
    pub q: [[i8; 32]; 4],
    pub seed: [[i32; 8]; 4],
    pub scales: [f32; 4],
    pub _pad: [f32; 4],
}

impl Default for Q8Block4 {
    fn default() -> Self {
        Self {
            q: [[0; 32]; 4],
            seed: [[0; 8]; 4],
            scales: [0.0; 4],
            _pad: [0.0; 4],
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct Q8Batch4Buf {
    pub blks: Vec<Q8Block4>,
    pub n_blocks: usize,
    pub all_finite: bool,
}

pub(crate) unsafe fn quantize_q8_4_ptrs(
    x_ptrs: [*const f32; 4],
    n_blocks: usize,
    dst_blks: *mut Q8Block4,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("avxvnni") {
                return unsafe { quantize_q8_4_avxvnni(x_ptrs, n_blocks, dst_blks) };
            }
            return unsafe { quantize_q8_4_avx2(x_ptrs, n_blocks, dst_blks) };
        }
    }
    let mut all_finite = true;
    for b in 0..n_blocks {
        let dst = unsafe { &mut *dst_blks.add(b) };
        for (t, &xp) in x_ptrs.iter().enumerate() {
            let xb = unsafe { std::slice::from_raw_parts(xp.add(b * 32), 32) };
            let mut amax = 0.0f32;
            let mut finite = true;
            for &v in xb {
                if !v.is_finite() {
                    finite = false;
                    break;
                }
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            if !finite {
                all_finite = false;
                dst.scales[t] = f32::NAN;
                dst.seed[t] = [0; 8];
                dst.q[t] = [0; 32];
                continue;
            }
            if amax == 0.0 {
                dst.scales[t] = 0.0;
                dst.seed[t] = [0; 8];
                dst.q[t] = [0; 32];
                continue;
            }
            let sc = amax * (1.0 / 127.0);
            dst.scales[t] = sc;
            let inv = 127.0 / amax;
            for (i, &xv) in xb.iter().enumerate().take(32) {
                dst.q[t][i] = (xv * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
            for k in 0..8 {
                let s = dst.q[t][k * 4] as i32
                    + dst.q[t][k * 4 + 1] as i32
                    + dst.q[t][k * 4 + 2] as i32
                    + dst.q[t][k * 4 + 3] as i32;
                dst.seed[t][k] = -12 * s;
            }
        }
    }
    all_finite
}

impl Q8Batch4Buf {
    pub(crate) fn quantize_from_ptrs(&mut self, x_ptrs: [*const f32; 4], n_blocks: usize) {
        self.n_blocks = n_blocks;
        if self.blks.len() < n_blocks {
            self.blks.resize(n_blocks, Q8Block4::default());
        }
        self.all_finite = unsafe { quantize_q8_4_ptrs(x_ptrs, n_blocks, self.blks.as_mut_ptr()) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn quantize_q8_4_avxvnni(
    x_ptrs: [*const f32; 4],
    n_blocks: usize,
    blks: *mut Q8Block4,
) -> bool {
    use std::arch::x86_64::*;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let bias12 = _mm256_set1_epi8(12);
    let zero_i = _mm256_setzero_si256();
    let min_q = _mm256_set1_epi8(-127);
    let mut all_finite = true;
    unsafe {
        for b in 0..n_blocks {
            let dst = blks.add(b);
            for (t, &x) in x_ptrs.iter().enumerate() {
                let xp = x.add(b * 32);
                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let x2 = _mm256_loadu_ps(xp.add(16));
                let x3 = _mm256_loadu_ps(xp.add(24));
                let m01 = _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask));
                let m23 = _mm256_max_ps(_mm256_and_ps(x2, abs_mask), _mm256_and_ps(x3, abs_mask));
                let m = _mm256_max_ps(m01, m23);
                let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
                let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                let m32 = _mm_max_ss(m64, _mm_movehdup_ps(m64));
                let amax = _mm_cvtss_f32(m32);
                if !amax.is_finite() {
                    all_finite = false;
                    (*dst).scales[t] = f32::NAN;
                    _mm256_store_si256((*dst).seed[t].as_mut_ptr() as *mut __m256i, zero_i);
                    _mm256_store_si256((*dst).q[t].as_mut_ptr() as *mut __m256i, zero_i);
                    continue;
                }
                if amax == 0.0 {
                    (*dst).scales[t] = 0.0;
                    _mm256_store_si256((*dst).seed[t].as_mut_ptr() as *mut __m256i, zero_i);
                    _mm256_store_si256((*dst).q[t].as_mut_ptr() as *mut __m256i, zero_i);
                    continue;
                }
                let sc = amax * (1.0 / 127.0);
                (*dst).scales[t] = sc;
                let v_inv = _mm256_set1_ps(127.0 / amax);
                let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, v_inv));
                let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, v_inv));
                let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, v_inv));
                let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, v_inv));
                let p01 = _mm256_packs_epi32(i0, i1);
                let p23 = _mm256_packs_epi32(i2, i3);
                let q = _mm256_max_epi8(
                    _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm),
                    min_q,
                );
                let seed = _mm256_sub_epi32(zero_i, _mm256_dpbusd_avx_epi32(zero_i, bias12, q));
                _mm256_store_si256((*dst).seed[t].as_mut_ptr() as *mut __m256i, seed);
                _mm256_store_si256((*dst).q[t].as_mut_ptr() as *mut __m256i, q);
            }
        }
    }
    all_finite
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_q8_4_avx2(
    x_ptrs: [*const f32; 4],
    n_blocks: usize,
    blks: *mut Q8Block4,
) -> bool {
    use std::arch::x86_64::*;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let bias12 = _mm256_set1_epi8(12);
    let neg_ones = _mm256_set1_epi16(-1);
    let zero_i = _mm256_setzero_si256();
    let min_q = _mm256_set1_epi8(-127);
    let mut all_finite = true;
    unsafe {
        for b in 0..n_blocks {
            let dst = blks.add(b);
            for (t, &x) in x_ptrs.iter().enumerate() {
                let xp = x.add(b * 32);
                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let x2 = _mm256_loadu_ps(xp.add(16));
                let x3 = _mm256_loadu_ps(xp.add(24));
                let m01 = _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask));
                let m23 = _mm256_max_ps(_mm256_and_ps(x2, abs_mask), _mm256_and_ps(x3, abs_mask));
                let m = _mm256_max_ps(m01, m23);
                let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
                let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
                let m32 = _mm_max_ss(m64, _mm_movehdup_ps(m64));
                let amax = _mm_cvtss_f32(m32);
                if !amax.is_finite() {
                    all_finite = false;
                    (*dst).scales[t] = f32::NAN;
                    _mm256_store_si256((*dst).seed[t].as_mut_ptr() as *mut __m256i, zero_i);
                    _mm256_store_si256((*dst).q[t].as_mut_ptr() as *mut __m256i, zero_i);
                    continue;
                }
                if amax == 0.0 {
                    (*dst).scales[t] = 0.0;
                    _mm256_store_si256((*dst).seed[t].as_mut_ptr() as *mut __m256i, zero_i);
                    _mm256_store_si256((*dst).q[t].as_mut_ptr() as *mut __m256i, zero_i);
                    continue;
                }
                let sc = amax * (1.0 / 127.0);
                (*dst).scales[t] = sc;
                let v_inv = _mm256_set1_ps(127.0 / amax);
                let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, v_inv));
                let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, v_inv));
                let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, v_inv));
                let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, v_inv));
                let p01 = _mm256_packs_epi32(i0, i1);
                let p23 = _mm256_packs_epi32(i2, i3);
                let q = _mm256_max_epi8(
                    _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm),
                    min_q,
                );
                let seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias12, q), neg_ones);
                _mm256_store_si256((*dst).seed[t].as_mut_ptr() as *mut __m256i, seed);
                _mm256_store_si256((*dst).q[t].as_mut_ptr() as *mut __m256i, q);
            }
        }
    }
    all_finite
}

#[derive(Clone, Default)]
pub(crate) struct Q8TokenBuf {
    pub blks: Vec<Q8Block>,
    pub n_blocks: usize,
    pub all_finite: bool,
}

#[repr(C, align(32))]
struct Aligned32<T>(T);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct Aligned64<T>(T);

static MXFP4_VALUES_U8: Aligned32<[u8; 32]> = Aligned32([
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0, 12, 13, 14, 15, 16, 18, 20, 24, 12,
    11, 10, 9, 8, 6, 4, 0,
]);

static MXFP4_VALUES_I8: Aligned32<[i8; 32]> = Aligned32([
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12, 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2,
    -3, -4, -6, -8, -12,
]);

static MXFP4_NIBBLE_SHIFT: Aligned32<[i32; 8]> = Aligned32([0, 0, 0, 0, 4, 4, 4, 4]);

#[cfg(target_arch = "x86_64")]
const MXFP4_PREFETCH_AHEAD: usize = 2048;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "avxvnni")]
unsafe fn quantize_q8_avxvnni(x: *const f32, n_blocks: usize, blks: *mut Q8Block) -> bool {
    use std::arch::x86_64::*;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let bias12 = _mm256_set1_epi8(12);
    let zero_i = _mm256_setzero_si256();
    let min_q = _mm256_set1_epi8(-127);
    let mut all_finite = true;
    unsafe {
        for b in 0..n_blocks {
            let xp = x.add(b * 32);
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));
            let m01 = _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask));
            let m23 = _mm256_max_ps(_mm256_and_ps(x2, abs_mask), _mm256_and_ps(x3, abs_mask));
            let m = _mm256_max_ps(m01, m23);
            let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
            let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            let m32 = _mm_max_ss(m64, _mm_movehdup_ps(m64));
            let amax = _mm_cvtss_f32(m32);
            let dst = blks.add(b);
            if !amax.is_finite() {
                all_finite = false;
                (*dst).scale = f32::NAN;
                _mm256_store_si256((*dst).seed.as_mut_ptr() as *mut __m256i, zero_i);
                _mm256_store_si256((*dst).q.as_mut_ptr() as *mut __m256i, zero_i);
                continue;
            }
            if amax == 0.0 {
                (*dst).scale = 0.0;
                _mm256_store_si256((*dst).seed.as_mut_ptr() as *mut __m256i, zero_i);
                _mm256_store_si256((*dst).q.as_mut_ptr() as *mut __m256i, zero_i);
                continue;
            }
            let sc = amax * (1.0 / 127.0);
            (*dst).scale = sc;
            let v_inv = _mm256_set1_ps(127.0 / amax);
            let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, v_inv));
            let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, v_inv));
            let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, v_inv));
            let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, v_inv));
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let q = _mm256_max_epi8(
                _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm),
                min_q,
            );
            let seed = _mm256_sub_epi32(zero_i, _mm256_dpbusd_avx_epi32(zero_i, bias12, q));
            _mm256_store_si256((*dst).seed.as_mut_ptr() as *mut __m256i, seed);
            _mm256_store_si256((*dst).q.as_mut_ptr() as *mut __m256i, q);
        }
    }
    all_finite
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_q8_avx2(x: *const f32, n_blocks: usize, blks: *mut Q8Block) -> bool {
    use std::arch::x86_64::*;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let bias12 = _mm256_set1_epi8(12);
    let neg_ones = _mm256_set1_epi16(-1);
    let zero_i = _mm256_setzero_si256();
    let min_q = _mm256_set1_epi8(-127);
    let mut all_finite = true;
    unsafe {
        for b in 0..n_blocks {
            let xp = x.add(b * 32);
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));
            let m01 = _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask));
            let m23 = _mm256_max_ps(_mm256_and_ps(x2, abs_mask), _mm256_and_ps(x3, abs_mask));
            let m = _mm256_max_ps(m01, m23);
            let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
            let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            let m32 = _mm_max_ss(m64, _mm_movehdup_ps(m64));
            let amax = _mm_cvtss_f32(m32);
            let dst = blks.add(b);
            if !amax.is_finite() {
                all_finite = false;
                (*dst).scale = f32::NAN;
                _mm256_store_si256((*dst).seed.as_mut_ptr() as *mut __m256i, zero_i);
                _mm256_store_si256((*dst).q.as_mut_ptr() as *mut __m256i, zero_i);
                continue;
            }
            if amax == 0.0 {
                (*dst).scale = 0.0;
                _mm256_store_si256((*dst).seed.as_mut_ptr() as *mut __m256i, zero_i);
                _mm256_store_si256((*dst).q.as_mut_ptr() as *mut __m256i, zero_i);
                continue;
            }
            let sc = amax * (1.0 / 127.0);
            (*dst).scale = sc;
            let v_inv = _mm256_set1_ps(127.0 / amax);
            let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, v_inv));
            let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, v_inv));
            let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, v_inv));
            let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, v_inv));
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let q = _mm256_max_epi8(
                _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm),
                min_q,
            );
            let seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias12, q), neg_ones);
            _mm256_store_si256((*dst).seed.as_mut_ptr() as *mut __m256i, seed);
            _mm256_store_si256((*dst).q.as_mut_ptr() as *mut __m256i, q);
        }
    }
    all_finite
}

impl Q8TokenBuf {
    pub(crate) fn quantize_from(&mut self, x: &[f32]) {
        let n_blocks = x.len() / MXFP4_BLOCK_ELEMS;
        self.n_blocks = n_blocks;
        if self.blks.len() < n_blocks {
            self.blks.resize(n_blocks, Q8Block::default());
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                if std::arch::is_x86_feature_detected!("avxvnni") {
                    self.all_finite = unsafe {
                        quantize_q8_avxvnni(x.as_ptr(), n_blocks, self.blks.as_mut_ptr())
                    };
                    return;
                }
                self.all_finite =
                    unsafe { quantize_q8_avx2(x.as_ptr(), n_blocks, self.blks.as_mut_ptr()) };
                return;
            }
        }
        let mut all_finite = true;
        for b in 0..n_blocks {
            let xb = &x[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            let mut finite = true;
            for &v in xb {
                if !v.is_finite() {
                    finite = false;
                    break;
                }
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            if !finite {
                all_finite = false;
                self.blks[b] = Q8Block {
                    q: [0; 32],
                    seed: [0; 8],
                    scale: f32::NAN,
                    _pad: [0.0; 7],
                };
                continue;
            }
            if amax == 0.0 {
                self.blks[b] = Q8Block::default();
                continue;
            }
            let sc = amax * (1.0 / 127.0);
            let inv = 127.0 / amax;
            let mut blk = Q8Block {
                q: [0; 32],
                seed: [0; 8],
                scale: sc,
                _pad: [0.0; 7],
            };
            for (i, &xv) in xb.iter().enumerate().take(32) {
                blk.q[i] = (xv * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
            for k in 0..8 {
                let s = blk.q[k * 4] as i32
                    + blk.q[k * 4 + 1] as i32
                    + blk.q[k * 4 + 2] as i32
                    + blk.q[k * 4 + 3] as i32;
                blk.seed[k] = -12 * s;
            }
            self.blks[b] = blk;
        }
        self.all_finite = all_finite;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline(never)]
unsafe fn relu2_clamped_4_pos_sse(
    z: std::arch::x86_64::__m128,
    clamp: f32,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let zp = _mm_max_ps(z, zero);
    let vc = _mm_set1_ps(clamp);
    let u = _mm_mul_ps(zp, _mm_set1_ps(1.0 / clamp));
    let u2 = _mm_mul_ps(u, u);
    let c135135 = _mm_set1_ps(135135.0);
    let num_p = _mm_fmadd_ps(
        u2,
        _mm_fmadd_ps(
            u2,
            _mm_fmadd_ps(u2, _mm_set1_ps(1.0), _mm_set1_ps(378.0)),
            _mm_set1_ps(17325.0),
        ),
        c135135,
    );
    let num = _mm_mul_ps(u, num_p);
    let den = _mm_fmadd_ps(
        u2,
        _mm_fmadd_ps(
            u2,
            _mm_fmadd_ps(u2, _mm_set1_ps(28.0), _mm_set1_ps(3150.0)),
            _mm_set1_ps(62370.0),
        ),
        c135135,
    );
    let t = _mm_div_ps(num, den);
    let v = _mm_mul_ps(vc, t);
    let mut out = _mm_mul_ps(v, v);
    let hi_mask = _mm_movemask_ps(_mm_cmpgt_ps(u, _mm_set1_ps(3.0)));
    if hi_mask != 0 {
        let mut zv = [0.0f32; 4];
        let mut ov = [0.0f32; 4];
        unsafe {
            _mm_storeu_ps(zv.as_mut_ptr(), z);
            _mm_storeu_ps(ov.as_mut_ptr(), out);
        }
        for i in 0..4 {
            if (hi_mask & (1 << i)) != 0 {
                ov[i] = relu2_clamped(zv[i], clamp);
            }
        }
        out = unsafe { _mm_loadu_ps(ov.as_ptr()) };
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn relu2_clamped_4_sse(
    z: std::arch::x86_64::__m128,
    clamp: f32,
) -> (std::arch::x86_64::__m128, u32) {
    use std::arch::x86_64::*;
    if clamp <= 0.0 {
        return (_mm_setzero_ps(), 0);
    }
    let zero = _mm_setzero_ps();
    let gt0 = _mm_cmpgt_ps(z, zero);
    let mask = _mm_movemask_ps(gt0) as u32;
    if mask == 0 {
        return (zero, 0);
    }
    (unsafe { relu2_clamped_4_pos_sse(z, clamp) }, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_256_ps_sse(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
    v2: std::arch::x86_64::__m256,
    v3: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let h01 = _mm256_hadd_ps(v0, v1);
    let h23 = _mm256_hadd_ps(v2, v3);
    let s = _mm256_hadd_ps(h01, h23);
    let lo = _mm256_castps256_ps128(s);
    let hi = _mm256_extractf128_ps(s, 1);
    _mm_add_ps(lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_mxfp4_u8(
    bp: *const u8,
    values: std::arch::x86_64::__m256i,
    m4b: std::arch::x86_64::__m256i,
    nibble: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    unsafe {
        let bits = _mm256_broadcastsi128_si256(_mm_loadu_si128(bp.add(1) as *const __m128i));
        _mm256_shuffle_epi8(
            values,
            _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store3_sse(dst: *mut f32, v: std::arch::x86_64::__m128) {
    use std::arch::x86_64::*;
    unsafe {
        let lo2 = _mm_cvtsi128_si64(_mm_castps_si128(v)) as u64;
        std::ptr::write_unaligned(dst as *mut u64, lo2);
        *dst.add(2) = _mm_cvtss_f32(_mm_movehl_ps(v, v));
    }
}

macro_rules! impl_up_q8_rows {
    ($fn_name:ident, $dp_op:ident, $($feat:literal),+) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature($(enable = $feat),+)]
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn $fn_name(
            weights: *const u8,
            row_bytes: usize,
            q8_blks: &[*const Q8Block],
            q8_m4: *const Q8Block4,
            hidden_interleaved: *mut f32,
            group_masks: *mut u32,
            r_start: usize,
            r_end: usize,
            clamp: f32,
        ) {
            use std::arch::x86_64::*;
            let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
            let batch = q8_blks.len();
            unsafe {
                let values = _mm256_load_si256(MXFP4_VALUES_U8.0.as_ptr() as *const __m256i);
                let m4b = _mm256_set1_epi8(0x0f);
                let nibble = _mm256_load_si256(MXFP4_NIBBLE_SHIFT.0.as_ptr() as *const __m256i);
                let lut_ptr = E8M0_HALF_LUT.as_ptr();
                let zero_ps = _mm256_setzero_ps();
                #[allow(unused_variables)]
                let ones_i16 = _mm256_set1_epi16(1);

                macro_rules! dot_q8 {
                    ($seed:expr, $wu:expr, $y:expr) => {
                        $dp_op!($seed, $wu, $y, ones_i16)
                    };
                }

                if batch == 1 {
                    let b0 = q8_blks[0];
                    let cg_start = r_start / 32;
                    let cg_end = r_end / 32;
                    for cg in cg_start..cg_end {
                        let mut gmask = 0u32;
                        let r_cg = cg * 32;
                        let mut j = 0usize;
                        while j < 32 {
                            let r = r_cg + j;
                            let p0 = weights.add(r * row_bytes);
                            let p1 = p0.add(row_bytes);
                            let p2 = p1.add(row_bytes);
                            let p3 = p2.add(row_bytes);
                            let mut acc0 = zero_ps;
                            let mut acc1 = zero_ps;
                            let mut acc2 = zero_ps;
                            let mut acc3 = zero_ps;
                            let mut off = 0usize;
                            let mut blk = 0usize;
                            macro_rules! step_b1 {
                                ($b_idx:expr, $off_val:expr) => {
                                    let qb = b0.add($b_idx);
                                    let y = _mm256_load_si256((*qb).q.as_ptr() as *const __m256i);
                                    let seed =
                                        _mm256_load_si256((*qb).seed.as_ptr() as *const __m256i);
                                    let dv = (*qb).scale;

                                    let bp0 = p0.add($off_val);
                                    let sv0 = *lut_ptr.add(*bp0 as usize);
                                    let wu0 = decode_mxfp4_u8(bp0, values, m4b, nibble);
                                    acc0 = _mm256_fmadd_ps(
                                        _mm256_set1_ps(dv * sv0),
                                        _mm256_cvtepi32_ps(dot_q8!(seed, wu0, y)),
                                        acc0,
                                    );

                                    let bp1 = p1.add($off_val);
                                    let sv1 = *lut_ptr.add(*bp1 as usize);
                                    let wu1 = decode_mxfp4_u8(bp1, values, m4b, nibble);
                                    acc1 = _mm256_fmadd_ps(
                                        _mm256_set1_ps(dv * sv1),
                                        _mm256_cvtepi32_ps(dot_q8!(seed, wu1, y)),
                                        acc1,
                                    );

                                    let bp2 = p2.add($off_val);
                                    let sv2 = *lut_ptr.add(*bp2 as usize);
                                    let wu2 = decode_mxfp4_u8(bp2, values, m4b, nibble);
                                    acc2 = _mm256_fmadd_ps(
                                        _mm256_set1_ps(dv * sv2),
                                        _mm256_cvtepi32_ps(dot_q8!(seed, wu2, y)),
                                        acc2,
                                    );

                                    let bp3 = p3.add($off_val);
                                    let sv3 = *lut_ptr.add(*bp3 as usize);
                                    let wu3 = decode_mxfp4_u8(bp3, values, m4b, nibble);
                                    acc3 = _mm256_fmadd_ps(
                                        _mm256_set1_ps(dv * sv3),
                                        _mm256_cvtepi32_ps(dot_q8!(seed, wu3, y)),
                                        acc3,
                                    );
                                };
                            }
                            while blk + 2 <= n_blocks {
                                _mm_prefetch(
                                    p0.add(off).wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                _mm_prefetch(
                                    p1.add(off).wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                _mm_prefetch(
                                    p2.add(off).wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                _mm_prefetch(
                                    p3.add(off).wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                step_b1!(blk, off);
                                step_b1!(blk + 1, off + MXFP4_BLOCK_BYTES);
                                off += MXFP4_BLOCK_BYTES * 2;
                                blk += 2;
                            }
                            if blk < n_blocks {
                                step_b1!(blk, off);
                            }
                            let sums = hsum4_256_ps_sse(acc0, acc1, acc2, acc3);
                            let (act, m4) = relu2_clamped_4_sse(sums, clamp);
                            if m4 != 0 {
                                _mm_storeu_ps(hidden_interleaved.add(r), act);
                                gmask |= m4 << j;
                            }
                            j += 4;
                        }
                        *group_masks.add(cg) = gmask;
                    }
                    return;
                }

                if batch == 4 && !q8_m4.is_null() {
                    let m4_base = q8_m4;
                    let zero_128 = _mm_setzero_ps();
                    let cg_start = r_start / 32;
                    let cg_end = r_end / 32;
                    for cg in cg_start..cg_end {
                        let mut gmask = 0u32;
                        let r_cg = cg * 32;
                        for j in 0..32 {
                            let r = r_cg + j;
                            let p0 = weights.add(r * row_bytes);
                            let mut a0 = zero_ps;
                            let mut a1 = zero_ps;
                            let mut a2 = zero_ps;
                            let mut a3 = zero_ps;
                            let mut off = 0usize;
                            let mut mp = m4_base;
                            let mut blk = 0usize;
                            macro_rules! step_m4 {
                                ($bp:expr, $mp_cur:expr) => {
                                    let wu = decode_mxfp4_u8($bp, values, m4b, nibble);
                                    let sv = *lut_ptr.add(*$bp as usize);

                                    let y0 = _mm256_load_si256(
                                        (*$mp_cur).q[0].as_ptr() as *const __m256i,
                                    );
                                    let s0 = _mm256_load_si256(
                                        (*$mp_cur).seed[0].as_ptr() as *const __m256i,
                                    );
                                    a0 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*$mp_cur).scales[0] * sv),
                                        _mm256_cvtepi32_ps(dot_q8!(s0, wu, y0)),
                                        a0,
                                    );

                                    let y1 = _mm256_load_si256(
                                        (*$mp_cur).q[1].as_ptr() as *const __m256i,
                                    );
                                    let s1 = _mm256_load_si256(
                                        (*$mp_cur).seed[1].as_ptr() as *const __m256i,
                                    );
                                    a1 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*$mp_cur).scales[1] * sv),
                                        _mm256_cvtepi32_ps(dot_q8!(s1, wu, y1)),
                                        a1,
                                    );

                                    let y2 = _mm256_load_si256(
                                        (*$mp_cur).q[2].as_ptr() as *const __m256i,
                                    );
                                    let s2 = _mm256_load_si256(
                                        (*$mp_cur).seed[2].as_ptr() as *const __m256i,
                                    );
                                    a2 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*$mp_cur).scales[2] * sv),
                                        _mm256_cvtepi32_ps(dot_q8!(s2, wu, y2)),
                                        a2,
                                    );

                                    let y3 = _mm256_load_si256(
                                        (*$mp_cur).q[3].as_ptr() as *const __m256i,
                                    );
                                    let s3 = _mm256_load_si256(
                                        (*$mp_cur).seed[3].as_ptr() as *const __m256i,
                                    );
                                    a3 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*$mp_cur).scales[3] * sv),
                                        _mm256_cvtepi32_ps(dot_q8!(s3, wu, y3)),
                                        a3,
                                    );
                                };
                            }
                            while blk + 2 <= n_blocks {
                                let bp0 = p0.add(off);
                                _mm_prefetch(
                                    bp0.wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                step_m4!(bp0, mp);
                                step_m4!(bp0.add(MXFP4_BLOCK_BYTES), mp.add(1));
                                off += MXFP4_BLOCK_BYTES * 2;
                                mp = mp.add(2);
                                blk += 2;
                            }
                            if blk < n_blocks {
                                step_m4!(p0.add(off), mp);
                            }
                            if clamp > 0.0 {
                                let sums = hsum4_256_ps_sse(a0, a1, a2, a3);
                                let m0 = _mm_movemask_ps(_mm_cmpgt_ps(sums, zero_128)) as u32;
                                if m0 != 0 {
                                    let act = relu2_clamped_4_pos_sse(sums, clamp);
                                    _mm_storeu_ps(hidden_interleaved.add(r * 4), act);
                                    gmask |= 1u32 << j;
                                }
                            }
                        }
                        *group_masks.add(cg) = gmask;
                    }
                    return;
                }

                if batch == 4 {
                    let b0 = q8_blks[0];
                    let b1 = q8_blks[1];
                    let b2 = q8_blks[2];
                    let b3 = q8_blks[3];
                    let zero_128 = _mm_setzero_ps();
                    let cg_start = r_start / 32;
                    let cg_end = r_end / 32;
                    for cg in cg_start..cg_end {
                        let mut gmask = 0u32;
                        let r_cg = cg * 32;
                        for j in 0..32 {
                            let r = r_cg + j;
                            let p0 = weights.add(r * row_bytes);
                            let mut a0 = zero_ps;
                            let mut a1 = zero_ps;
                            let mut a2 = zero_ps;
                            let mut a3 = zero_ps;
                            let mut off = 0usize;
                            let mut blk = 0usize;
                            macro_rules! step_b4 {
                                ($bp:expr, $b_idx:expr) => {
                                    let wu = decode_mxfp4_u8($bp, values, m4b, nibble);
                                    let sv = *lut_ptr.add(*$bp as usize);

                                    let qb0 = b0.add($b_idx);
                                    let y0 = _mm256_load_si256((*qb0).q.as_ptr() as *const __m256i);
                                    let s0 =
                                        _mm256_load_si256((*qb0).seed.as_ptr() as *const __m256i);
                                    a0 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb0).scale * sv),
                                        _mm256_cvtepi32_ps(dot_q8!(s0, wu, y0)),
                                        a0,
                                    );

                                    let qb1 = b1.add($b_idx);
                                    let y1 = _mm256_load_si256((*qb1).q.as_ptr() as *const __m256i);
                                    let s1 =
                                        _mm256_load_si256((*qb1).seed.as_ptr() as *const __m256i);
                                    a1 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb1).scale * sv),
                                        _mm256_cvtepi32_ps(dot_q8!(s1, wu, y1)),
                                        a1,
                                    );

                                    let qb2 = b2.add($b_idx);
                                    let y2 = _mm256_load_si256((*qb2).q.as_ptr() as *const __m256i);
                                    let s2 =
                                        _mm256_load_si256((*qb2).seed.as_ptr() as *const __m256i);
                                    a2 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb2).scale * sv),
                                        _mm256_cvtepi32_ps(dot_q8!(s2, wu, y2)),
                                        a2,
                                    );

                                    let qb3 = b3.add($b_idx);
                                    let y3 = _mm256_load_si256((*qb3).q.as_ptr() as *const __m256i);
                                    let s3 =
                                        _mm256_load_si256((*qb3).seed.as_ptr() as *const __m256i);
                                    a3 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb3).scale * sv),
                                        _mm256_cvtepi32_ps(dot_q8!(s3, wu, y3)),
                                        a3,
                                    );
                                };
                            }
                            while blk + 2 <= n_blocks {
                                let bp0 = p0.add(off);
                                _mm_prefetch(
                                    bp0.wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                step_b4!(bp0, blk);
                                step_b4!(bp0.add(MXFP4_BLOCK_BYTES), blk + 1);
                                off += MXFP4_BLOCK_BYTES * 2;
                                blk += 2;
                            }
                            if blk < n_blocks {
                                step_b4!(p0.add(off), blk);
                            }
                            if clamp > 0.0 {
                                let sums = hsum4_256_ps_sse(a0, a1, a2, a3);
                                let m0 = _mm_movemask_ps(_mm_cmpgt_ps(sums, zero_128)) as u32;
                                if m0 != 0 {
                                    let act = relu2_clamped_4_pos_sse(sums, clamp);
                                    _mm_storeu_ps(hidden_interleaved.add(r * 4), act);
                                    gmask |= 1u32 << j;
                                }
                            }
                        }
                        *group_masks.add(cg) = gmask;
                    }
                    return;
                }

                if batch == 2 {
                    let b0 = q8_blks[0];
                    let b1 = q8_blks[1];
                    let cg_start = r_start / 32;
                    let cg_end = r_end / 32;
                    for cg in cg_start..cg_end {
                        let mut gmask = 0u32;
                        let r_cg = cg * 32;
                        let mut j = 0usize;
                        while j < 32 {
                            let r = r_cg + j;
                            let p0 = weights.add(r * row_bytes);
                            let p1 = p0.add(row_bytes);
                            let mut a00 = zero_ps;
                            let mut a01 = zero_ps;
                            let mut a10 = zero_ps;
                            let mut a11 = zero_ps;
                            let mut off = 0usize;
                            let mut blk = 0usize;
                            macro_rules! step_b2 {
                                ($b_idx:expr, $off_val:expr) => {
                                    let bp0 = p0.add($off_val);
                                    let bp1 = p1.add($off_val);
                                    let wu0 = decode_mxfp4_u8(bp0, values, m4b, nibble);
                                    let sv0 = *lut_ptr.add(*bp0 as usize);
                                    let wu1 = decode_mxfp4_u8(bp1, values, m4b, nibble);
                                    let sv1 = *lut_ptr.add(*bp1 as usize);

                                    let qb0 = b0.add($b_idx);
                                    let y0 = _mm256_load_si256((*qb0).q.as_ptr() as *const __m256i);
                                    let s0 =
                                        _mm256_load_si256((*qb0).seed.as_ptr() as *const __m256i);
                                    let dv0 = (*qb0).scale;
                                    a00 = _mm256_fmadd_ps(
                                        _mm256_set1_ps(dv0 * sv0),
                                        _mm256_cvtepi32_ps(dot_q8!(s0, wu0, y0)),
                                        a00,
                                    );
                                    a10 = _mm256_fmadd_ps(
                                        _mm256_set1_ps(dv0 * sv1),
                                        _mm256_cvtepi32_ps(dot_q8!(s0, wu1, y0)),
                                        a10,
                                    );

                                    let qb1 = b1.add($b_idx);
                                    let y1 = _mm256_load_si256((*qb1).q.as_ptr() as *const __m256i);
                                    let s1 =
                                        _mm256_load_si256((*qb1).seed.as_ptr() as *const __m256i);
                                    let dv1 = (*qb1).scale;
                                    a01 = _mm256_fmadd_ps(
                                        _mm256_set1_ps(dv1 * sv0),
                                        _mm256_cvtepi32_ps(dot_q8!(s1, wu0, y1)),
                                        a01,
                                    );
                                    a11 = _mm256_fmadd_ps(
                                        _mm256_set1_ps(dv1 * sv1),
                                        _mm256_cvtepi32_ps(dot_q8!(s1, wu1, y1)),
                                        a11,
                                    );
                                };
                            }
                            while blk + 2 <= n_blocks {
                                _mm_prefetch(
                                    p0.add(off).wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                _mm_prefetch(
                                    p1.add(off).wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                step_b2!(blk, off);
                                step_b2!(blk + 1, off + MXFP4_BLOCK_BYTES);
                                off += MXFP4_BLOCK_BYTES * 2;
                                blk += 2;
                            }
                            if blk < n_blocks {
                                step_b2!(blk, off);
                            }
                            let sums = hsum4_256_ps_sse(a00, a01, a10, a11);
                            let (act, m4) = relu2_clamped_4_sse(sums, clamp);
                            if m4 != 0 {
                                _mm_storeu_ps(hidden_interleaved.add(r * 2), act);
                                if (m4 & 0b0011) != 0 {
                                    gmask |= 1u32 << j;
                                }
                                if (m4 & 0b1100) != 0 {
                                    gmask |= 1u32 << (j + 1);
                                }
                            }
                            j += 2;
                        }
                        *group_masks.add(cg) = gmask;
                    }
                    return;
                }

                if batch == 3 {
                    let b0 = q8_blks[0];
                    let b1 = q8_blks[1];
                    let b2 = q8_blks[2];
                    let cg_start = r_start / 32;
                    let cg_end = r_end / 32;
                    for cg in cg_start..cg_end {
                        let mut gmask = 0u32;
                        let r_cg = cg * 32;
                        let mut j = 0usize;
                        while j < 32 {
                            let r = r_cg + j;
                            let p0 = weights.add(r * row_bytes);
                            let p1 = p0.add(row_bytes);
                            let mut a00 = zero_ps;
                            let mut a01 = zero_ps;
                            let mut a02 = zero_ps;
                            let mut a10 = zero_ps;
                            let mut a11 = zero_ps;
                            let mut a12 = zero_ps;
                            let mut off = 0usize;
                            let mut blk = 0usize;
                            macro_rules! step_b3 {
                                ($b_idx:expr, $off_val:expr) => {
                                    let qb0 = b0.add($b_idx);
                                    let qb1 = b1.add($b_idx);
                                    let qb2 = b2.add($b_idx);

                                    let bp0 = p0.add($off_val);
                                    let wu0 = decode_mxfp4_u8(bp0, values, m4b, nibble);
                                    let sv0 = *lut_ptr.add(*bp0 as usize);
                                    let y0 = _mm256_load_si256((*qb0).q.as_ptr() as *const __m256i);
                                    let s0 =
                                        _mm256_load_si256((*qb0).seed.as_ptr() as *const __m256i);
                                    a00 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb0).scale * sv0),
                                        _mm256_cvtepi32_ps(dot_q8!(s0, wu0, y0)),
                                        a00,
                                    );
                                    let y1 = _mm256_load_si256((*qb1).q.as_ptr() as *const __m256i);
                                    let s1 =
                                        _mm256_load_si256((*qb1).seed.as_ptr() as *const __m256i);
                                    a01 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb1).scale * sv0),
                                        _mm256_cvtepi32_ps(dot_q8!(s1, wu0, y1)),
                                        a01,
                                    );
                                    let y2 = _mm256_load_si256((*qb2).q.as_ptr() as *const __m256i);
                                    let s2 =
                                        _mm256_load_si256((*qb2).seed.as_ptr() as *const __m256i);
                                    a02 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb2).scale * sv0),
                                        _mm256_cvtepi32_ps(dot_q8!(s2, wu0, y2)),
                                        a02,
                                    );

                                    let bp1 = p1.add($off_val);
                                    let wu1 = decode_mxfp4_u8(bp1, values, m4b, nibble);
                                    let sv1 = *lut_ptr.add(*bp1 as usize);
                                    let y0b =
                                        _mm256_load_si256((*qb0).q.as_ptr() as *const __m256i);
                                    let s0b =
                                        _mm256_load_si256((*qb0).seed.as_ptr() as *const __m256i);
                                    a10 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb0).scale * sv1),
                                        _mm256_cvtepi32_ps(dot_q8!(s0b, wu1, y0b)),
                                        a10,
                                    );
                                    let y1b =
                                        _mm256_load_si256((*qb1).q.as_ptr() as *const __m256i);
                                    let s1b =
                                        _mm256_load_si256((*qb1).seed.as_ptr() as *const __m256i);
                                    a11 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb1).scale * sv1),
                                        _mm256_cvtepi32_ps(dot_q8!(s1b, wu1, y1b)),
                                        a11,
                                    );
                                    let y2b =
                                        _mm256_load_si256((*qb2).q.as_ptr() as *const __m256i);
                                    let s2b =
                                        _mm256_load_si256((*qb2).seed.as_ptr() as *const __m256i);
                                    a12 = _mm256_fmadd_ps(
                                        _mm256_set1_ps((*qb2).scale * sv1),
                                        _mm256_cvtepi32_ps(dot_q8!(s2b, wu1, y2b)),
                                        a12,
                                    );
                                };
                            }
                            while blk + 2 <= n_blocks {
                                _mm_prefetch(
                                    p0.add(off).wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                _mm_prefetch(
                                    p1.add(off).wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                step_b3!(blk, off);
                                step_b3!(blk + 1, off + MXFP4_BLOCK_BYTES);
                                off += MXFP4_BLOCK_BYTES * 2;
                                blk += 2;
                            }
                            if blk < n_blocks {
                                step_b3!(blk, off);
                            }
                            let sums0 = hsum4_256_ps_sse(a00, a01, a02, zero_ps);
                            let (act0, m0) = relu2_clamped_4_sse(sums0, clamp);
                            if (m0 & 0b0111) != 0 {
                                store3_sse(hidden_interleaved.add(r * 3), act0);
                                gmask |= 1u32 << j;
                            }
                            let sums1 = hsum4_256_ps_sse(a10, a11, a12, zero_ps);
                            let (act1, m1) = relu2_clamped_4_sse(sums1, clamp);
                            if (m1 & 0b0111) != 0 {
                                store3_sse(hidden_interleaved.add((r + 1) * 3), act1);
                                gmask |= 1u32 << (j + 1);
                            }
                            j += 2;
                        }
                        *group_masks.add(cg) = gmask;
                    }
                    return;
                }

                let cg_start = r_start / 32;
                let cg_end = r_end / 32;
                for cg in cg_start..cg_end {
                    let mut gmask = 0u32;
                    let r_cg = cg * 32;
                    for j in 0..32 {
                        let r = r_cg + j;
                        let p = weights.add(r * row_bytes);
                        let mut any_pos = false;
                        let mut t_base = 0usize;
                        while t_base < batch {
                            let rem = (batch - t_base).min(4);
                            let mut acc = [zero_ps; 4];
                            let mut off = 0usize;
                            let mut blk = 0usize;
                            macro_rules! step_gen {
                                ($bp:expr, $b_idx:expr) => {
                                    let wu = decode_mxfp4_u8($bp, values, m4b, nibble);
                                    let sv = *lut_ptr.add(*$bp as usize);
                                    for ti in 0..rem {
                                        let qb = q8_blks[t_base + ti].add($b_idx);
                                        let y =
                                            _mm256_load_si256((*qb).q.as_ptr() as *const __m256i);
                                        let s = _mm256_load_si256(
                                            (*qb).seed.as_ptr() as *const __m256i,
                                        );
                                        acc[ti] = _mm256_fmadd_ps(
                                            _mm256_set1_ps((*qb).scale * sv),
                                            _mm256_cvtepi32_ps(dot_q8!(s, wu, y)),
                                            acc[ti],
                                        );
                                    }
                                };
                            }
                            while blk + 2 <= n_blocks {
                                let bp = p.add(off);
                                _mm_prefetch(
                                    bp.wrapping_add(MXFP4_PREFETCH_AHEAD) as *const i8,
                                    _MM_HINT_T0,
                                );
                                step_gen!(bp, blk);
                                step_gen!(bp.add(MXFP4_BLOCK_BYTES), blk + 1);
                                off += MXFP4_BLOCK_BYTES * 2;
                                blk += 2;
                            }
                            if blk < n_blocks {
                                step_gen!(p.add(off), blk);
                            }
                            let sums = hsum4_256_ps_sse(acc[0], acc[1], acc[2], acc[3]);
                            let (act, m4) = relu2_clamped_4_sse(sums, clamp);
                            let mut out_arr = [0.0f32; 4];
                            _mm_storeu_ps(out_arr.as_mut_ptr(), act);
                            for ti in 0..rem {
                                *hidden_interleaved.add(r * batch + t_base + ti) = out_arr[ti];
                            }
                            if (m4 & ((1u32 << rem) - 1)) != 0 {
                                any_pos = true;
                            }
                            t_base += rem;
                        }
                        if any_pos {
                            gmask |= 1u32 << j;
                        }
                    }
                    *group_masks.add(cg) = gmask;
                }
            }
        }
    };
}

macro_rules! dp_vnni {
    ($seed:expr, $wu:expr, $y:expr, $_ones:expr) => {
        _mm256_dpbusd_avx_epi32($seed, $wu, $y)
    };
}

macro_rules! dp_avx2 {
    ($seed:expr, $wu:expr, $y:expr, $ones:expr) => {
        _mm256_add_epi32(
            $seed,
            _mm256_madd_epi16(_mm256_maddubs_epi16($wu, $y), $ones),
        )
    };
}

macro_rules! dp_avx512_vnni {
    ($seed:expr, $wu:expr, $y:expr, $_ones:expr) => {
        _mm256_dpbusd_epi32($seed, $wu, $y)
    };
}

impl_up_q8_rows!(
    mxfp4_up_q8_rows_avx512vnni,
    dp_avx512_vnni,
    "avx512f",
    "avx512bw",
    "avx512vl",
    "avx512vnni",
    "fma"
);
impl_up_q8_rows!(mxfp4_up_q8_rows_avxvnni, dp_vnni, "avx2", "fma", "avxvnni");
impl_up_q8_rows!(mxfp4_up_q8_rows_avx2, dp_avx2, "avx2", "fma");

#[allow(clippy::too_many_arguments)]
pub(crate) fn mxfp4_up_q8_rows_relu2_masks(
    weights: *const u8,
    row_bytes: usize,
    q8_blks: &[*const Q8Block],
    q8_m4: *const Q8Block4,
    x_fallback_ptrs: &[*const f32],
    all_finite: bool,
    hidden_interleaved: *mut f32,
    group_masks: *mut u32,
    r_start: usize,
    r_end: usize,
    clamp: f32,
) {
    if r_start >= r_end || (q8_blks.is_empty() && q8_m4.is_null()) {
        return;
    }
    debug_assert!(r_start.is_multiple_of(32) && r_end.is_multiple_of(32));
    #[cfg(target_arch = "x86_64")]
    {
        if all_finite && has_avx512_vnni() {
            unsafe {
                mxfp4_up_q8_rows_avx512vnni(
                    weights,
                    row_bytes,
                    q8_blks,
                    q8_m4,
                    hidden_interleaved,
                    group_masks,
                    r_start,
                    r_end,
                    clamp,
                );
            }
            return;
        }
        if all_finite
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("avxvnni") {
                unsafe {
                    mxfp4_up_q8_rows_avxvnni(
                        weights,
                        row_bytes,
                        q8_blks,
                        q8_m4,
                        hidden_interleaved,
                        group_masks,
                        r_start,
                        r_end,
                        clamp,
                    );
                }
                return;
            }
            unsafe {
                mxfp4_up_q8_rows_avx2(
                    weights,
                    row_bytes,
                    q8_blks,
                    q8_m4,
                    hidden_interleaved,
                    group_masks,
                    r_start,
                    r_end,
                    clamp,
                );
            }
            return;
        }
    }
    let _ = all_finite;
    let batch = x_fallback_ptrs.len();
    let cols = (row_bytes / MXFP4_BLOCK_BYTES) * MXFP4_BLOCK_ELEMS;
    let cg_start = r_start / 32;
    let cg_end = r_end / 32;
    for cg in cg_start..cg_end {
        let mut gmask = 0u32;
        let r_cg = cg * 32;
        for j in 0..32 {
            let r = r_cg + j;
            let row = unsafe { std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes) };
            let mut any_pos = false;
            for (t, &xp) in x_fallback_ptrs.iter().enumerate() {
                let x = unsafe { std::slice::from_raw_parts(xp, cols) };
                let v = relu2_clamped(mxfp4_dot_scalar(row, x), clamp);
                unsafe {
                    *hidden_interleaved.add(r * batch + t) = v;
                }
                if v != 0.0 {
                    any_pos = true;
                }
            }
            if any_pos {
                gmask |= 1u32 << j;
            }
        }
        unsafe {
            *group_masks.add(cg) = gmask;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn e8m0_all_normal_64(p: *const u8) -> bool {
    use std::arch::x86_64::*;
    unsafe {
        let two = _mm256_set1_epi8(2);
        let lim = _mm256_set1_epi8(-4i8);
        let a = _mm256_sub_epi8(_mm256_loadu_si256(p as *const __m256i), two);
        let b = _mm256_sub_epi8(_mm256_loadu_si256(p.add(32) as *const __m256i), two);
        let mx = _mm256_max_epu8(_mm256_max_epu8(a, b), lim);
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(mx, lim)) == -1i32
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn e8m0_half_8_normal(p: *const u8) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i));
        _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_sub_epi32(e, _mm256_set1_epi32(1)),
            23,
        ))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn e8m0_half_8(p: *const u8) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i));
        let normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
        let sub_m = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
        let nan_m = _mm256_cmpeq_epi32(e, _mm256_set1_epi32(255));
        let special = _mm256_or_si256(sub_m, nan_m);
        if _mm256_testz_si256(special, special) != 0 {
            return _mm256_castsi256_ps(normal);
        }
        let sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x0020_0000), e);
        let with_sub = _mm256_blendv_epi8(normal, sub, sub_m);
        let with_nan = _mm256_blendv_epi8(with_sub, _mm256_set1_epi32(0x7fc0_0000), nan_m);
        _mm256_castsi256_ps(with_nan)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn mxfp4_sparse_down_colmajor_avx2(
    w_colmajor: *const u8,
    latent_dim: usize,
    active_cgs: &[u16],
    active_masks: &[u32],
    hidden_interleaved: *const f32,
    batch: usize,
    out_base: *mut f32,
    out_stride: usize,
    r0: usize,
    r1: usize,
    weight_scale: f32,
) {
    use std::arch::x86_64::*;
    let n_active = active_cgs.len();
    let group_bytes = latent_dim * MXFP4_BLOCK_BYTES;
    let col_stride = latent_dim >> 1;
    let pf_ahead = 3usize;
    unsafe {
        let v_lut = _mm256_load_si256(MXFP4_VALUES_I8.0.as_ptr() as *const __m256i);
        let v_lut128 = _mm256_castsi256_si128(v_lut);
        let v_m4b = _mm256_set1_epi8(0x0f);
        let v_m4b128 = _mm_set1_epi8(0x0f);
        let z = _mm256_setzero_ps();
        let v_wscale = _mm256_set1_ps(weight_scale);

        if n_active == 0 {
            for t in 0..batch {
                let dst = out_base.add(t * out_stride);
                let mut r = r0;
                while r < r1 {
                    _mm256_storeu_ps(dst.add(r), z);
                    r += 8;
                }
            }
            return;
        }

        if batch == 1 {
            let mut r_base = r0;
            while r_base < r1 {
                let ch_byte = (r_base >> 6) * 32;
                let mut acc = Aligned32([0.0f32; 64]);
                let prime = n_active.min(pf_ahead);
                for pi in 0..prime {
                    let pg = w_colmajor.add((*active_cgs.get_unchecked(pi) as usize) * group_bytes);
                    _mm_prefetch(pg.add(r_base) as *const i8, _MM_HINT_T0);
                    let pcols = pg.add(latent_dim + ch_byte);
                    let mut pm = *active_masks.get_unchecked(pi);
                    while pm != 0 {
                        let pj = pm.trailing_zeros() as usize;
                        pm &= pm - 1;
                        _mm_prefetch(pcols.add(pj * col_stride) as *const i8, _MM_HINT_T0);
                    }
                }
                for ai in 0..n_active {
                    if ai + pf_ahead < n_active {
                        let pi = ai + pf_ahead;
                        let pg =
                            w_colmajor.add((*active_cgs.get_unchecked(pi) as usize) * group_bytes);
                        _mm_prefetch(pg.add(r_base) as *const i8, _MM_HINT_T0);
                        let pcols = pg.add(latent_dim + ch_byte);
                        let mut pm = *active_masks.get_unchecked(pi);
                        while pm != 0 {
                            let pj = pm.trailing_zeros() as usize;
                            pm &= pm - 1;
                            _mm_prefetch(pcols.add(pj * col_stride) as *const i8, _MM_HINT_T0);
                        }
                    }
                    let cg = *active_cgs.get_unchecked(ai) as usize;
                    let mut mask = *active_masks.get_unchecked(ai);
                    let g_ptr = w_colmajor.add(cg * group_bytes);
                    let cols = g_ptr.add(latent_dim + ch_byte);
                    let mut g0 = z;
                    let mut g1 = z;
                    let mut g2 = z;
                    let mut g3 = z;
                    let mut g4 = z;
                    let mut g5 = z;
                    let mut g6 = z;
                    let mut g7 = z;
                    while mask != 0 {
                        let j = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if mask != 0 {
                            let next_j = mask.trailing_zeros() as usize;
                            _mm_prefetch(cols.add(next_j * col_stride) as *const i8, _MM_HINT_T0);
                        }
                        let cp = cols.add(j * col_stride);
                        let a = _mm256_broadcast_ss(&*hidden_interleaved.add(cg * 32 + j));
                        let q256 = _mm256_loadu_si256(cp as *const __m256i);
                        let w_lo = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(q256, v_m4b));
                        let w_hi = _mm256_shuffle_epi8(
                            v_lut,
                            _mm256_and_si256(_mm256_srli_epi16(q256, 4), v_m4b),
                        );
                        let lo0 = _mm256_castsi256_si128(w_lo);
                        let lo1 = _mm256_extracti128_si256(w_lo, 1);
                        let hi0 = _mm256_castsi256_si128(w_hi);
                        let hi1 = _mm256_extracti128_si256(w_hi, 1);
                        g0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), a, g0);
                        g1 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))),
                            a,
                            g1,
                        );
                        g2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), a, g2);
                        g3 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))),
                            a,
                            g3,
                        );
                        g4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), a, g4);
                        g5 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))),
                            a,
                            g5,
                        );
                        g6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), a, g6);
                        g7 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))),
                            a,
                            g7,
                        );
                    }
                    let sc = g_ptr.add(r_base);
                    let ap = acc.0.as_mut_ptr();
                    if e8m0_all_normal_64(sc) {
                        _mm256_store_ps(
                            ap,
                            _mm256_fmadd_ps(g0, e8m0_half_8_normal(sc), _mm256_load_ps(ap)),
                        );
                        _mm256_store_ps(
                            ap.add(8),
                            _mm256_fmadd_ps(
                                g1,
                                e8m0_half_8_normal(sc.add(8)),
                                _mm256_load_ps(ap.add(8)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(16),
                            _mm256_fmadd_ps(
                                g2,
                                e8m0_half_8_normal(sc.add(16)),
                                _mm256_load_ps(ap.add(16)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(24),
                            _mm256_fmadd_ps(
                                g3,
                                e8m0_half_8_normal(sc.add(24)),
                                _mm256_load_ps(ap.add(24)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(32),
                            _mm256_fmadd_ps(
                                g4,
                                e8m0_half_8_normal(sc.add(32)),
                                _mm256_load_ps(ap.add(32)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(40),
                            _mm256_fmadd_ps(
                                g5,
                                e8m0_half_8_normal(sc.add(40)),
                                _mm256_load_ps(ap.add(40)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(48),
                            _mm256_fmadd_ps(
                                g6,
                                e8m0_half_8_normal(sc.add(48)),
                                _mm256_load_ps(ap.add(48)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(56),
                            _mm256_fmadd_ps(
                                g7,
                                e8m0_half_8_normal(sc.add(56)),
                                _mm256_load_ps(ap.add(56)),
                            ),
                        );
                    } else {
                        _mm256_store_ps(
                            ap,
                            _mm256_fmadd_ps(g0, e8m0_half_8(sc), _mm256_load_ps(ap)),
                        );
                        _mm256_store_ps(
                            ap.add(8),
                            _mm256_fmadd_ps(g1, e8m0_half_8(sc.add(8)), _mm256_load_ps(ap.add(8))),
                        );
                        _mm256_store_ps(
                            ap.add(16),
                            _mm256_fmadd_ps(
                                g2,
                                e8m0_half_8(sc.add(16)),
                                _mm256_load_ps(ap.add(16)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(24),
                            _mm256_fmadd_ps(
                                g3,
                                e8m0_half_8(sc.add(24)),
                                _mm256_load_ps(ap.add(24)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(32),
                            _mm256_fmadd_ps(
                                g4,
                                e8m0_half_8(sc.add(32)),
                                _mm256_load_ps(ap.add(32)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(40),
                            _mm256_fmadd_ps(
                                g5,
                                e8m0_half_8(sc.add(40)),
                                _mm256_load_ps(ap.add(40)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(48),
                            _mm256_fmadd_ps(
                                g6,
                                e8m0_half_8(sc.add(48)),
                                _mm256_load_ps(ap.add(48)),
                            ),
                        );
                        _mm256_store_ps(
                            ap.add(56),
                            _mm256_fmadd_ps(
                                g7,
                                e8m0_half_8(sc.add(56)),
                                _mm256_load_ps(ap.add(56)),
                            ),
                        );
                    }
                }
                let dst = out_base.add(r_base);
                let ap = acc.0.as_ptr();
                for v in 0..8 {
                    _mm256_storeu_ps(
                        dst.add(v * 8),
                        _mm256_mul_ps(_mm256_load_ps(ap.add(v * 8)), v_wscale),
                    );
                }
                r_base += 64;
            }
            return;
        }

        let mut t_base = 0usize;
        while t_base < batch {
            let rem = (batch - t_base).min(4);
            let mut r_base = r0;
            while r_base < r1 {
                let ch_byte = (r_base >> 6) * 32;
                let mut acc = Aligned32([[0.0f32; 64]; 4]);
                let prime = n_active.min(pf_ahead);
                for pi in 0..prime {
                    let pg = w_colmajor.add((*active_cgs.get_unchecked(pi) as usize) * group_bytes);
                    _mm_prefetch(pg.add(r_base) as *const i8, _MM_HINT_T0);
                    let pcols = pg.add(latent_dim + ch_byte);
                    let mut pm = *active_masks.get_unchecked(pi);
                    while pm != 0 {
                        let pj = pm.trailing_zeros() as usize;
                        pm &= pm - 1;
                        _mm_prefetch(pcols.add(pj * col_stride) as *const i8, _MM_HINT_T0);
                    }
                }

                if rem == 2 {
                    for ai in 0..n_active {
                        if ai + pf_ahead < n_active {
                            let pi = ai + pf_ahead;
                            let pg = w_colmajor
                                .add((*active_cgs.get_unchecked(pi) as usize) * group_bytes);
                            _mm_prefetch(pg.add(r_base) as *const i8, _MM_HINT_T0);
                            let pcols = pg.add(latent_dim + ch_byte);
                            let mut pm = *active_masks.get_unchecked(pi);
                            while pm != 0 {
                                let pj = pm.trailing_zeros() as usize;
                                pm &= pm - 1;
                                _mm_prefetch(pcols.add(pj * col_stride) as *const i8, _MM_HINT_T0);
                            }
                        }
                        let cg = *active_cgs.get_unchecked(ai) as usize;
                        let mask0 = *active_masks.get_unchecked(ai);
                        let g_ptr = w_colmajor.add(cg * group_bytes);
                        let cols = g_ptr.add(latent_dim + ch_byte);
                        let sc = g_ptr.add(r_base);
                        let normal_sc = e8m0_all_normal_64(sc);
                        for half in 0..2 {
                            let p = half * 32;
                            let mut g00 = z;
                            let mut g01 = z;
                            let mut g02 = z;
                            let mut g03 = z;
                            let mut g10 = z;
                            let mut g11 = z;
                            let mut g12 = z;
                            let mut g13 = z;
                            let mut mask = mask0;
                            while mask != 0 {
                                let j = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                if half == 0 && mask != 0 {
                                    let next_j = mask.trailing_zeros() as usize;
                                    _mm_prefetch(
                                        cols.add(next_j * col_stride) as *const i8,
                                        _MM_HINT_T0,
                                    );
                                }
                                let cp = cols.add(j * col_stride);
                                let hp = hidden_interleaved.add((cg * 32 + j) * batch + t_base);
                                let a0 = _mm256_broadcast_ss(&*hp);
                                let a1 = _mm256_broadcast_ss(&*hp.add(1));
                                let q256 = _mm256_loadu_si256(cp as *const __m256i);
                                let nib = if half == 0 {
                                    q256
                                } else {
                                    _mm256_srli_epi16(q256, 4)
                                };
                                let w = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(nib, v_m4b));
                                let w0 = _mm256_castsi256_si128(w);
                                let w1 = _mm256_extracti128_si256(w, 1);
                                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0));
                                let f1 =
                                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0, 8)));
                                let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1));
                                let f3 =
                                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1, 8)));
                                g00 = _mm256_fmadd_ps(f0, a0, g00);
                                g10 = _mm256_fmadd_ps(f0, a1, g10);
                                g01 = _mm256_fmadd_ps(f1, a0, g01);
                                g11 = _mm256_fmadd_ps(f1, a1, g11);
                                g02 = _mm256_fmadd_ps(f2, a0, g02);
                                g12 = _mm256_fmadd_ps(f2, a1, g12);
                                g03 = _mm256_fmadd_ps(f3, a0, g03);
                                g13 = _mm256_fmadd_ps(f3, a1, g13);
                            }
                            let (s0, s1, s2, s3) = if normal_sc {
                                (
                                    e8m0_half_8_normal(sc.add(p)),
                                    e8m0_half_8_normal(sc.add(p + 8)),
                                    e8m0_half_8_normal(sc.add(p + 16)),
                                    e8m0_half_8_normal(sc.add(p + 24)),
                                )
                            } else {
                                (
                                    e8m0_half_8(sc.add(p)),
                                    e8m0_half_8(sc.add(p + 8)),
                                    e8m0_half_8(sc.add(p + 16)),
                                    e8m0_half_8(sc.add(p + 24)),
                                )
                            };
                            let ap0 = acc.0[0].as_mut_ptr().add(p);
                            let ap1 = acc.0[1].as_mut_ptr().add(p);
                            _mm256_store_ps(ap0, _mm256_fmadd_ps(g00, s0, _mm256_load_ps(ap0)));
                            _mm256_store_ps(ap1, _mm256_fmadd_ps(g10, s0, _mm256_load_ps(ap1)));
                            _mm256_store_ps(
                                ap0.add(8),
                                _mm256_fmadd_ps(g01, s1, _mm256_load_ps(ap0.add(8))),
                            );
                            _mm256_store_ps(
                                ap1.add(8),
                                _mm256_fmadd_ps(g11, s1, _mm256_load_ps(ap1.add(8))),
                            );
                            _mm256_store_ps(
                                ap0.add(16),
                                _mm256_fmadd_ps(g02, s2, _mm256_load_ps(ap0.add(16))),
                            );
                            _mm256_store_ps(
                                ap1.add(16),
                                _mm256_fmadd_ps(g12, s2, _mm256_load_ps(ap1.add(16))),
                            );
                            _mm256_store_ps(
                                ap0.add(24),
                                _mm256_fmadd_ps(g03, s3, _mm256_load_ps(ap0.add(24))),
                            );
                            _mm256_store_ps(
                                ap1.add(24),
                                _mm256_fmadd_ps(g13, s3, _mm256_load_ps(ap1.add(24))),
                            );
                        }
                    }
                } else if rem == 4 {
                    for ai in 0..n_active {
                        if ai + pf_ahead < n_active {
                            let pi = ai + pf_ahead;
                            let pg = w_colmajor
                                .add((*active_cgs.get_unchecked(pi) as usize) * group_bytes);
                            _mm_prefetch(pg.add(r_base) as *const i8, _MM_HINT_T0);
                            let pcols = pg.add(latent_dim + ch_byte);
                            let mut pm = *active_masks.get_unchecked(pi);
                            while pm != 0 {
                                let pj = pm.trailing_zeros() as usize;
                                pm &= pm - 1;
                                _mm_prefetch(pcols.add(pj * col_stride) as *const i8, _MM_HINT_T0);
                            }
                        }
                        let cg = *active_cgs.get_unchecked(ai) as usize;
                        let mask0 = *active_masks.get_unchecked(ai);
                        let g_ptr = w_colmajor.add(cg * group_bytes);
                        let cols = g_ptr.add(latent_dim + ch_byte);
                        let sc = g_ptr.add(r_base);
                        let normal_sc = e8m0_all_normal_64(sc);
                        for p_idx in 0..4 {
                            let p = p_idx * 16;
                            let b0 = p & 31;
                            let hi_half = p >= 32;
                            let mut g00 = z;
                            let mut g01 = z;
                            let mut g10 = z;
                            let mut g11 = z;
                            let mut g20 = z;
                            let mut g21 = z;
                            let mut g30 = z;
                            let mut g31 = z;
                            let mut mask = mask0;
                            while mask != 0 {
                                let j = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                if p_idx == 0 && mask != 0 {
                                    let next_j = mask.trailing_zeros() as usize;
                                    _mm_prefetch(
                                        cols.add(next_j * col_stride) as *const i8,
                                        _MM_HINT_T0,
                                    );
                                }
                                let cp = cols.add(j * col_stride + b0);
                                let hp = hidden_interleaved.add((cg * 32 + j) * batch + t_base);
                                let a0 = _mm256_broadcast_ss(&*hp);
                                let a1 = _mm256_broadcast_ss(&*hp.add(1));
                                let a2 = _mm256_broadcast_ss(&*hp.add(2));
                                let a3 = _mm256_broadcast_ss(&*hp.add(3));
                                let q = _mm_loadu_si128(cp as *const __m128i);
                                let nib = if hi_half { _mm_srli_epi16(q, 4) } else { q };
                                let w = _mm_shuffle_epi8(v_lut128, _mm_and_si128(nib, v_m4b128));
                                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w));
                                let f1 =
                                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w, 8)));
                                g00 = _mm256_fmadd_ps(f0, a0, g00);
                                g10 = _mm256_fmadd_ps(f0, a1, g10);
                                g20 = _mm256_fmadd_ps(f0, a2, g20);
                                g30 = _mm256_fmadd_ps(f0, a3, g30);
                                g01 = _mm256_fmadd_ps(f1, a0, g01);
                                g11 = _mm256_fmadd_ps(f1, a1, g11);
                                g21 = _mm256_fmadd_ps(f1, a2, g21);
                                g31 = _mm256_fmadd_ps(f1, a3, g31);
                            }
                            let (s0, s1) = if normal_sc {
                                (
                                    e8m0_half_8_normal(sc.add(p)),
                                    e8m0_half_8_normal(sc.add(p + 8)),
                                )
                            } else {
                                (e8m0_half_8(sc.add(p)), e8m0_half_8(sc.add(p + 8)))
                            };
                            let ap0 = acc.0[0].as_mut_ptr().add(p);
                            let ap1 = acc.0[1].as_mut_ptr().add(p);
                            let ap2 = acc.0[2].as_mut_ptr().add(p);
                            let ap3 = acc.0[3].as_mut_ptr().add(p);
                            _mm256_store_ps(ap0, _mm256_fmadd_ps(g00, s0, _mm256_load_ps(ap0)));
                            _mm256_store_ps(ap1, _mm256_fmadd_ps(g10, s0, _mm256_load_ps(ap1)));
                            _mm256_store_ps(ap2, _mm256_fmadd_ps(g20, s0, _mm256_load_ps(ap2)));
                            _mm256_store_ps(ap3, _mm256_fmadd_ps(g30, s0, _mm256_load_ps(ap3)));
                            _mm256_store_ps(
                                ap0.add(8),
                                _mm256_fmadd_ps(g01, s1, _mm256_load_ps(ap0.add(8))),
                            );
                            _mm256_store_ps(
                                ap1.add(8),
                                _mm256_fmadd_ps(g11, s1, _mm256_load_ps(ap1.add(8))),
                            );
                            _mm256_store_ps(
                                ap2.add(8),
                                _mm256_fmadd_ps(g21, s1, _mm256_load_ps(ap2.add(8))),
                            );
                            _mm256_store_ps(
                                ap3.add(8),
                                _mm256_fmadd_ps(g31, s1, _mm256_load_ps(ap3.add(8))),
                            );
                        }
                    }
                } else if rem == 3 {
                    for ai in 0..n_active {
                        if ai + pf_ahead < n_active {
                            let pi = ai + pf_ahead;
                            let pg = w_colmajor
                                .add((*active_cgs.get_unchecked(pi) as usize) * group_bytes);
                            _mm_prefetch(pg.add(r_base) as *const i8, _MM_HINT_T0);
                            let pcols = pg.add(latent_dim + ch_byte);
                            let mut pm = *active_masks.get_unchecked(pi);
                            while pm != 0 {
                                let pj = pm.trailing_zeros() as usize;
                                pm &= pm - 1;
                                _mm_prefetch(pcols.add(pj * col_stride) as *const i8, _MM_HINT_T0);
                            }
                        }
                        let cg = *active_cgs.get_unchecked(ai) as usize;
                        let mask0 = *active_masks.get_unchecked(ai);
                        let g_ptr = w_colmajor.add(cg * group_bytes);
                        let cols = g_ptr.add(latent_dim + ch_byte);
                        let sc = g_ptr.add(r_base);
                        let normal_sc = e8m0_all_normal_64(sc);
                        for p_idx in 0..4 {
                            let p = p_idx * 16;
                            let b0 = p & 31;
                            let hi_half = p >= 32;
                            let mut g00 = z;
                            let mut g01 = z;
                            let mut g10 = z;
                            let mut g11 = z;
                            let mut g20 = z;
                            let mut g21 = z;
                            let mut mask = mask0;
                            while mask != 0 {
                                let j = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                if p_idx == 0 && mask != 0 {
                                    let next_j = mask.trailing_zeros() as usize;
                                    _mm_prefetch(
                                        cols.add(next_j * col_stride) as *const i8,
                                        _MM_HINT_T0,
                                    );
                                }
                                let cp = cols.add(j * col_stride + b0);
                                let hp = hidden_interleaved.add((cg * 32 + j) * batch + t_base);
                                let a0 = _mm256_broadcast_ss(&*hp);
                                let a1 = _mm256_broadcast_ss(&*hp.add(1));
                                let a2 = _mm256_broadcast_ss(&*hp.add(2));
                                let q = _mm_loadu_si128(cp as *const __m128i);
                                let nib = if hi_half { _mm_srli_epi16(q, 4) } else { q };
                                let w = _mm_shuffle_epi8(v_lut128, _mm_and_si128(nib, v_m4b128));
                                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w));
                                let f1 =
                                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w, 8)));
                                g00 = _mm256_fmadd_ps(f0, a0, g00);
                                g10 = _mm256_fmadd_ps(f0, a1, g10);
                                g20 = _mm256_fmadd_ps(f0, a2, g20);
                                g01 = _mm256_fmadd_ps(f1, a0, g01);
                                g11 = _mm256_fmadd_ps(f1, a1, g11);
                                g21 = _mm256_fmadd_ps(f1, a2, g21);
                            }
                            let (s0, s1) = if normal_sc {
                                (
                                    e8m0_half_8_normal(sc.add(p)),
                                    e8m0_half_8_normal(sc.add(p + 8)),
                                )
                            } else {
                                (e8m0_half_8(sc.add(p)), e8m0_half_8(sc.add(p + 8)))
                            };
                            let ap0 = acc.0[0].as_mut_ptr().add(p);
                            let ap1 = acc.0[1].as_mut_ptr().add(p);
                            let ap2 = acc.0[2].as_mut_ptr().add(p);
                            _mm256_store_ps(ap0, _mm256_fmadd_ps(g00, s0, _mm256_load_ps(ap0)));
                            _mm256_store_ps(ap1, _mm256_fmadd_ps(g10, s0, _mm256_load_ps(ap1)));
                            _mm256_store_ps(ap2, _mm256_fmadd_ps(g20, s0, _mm256_load_ps(ap2)));
                            _mm256_store_ps(
                                ap0.add(8),
                                _mm256_fmadd_ps(g01, s1, _mm256_load_ps(ap0.add(8))),
                            );
                            _mm256_store_ps(
                                ap1.add(8),
                                _mm256_fmadd_ps(g11, s1, _mm256_load_ps(ap1.add(8))),
                            );
                            _mm256_store_ps(
                                ap2.add(8),
                                _mm256_fmadd_ps(g21, s1, _mm256_load_ps(ap2.add(8))),
                            );
                        }
                    }
                } else {
                    for ai in 0..n_active {
                        if ai + pf_ahead < n_active {
                            let pi = ai + pf_ahead;
                            let pg = w_colmajor
                                .add((*active_cgs.get_unchecked(pi) as usize) * group_bytes);
                            _mm_prefetch(pg.add(r_base) as *const i8, _MM_HINT_T0);
                            let pcols = pg.add(latent_dim + ch_byte);
                            let mut pm = *active_masks.get_unchecked(pi);
                            while pm != 0 {
                                let pj = pm.trailing_zeros() as usize;
                                pm &= pm - 1;
                                _mm_prefetch(pcols.add(pj * col_stride) as *const i8, _MM_HINT_T0);
                            }
                        }
                        let cg = *active_cgs.get_unchecked(ai) as usize;
                        let mut mask = *active_masks.get_unchecked(ai);
                        let g_ptr = w_colmajor.add(cg * group_bytes);
                        let cols = g_ptr.add(latent_dim + ch_byte);
                        let mut g0 = z;
                        let mut g1 = z;
                        let mut g2 = z;
                        let mut g3 = z;
                        let mut g4 = z;
                        let mut g5 = z;
                        let mut g6 = z;
                        let mut g7 = z;
                        while mask != 0 {
                            let j = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if mask != 0 {
                                let next_j = mask.trailing_zeros() as usize;
                                _mm_prefetch(
                                    cols.add(next_j * col_stride) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            let cp = cols.add(j * col_stride);
                            let a = _mm256_broadcast_ss(
                                &*hidden_interleaved.add((cg * 32 + j) * batch + t_base),
                            );
                            let q256 = _mm256_loadu_si256(cp as *const __m256i);
                            let w_lo = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(q256, v_m4b));
                            let w_hi = _mm256_shuffle_epi8(
                                v_lut,
                                _mm256_and_si256(_mm256_srli_epi16(q256, 4), v_m4b),
                            );
                            let lo0 = _mm256_castsi256_si128(w_lo);
                            let lo1 = _mm256_extracti128_si256(w_lo, 1);
                            let hi0 = _mm256_castsi256_si128(w_hi);
                            let hi1 = _mm256_extracti128_si256(w_hi, 1);
                            g0 = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)),
                                a,
                                g0,
                            );
                            g1 = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))),
                                a,
                                g1,
                            );
                            g2 = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)),
                                a,
                                g2,
                            );
                            g3 = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))),
                                a,
                                g3,
                            );
                            g4 = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)),
                                a,
                                g4,
                            );
                            g5 = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))),
                                a,
                                g5,
                            );
                            g6 = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)),
                                a,
                                g6,
                            );
                            g7 = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))),
                                a,
                                g7,
                            );
                        }
                        let sc = g_ptr.add(r_base);
                        let ap = acc.0[0].as_mut_ptr();
                        if e8m0_all_normal_64(sc) {
                            _mm256_store_ps(
                                ap,
                                _mm256_fmadd_ps(g0, e8m0_half_8_normal(sc), _mm256_load_ps(ap)),
                            );
                            _mm256_store_ps(
                                ap.add(8),
                                _mm256_fmadd_ps(
                                    g1,
                                    e8m0_half_8_normal(sc.add(8)),
                                    _mm256_load_ps(ap.add(8)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(16),
                                _mm256_fmadd_ps(
                                    g2,
                                    e8m0_half_8_normal(sc.add(16)),
                                    _mm256_load_ps(ap.add(16)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(24),
                                _mm256_fmadd_ps(
                                    g3,
                                    e8m0_half_8_normal(sc.add(24)),
                                    _mm256_load_ps(ap.add(24)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(32),
                                _mm256_fmadd_ps(
                                    g4,
                                    e8m0_half_8_normal(sc.add(32)),
                                    _mm256_load_ps(ap.add(32)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(40),
                                _mm256_fmadd_ps(
                                    g5,
                                    e8m0_half_8_normal(sc.add(40)),
                                    _mm256_load_ps(ap.add(40)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(48),
                                _mm256_fmadd_ps(
                                    g6,
                                    e8m0_half_8_normal(sc.add(48)),
                                    _mm256_load_ps(ap.add(48)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(56),
                                _mm256_fmadd_ps(
                                    g7,
                                    e8m0_half_8_normal(sc.add(56)),
                                    _mm256_load_ps(ap.add(56)),
                                ),
                            );
                        } else {
                            _mm256_store_ps(
                                ap,
                                _mm256_fmadd_ps(g0, e8m0_half_8(sc), _mm256_load_ps(ap)),
                            );
                            _mm256_store_ps(
                                ap.add(8),
                                _mm256_fmadd_ps(
                                    g1,
                                    e8m0_half_8(sc.add(8)),
                                    _mm256_load_ps(ap.add(8)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(16),
                                _mm256_fmadd_ps(
                                    g2,
                                    e8m0_half_8(sc.add(16)),
                                    _mm256_load_ps(ap.add(16)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(24),
                                _mm256_fmadd_ps(
                                    g3,
                                    e8m0_half_8(sc.add(24)),
                                    _mm256_load_ps(ap.add(24)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(32),
                                _mm256_fmadd_ps(
                                    g4,
                                    e8m0_half_8(sc.add(32)),
                                    _mm256_load_ps(ap.add(32)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(40),
                                _mm256_fmadd_ps(
                                    g5,
                                    e8m0_half_8(sc.add(40)),
                                    _mm256_load_ps(ap.add(40)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(48),
                                _mm256_fmadd_ps(
                                    g6,
                                    e8m0_half_8(sc.add(48)),
                                    _mm256_load_ps(ap.add(48)),
                                ),
                            );
                            _mm256_store_ps(
                                ap.add(56),
                                _mm256_fmadd_ps(
                                    g7,
                                    e8m0_half_8(sc.add(56)),
                                    _mm256_load_ps(ap.add(56)),
                                ),
                            );
                        }
                    }
                }

                for (ti, acc_row) in acc.0.iter().enumerate().take(rem) {
                    let dst = out_base.add((t_base + ti) * out_stride + r_base);
                    let ap = acc_row.as_ptr();
                    for v in 0..8 {
                        _mm256_storeu_ps(
                            dst.add(v * 8),
                            _mm256_mul_ps(_mm256_load_ps(ap.add(v * 8)), v_wscale),
                        );
                    }
                }
                r_base += 64;
            }
            t_base += rem;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
#[inline]
unsafe fn e8m0_all_normal_64_avx512(p: *const u8) -> bool {
    use std::arch::x86_64::*;
    unsafe {
        let v = _mm512_loadu_si512(p as *const __m512i);
        let shifted = _mm512_sub_epi8(v, _mm512_set1_epi8(2));
        _mm512_cmple_epu8_mask(shifted, _mm512_set1_epi8(-4i8)) == u64::MAX
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn e8m0_half_16_normal(p: *const u8) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    unsafe {
        let e = _mm512_cvtepu8_epi32(_mm_loadu_si128(p as *const __m128i));
        _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_sub_epi32(e, _mm512_set1_epi32(1)),
            23,
        ))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn e8m0_half_16(p: *const u8) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    unsafe {
        let e = _mm512_cvtepu8_epi32(_mm_loadu_si128(p as *const __m128i));
        let normal = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
        let sub_m = _mm512_cmplt_epi32_mask(e, _mm512_set1_epi32(2));
        let nan_m = _mm512_cmpeq_epi32_mask(e, _mm512_set1_epi32(255));
        if (sub_m | nan_m) == 0 {
            return _mm512_castsi512_ps(normal);
        }
        let sub = _mm512_sllv_epi32(_mm512_set1_epi32(0x0020_0000), e);
        let with_sub = _mm512_mask_blend_epi32(sub_m, normal, sub);
        let with_nan = _mm512_mask_blend_epi32(nan_m, with_sub, _mm512_set1_epi32(0x7fc0_0000));
        _mm512_castsi512_ps(with_nan)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
#[inline]
unsafe fn e8m0_half_64_avx512(
    sc: *const u8,
) -> (
    std::arch::x86_64::__m512,
    std::arch::x86_64::__m512,
    std::arch::x86_64::__m512,
    std::arch::x86_64::__m512,
) {
    unsafe {
        if e8m0_all_normal_64_avx512(sc) {
            (
                e8m0_half_16_normal(sc),
                e8m0_half_16_normal(sc.add(16)),
                e8m0_half_16_normal(sc.add(32)),
                e8m0_half_16_normal(sc.add(48)),
            )
        } else {
            (
                e8m0_half_16(sc),
                e8m0_half_16(sc.add(16)),
                e8m0_half_16(sc.add(32)),
                e8m0_half_16(sc.add(48)),
            )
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
pub(crate) unsafe fn mxfp4_sparse_down_colmajor_avx512(
    w_colmajor: *const u8,
    latent_dim: usize,
    active_cgs: &[u16],
    active_masks: &[u32],
    hidden_interleaved: *const f32,
    batch: usize,
    out_base: *mut f32,
    out_stride: usize,
    r0: usize,
    r1: usize,
    weight_scale: f32,
) {
    use std::arch::x86_64::*;
    if r0 >= r1 || batch == 0 {
        return;
    }
    let n_active = active_cgs.len();
    let group_bytes = latent_dim * MXFP4_BLOCK_BYTES;
    let col_stride = latent_dim >> 1;
    let pf_ahead = 3usize;
    unsafe {
        let v_lut = _mm256_load_si256(MXFP4_VALUES_I8.0.as_ptr() as *const __m256i);
        let v_m4b = _mm256_set1_epi8(0x0f);
        let z = _mm512_setzero_ps();
        let v_wscale = _mm512_set1_ps(weight_scale);

        if n_active == 0 {
            for t in 0..batch {
                let dst = out_base.add(t * out_stride);
                let mut r = r0;
                while r < r1 {
                    _mm512_storeu_ps(dst.add(r), z);
                    r += 16;
                }
            }
            return;
        }

        macro_rules! prefetch_cg {
            ($idx:expr, $rb:expr, $cb:expr) => {{
                let pi = $idx;
                let pg = w_colmajor.add((*active_cgs.get_unchecked(pi) as usize) * group_bytes);
                _mm_prefetch(pg.add($rb) as *const i8, _MM_HINT_T0);
                let pcols = pg.add(latent_dim + $cb);
                let mut pm = *active_masks.get_unchecked(pi);
                while pm != 0 {
                    let pj = pm.trailing_zeros() as usize;
                    pm &= pm - 1;
                    _mm_prefetch(pcols.add(pj * col_stride) as *const i8, _MM_HINT_T0);
                }
            }};
        }

        macro_rules! unpack_col64 {
            ($cp:expr) => {{
                let q256 = _mm256_loadu_si256($cp as *const __m256i);
                let w_lo = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(q256, v_m4b));
                let w_hi =
                    _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(q256, 4), v_m4b));
                let lo0 = _mm256_castsi256_si128(w_lo);
                let lo1 = _mm256_extracti128_si256(w_lo, 1);
                let hi0 = _mm256_castsi256_si128(w_hi);
                let hi1 = _mm256_extracti128_si256(w_hi, 1);
                (
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo0)),
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo1)),
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi0)),
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi1)),
                )
            }};
        }

        if batch == 1 {
            let mut r_base = r0;
            while r_base < r1 {
                let ch_byte = (r_base >> 6) * 32;
                let mut acc0 = z;
                let mut acc1 = z;
                let mut acc2 = z;
                let mut acc3 = z;
                let prime = n_active.min(pf_ahead);
                for pi in 0..prime {
                    prefetch_cg!(pi, r_base, ch_byte);
                }
                for ai in 0..n_active {
                    if ai + pf_ahead < n_active {
                        prefetch_cg!(ai + pf_ahead, r_base, ch_byte);
                    }
                    let cg = *active_cgs.get_unchecked(ai) as usize;
                    let mut mask = *active_masks.get_unchecked(ai);
                    let g_ptr = w_colmajor.add(cg * group_bytes);
                    let cols = g_ptr.add(latent_dim + ch_byte);
                    let mut g0 = z;
                    let mut g1 = z;
                    let mut g2 = z;
                    let mut g3 = z;
                    while mask != 0 {
                        let j = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if mask != 0 {
                            let next_j = mask.trailing_zeros() as usize;
                            _mm_prefetch(cols.add(next_j * col_stride) as *const i8, _MM_HINT_T0);
                        }
                        let a = _mm512_set1_ps(*hidden_interleaved.add(cg * 32 + j));
                        let (f0, f1, f2, f3) = unpack_col64!(cols.add(j * col_stride));
                        g0 = _mm512_fmadd_ps(f0, a, g0);
                        g1 = _mm512_fmadd_ps(f1, a, g1);
                        g2 = _mm512_fmadd_ps(f2, a, g2);
                        g3 = _mm512_fmadd_ps(f3, a, g3);
                    }
                    let (s0, s1, s2, s3) = e8m0_half_64_avx512(g_ptr.add(r_base));
                    acc0 = _mm512_fmadd_ps(g0, s0, acc0);
                    acc1 = _mm512_fmadd_ps(g1, s1, acc1);
                    acc2 = _mm512_fmadd_ps(g2, s2, acc2);
                    acc3 = _mm512_fmadd_ps(g3, s3, acc3);
                }
                let dst = out_base.add(r_base);
                _mm512_storeu_ps(dst, _mm512_mul_ps(acc0, v_wscale));
                _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(acc1, v_wscale));
                _mm512_storeu_ps(dst.add(32), _mm512_mul_ps(acc2, v_wscale));
                _mm512_storeu_ps(dst.add(48), _mm512_mul_ps(acc3, v_wscale));
                r_base += 64;
            }
            return;
        }

        let mut t_base = 0usize;
        while t_base < batch {
            let rem = (batch - t_base).min(4);
            let mut r_base = r0;
            while r_base < r1 {
                let ch_byte = (r_base >> 6) * 32;
                let prime = n_active.min(pf_ahead);
                for pi in 0..prime {
                    prefetch_cg!(pi, r_base, ch_byte);
                }

                if rem == 2 {
                    let mut acc00 = z;
                    let mut acc01 = z;
                    let mut acc02 = z;
                    let mut acc03 = z;
                    let mut acc10 = z;
                    let mut acc11 = z;
                    let mut acc12 = z;
                    let mut acc13 = z;
                    for ai in 0..n_active {
                        if ai + pf_ahead < n_active {
                            prefetch_cg!(ai + pf_ahead, r_base, ch_byte);
                        }
                        let cg = *active_cgs.get_unchecked(ai) as usize;
                        let mut mask = *active_masks.get_unchecked(ai);
                        let g_ptr = w_colmajor.add(cg * group_bytes);
                        let cols = g_ptr.add(latent_dim + ch_byte);
                        let mut g00 = z;
                        let mut g01 = z;
                        let mut g02 = z;
                        let mut g03 = z;
                        let mut g10 = z;
                        let mut g11 = z;
                        let mut g12 = z;
                        let mut g13 = z;
                        while mask != 0 {
                            let j = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if mask != 0 {
                                let next_j = mask.trailing_zeros() as usize;
                                _mm_prefetch(
                                    cols.add(next_j * col_stride) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            let hp = hidden_interleaved.add((cg * 32 + j) * batch + t_base);
                            let a0 = _mm512_set1_ps(*hp);
                            let a1 = _mm512_set1_ps(*hp.add(1));
                            let (f0, f1, f2, f3) = unpack_col64!(cols.add(j * col_stride));
                            g00 = _mm512_fmadd_ps(f0, a0, g00);
                            g10 = _mm512_fmadd_ps(f0, a1, g10);
                            g01 = _mm512_fmadd_ps(f1, a0, g01);
                            g11 = _mm512_fmadd_ps(f1, a1, g11);
                            g02 = _mm512_fmadd_ps(f2, a0, g02);
                            g12 = _mm512_fmadd_ps(f2, a1, g12);
                            g03 = _mm512_fmadd_ps(f3, a0, g03);
                            g13 = _mm512_fmadd_ps(f3, a1, g13);
                        }
                        let (s0, s1, s2, s3) = e8m0_half_64_avx512(g_ptr.add(r_base));
                        acc00 = _mm512_fmadd_ps(g00, s0, acc00);
                        acc10 = _mm512_fmadd_ps(g10, s0, acc10);
                        acc01 = _mm512_fmadd_ps(g01, s1, acc01);
                        acc11 = _mm512_fmadd_ps(g11, s1, acc11);
                        acc02 = _mm512_fmadd_ps(g02, s2, acc02);
                        acc12 = _mm512_fmadd_ps(g12, s2, acc12);
                        acc03 = _mm512_fmadd_ps(g03, s3, acc03);
                        acc13 = _mm512_fmadd_ps(g13, s3, acc13);
                    }
                    let dst0 = out_base.add(t_base * out_stride + r_base);
                    let dst1 = out_base.add((t_base + 1) * out_stride + r_base);
                    _mm512_storeu_ps(dst0, _mm512_mul_ps(acc00, v_wscale));
                    _mm512_storeu_ps(dst0.add(16), _mm512_mul_ps(acc01, v_wscale));
                    _mm512_storeu_ps(dst0.add(32), _mm512_mul_ps(acc02, v_wscale));
                    _mm512_storeu_ps(dst0.add(48), _mm512_mul_ps(acc03, v_wscale));
                    _mm512_storeu_ps(dst1, _mm512_mul_ps(acc10, v_wscale));
                    _mm512_storeu_ps(dst1.add(16), _mm512_mul_ps(acc11, v_wscale));
                    _mm512_storeu_ps(dst1.add(32), _mm512_mul_ps(acc12, v_wscale));
                    _mm512_storeu_ps(dst1.add(48), _mm512_mul_ps(acc13, v_wscale));
                } else if rem == 4 {
                    let mut acc = Aligned64([[0.0f32; 64]; 4]);
                    for ai in 0..n_active {
                        if ai + pf_ahead < n_active {
                            prefetch_cg!(ai + pf_ahead, r_base, ch_byte);
                        }
                        let cg = *active_cgs.get_unchecked(ai) as usize;
                        let mut mask = *active_masks.get_unchecked(ai);
                        let g_ptr = w_colmajor.add(cg * group_bytes);
                        let cols = g_ptr.add(latent_dim + ch_byte);
                        let mut g00 = z;
                        let mut g01 = z;
                        let mut g02 = z;
                        let mut g03 = z;
                        let mut g10 = z;
                        let mut g11 = z;
                        let mut g12 = z;
                        let mut g13 = z;
                        let mut g20 = z;
                        let mut g21 = z;
                        let mut g22 = z;
                        let mut g23 = z;
                        let mut g30 = z;
                        let mut g31 = z;
                        let mut g32 = z;
                        let mut g33 = z;
                        while mask != 0 {
                            let j = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if mask != 0 {
                                let next_j = mask.trailing_zeros() as usize;
                                _mm_prefetch(
                                    cols.add(next_j * col_stride) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            let hp = hidden_interleaved.add((cg * 32 + j) * batch + t_base);
                            let a0 = _mm512_set1_ps(*hp);
                            let a1 = _mm512_set1_ps(*hp.add(1));
                            let a2 = _mm512_set1_ps(*hp.add(2));
                            let a3 = _mm512_set1_ps(*hp.add(3));
                            let (f0, f1, f2, f3) = unpack_col64!(cols.add(j * col_stride));
                            g00 = _mm512_fmadd_ps(f0, a0, g00);
                            g10 = _mm512_fmadd_ps(f0, a1, g10);
                            g20 = _mm512_fmadd_ps(f0, a2, g20);
                            g30 = _mm512_fmadd_ps(f0, a3, g30);
                            g01 = _mm512_fmadd_ps(f1, a0, g01);
                            g11 = _mm512_fmadd_ps(f1, a1, g11);
                            g21 = _mm512_fmadd_ps(f1, a2, g21);
                            g31 = _mm512_fmadd_ps(f1, a3, g31);
                            g02 = _mm512_fmadd_ps(f2, a0, g02);
                            g12 = _mm512_fmadd_ps(f2, a1, g12);
                            g22 = _mm512_fmadd_ps(f2, a2, g22);
                            g32 = _mm512_fmadd_ps(f2, a3, g32);
                            g03 = _mm512_fmadd_ps(f3, a0, g03);
                            g13 = _mm512_fmadd_ps(f3, a1, g13);
                            g23 = _mm512_fmadd_ps(f3, a2, g23);
                            g33 = _mm512_fmadd_ps(f3, a3, g33);
                        }
                        let (s0, s1, s2, s3) = e8m0_half_64_avx512(g_ptr.add(r_base));
                        let ap0 = acc.0[0].as_mut_ptr();
                        let ap1 = acc.0[1].as_mut_ptr();
                        let ap2 = acc.0[2].as_mut_ptr();
                        let ap3 = acc.0[3].as_mut_ptr();
                        _mm512_store_ps(ap0, _mm512_fmadd_ps(g00, s0, _mm512_load_ps(ap0)));
                        _mm512_store_ps(ap1, _mm512_fmadd_ps(g10, s0, _mm512_load_ps(ap1)));
                        _mm512_store_ps(ap2, _mm512_fmadd_ps(g20, s0, _mm512_load_ps(ap2)));
                        _mm512_store_ps(ap3, _mm512_fmadd_ps(g30, s0, _mm512_load_ps(ap3)));
                        _mm512_store_ps(
                            ap0.add(16),
                            _mm512_fmadd_ps(g01, s1, _mm512_load_ps(ap0.add(16))),
                        );
                        _mm512_store_ps(
                            ap1.add(16),
                            _mm512_fmadd_ps(g11, s1, _mm512_load_ps(ap1.add(16))),
                        );
                        _mm512_store_ps(
                            ap2.add(16),
                            _mm512_fmadd_ps(g21, s1, _mm512_load_ps(ap2.add(16))),
                        );
                        _mm512_store_ps(
                            ap3.add(16),
                            _mm512_fmadd_ps(g31, s1, _mm512_load_ps(ap3.add(16))),
                        );
                        _mm512_store_ps(
                            ap0.add(32),
                            _mm512_fmadd_ps(g02, s2, _mm512_load_ps(ap0.add(32))),
                        );
                        _mm512_store_ps(
                            ap1.add(32),
                            _mm512_fmadd_ps(g12, s2, _mm512_load_ps(ap1.add(32))),
                        );
                        _mm512_store_ps(
                            ap2.add(32),
                            _mm512_fmadd_ps(g22, s2, _mm512_load_ps(ap2.add(32))),
                        );
                        _mm512_store_ps(
                            ap3.add(32),
                            _mm512_fmadd_ps(g32, s2, _mm512_load_ps(ap3.add(32))),
                        );
                        _mm512_store_ps(
                            ap0.add(48),
                            _mm512_fmadd_ps(g03, s3, _mm512_load_ps(ap0.add(48))),
                        );
                        _mm512_store_ps(
                            ap1.add(48),
                            _mm512_fmadd_ps(g13, s3, _mm512_load_ps(ap1.add(48))),
                        );
                        _mm512_store_ps(
                            ap2.add(48),
                            _mm512_fmadd_ps(g23, s3, _mm512_load_ps(ap2.add(48))),
                        );
                        _mm512_store_ps(
                            ap3.add(48),
                            _mm512_fmadd_ps(g33, s3, _mm512_load_ps(ap3.add(48))),
                        );
                    }
                    for (ti, acc_row) in acc.0.iter().enumerate() {
                        let dst = out_base.add((t_base + ti) * out_stride + r_base);
                        let ap = acc_row.as_ptr();
                        for v in 0..4 {
                            _mm512_storeu_ps(
                                dst.add(v * 16),
                                _mm512_mul_ps(_mm512_load_ps(ap.add(v * 16)), v_wscale),
                            );
                        }
                    }
                } else if rem == 3 {
                    let mut acc = Aligned64([[0.0f32; 64]; 3]);
                    for ai in 0..n_active {
                        if ai + pf_ahead < n_active {
                            prefetch_cg!(ai + pf_ahead, r_base, ch_byte);
                        }
                        let cg = *active_cgs.get_unchecked(ai) as usize;
                        let mut mask = *active_masks.get_unchecked(ai);
                        let g_ptr = w_colmajor.add(cg * group_bytes);
                        let cols = g_ptr.add(latent_dim + ch_byte);
                        let mut g00 = z;
                        let mut g01 = z;
                        let mut g02 = z;
                        let mut g03 = z;
                        let mut g10 = z;
                        let mut g11 = z;
                        let mut g12 = z;
                        let mut g13 = z;
                        let mut g20 = z;
                        let mut g21 = z;
                        let mut g22 = z;
                        let mut g23 = z;
                        while mask != 0 {
                            let j = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if mask != 0 {
                                let next_j = mask.trailing_zeros() as usize;
                                _mm_prefetch(
                                    cols.add(next_j * col_stride) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            let hp = hidden_interleaved.add((cg * 32 + j) * batch + t_base);
                            let a0 = _mm512_set1_ps(*hp);
                            let a1 = _mm512_set1_ps(*hp.add(1));
                            let a2 = _mm512_set1_ps(*hp.add(2));
                            let (f0, f1, f2, f3) = unpack_col64!(cols.add(j * col_stride));
                            g00 = _mm512_fmadd_ps(f0, a0, g00);
                            g10 = _mm512_fmadd_ps(f0, a1, g10);
                            g20 = _mm512_fmadd_ps(f0, a2, g20);
                            g01 = _mm512_fmadd_ps(f1, a0, g01);
                            g11 = _mm512_fmadd_ps(f1, a1, g11);
                            g21 = _mm512_fmadd_ps(f1, a2, g21);
                            g02 = _mm512_fmadd_ps(f2, a0, g02);
                            g12 = _mm512_fmadd_ps(f2, a1, g12);
                            g22 = _mm512_fmadd_ps(f2, a2, g22);
                            g03 = _mm512_fmadd_ps(f3, a0, g03);
                            g13 = _mm512_fmadd_ps(f3, a1, g13);
                            g23 = _mm512_fmadd_ps(f3, a2, g23);
                        }
                        let (s0, s1, s2, s3) = e8m0_half_64_avx512(g_ptr.add(r_base));
                        let ap0 = acc.0[0].as_mut_ptr();
                        let ap1 = acc.0[1].as_mut_ptr();
                        let ap2 = acc.0[2].as_mut_ptr();
                        _mm512_store_ps(ap0, _mm512_fmadd_ps(g00, s0, _mm512_load_ps(ap0)));
                        _mm512_store_ps(ap1, _mm512_fmadd_ps(g10, s0, _mm512_load_ps(ap1)));
                        _mm512_store_ps(ap2, _mm512_fmadd_ps(g20, s0, _mm512_load_ps(ap2)));
                        _mm512_store_ps(
                            ap0.add(16),
                            _mm512_fmadd_ps(g01, s1, _mm512_load_ps(ap0.add(16))),
                        );
                        _mm512_store_ps(
                            ap1.add(16),
                            _mm512_fmadd_ps(g11, s1, _mm512_load_ps(ap1.add(16))),
                        );
                        _mm512_store_ps(
                            ap2.add(16),
                            _mm512_fmadd_ps(g21, s1, _mm512_load_ps(ap2.add(16))),
                        );
                        _mm512_store_ps(
                            ap0.add(32),
                            _mm512_fmadd_ps(g02, s2, _mm512_load_ps(ap0.add(32))),
                        );
                        _mm512_store_ps(
                            ap1.add(32),
                            _mm512_fmadd_ps(g12, s2, _mm512_load_ps(ap1.add(32))),
                        );
                        _mm512_store_ps(
                            ap2.add(32),
                            _mm512_fmadd_ps(g22, s2, _mm512_load_ps(ap2.add(32))),
                        );
                        _mm512_store_ps(
                            ap0.add(48),
                            _mm512_fmadd_ps(g03, s3, _mm512_load_ps(ap0.add(48))),
                        );
                        _mm512_store_ps(
                            ap1.add(48),
                            _mm512_fmadd_ps(g13, s3, _mm512_load_ps(ap1.add(48))),
                        );
                        _mm512_store_ps(
                            ap2.add(48),
                            _mm512_fmadd_ps(g23, s3, _mm512_load_ps(ap2.add(48))),
                        );
                    }
                    for (ti, acc_row) in acc.0.iter().enumerate() {
                        let dst = out_base.add((t_base + ti) * out_stride + r_base);
                        let ap = acc_row.as_ptr();
                        for v in 0..4 {
                            _mm512_storeu_ps(
                                dst.add(v * 16),
                                _mm512_mul_ps(_mm512_load_ps(ap.add(v * 16)), v_wscale),
                            );
                        }
                    }
                } else {
                    let mut acc0 = z;
                    let mut acc1 = z;
                    let mut acc2 = z;
                    let mut acc3 = z;
                    for ai in 0..n_active {
                        if ai + pf_ahead < n_active {
                            prefetch_cg!(ai + pf_ahead, r_base, ch_byte);
                        }
                        let cg = *active_cgs.get_unchecked(ai) as usize;
                        let mut mask = *active_masks.get_unchecked(ai);
                        let g_ptr = w_colmajor.add(cg * group_bytes);
                        let cols = g_ptr.add(latent_dim + ch_byte);
                        let mut g0 = z;
                        let mut g1 = z;
                        let mut g2 = z;
                        let mut g3 = z;
                        while mask != 0 {
                            let j = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if mask != 0 {
                                let next_j = mask.trailing_zeros() as usize;
                                _mm_prefetch(
                                    cols.add(next_j * col_stride) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            let a = _mm512_set1_ps(
                                *hidden_interleaved.add((cg * 32 + j) * batch + t_base),
                            );
                            let (f0, f1, f2, f3) = unpack_col64!(cols.add(j * col_stride));
                            g0 = _mm512_fmadd_ps(f0, a, g0);
                            g1 = _mm512_fmadd_ps(f1, a, g1);
                            g2 = _mm512_fmadd_ps(f2, a, g2);
                            g3 = _mm512_fmadd_ps(f3, a, g3);
                        }
                        let (s0, s1, s2, s3) = e8m0_half_64_avx512(g_ptr.add(r_base));
                        acc0 = _mm512_fmadd_ps(g0, s0, acc0);
                        acc1 = _mm512_fmadd_ps(g1, s1, acc1);
                        acc2 = _mm512_fmadd_ps(g2, s2, acc2);
                        acc3 = _mm512_fmadd_ps(g3, s3, acc3);
                    }
                    let dst = out_base.add(t_base * out_stride + r_base);
                    _mm512_storeu_ps(dst, _mm512_mul_ps(acc0, v_wscale));
                    _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(acc1, v_wscale));
                    _mm512_storeu_ps(dst.add(32), _mm512_mul_ps(acc2, v_wscale));
                    _mm512_storeu_ps(dst.add(48), _mm512_mul_ps(acc3, v_wscale));
                }
                r_base += 64;
            }
            t_base += rem;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mxfp4_sparse_down_colmajor_rows(
    w_colmajor: *const u8,
    latent_dim: usize,
    active_cgs: &[u16],
    active_masks: &[u32],
    hidden_interleaved: *const f32,
    batch: usize,
    out_base: *mut f32,
    out_stride: usize,
    r0: usize,
    r1: usize,
    weight_scale: f32,
) {
    if r0 >= r1 || batch == 0 {
        return;
    }
    assert!(
        !w_colmajor.is_null()
            && !out_base.is_null()
            && (active_cgs.is_empty() || !hidden_interleaved.is_null())
            && active_cgs.len() == active_masks.len()
            && latent_dim > 0
            && latent_dim.is_multiple_of(64)
            && r0.is_multiple_of(64)
            && r1.is_multiple_of(64)
            && r1 <= latent_dim
            && r1 <= out_stride,
        "mxfp4_sparse_down_colmajor_rows out of bounds: r0={r0} r1={r1} latent_dim={latent_dim} out_stride={out_stride}"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            unsafe {
                mxfp4_sparse_down_colmajor_avx512(
                    w_colmajor,
                    latent_dim,
                    active_cgs,
                    active_masks,
                    hidden_interleaved,
                    batch,
                    out_base,
                    out_stride,
                    r0,
                    r1,
                    weight_scale,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                mxfp4_sparse_down_colmajor_avx2(
                    w_colmajor,
                    latent_dim,
                    active_cgs,
                    active_masks,
                    hidden_interleaved,
                    batch,
                    out_base,
                    out_stride,
                    r0,
                    r1,
                    weight_scale,
                );
            }
            return;
        }
    }
    let group_bytes = latent_dim * MXFP4_BLOCK_BYTES;
    let col_stride = latent_dim >> 1;
    for t in 0..batch {
        for r in r0..r1 {
            unsafe {
                *out_base.add(t * out_stride + r) = 0.0;
            }
        }
    }
    for (&cg_u16, &mask0) in active_cgs.iter().zip(active_masks.iter()) {
        let cg = cg_u16 as usize;
        let g_ptr = unsafe { w_colmajor.add(cg * group_bytes) };
        let cols = unsafe { g_ptr.add(latent_dim) };
        let mut r_base = r0;
        while r_base < r1 {
            let ch_off = (r_base >> 6) * 32;
            for t in 0..batch {
                let mut g = [0.0f32; 64];
                let mut mask = mask0;
                while mask != 0 {
                    let j = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let act = unsafe { *hidden_interleaved.add((cg * 32 + j) * batch + t) };
                    let cp = unsafe { cols.add(j * col_stride + ch_off) };
                    for k in 0..32 {
                        let byte = unsafe { *cp.add(k) };
                        g[k] += E2M1_LUT[(byte & 0x0f) as usize] * act;
                        g[k + 32] += E2M1_LUT[(byte >> 4) as usize] * act;
                    }
                }
                for (k, &gv) in g.iter().enumerate() {
                    let sc = e8m0_to_f32(unsafe { *g_ptr.add(r_base + k) });
                    unsafe {
                        *out_base.add(t * out_stride + r_base + k) += gv * sc;
                    }
                }
            }
            r_base += 64;
        }
    }
    if weight_scale != 1.0 {
        for t in 0..batch {
            for r in r0..r1 {
                unsafe {
                    *out_base.add(t * out_stride + r) *= weight_scale;
                }
            }
        }
    }
}

pub(crate) fn compact_group_masks(
    group_masks: &[u32],
    active_cgs: &mut Vec<u16>,
    active_masks: &mut Vec<u32>,
) {
    active_cgs.clear();
    active_masks.clear();
    for (cg, &mask) in group_masks.iter().enumerate() {
        if mask != 0 {
            active_cgs.push(cg as u16);
            active_masks.push(mask);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mxfp4_moe_expert_colmajor_batch_f32(
    up_weights: &[u8],
    down_colmajor: &[u8],
    lats: &[f32],
    outs: &mut [f32],
    batch: usize,
    latent_dim: usize,
    hidden_dim: usize,
    clamp: f32,
    weight_scale: f32,
) -> Result<(), CpuError> {
    if !mxfp4_sparse_down_fits(latent_dim, hidden_dim) {
        return Err(CpuError::InvalidDimensions(format!(
            "mxfp4 colmajor moe dims latent={latent_dim} hidden={hidden_dim} invalid"
        )));
    }
    let up_row_bytes = (latent_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
    let down_bytes = latent_dim * (hidden_dim / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
    let up_bytes = hidden_dim * up_row_bytes;
    let need_io = batch
        .checked_mul(latent_dim)
        .ok_or_else(|| CpuError::InvalidDimensions("batch io overflow".into()))?;
    if up_weights.len() != up_bytes
        || down_colmajor.len() != down_bytes
        || lats.len() != need_io
        || outs.len() != need_io
    {
        return Err(CpuError::InvalidDimensions(format!(
            "mxfp4 colmajor moe shape mismatch: batch={batch} latent={latent_dim} hidden={hidden_dim}"
        )));
    }
    if batch == 0 {
        return Ok(());
    }
    let mut m4_buf = Q8Batch4Buf::default();
    let mut q8_bufs = Vec::new();
    let mut q8_blks = Vec::new();
    let x_ptrs: Vec<*const f32> = (0..batch)
        .map(|t| unsafe { lats.as_ptr().add(t * latent_dim) })
        .collect();
    let (q8_m4_ptr, all_finite) = if batch == 4 {
        m4_buf.quantize_from_ptrs(
            [x_ptrs[0], x_ptrs[1], x_ptrs[2], x_ptrs[3]],
            latent_dim / MXFP4_BLOCK_ELEMS,
        );
        q8_blks.resize(4, std::ptr::null());
        (m4_buf.blks.as_ptr(), m4_buf.all_finite)
    } else {
        q8_bufs.resize(batch, Q8TokenBuf::default());
        let mut finite = true;
        for (t, qb) in q8_bufs.iter_mut().enumerate() {
            qb.quantize_from(&lats[t * latent_dim..(t + 1) * latent_dim]);
            finite &= qb.all_finite;
        }
        q8_blks = q8_bufs.iter().map(|b| b.blks.as_ptr()).collect();
        (std::ptr::null(), finite)
    };
    let n_groups = hidden_dim / 32;
    let mut hidden = vec![0.0f32; hidden_dim * batch];
    let mut group_masks = vec![0u32; n_groups];
    mxfp4_up_q8_rows_relu2_masks(
        up_weights.as_ptr(),
        up_row_bytes,
        &q8_blks,
        q8_m4_ptr,
        &x_ptrs,
        all_finite,
        hidden.as_mut_ptr(),
        group_masks.as_mut_ptr(),
        0,
        hidden_dim,
        clamp,
    );
    let mut active_cgs = Vec::with_capacity(n_groups);
    let mut active_masks = Vec::with_capacity(n_groups);
    compact_group_masks(&group_masks, &mut active_cgs, &mut active_masks);
    mxfp4_sparse_down_colmajor_rows(
        down_colmajor.as_ptr(),
        latent_dim,
        &active_cgs,
        &active_masks,
        hidden.as_ptr(),
        batch,
        outs.as_mut_ptr(),
        latent_dim,
        0,
        latent_dim,
        weight_scale,
    );
    Ok(())
}

pub fn mxfp4_moe_expert_colmajor_f32(
    up_weights: &[u8],
    down_colmajor: &[u8],
    lat: &[f32],
    out: &mut [f32],
    latent_dim: usize,
    hidden_dim: usize,
    clamp: f32,
) -> Result<(), CpuError> {
    mxfp4_moe_expert_colmajor_batch_f32(
        up_weights,
        down_colmajor,
        lat,
        out,
        1,
        latent_dim,
        hidden_dim,
        clamp,
        1.0,
    )
}

pub fn mxfp4_moe_expert_blob_colmajor_f32(
    blob: &[u8],
    lat: &[f32],
    out: &mut [f32],
) -> Result<(), CpuError> {
    if blob.len() < MISTRAL5_EXPERT_BLOB_BYTES {
        return Err(CpuError::InvalidDimensions(format!(
            "expert blob {} smaller than required {}",
            blob.len(),
            MISTRAL5_EXPERT_BLOB_BYTES
        )));
    }
    let (up_weights, rest) = blob.split_at(MISTRAL5_EXPERT_UP_BYTES);
    let down_colmajor = &rest[..MISTRAL5_EXPERT_DOWN_BYTES];
    mxfp4_moe_expert_colmajor_f32(
        up_weights,
        down_colmajor,
        lat,
        out,
        MISTRAL5_MOE_LATENT_DIM,
        MISTRAL5_MOE_HIDDEN_DIM,
        MISTRAL5_MOE_CLAMP,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuExpertFormat {
    MxFp4,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Bf16,
    F16,
}

impl CpuExpertFormat {
    pub const ALL: [CpuExpertFormat; 7] = [
        Self::MxFp4,
        Self::Q8_0,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Bf16,
        Self::F16,
    ];

    pub const fn block_elems(self) -> usize {
        match self {
            Self::MxFp4 => MXFP4_BLOCK_ELEMS,
            Self::Q8_0 => Q8_0_BLOCK_ELEMS,
            Self::Q4K => Q4_K_BLOCK_ELEMS,
            Self::Q5K => Q5_K_BLOCK_ELEMS,
            Self::Q6K => Q6_K_BLOCK_ELEMS,
            Self::Bf16 | Self::F16 => 1,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::MxFp4 => MXFP4_BLOCK_BYTES,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
            Self::Q4K => Q4_K_BLOCK_BYTES,
            Self::Q5K => Q5_K_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
            Self::Bf16 | Self::F16 => 2,
        }
    }

    pub fn checked_row_bytes(self, cols: usize) -> Option<usize> {
        let be = self.block_elems();
        if cols == 0 || !cols.is_multiple_of(be) {
            return None;
        }
        (cols / be).checked_mul(self.block_bytes())
    }

    pub fn checked_matrix_bytes(self, rows: usize, cols: usize) -> Option<usize> {
        if rows == 0 {
            return None;
        }
        self.checked_row_bytes(cols)?.checked_mul(rows)
    }

    pub fn checked_swiglu_blob_bytes(self, in_dim: usize, hidden_dim: usize) -> Option<usize> {
        let gate_bytes = self.checked_matrix_bytes(hidden_dim, in_dim)?;
        let down_bytes = self.checked_matrix_bytes(in_dim, hidden_dim)?;
        gate_bytes.checked_add(gate_bytes)?.checked_add(down_bytes)
    }

    #[inline]
    pub fn dot_scalar(self, row: &[u8], x: &[f32]) -> f32 {
        match self {
            Self::MxFp4 => mxfp4_dot_scalar(row, x),
            Self::Q8_0 => q8_0_dot_scalar(row, x),
            Self::Q4K => q4_k_dot_scalar(row, x),
            Self::Q5K => q5_k_dot_scalar(row, x),
            Self::Q6K => q6_k_dot_scalar(row, x),
            Self::Bf16 => bf16_dot_scalar(row, x),
            Self::F16 => f16_dot_scalar(row, x),
        }
    }

    #[inline]
    pub fn dot(self, row: &[u8], x: &[f32]) -> f32 {
        match self {
            Self::MxFp4 => mxfp4_dot(row, x),
            Self::Q8_0 => q8_0_dot(row, x),
            Self::Q4K => q4_k_dot(row, x),
            Self::Q5K => q5_k_dot(row, x),
            Self::Q6K => q6_k_dot(row, x),
            Self::Bf16 => bf16_dot(row, x),
            Self::F16 => f16_dot(row, x),
        }
    }
}

#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn cpu_expert_dot(format: CpuExpertFormat, row: &[u8], x: &[f32]) -> f32 {
    format.dot(row, x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn mxfp4_dot_quad_avx512(rows: [*const u8; 4], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * MXFP4_BLOCK_ELEMS);
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let xp0 = x.as_ptr();
        let lut_ptr = E8M0_HALF_LUT.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let xp = xp0.add(b * MXFP4_BLOCK_ELEMS);
            let x_lo = _mm512_loadu_ps(xp);
            let x_hi = _mm512_loadu_ps(xp.add(16));
            macro_rules! step_mx512 {
                ($base:expr, $acc:ident) => {{
                    let bp = $base.add(off);
                    let v_sc = _mm512_set1_ps(*lut_ptr.add(*bp as usize));
                    let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
                    let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                    let q_hi =
                        _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
                    let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
                    let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
                    let prod = _mm512_fmadd_ps(f_hi, x_hi, _mm512_mul_ps(f_lo, x_lo));
                    $acc = _mm512_fmadd_ps(prod, v_sc, $acc);
                }};
            }
            step_mx512!(rows[0], acc0);
            step_mx512!(rows[1], acc1);
            step_mx512!(rows[2], acc2);
            step_mx512!(rows[3], acc3);
            off += MXFP4_BLOCK_BYTES;
        }
        [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn mxfp4_dot_pair_avx512(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * MXFP4_BLOCK_ELEMS);
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let xp0 = x.as_ptr();
        let lut_ptr = E8M0_HALF_LUT.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let xp = xp0.add(b * MXFP4_BLOCK_ELEMS);
            let x_lo = _mm512_loadu_ps(xp);
            let x_hi = _mm512_loadu_ps(xp.add(16));
            macro_rules! step_mx512 {
                ($base:expr, $acc:ident) => {{
                    let bp = $base.add(off);
                    let v_sc = _mm512_set1_ps(*lut_ptr.add(*bp as usize));
                    let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
                    let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                    let q_hi =
                        _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
                    let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
                    let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
                    let prod = _mm512_fmadd_ps(f_hi, x_hi, _mm512_mul_ps(f_lo, x_lo));
                    $acc = _mm512_fmadd_ps(prod, v_sc, $acc);
                }};
            }
            step_mx512!(r0, acc0);
            step_mx512!(r1, acc1);
            off += MXFP4_BLOCK_BYTES;
        }
        (hsum512_ps(acc0), hsum512_ps(acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn mxfp4_dot_batch4_avx512(
    row: *const u8,
    row_bytes: usize,
    xs: [*const f32; 4],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let lut_ptr = E8M0_HALF_LUT.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let bp = row.add(off);
            let v_sc = _mm512_set1_ps(*lut_ptr.add(*bp as usize));
            let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
            let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
            let q_hi = _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
            let w_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo)), v_sc);
            let w_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi)), v_sc);
            let xo = b * MXFP4_BLOCK_ELEMS;
            acc0 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xs[0].add(xo)), acc0);
            acc0 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xs[0].add(xo + 16)), acc0);
            acc1 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xs[1].add(xo)), acc1);
            acc1 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xs[1].add(xo + 16)), acc1);
            acc2 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xs[2].add(xo)), acc2);
            acc2 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xs[2].add(xo + 16)), acc2);
            acc3 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xs[3].add(xo)), acc3);
            acc3 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xs[3].add(xo + 16)), acc3);
            off += MXFP4_BLOCK_BYTES;
        }
        [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn mxfp4_dot_quad_avx2(rows: [*const u8; 4], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * MXFP4_BLOCK_ELEMS);
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let xp0 = x.as_ptr();
        let lut_ptr = E8M0_HALF_LUT.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let xp = xp0.add(b * MXFP4_BLOCK_ELEMS);
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));
            macro_rules! step_mx2 {
                ($base:expr, $acc:ident) => {{
                    let bp = $base.add(off);
                    let v_sc = _mm256_broadcast_ss(&*lut_ptr.add(*bp as usize));
                    let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
                    let q_lo = _mm_shuffle_epi8(v_lut, _mm_and_si128(raw, v_mask));
                    let q_hi =
                        _mm_shuffle_epi8(v_lut, _mm_and_si128(_mm_srli_epi16(raw, 4), v_mask));
                    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
                    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
                    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
                    let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
                    let s0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
                    let s1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
                    $acc = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), v_sc, $acc);
                }};
            }
            step_mx2!(rows[0], acc0);
            step_mx2!(rows[1], acc1);
            step_mx2!(rows[2], acc2);
            step_mx2!(rows[3], acc3);
            off += MXFP4_BLOCK_BYTES;
        }
        hsum4_256_ps(acc0, acc1, acc2, acc3)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn mxfp4_dot_pair_avx2(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    let d = unsafe { mxfp4_dot_quad_avx2([r0, r1, r0, r1], row_bytes, x) };
    (d[0], d[1])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn mxfp4_dot_batch4_avx2(row: *const u8, row_bytes: usize, xs: [*const f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / MXFP4_BLOCK_BYTES;
    let lut_x2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    unsafe {
        let v_lut = _mm_loadu_si128(lut_x2.as_ptr() as *const __m128i);
        let v_mask = _mm_set1_epi8(0x0f);
        let lut_ptr = E8M0_HALF_LUT.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let bp = row.add(off);
            let v_sc = _mm256_broadcast_ss(&*lut_ptr.add(*bp as usize));
            let raw = _mm_loadu_si128(bp.add(1) as *const __m128i);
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
            let xo = b * MXFP4_BLOCK_ELEMS;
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
            off += MXFP4_BLOCK_BYTES;
        }
        hsum4_256_ps(acc0, acc1, acc2, acc3)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn q8_0_dot_quad_avx512(rows: [*const u8; 4], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q8_0_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * Q8_0_BLOCK_ELEMS);
    unsafe {
        let xp0 = x.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let xp = xp0.add(b * Q8_0_BLOCK_ELEMS);
            let x_lo = _mm512_loadu_ps(xp);
            let x_hi = _mm512_loadu_ps(xp.add(16));
            macro_rules! step_q8_512 {
                ($base:expr, $acc:ident) => {{
                    let bp = $base.add(off);
                    let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
                    let v_sc = _mm512_set1_ps(f16_to_f32(d_bits));
                    let q_lo = _mm_loadu_si128(bp.add(2) as *const __m128i);
                    let q_hi = _mm_loadu_si128(bp.add(18) as *const __m128i);
                    let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
                    let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
                    let prod = _mm512_fmadd_ps(f_hi, x_hi, _mm512_mul_ps(f_lo, x_lo));
                    $acc = _mm512_fmadd_ps(prod, v_sc, $acc);
                }};
            }
            step_q8_512!(rows[0], acc0);
            step_q8_512!(rows[1], acc1);
            step_q8_512!(rows[2], acc2);
            step_q8_512!(rows[3], acc3);
            off += Q8_0_BLOCK_BYTES;
        }
        [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn q8_0_dot_pair_avx512(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q8_0_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * Q8_0_BLOCK_ELEMS);
    unsafe {
        let xp0 = x.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let xp = xp0.add(b * Q8_0_BLOCK_ELEMS);
            let x_lo = _mm512_loadu_ps(xp);
            let x_hi = _mm512_loadu_ps(xp.add(16));
            macro_rules! step_q8_512 {
                ($base:expr, $acc:ident) => {{
                    let bp = $base.add(off);
                    let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
                    let v_sc = _mm512_set1_ps(f16_to_f32(d_bits));
                    let q_lo = _mm_loadu_si128(bp.add(2) as *const __m128i);
                    let q_hi = _mm_loadu_si128(bp.add(18) as *const __m128i);
                    let f_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo));
                    let f_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi));
                    let prod = _mm512_fmadd_ps(f_hi, x_hi, _mm512_mul_ps(f_lo, x_lo));
                    $acc = _mm512_fmadd_ps(prod, v_sc, $acc);
                }};
            }
            step_q8_512!(r0, acc0);
            step_q8_512!(r1, acc1);
            off += Q8_0_BLOCK_BYTES;
        }
        (hsum512_ps(acc0), hsum512_ps(acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn q8_0_dot_batch4_avx512(
    row: *const u8,
    row_bytes: usize,
    xs: [*const f32; 4],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q8_0_BLOCK_BYTES;
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let bp = row.add(off);
            let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
            let v_sc = _mm512_set1_ps(f16_to_f32(d_bits));
            let q_lo = _mm_loadu_si128(bp.add(2) as *const __m128i);
            let q_hi = _mm_loadu_si128(bp.add(18) as *const __m128i);
            let w_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_lo)), v_sc);
            let w_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q_hi)), v_sc);
            let xo = b * Q8_0_BLOCK_ELEMS;
            acc0 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xs[0].add(xo)), acc0);
            acc0 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xs[0].add(xo + 16)), acc0);
            acc1 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xs[1].add(xo)), acc1);
            acc1 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xs[1].add(xo + 16)), acc1);
            acc2 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xs[2].add(xo)), acc2);
            acc2 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xs[2].add(xo + 16)), acc2);
            acc3 = _mm512_fmadd_ps(w_lo, _mm512_loadu_ps(xs[3].add(xo)), acc3);
            acc3 = _mm512_fmadd_ps(w_hi, _mm512_loadu_ps(xs[3].add(xo + 16)), acc3);
            off += Q8_0_BLOCK_BYTES;
        }
        [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn q8_0_dot_quad_avx2(rows: [*const u8; 4], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q8_0_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * Q8_0_BLOCK_ELEMS);
    unsafe {
        let xp0 = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let xp = xp0.add(b * Q8_0_BLOCK_ELEMS);
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));
            macro_rules! step_q8_2 {
                ($base:expr, $acc:ident) => {{
                    let bp = $base.add(off);
                    let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
                    let v_sc = _mm256_set1_ps(f16_to_f32(d_bits));
                    let q_lo = _mm_loadu_si128(bp.add(2) as *const __m128i);
                    let q_hi = _mm_loadu_si128(bp.add(18) as *const __m128i);
                    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
                    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
                    let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
                    let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
                    let s0 = _mm256_fmadd_ps(f2, x2, _mm256_mul_ps(f0, x0));
                    let s1 = _mm256_fmadd_ps(f3, x3, _mm256_mul_ps(f1, x1));
                    $acc = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), v_sc, $acc);
                }};
            }
            step_q8_2!(rows[0], acc0);
            step_q8_2!(rows[1], acc1);
            step_q8_2!(rows[2], acc2);
            step_q8_2!(rows[3], acc3);
            off += Q8_0_BLOCK_BYTES;
        }
        hsum4_256_ps(acc0, acc1, acc2, acc3)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn q8_0_dot_pair_avx2(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    let d = unsafe { q8_0_dot_quad_avx2([r0, r1, r0, r1], row_bytes, x) };
    (d[0], d[1])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn q8_0_dot_batch4_avx2(row: *const u8, row_bytes: usize, xs: [*const f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q8_0_BLOCK_BYTES;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut off = 0usize;
        for b in 0..n_blocks {
            let bp = row.add(off);
            let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
            let v_sc = _mm256_set1_ps(f16_to_f32(d_bits));
            let q_lo = _mm_loadu_si128(bp.add(2) as *const __m128i);
            let q_hi = _mm_loadu_si128(bp.add(18) as *const __m128i);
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
            let xo = b * Q8_0_BLOCK_ELEMS;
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
            off += Q8_0_BLOCK_BYTES;
        }
        hsum4_256_ps(acc0, acc1, acc2, acc3)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn bf16_dot_quad_avx512(rows: [*const u8; 4], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    debug_assert!(x.len() >= n);
    unsafe {
        let xp = x.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let xv = _mm512_loadu_ps(xp.add(i));
            let bo = i * 2;
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(rows[0].add(bo) as *const __m256i)),
                16,
            ));
            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(rows[1].add(bo) as *const __m256i)),
                16,
            ));
            let w2 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(rows[2].add(bo) as *const __m256i)),
                16,
            ));
            let w3 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(rows[3].add(bo) as *const __m256i)),
                16,
            ));
            acc0 = _mm512_fmadd_ps(w0, xv, acc0);
            acc1 = _mm512_fmadd_ps(w1, xv, acc1);
            acc2 = _mm512_fmadd_ps(w2, xv, acc2);
            acc3 = _mm512_fmadd_ps(w3, xv, acc3);
            i += 16;
        }
        let mut out = [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ];
        while i < n {
            let xv = *xp.add(i);
            let bo = i * 2;
            for k in 0..4 {
                let bits = u16::from_le_bytes([*rows[k].add(bo), *rows[k].add(bo + 1)]);
                out[k] += bf16_to_f32(bits) * xv;
            }
            i += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn bf16_dot_pair_avx512(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    debug_assert!(x.len() >= n);
    unsafe {
        let xp = x.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let xv = _mm512_loadu_ps(xp.add(i));
            let bo = i * 2;
            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(r0.add(bo) as *const __m256i)),
                16,
            ));
            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(r1.add(bo) as *const __m256i)),
                16,
            ));
            acc0 = _mm512_fmadd_ps(w0, xv, acc0);
            acc1 = _mm512_fmadd_ps(w1, xv, acc1);
            i += 16;
        }
        let mut s0 = hsum512_ps(acc0);
        let mut s1 = hsum512_ps(acc1);
        while i < n {
            let xv = *xp.add(i);
            let bo = i * 2;
            s0 += bf16_to_f32(u16::from_le_bytes([*r0.add(bo), *r0.add(bo + 1)])) * xv;
            s1 += bf16_to_f32(u16::from_le_bytes([*r1.add(bo), *r1.add(bo + 1)])) * xv;
            i += 1;
        }
        (s0, s1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn bf16_dot_batch4_avx512(
    row: *const u8,
    row_bytes: usize,
    xs: [*const f32; 4],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let w = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(row.add(i * 2) as *const __m256i)),
                16,
            ));
            acc0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[0].add(i)), acc0);
            acc1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[1].add(i)), acc1);
            acc2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[2].add(i)), acc2);
            acc3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[3].add(i)), acc3);
            i += 16;
        }
        let mut out = [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ];
        while i < n {
            let w = bf16_to_f32(u16::from_le_bytes([*row.add(i * 2), *row.add(i * 2 + 1)]));
            for k in 0..4 {
                out[k] += w * *xs[k].add(i);
            }
            i += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn bf16_dot_quad_avx2(rows: [*const u8; 4], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    debug_assert!(x.len() >= n);
    unsafe {
        let xp = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(xp.add(i));
            let bo = i * 2;
            let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(rows[0].add(bo) as *const __m128i)),
                16,
            ));
            let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(rows[1].add(bo) as *const __m128i)),
                16,
            ));
            let w2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(rows[2].add(bo) as *const __m128i)),
                16,
            ));
            let w3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(rows[3].add(bo) as *const __m128i)),
                16,
            ));
            acc0 = _mm256_fmadd_ps(w0, xv, acc0);
            acc1 = _mm256_fmadd_ps(w1, xv, acc1);
            acc2 = _mm256_fmadd_ps(w2, xv, acc2);
            acc3 = _mm256_fmadd_ps(w3, xv, acc3);
            i += 8;
        }
        let mut out = hsum4_256_ps(acc0, acc1, acc2, acc3);
        while i < n {
            let xv = *xp.add(i);
            let bo = i * 2;
            for k in 0..4 {
                let bits = u16::from_le_bytes([*rows[k].add(bo), *rows[k].add(bo + 1)]);
                out[k] += bf16_to_f32(bits) * xv;
            }
            i += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn bf16_dot_pair_avx2(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    let d = unsafe { bf16_dot_quad_avx2([r0, r1, r0, r1], row_bytes, x) };
    (d[0], d[1])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn bf16_dot_batch4_avx2(row: *const u8, row_bytes: usize, xs: [*const f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let w = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(row.add(i * 2) as *const __m128i)),
                16,
            ));
            acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[0].add(i)), acc0);
            acc1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[1].add(i)), acc1);
            acc2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[2].add(i)), acc2);
            acc3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[3].add(i)), acc3);
            i += 8;
        }
        let mut out = hsum4_256_ps(acc0, acc1, acc2, acc3);
        while i < n {
            let w = bf16_to_f32(u16::from_le_bytes([*row.add(i * 2), *row.add(i * 2 + 1)]));
            for k in 0..4 {
                out[k] += w * *xs[k].add(i);
            }
            i += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn f16_dot_quad_avx512(rows: [*const u8; 4], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    debug_assert!(x.len() >= n);
    unsafe {
        let xp = x.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let xv = _mm512_loadu_ps(xp.add(i));
            let bo = i * 2;
            let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(rows[0].add(bo) as *const __m256i));
            let w1 = _mm512_cvtph_ps(_mm256_loadu_si256(rows[1].add(bo) as *const __m256i));
            let w2 = _mm512_cvtph_ps(_mm256_loadu_si256(rows[2].add(bo) as *const __m256i));
            let w3 = _mm512_cvtph_ps(_mm256_loadu_si256(rows[3].add(bo) as *const __m256i));
            acc0 = _mm512_fmadd_ps(w0, xv, acc0);
            acc1 = _mm512_fmadd_ps(w1, xv, acc1);
            acc2 = _mm512_fmadd_ps(w2, xv, acc2);
            acc3 = _mm512_fmadd_ps(w3, xv, acc3);
            i += 16;
        }
        let mut out = [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ];
        while i < n {
            let xv = *xp.add(i);
            let bo = i * 2;
            for k in 0..4 {
                let bits = u16::from_le_bytes([*rows[k].add(bo), *rows[k].add(bo + 1)]);
                out[k] += f16_to_f32(bits) * xv;
            }
            i += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn f16_dot_pair_avx512(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    debug_assert!(x.len() >= n);
    unsafe {
        let xp = x.as_ptr();
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let xv = _mm512_loadu_ps(xp.add(i));
            let bo = i * 2;
            let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(r0.add(bo) as *const __m256i));
            let w1 = _mm512_cvtph_ps(_mm256_loadu_si256(r1.add(bo) as *const __m256i));
            acc0 = _mm512_fmadd_ps(w0, xv, acc0);
            acc1 = _mm512_fmadd_ps(w1, xv, acc1);
            i += 16;
        }
        let mut s0 = hsum512_ps(acc0);
        let mut s1 = hsum512_ps(acc1);
        while i < n {
            let xv = *xp.add(i);
            let bo = i * 2;
            s0 += f16_to_f32(u16::from_le_bytes([*r0.add(bo), *r0.add(bo + 1)])) * xv;
            s1 += f16_to_f32(u16::from_le_bytes([*r1.add(bo), *r1.add(bo + 1)])) * xv;
            i += 1;
        }
        (s0, s1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn f16_dot_batch4_avx512(row: *const u8, row_bytes: usize, xs: [*const f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let w = _mm512_cvtph_ps(_mm256_loadu_si256(row.add(i * 2) as *const __m256i));
            acc0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[0].add(i)), acc0);
            acc1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[1].add(i)), acc1);
            acc2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[2].add(i)), acc2);
            acc3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(xs[3].add(i)), acc3);
            i += 16;
        }
        let mut out = [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ];
        while i < n {
            let w = f16_to_f32(u16::from_le_bytes([*row.add(i * 2), *row.add(i * 2 + 1)]));
            for k in 0..4 {
                out[k] += w * *xs[k].add(i);
            }
            i += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16_dot_quad_avx2(rows: [*const u8; 4], row_bytes: usize, x: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    debug_assert!(x.len() >= n);
    unsafe {
        let xp = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(xp.add(i));
            let bo = i * 2;
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(rows[0].add(bo) as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(rows[1].add(bo) as *const __m128i));
            let w2 = _mm256_cvtph_ps(_mm_loadu_si128(rows[2].add(bo) as *const __m128i));
            let w3 = _mm256_cvtph_ps(_mm_loadu_si128(rows[3].add(bo) as *const __m128i));
            acc0 = _mm256_fmadd_ps(w0, xv, acc0);
            acc1 = _mm256_fmadd_ps(w1, xv, acc1);
            acc2 = _mm256_fmadd_ps(w2, xv, acc2);
            acc3 = _mm256_fmadd_ps(w3, xv, acc3);
            i += 8;
        }
        let mut out = hsum4_256_ps(acc0, acc1, acc2, acc3);
        while i < n {
            let xv = *xp.add(i);
            let bo = i * 2;
            for k in 0..4 {
                let bits = u16::from_le_bytes([*rows[k].add(bo), *rows[k].add(bo + 1)]);
                out[k] += f16_to_f32(bits) * xv;
            }
            i += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16_dot_pair_avx2(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    let d = unsafe { f16_dot_quad_avx2([r0, r1, r0, r1], row_bytes, x) };
    (d[0], d[1])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16_dot_batch4_avx2(row: *const u8, row_bytes: usize, xs: [*const f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = row_bytes / 2;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let w = _mm256_cvtph_ps(_mm_loadu_si128(row.add(i * 2) as *const __m128i));
            acc0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[0].add(i)), acc0);
            acc1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[1].add(i)), acc1);
            acc2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[2].add(i)), acc2);
            acc3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[3].add(i)), acc3);
            i += 8;
        }
        let mut out = hsum4_256_ps(acc0, acc1, acc2, acc3);
        while i < n {
            let w = f16_to_f32(u16::from_le_bytes([*row.add(i * 2), *row.add(i * 2 + 1)]));
            for k in 0..4 {
                out[k] += w * *xs[k].add(i);
            }
            i += 1;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn q4_k_dot_pair_avx512(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q4_K_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * Q4_K_BLOCK_ELEMS);
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0a = _mm512_setzero_ps();
        let mut acc0b = _mm512_setzero_ps();
        let mut acc1a = _mm512_setzero_ps();
        let mut acc1b = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let blk0 = std::slice::from_raw_parts(r0.add(b * Q4_K_BLOCK_BYTES), Q4_K_BLOCK_BYTES);
            let blk1 = std::slice::from_raw_parts(r1.add(b * Q4_K_BLOCK_BYTES), Q4_K_BLOCK_BYTES);
            let d0 = f16_to_f32(u16::from_le_bytes([blk0[0], blk0[1]]));
            let dm0 = f16_to_f32(u16::from_le_bytes([blk0[2], blk0[3]]));
            let sc0 = &blk0[4..16];
            let qs0 = blk0.as_ptr().add(16);
            let d1 = f16_to_f32(u16::from_le_bytes([blk1[0], blk1[1]]));
            let dm1 = f16_to_f32(u16::from_le_bytes([blk1[2], blk1[3]]));
            let sc1 = &blk1[4..16];
            let qs1 = blk1.as_ptr().add(16);
            let xp_base = x.as_ptr().add(b * Q4_K_BLOCK_ELEMS);
            for chunk in 0..4 {
                let xp = xp_base.add(chunk * 64);
                let x0 = _mm512_loadu_ps(xp);
                let x1 = _mm512_loadu_ps(xp.add(16));
                let x2 = _mm512_loadu_ps(xp.add(32));
                let x3 = _mm512_loadu_ps(xp.add(48));
                macro_rules! step_q4k_512 {
                    ($d:expr, $dm:expr, $sc:expr, $qs:expr, $aa:ident, $ab:ident) => {{
                        let (s1, m1) = get_scale_min_k4(chunk * 2, $sc);
                        let (s2, m2) = get_scale_min_k4(chunk * 2 + 1, $sc);
                        let vd1 = _mm512_set1_ps($d * (s1 as f32));
                        let vm1 = _mm512_set1_ps($dm * (m1 as f32));
                        let vd2 = _mm512_set1_ps($d * (s2 as f32));
                        let vm2 = _mm512_set1_ps($dm * (m2 as f32));
                        let raw = _mm256_loadu_si256($qs.add(chunk * 32) as *const __m256i);
                        let n_lo = _mm256_and_si256(raw, mask_0f);
                        let n_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                        let qf0 =
                            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_lo)));
                        let qf1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                            _mm256_extracti128_si256(n_lo, 1),
                        ));
                        let qf2 =
                            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_hi)));
                        let qf3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                            _mm256_extracti128_si256(n_hi, 1),
                        ));
                        $aa = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, qf0, vm1), x0, $aa);
                        $ab = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, qf1, vm1), x1, $ab);
                        $aa = _mm512_fmadd_ps(_mm512_fmsub_ps(vd2, qf2, vm2), x2, $aa);
                        $ab = _mm512_fmadd_ps(_mm512_fmsub_ps(vd2, qf3, vm2), x3, $ab);
                    }};
                }
                step_q4k_512!(d0, dm0, sc0, qs0, acc0a, acc0b);
                step_q4k_512!(d1, dm1, sc1, qs1, acc1a, acc1b);
            }
        }
        (
            hsum512_ps(_mm512_add_ps(acc0a, acc0b)),
            hsum512_ps(_mm512_add_ps(acc1a, acc1b)),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn q4_k_dot_batch4_avx512(
    row: *const u8,
    row_bytes: usize,
    xs: [*const f32; 4],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q4_K_BLOCK_BYTES;
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row.add(b * Q4_K_BLOCK_BYTES), Q4_K_BLOCK_BYTES);
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let bo = b * Q4_K_BLOCK_ELEMS;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                let vd1 = _mm512_set1_ps(d * (sc1 as f32));
                let vm1 = _mm512_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm512_set1_ps(d * (sc2 as f32));
                let vm2 = _mm512_set1_ps(dmin * (m2 as f32));
                let raw = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let n_lo = _mm256_and_si256(raw, mask_0f);
                let n_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                let w0 = _mm512_fmsub_ps(
                    vd1,
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_lo))),
                    vm1,
                );
                let w1 = _mm512_fmsub_ps(
                    vd1,
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(n_lo, 1))),
                    vm1,
                );
                let w2 = _mm512_fmsub_ps(
                    vd2,
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_hi))),
                    vm2,
                );
                let w3 = _mm512_fmsub_ps(
                    vd2,
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(n_hi, 1))),
                    vm2,
                );
                let xo = bo + chunk * 64;
                macro_rules! step_tok {
                    ($xp:expr, $acc:ident) => {{
                        let p = $xp.add(xo);
                        $acc = _mm512_fmadd_ps(w0, _mm512_loadu_ps(p), $acc);
                        $acc = _mm512_fmadd_ps(w1, _mm512_loadu_ps(p.add(16)), $acc);
                        $acc = _mm512_fmadd_ps(w2, _mm512_loadu_ps(p.add(32)), $acc);
                        $acc = _mm512_fmadd_ps(w3, _mm512_loadu_ps(p.add(48)), $acc);
                    }};
                }
                step_tok!(xs[0], acc0);
                step_tok!(xs[1], acc1);
                step_tok!(xs[2], acc2);
                step_tok!(xs[3], acc3);
            }
        }
        [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn q4_k_dot_pair_avx2(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    let s0 = unsafe { q4_k_dot_avx2_inner(std::slice::from_raw_parts(r0, row_bytes), x) };
    let s1 = unsafe { q4_k_dot_avx2_inner(std::slice::from_raw_parts(r1, row_bytes), x) };
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn q4_k_dot_batch4_avx2(row: *const u8, row_bytes: usize, xs: [*const f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q4_K_BLOCK_BYTES;
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row.add(b * Q4_K_BLOCK_BYTES), Q4_K_BLOCK_BYTES);
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let bo = b * Q4_K_BLOCK_ELEMS;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                let vd1 = _mm256_set1_ps(d * (sc1 as f32));
                let vm1 = _mm256_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm256_set1_ps(d * (sc2 as f32));
                let vm2 = _mm256_set1_ps(dmin * (m2 as f32));
                let raw = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let n_lo = _mm256_and_si256(raw, mask_0f);
                let n_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
                let lo0 = _mm256_castsi256_si128(n_lo);
                let lo1 = _mm256_extracti128_si256(n_lo, 1);
                let hi0 = _mm256_castsi256_si128(n_hi);
                let hi1 = _mm256_extracti128_si256(n_hi, 1);
                let xo = bo + chunk * 64;
                macro_rules! step_half32 {
                    ($p0:expr, $p1:expr, $vd:expr, $vm:expr, $x_sub:expr) => {{
                        let w0 = _mm256_fmsub_ps(
                            $vd,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32($p0)),
                            $vm,
                        );
                        let w1 = _mm256_fmsub_ps(
                            $vd,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128($p0, 8))),
                            $vm,
                        );
                        let w2 = _mm256_fmsub_ps(
                            $vd,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32($p1)),
                            $vm,
                        );
                        let w3 = _mm256_fmsub_ps(
                            $vd,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128($p1, 8))),
                            $vm,
                        );
                        macro_rules! tok {
                            ($xp:expr, $acc:ident) => {{
                                let p = $xp.add(xo + $x_sub);
                                $acc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(p), $acc);
                                $acc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p.add(8)), $acc);
                                $acc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p.add(16)), $acc);
                                $acc = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p.add(24)), $acc);
                            }};
                        }
                        tok!(xs[0], acc0);
                        tok!(xs[1], acc1);
                        tok!(xs[2], acc2);
                        tok!(xs[3], acc3);
                    }};
                }
                step_half32!(lo0, lo1, vd1, vm1, 0);
                step_half32!(hi0, hi1, vd2, vm2, 32);
            }
        }
        hsum4_256_ps(acc0, acc1, acc2, acc3)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn q5_k_dot_pair_avx512(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q5_K_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * Q5_K_BLOCK_ELEMS);
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0a = _mm512_setzero_ps();
        let mut acc0b = _mm512_setzero_ps();
        let mut acc1a = _mm512_setzero_ps();
        let mut acc1b = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let blk0 = std::slice::from_raw_parts(r0.add(b * Q5_K_BLOCK_BYTES), Q5_K_BLOCK_BYTES);
            let blk1 = std::slice::from_raw_parts(r1.add(b * Q5_K_BLOCK_BYTES), Q5_K_BLOCK_BYTES);
            let d0 = f16_to_f32(u16::from_le_bytes([blk0[0], blk0[1]]));
            let dm0 = f16_to_f32(u16::from_le_bytes([blk0[2], blk0[3]]));
            let sc0 = &blk0[4..16];
            let qh0 = _mm256_loadu_si256(blk0.as_ptr().add(16) as *const __m256i);
            let qs0 = blk0.as_ptr().add(48);
            let d1 = f16_to_f32(u16::from_le_bytes([blk1[0], blk1[1]]));
            let dm1 = f16_to_f32(u16::from_le_bytes([blk1[2], blk1[3]]));
            let sc1 = &blk1[4..16];
            let qh1 = _mm256_loadu_si256(blk1.as_ptr().add(16) as *const __m256i);
            let qs1 = blk1.as_ptr().add(48);
            let xp_base = x.as_ptr().add(b * Q5_K_BLOCK_ELEMS);
            for chunk in 0..4 {
                let xp = xp_base.add(chunk * 64);
                let x0 = _mm512_loadu_ps(xp);
                let x1 = _mm512_loadu_ps(xp.add(16));
                let x2 = _mm512_loadu_ps(xp.add(32));
                let x3 = _mm512_loadu_ps(xp.add(48));
                macro_rules! step_q5k_512 {
                    ($d:expr, $dm:expr, $sc:expr, $qh:expr, $qs:expr, $aa:ident, $ab:ident) => {{
                        let (s1, m1) = get_scale_min_k4(chunk * 2, $sc);
                        let (s2, m2) = get_scale_min_k4(chunk * 2 + 1, $sc);
                        let vd1 = _mm512_set1_ps($d * (s1 as f32));
                        let vm1 = _mm512_set1_ps($dm * (m1 as f32));
                        let vd2 = _mm512_set1_ps($d * (s2 as f32));
                        let vm2 = _mm512_set1_ps($dm * (m2 as f32));
                        let raw = _mm256_loadu_si256($qs.add(chunk * 32) as *const __m256i);
                        let (h_lo, h_hi) = q5_k_high_bits_avx2($qh, chunk);
                        let n_lo = _mm256_or_si256(_mm256_and_si256(raw, mask_0f), h_lo);
                        let n_hi = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f),
                            h_hi,
                        );
                        let qf0 =
                            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_lo)));
                        let qf1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                            _mm256_extracti128_si256(n_lo, 1),
                        ));
                        let qf2 =
                            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_hi)));
                        let qf3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                            _mm256_extracti128_si256(n_hi, 1),
                        ));
                        $aa = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, qf0, vm1), x0, $aa);
                        $ab = _mm512_fmadd_ps(_mm512_fmsub_ps(vd1, qf1, vm1), x1, $ab);
                        $aa = _mm512_fmadd_ps(_mm512_fmsub_ps(vd2, qf2, vm2), x2, $aa);
                        $ab = _mm512_fmadd_ps(_mm512_fmsub_ps(vd2, qf3, vm2), x3, $ab);
                    }};
                }
                step_q5k_512!(d0, dm0, sc0, qh0, qs0, acc0a, acc0b);
                step_q5k_512!(d1, dm1, sc1, qh1, qs1, acc1a, acc1b);
            }
        }
        (
            hsum512_ps(_mm512_add_ps(acc0a, acc0b)),
            hsum512_ps(_mm512_add_ps(acc1a, acc1b)),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn q5_k_dot_batch4_avx512(
    row: *const u8,
    row_bytes: usize,
    xs: [*const f32; 4],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q5_K_BLOCK_BYTES;
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row.add(b * Q5_K_BLOCK_BYTES), Q5_K_BLOCK_BYTES);
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let v_qh = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
            let qs_ptr = blk.as_ptr().add(48);
            let bo = b * Q5_K_BLOCK_ELEMS;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                let vd1 = _mm512_set1_ps(d * (sc1 as f32));
                let vm1 = _mm512_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm512_set1_ps(d * (sc2 as f32));
                let vm2 = _mm512_set1_ps(dmin * (m2 as f32));
                let raw = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let (h_lo, h_hi) = q5_k_high_bits_avx2(v_qh, chunk);
                let n_lo = _mm256_or_si256(_mm256_and_si256(raw, mask_0f), h_lo);
                let n_hi =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f), h_hi);
                let w0 = _mm512_fmsub_ps(
                    vd1,
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_lo))),
                    vm1,
                );
                let w1 = _mm512_fmsub_ps(
                    vd1,
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(n_lo, 1))),
                    vm1,
                );
                let w2 = _mm512_fmsub_ps(
                    vd2,
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n_hi))),
                    vm2,
                );
                let w3 = _mm512_fmsub_ps(
                    vd2,
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(n_hi, 1))),
                    vm2,
                );
                let xo = bo + chunk * 64;
                macro_rules! step_tok {
                    ($xp:expr, $acc:ident) => {{
                        let p = $xp.add(xo);
                        $acc = _mm512_fmadd_ps(w0, _mm512_loadu_ps(p), $acc);
                        $acc = _mm512_fmadd_ps(w1, _mm512_loadu_ps(p.add(16)), $acc);
                        $acc = _mm512_fmadd_ps(w2, _mm512_loadu_ps(p.add(32)), $acc);
                        $acc = _mm512_fmadd_ps(w3, _mm512_loadu_ps(p.add(48)), $acc);
                    }};
                }
                step_tok!(xs[0], acc0);
                step_tok!(xs[1], acc1);
                step_tok!(xs[2], acc2);
                step_tok!(xs[3], acc3);
            }
        }
        [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn q5_k_dot_pair_avx2(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    let s0 = unsafe { q5_k_dot_avx2_inner(std::slice::from_raw_parts(r0, row_bytes), x) };
    let s1 = unsafe { q5_k_dot_avx2_inner(std::slice::from_raw_parts(r1, row_bytes), x) };
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn q5_k_dot_batch4_avx2(row: *const u8, row_bytes: usize, xs: [*const f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q5_K_BLOCK_BYTES;
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row.add(b * Q5_K_BLOCK_BYTES), Q5_K_BLOCK_BYTES);
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let v_qh = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
            let qs_ptr = blk.as_ptr().add(48);
            let bo = b * Q5_K_BLOCK_ELEMS;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                let vd1 = _mm256_set1_ps(d * (sc1 as f32));
                let vm1 = _mm256_set1_ps(dmin * (m1 as f32));
                let vd2 = _mm256_set1_ps(d * (sc2 as f32));
                let vm2 = _mm256_set1_ps(dmin * (m2 as f32));
                let raw = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let (h_lo, h_hi) = q5_k_high_bits_avx2(v_qh, chunk);
                let n_lo = _mm256_or_si256(_mm256_and_si256(raw, mask_0f), h_lo);
                let n_hi =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f), h_hi);
                let lo0 = _mm256_castsi256_si128(n_lo);
                let lo1 = _mm256_extracti128_si256(n_lo, 1);
                let hi0 = _mm256_castsi256_si128(n_hi);
                let hi1 = _mm256_extracti128_si256(n_hi, 1);
                let xo = bo + chunk * 64;
                macro_rules! step_half32 {
                    ($p0:expr, $p1:expr, $vd:expr, $vm:expr, $x_sub:expr) => {{
                        let w0 = _mm256_fmsub_ps(
                            $vd,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32($p0)),
                            $vm,
                        );
                        let w1 = _mm256_fmsub_ps(
                            $vd,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128($p0, 8))),
                            $vm,
                        );
                        let w2 = _mm256_fmsub_ps(
                            $vd,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32($p1)),
                            $vm,
                        );
                        let w3 = _mm256_fmsub_ps(
                            $vd,
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128($p1, 8))),
                            $vm,
                        );
                        macro_rules! tok {
                            ($xp:expr, $acc:ident) => {{
                                let p = $xp.add(xo + $x_sub);
                                $acc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(p), $acc);
                                $acc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p.add(8)), $acc);
                                $acc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p.add(16)), $acc);
                                $acc = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p.add(24)), $acc);
                            }};
                        }
                        tok!(xs[0], acc0);
                        tok!(xs[1], acc1);
                        tok!(xs[2], acc2);
                        tok!(xs[3], acc3);
                    }};
                }
                step_half32!(lo0, lo1, vd1, vm1, 0);
                step_half32!(hi0, hi1, vd2, vm2, 32);
            }
        }
        hsum4_256_ps(acc0, acc1, acc2, acc3)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn q6_k_dot_pair_avx512(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q6_K_BLOCK_BYTES;
    debug_assert!(x.len() >= n_blocks * Q6_K_BLOCK_ELEMS);
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mask_30 = _mm256_set1_epi8(0x30);
        let bias_32 = _mm256_set1_epi8(32);
        let mut acc0a = _mm512_setzero_ps();
        let mut acc0b = _mm512_setzero_ps();
        let mut acc1a = _mm512_setzero_ps();
        let mut acc1b = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let blk0 = std::slice::from_raw_parts(r0.add(b * Q6_K_BLOCK_BYTES), Q6_K_BLOCK_BYTES);
            let blk1 = std::slice::from_raw_parts(r1.add(b * Q6_K_BLOCK_BYTES), Q6_K_BLOCK_BYTES);
            let d0 = f16_to_f32(u16::from_le_bytes([blk0[208], blk0[209]]));
            let d1 = f16_to_f32(u16::from_le_bytes([blk1[208], blk1[209]]));
            let bp0 = blk0.as_ptr();
            let bp1 = blk1.as_ptr();
            let xp_base = x.as_ptr().add(b * Q6_K_BLOCK_ELEMS);
            for half in 0..2 {
                let xp = xp_base.add(half * 128);
                let sc0 = &blk0[192 + half * 8..192 + (half + 1) * 8];
                let sc1 = &blk1[192 + half * 8..192 + (half + 1) * 8];
                macro_rules! unpack_q6 {
                    ($bp:expr) => {{
                        let ql0 = _mm256_loadu_si256($bp.add(half * 64) as *const __m256i);
                        let ql1 = _mm256_loadu_si256($bp.add(half * 64 + 32) as *const __m256i);
                        let qhv = _mm256_loadu_si256($bp.add(128 + half * 32) as *const __m256i);
                        let q1 = _mm256_sub_epi8(
                            _mm256_or_si256(
                                _mm256_and_si256(ql0, mask_0f),
                                _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_30),
                            ),
                            bias_32,
                        );
                        let q2 = _mm256_sub_epi8(
                            _mm256_or_si256(
                                _mm256_and_si256(ql1, mask_0f),
                                _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_30),
                            ),
                            bias_32,
                        );
                        let q3 = _mm256_sub_epi8(
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                                _mm256_and_si256(qhv, mask_30),
                            ),
                            bias_32,
                        );
                        let q4 = _mm256_sub_epi8(
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                                _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_30),
                            ),
                            bias_32,
                        );
                        (q1, q2, q3, q4)
                    }};
                }
                let (a1, a2, a3, a4) = unpack_q6!(bp0);
                let (b1, b2, b3, b4) = unpack_q6!(bp1);
                macro_rules! accum_pair_32 {
                    ($qa:expr, $qb:expr, $s_lo:expr, $s_hi:expr, $x_off:expr) => {{
                        let x0 = _mm512_loadu_ps(xp.add($x_off));
                        let x1 = _mm512_loadu_ps(xp.add($x_off + 16));
                        let fa0 =
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128($qa)));
                        let fa1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                            _mm256_extracti128_si256($qa, 1),
                        ));
                        acc0a = _mm512_fmadd_ps(
                            _mm512_mul_ps(fa0, x0),
                            _mm512_set1_ps(d0 * (sc0[$s_lo] as i8 as f32)),
                            acc0a,
                        );
                        acc0b = _mm512_fmadd_ps(
                            _mm512_mul_ps(fa1, x1),
                            _mm512_set1_ps(d0 * (sc0[$s_hi] as i8 as f32)),
                            acc0b,
                        );
                        let fb0 =
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128($qb)));
                        let fb1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                            _mm256_extracti128_si256($qb, 1),
                        ));
                        acc1a = _mm512_fmadd_ps(
                            _mm512_mul_ps(fb0, x0),
                            _mm512_set1_ps(d1 * (sc1[$s_lo] as i8 as f32)),
                            acc1a,
                        );
                        acc1b = _mm512_fmadd_ps(
                            _mm512_mul_ps(fb1, x1),
                            _mm512_set1_ps(d1 * (sc1[$s_hi] as i8 as f32)),
                            acc1b,
                        );
                    }};
                }
                accum_pair_32!(a1, b1, 0, 1, 0);
                accum_pair_32!(a2, b2, 2, 3, 32);
                accum_pair_32!(a3, b3, 4, 5, 64);
                accum_pair_32!(a4, b4, 6, 7, 96);
            }
        }
        (
            hsum512_ps(_mm512_add_ps(acc0a, acc0b)),
            hsum512_ps(_mm512_add_ps(acc1a, acc1b)),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
#[inline]
unsafe fn q6_k_dot_batch4_avx512(
    row: *const u8,
    row_bytes: usize,
    xs: [*const f32; 4],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q6_K_BLOCK_BYTES;
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mask_30 = _mm256_set1_epi8(0x30);
        let bias_32 = _mm256_set1_epi8(32);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row.add(b * Q6_K_BLOCK_BYTES), Q6_K_BLOCK_BYTES);
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            let bp = blk.as_ptr();
            let bo = b * Q6_K_BLOCK_ELEMS;
            for half in 0..2 {
                let ql0 = _mm256_loadu_si256(bp.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(bp.add(half * 64 + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(bp.add(128 + half * 32) as *const __m256i);
                let sc = &blk[192 + half * 8..192 + (half + 1) * 8];
                let ho = bo + half * 128;
                let q1 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql0, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_30),
                    ),
                    bias_32,
                );
                let q2 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_30),
                    ),
                    bias_32,
                );
                let q3 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                        _mm256_and_si256(qhv, mask_30),
                    ),
                    bias_32,
                );
                let q4 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_30),
                    ),
                    bias_32,
                );
                macro_rules! step_q6_32 {
                    ($qv:expr, $sc_lo:expr, $sc_hi:expr, $x_off:expr) => {{
                        let v_sc0 = _mm512_set1_ps(d * ($sc_lo as i8 as f32));
                        let v_sc1 = _mm512_set1_ps(d * ($sc_hi as i8 as f32));
                        let w0 = _mm512_mul_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128($qv))),
                            v_sc0,
                        );
                        let w1 = _mm512_mul_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(
                                $qv, 1,
                            ))),
                            v_sc1,
                        );
                        let xo = ho + $x_off;
                        acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xs[0].add(xo)), acc0);
                        acc0 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xs[0].add(xo + 16)), acc0);
                        acc1 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xs[1].add(xo)), acc1);
                        acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xs[1].add(xo + 16)), acc1);
                        acc2 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xs[2].add(xo)), acc2);
                        acc2 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xs[2].add(xo + 16)), acc2);
                        acc3 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xs[3].add(xo)), acc3);
                        acc3 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xs[3].add(xo + 16)), acc3);
                    }};
                }
                step_q6_32!(q1, sc[0], sc[1], 0);
                step_q6_32!(q2, sc[2], sc[3], 32);
                step_q6_32!(q3, sc[4], sc[5], 64);
                step_q6_32!(q4, sc[6], sc[7], 96);
            }
        }
        [
            hsum512_ps(acc0),
            hsum512_ps(acc1),
            hsum512_ps(acc2),
            hsum512_ps(acc3),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn q6_k_dot_pair_avx2(
    r0: *const u8,
    r1: *const u8,
    row_bytes: usize,
    x: &[f32],
) -> (f32, f32) {
    let s0 = unsafe { q6_k_dot_avx2_inner(std::slice::from_raw_parts(r0, row_bytes), x) };
    let s1 = unsafe { q6_k_dot_avx2_inner(std::slice::from_raw_parts(r1, row_bytes), x) };
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn q6_k_dot_batch4_avx2(row: *const u8, row_bytes: usize, xs: [*const f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n_blocks = row_bytes / Q6_K_BLOCK_BYTES;
    unsafe {
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mask_30 = _mm256_set1_epi8(0x30);
        let bias_32 = _mm256_set1_epi8(32);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        for b in 0..n_blocks {
            let blk = std::slice::from_raw_parts(row.add(b * Q6_K_BLOCK_BYTES), Q6_K_BLOCK_BYTES);
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            let bp = blk.as_ptr();
            let bo = b * Q6_K_BLOCK_ELEMS;
            for half in 0..2 {
                let ql0 = _mm256_loadu_si256(bp.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(bp.add(half * 64 + 32) as *const __m256i);
                let qhv = _mm256_loadu_si256(bp.add(128 + half * 32) as *const __m256i);
                let sc = &blk[192 + half * 8..192 + (half + 1) * 8];
                let ho = bo + half * 128;
                let q1 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql0, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_30),
                    ),
                    bias_32,
                );
                let q2 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, mask_0f),
                        _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_30),
                    ),
                    bias_32,
                );
                let q3 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                        _mm256_and_si256(qhv, mask_30),
                    ),
                    bias_32,
                );
                let q4 = _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_30),
                    ),
                    bias_32,
                );
                macro_rules! step_q6_32 {
                    ($qv:expr, $sc_lo:expr, $sc_hi:expr, $x_off:expr) => {{
                        let lo128 = _mm256_castsi256_si128($qv);
                        let hi128 = _mm256_extracti128_si256($qv, 1);
                        let v_sc0 = _mm256_set1_ps(d * ($sc_lo as i8 as f32));
                        let v_sc1 = _mm256_set1_ps(d * ($sc_hi as i8 as f32));
                        let w0 =
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128)), v_sc0);
                        let w1 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8))),
                            v_sc0,
                        );
                        let w2 =
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128)), v_sc1);
                        let w3 = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8))),
                            v_sc1,
                        );
                        let xo = ho + $x_off;
                        macro_rules! tok {
                            ($xp:expr, $acc:ident) => {{
                                let p = $xp.add(xo);
                                $acc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(p), $acc);
                                $acc = _mm256_fmadd_ps(w1, _mm256_loadu_ps(p.add(8)), $acc);
                                $acc = _mm256_fmadd_ps(w2, _mm256_loadu_ps(p.add(16)), $acc);
                                $acc = _mm256_fmadd_ps(w3, _mm256_loadu_ps(p.add(24)), $acc);
                            }};
                        }
                        tok!(xs[0], acc0);
                        tok!(xs[1], acc1);
                        tok!(xs[2], acc2);
                        tok!(xs[3], acc3);
                    }};
                }
                step_q6_32!(q1, sc[0], sc[1], 0);
                step_q6_32!(q2, sc[2], sc[3], 32);
                step_q6_32!(q3, sc[4], sc[5], 64);
                step_q6_32!(q4, sc[6], sc[7], 96);
            }
        }
        hsum4_256_ps(acc0, acc1, acc2, acc3)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512vl",
    enable = "fma"
)]
unsafe fn swiglu_gate_up_rows_avx512_inner(
    format: CpuExpertFormat,
    gate_weights: *const u8,
    up_weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
) {
    unsafe {
        match format {
            CpuExpertFormat::MxFp4 => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let g0 = gate_weights.add(r * row_bytes);
                    let u0 = up_weights.add(r * row_bytes);
                    let g1 = g0.add(row_bytes);
                    let u1 = u0.add(row_bytes);
                    let d = mxfp4_dot_quad_avx512([g0, u0, g1, u1], row_bytes, x);
                    *out.add(r) = silu_f32(d[0]) * d[1];
                    *out.add(r + 1) = silu_f32(d[2]) * d[3];
                    r += 2;
                }
                if r < n_rows {
                    let (g, u) = mxfp4_dot_pair_avx512(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Q8_0 => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let g0 = gate_weights.add(r * row_bytes);
                    let u0 = up_weights.add(r * row_bytes);
                    let g1 = g0.add(row_bytes);
                    let u1 = u0.add(row_bytes);
                    let d = q8_0_dot_quad_avx512([g0, u0, g1, u1], row_bytes, x);
                    *out.add(r) = silu_f32(d[0]) * d[1];
                    *out.add(r + 1) = silu_f32(d[2]) * d[3];
                    r += 2;
                }
                if r < n_rows {
                    let (g, u) = q8_0_dot_pair_avx512(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Bf16 => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let g0 = gate_weights.add(r * row_bytes);
                    let u0 = up_weights.add(r * row_bytes);
                    let g1 = g0.add(row_bytes);
                    let u1 = u0.add(row_bytes);
                    let d = bf16_dot_quad_avx512([g0, u0, g1, u1], row_bytes, x);
                    *out.add(r) = silu_f32(d[0]) * d[1];
                    *out.add(r + 1) = silu_f32(d[2]) * d[3];
                    r += 2;
                }
                if r < n_rows {
                    let (g, u) = bf16_dot_pair_avx512(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::F16 => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let g0 = gate_weights.add(r * row_bytes);
                    let u0 = up_weights.add(r * row_bytes);
                    let g1 = g0.add(row_bytes);
                    let u1 = u0.add(row_bytes);
                    let d = f16_dot_quad_avx512([g0, u0, g1, u1], row_bytes, x);
                    *out.add(r) = silu_f32(d[0]) * d[1];
                    *out.add(r + 1) = silu_f32(d[2]) * d[3];
                    r += 2;
                }
                if r < n_rows {
                    let (g, u) = f16_dot_pair_avx512(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Q4K => {
                for r in 0..n_rows {
                    let (g, u) = q4_k_dot_pair_avx512(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Q5K => {
                for r in 0..n_rows {
                    let (g, u) = q5_k_dot_pair_avx512(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Q6K => {
                for r in 0..n_rows {
                    let (g, u) = q6_k_dot_pair_avx512(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn swiglu_gate_up_rows_avx2_inner(
    format: CpuExpertFormat,
    gate_weights: *const u8,
    up_weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
) {
    unsafe {
        match format {
            CpuExpertFormat::MxFp4 => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let g0 = gate_weights.add(r * row_bytes);
                    let u0 = up_weights.add(r * row_bytes);
                    let g1 = g0.add(row_bytes);
                    let u1 = u0.add(row_bytes);
                    let d = mxfp4_dot_quad_avx2([g0, u0, g1, u1], row_bytes, x);
                    *out.add(r) = silu_f32(d[0]) * d[1];
                    *out.add(r + 1) = silu_f32(d[2]) * d[3];
                    r += 2;
                }
                if r < n_rows {
                    let (g, u) = mxfp4_dot_pair_avx2(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Q8_0 => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let g0 = gate_weights.add(r * row_bytes);
                    let u0 = up_weights.add(r * row_bytes);
                    let g1 = g0.add(row_bytes);
                    let u1 = u0.add(row_bytes);
                    let d = q8_0_dot_quad_avx2([g0, u0, g1, u1], row_bytes, x);
                    *out.add(r) = silu_f32(d[0]) * d[1];
                    *out.add(r + 1) = silu_f32(d[2]) * d[3];
                    r += 2;
                }
                if r < n_rows {
                    let (g, u) = q8_0_dot_pair_avx2(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Bf16 => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let g0 = gate_weights.add(r * row_bytes);
                    let u0 = up_weights.add(r * row_bytes);
                    let g1 = g0.add(row_bytes);
                    let u1 = u0.add(row_bytes);
                    let d = bf16_dot_quad_avx2([g0, u0, g1, u1], row_bytes, x);
                    *out.add(r) = silu_f32(d[0]) * d[1];
                    *out.add(r + 1) = silu_f32(d[2]) * d[3];
                    r += 2;
                }
                if r < n_rows {
                    let (g, u) = bf16_dot_pair_avx2(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::F16 => {
                for r in 0..n_rows {
                    let g = f16_dot_scalar(
                        std::slice::from_raw_parts(gate_weights.add(r * row_bytes), row_bytes),
                        x,
                    );
                    let u = f16_dot_scalar(
                        std::slice::from_raw_parts(up_weights.add(r * row_bytes), row_bytes),
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Q4K => {
                for r in 0..n_rows {
                    let (g, u) = q4_k_dot_pair_avx2(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Q5K => {
                for r in 0..n_rows {
                    let (g, u) = q5_k_dot_pair_avx2(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
            CpuExpertFormat::Q6K => {
                for r in 0..n_rows {
                    let (g, u) = q6_k_dot_pair_avx2(
                        gate_weights.add(r * row_bytes),
                        up_weights.add(r * row_bytes),
                        row_bytes,
                        x,
                    );
                    *out.add(r) = silu_f32(g) * u;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn swiglu_gate_up_rows_f16_avx2_inner(
    gate_weights: *const u8,
    up_weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
) {
    unsafe {
        let mut r = 0usize;
        while r + 2 <= n_rows {
            let g0 = gate_weights.add(r * row_bytes);
            let u0 = up_weights.add(r * row_bytes);
            let g1 = g0.add(row_bytes);
            let u1 = u0.add(row_bytes);
            let d = f16_dot_quad_avx2([g0, u0, g1, u1], row_bytes, x);
            *out.add(r) = silu_f32(d[0]) * d[1];
            *out.add(r + 1) = silu_f32(d[2]) * d[3];
            r += 2;
        }
        if r < n_rows {
            let (g, u) = f16_dot_pair_avx2(
                gate_weights.add(r * row_bytes),
                up_weights.add(r * row_bytes),
                row_bytes,
                x,
            );
            *out.add(r) = silu_f32(g) * u;
        }
    }
}

pub(crate) fn swiglu_gate_up_rows_fast(
    format: CpuExpertFormat,
    gate_weights: *const u8,
    up_weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
) {
    if n_rows == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            unsafe {
                swiglu_gate_up_rows_avx512_inner(
                    format,
                    gate_weights,
                    up_weights,
                    row_bytes,
                    x,
                    out,
                    n_rows,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if format == CpuExpertFormat::F16 && std::arch::is_x86_feature_detected!("f16c") {
                unsafe {
                    swiglu_gate_up_rows_f16_avx2_inner(
                        gate_weights,
                        up_weights,
                        row_bytes,
                        x,
                        out,
                        n_rows,
                    );
                }
                return;
            }
            unsafe {
                swiglu_gate_up_rows_avx2_inner(
                    format,
                    gate_weights,
                    up_weights,
                    row_bytes,
                    x,
                    out,
                    n_rows,
                );
            }
            return;
        }
    }
    for r in 0..n_rows {
        let gr = unsafe { std::slice::from_raw_parts(gate_weights.add(r * row_bytes), row_bytes) };
        let ur = unsafe { std::slice::from_raw_parts(up_weights.add(r * row_bytes), row_bytes) };
        let g = format.dot_scalar(gr, x);
        let u = format.dot_scalar(ur, x);
        unsafe {
            *out.add(r) = silu_f32(g) * u;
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
unsafe fn swiglu_gate_up_matmul_rows_avx512_inner(
    format: CpuExpertFormat,
    gate_weights: *const u8,
    up_weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
) {
    unsafe {
        let mut t_base = 0usize;
        while t_base < batch {
            let rem = (batch - t_base).min(4);
            if rem == 1 {
                let x = std::slice::from_raw_parts(x_base.add(t_base * x_stride), x_stride);
                swiglu_gate_up_rows_avx512_inner(
                    format,
                    gate_weights,
                    up_weights,
                    row_bytes,
                    x,
                    out_base.add(t_base * out_stride),
                    n_rows,
                );
                break;
            }
            let xs = [
                x_base.add(t_base * x_stride),
                x_base.add((t_base + 1) * x_stride),
                x_base.add((t_base + 2usize.min(rem - 1)) * x_stride),
                x_base.add((t_base + 3usize.min(rem - 1)) * x_stride),
            ];
            for r in 0..n_rows {
                let gr = gate_weights.add(r * row_bytes);
                let ur = up_weights.add(r * row_bytes);
                let (gv, uv) = match format {
                    CpuExpertFormat::MxFp4 => (
                        mxfp4_dot_batch4_avx512(gr, row_bytes, xs),
                        mxfp4_dot_batch4_avx512(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Q8_0 => (
                        q8_0_dot_batch4_avx512(gr, row_bytes, xs),
                        q8_0_dot_batch4_avx512(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Q4K => (
                        q4_k_dot_batch4_avx512(gr, row_bytes, xs),
                        q4_k_dot_batch4_avx512(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Q5K => (
                        q5_k_dot_batch4_avx512(gr, row_bytes, xs),
                        q5_k_dot_batch4_avx512(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Q6K => (
                        q6_k_dot_batch4_avx512(gr, row_bytes, xs),
                        q6_k_dot_batch4_avx512(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Bf16 => (
                        bf16_dot_batch4_avx512(gr, row_bytes, xs),
                        bf16_dot_batch4_avx512(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::F16 => (
                        f16_dot_batch4_avx512(gr, row_bytes, xs),
                        f16_dot_batch4_avx512(ur, row_bytes, xs),
                    ),
                };
                for ti in 0..rem {
                    *out_base.add((t_base + ti) * out_stride + r) = silu_f32(gv[ti]) * uv[ti];
                }
            }
            t_base += rem;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn swiglu_gate_up_matmul_rows_avx2_inner(
    format: CpuExpertFormat,
    gate_weights: *const u8,
    up_weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
) {
    unsafe {
        let mut t_base = 0usize;
        while t_base < batch {
            let rem = (batch - t_base).min(4);
            if rem == 1 {
                let x = std::slice::from_raw_parts(x_base.add(t_base * x_stride), x_stride);
                swiglu_gate_up_rows_avx2_inner(
                    format,
                    gate_weights,
                    up_weights,
                    row_bytes,
                    x,
                    out_base.add(t_base * out_stride),
                    n_rows,
                );
                break;
            }
            let xs = [
                x_base.add(t_base * x_stride),
                x_base.add((t_base + 1) * x_stride),
                x_base.add((t_base + 2usize.min(rem - 1)) * x_stride),
                x_base.add((t_base + 3usize.min(rem - 1)) * x_stride),
            ];
            for r in 0..n_rows {
                let gr = gate_weights.add(r * row_bytes);
                let ur = up_weights.add(r * row_bytes);
                let (gv, uv) = match format {
                    CpuExpertFormat::MxFp4 => (
                        mxfp4_dot_batch4_avx2(gr, row_bytes, xs),
                        mxfp4_dot_batch4_avx2(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Q8_0 => (
                        q8_0_dot_batch4_avx2(gr, row_bytes, xs),
                        q8_0_dot_batch4_avx2(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Q4K => (
                        q4_k_dot_batch4_avx2(gr, row_bytes, xs),
                        q4_k_dot_batch4_avx2(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Q5K => (
                        q5_k_dot_batch4_avx2(gr, row_bytes, xs),
                        q5_k_dot_batch4_avx2(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Q6K => (
                        q6_k_dot_batch4_avx2(gr, row_bytes, xs),
                        q6_k_dot_batch4_avx2(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::Bf16 => (
                        bf16_dot_batch4_avx2(gr, row_bytes, xs),
                        bf16_dot_batch4_avx2(ur, row_bytes, xs),
                    ),
                    CpuExpertFormat::F16 => {
                        let gs = std::slice::from_raw_parts(gr, row_bytes);
                        let us = std::slice::from_raw_parts(ur, row_bytes);
                        let mut g_out = [0.0f32; 4];
                        let mut u_out = [0.0f32; 4];
                        for ti in 0..rem {
                            let xt = std::slice::from_raw_parts(xs[ti], x_stride);
                            g_out[ti] = f16_dot_scalar(gs, xt);
                            u_out[ti] = f16_dot_scalar(us, xt);
                        }
                        (g_out, u_out)
                    }
                };
                for ti in 0..rem {
                    *out_base.add((t_base + ti) * out_stride + r) = silu_f32(gv[ti]) * uv[ti];
                }
            }
            t_base += rem;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn swiglu_gate_up_matmul_rows_f16_avx2_inner(
    gate_weights: *const u8,
    up_weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
) {
    unsafe {
        let mut t_base = 0usize;
        while t_base < batch {
            let rem = (batch - t_base).min(4);
            if rem == 1 {
                let x = std::slice::from_raw_parts(x_base.add(t_base * x_stride), x_stride);
                swiglu_gate_up_rows_f16_avx2_inner(
                    gate_weights,
                    up_weights,
                    row_bytes,
                    x,
                    out_base.add(t_base * out_stride),
                    n_rows,
                );
                break;
            }
            let xs = [
                x_base.add(t_base * x_stride),
                x_base.add((t_base + 1) * x_stride),
                x_base.add((t_base + 2usize.min(rem - 1)) * x_stride),
                x_base.add((t_base + 3usize.min(rem - 1)) * x_stride),
            ];
            for r in 0..n_rows {
                let gv = f16_dot_batch4_avx2(gate_weights.add(r * row_bytes), row_bytes, xs);
                let uv = f16_dot_batch4_avx2(up_weights.add(r * row_bytes), row_bytes, xs);
                for ti in 0..rem {
                    *out_base.add((t_base + ti) * out_stride + r) = silu_f32(gv[ti]) * uv[ti];
                }
            }
            t_base += rem;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn swiglu_gate_up_matmul_rows_fast(
    format: CpuExpertFormat,
    gate_weights: *const u8,
    up_weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
) {
    if n_rows == 0 || batch == 0 {
        return;
    }
    if batch == 1 {
        let x = unsafe { std::slice::from_raw_parts(x_base, x_stride) };
        swiglu_gate_up_rows_fast(
            format,
            gate_weights,
            up_weights,
            row_bytes,
            x,
            out_base,
            n_rows,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            unsafe {
                swiglu_gate_up_matmul_rows_avx512_inner(
                    format,
                    gate_weights,
                    up_weights,
                    row_bytes,
                    x_base,
                    x_stride,
                    out_base,
                    out_stride,
                    batch,
                    n_rows,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if format == CpuExpertFormat::F16 && std::arch::is_x86_feature_detected!("f16c") {
                unsafe {
                    swiglu_gate_up_matmul_rows_f16_avx2_inner(
                        gate_weights,
                        up_weights,
                        row_bytes,
                        x_base,
                        x_stride,
                        out_base,
                        out_stride,
                        batch,
                        n_rows,
                    );
                }
                return;
            }
            unsafe {
                swiglu_gate_up_matmul_rows_avx2_inner(
                    format,
                    gate_weights,
                    up_weights,
                    row_bytes,
                    x_base,
                    x_stride,
                    out_base,
                    out_stride,
                    batch,
                    n_rows,
                );
            }
            return;
        }
    }
    for t in 0..batch {
        let x = unsafe { std::slice::from_raw_parts(x_base.add(t * x_stride), x_stride) };
        for r in 0..n_rows {
            let gr =
                unsafe { std::slice::from_raw_parts(gate_weights.add(r * row_bytes), row_bytes) };
            let ur =
                unsafe { std::slice::from_raw_parts(up_weights.add(r * row_bytes), row_bytes) };
            let g = format.dot_scalar(gr, x);
            let u = format.dot_scalar(ur, x);
            unsafe {
                *out_base.add(t * out_stride + r) = silu_f32(g) * u;
            }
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
unsafe fn quant_matvec_rows_avx512_inner(
    format: CpuExpertFormat,
    weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
    weight_scale: f32,
) {
    unsafe {
        match format {
            CpuExpertFormat::MxFp4 => {
                mxfp4_matvec_rows_avx512_inner(
                    weights,
                    row_bytes,
                    x,
                    out,
                    n_rows,
                    0.0,
                    weight_scale,
                    false,
                );
            }
            CpuExpertFormat::Q8_0 => {
                let mut r = 0usize;
                while r + 4 <= n_rows {
                    let p0 = weights.add(r * row_bytes);
                    let d = q8_0_dot_quad_avx512(
                        [
                            p0,
                            p0.add(row_bytes),
                            p0.add(row_bytes * 2),
                            p0.add(row_bytes * 3),
                        ],
                        row_bytes,
                        x,
                    );
                    for (k, &v) in d.iter().enumerate() {
                        *out.add(r + k) = v * weight_scale;
                    }
                    r += 4;
                }
                while r < n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = q8_0_dot_avx512_inner(row, x) * weight_scale;
                    r += 1;
                }
            }
            CpuExpertFormat::Bf16 => {
                let mut r = 0usize;
                while r + 4 <= n_rows {
                    let p0 = weights.add(r * row_bytes);
                    let d = bf16_dot_quad_avx512(
                        [
                            p0,
                            p0.add(row_bytes),
                            p0.add(row_bytes * 2),
                            p0.add(row_bytes * 3),
                        ],
                        row_bytes,
                        x,
                    );
                    for (k, &v) in d.iter().enumerate() {
                        *out.add(r + k) = v * weight_scale;
                    }
                    r += 4;
                }
                while r < n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = bf16_dot_avx512_inner(row, x) * weight_scale;
                    r += 1;
                }
            }
            CpuExpertFormat::F16 => {
                let mut r = 0usize;
                while r + 4 <= n_rows {
                    let p0 = weights.add(r * row_bytes);
                    let d = f16_dot_quad_avx512(
                        [
                            p0,
                            p0.add(row_bytes),
                            p0.add(row_bytes * 2),
                            p0.add(row_bytes * 3),
                        ],
                        row_bytes,
                        x,
                    );
                    for (k, &v) in d.iter().enumerate() {
                        *out.add(r + k) = v * weight_scale;
                    }
                    r += 4;
                }
                while r < n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = f16_dot_avx512_inner(row, x) * weight_scale;
                    r += 1;
                }
            }
            CpuExpertFormat::Q4K => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let p0 = weights.add(r * row_bytes);
                    let (d0, d1) = q4_k_dot_pair_avx512(p0, p0.add(row_bytes), row_bytes, x);
                    *out.add(r) = d0 * weight_scale;
                    *out.add(r + 1) = d1 * weight_scale;
                    r += 2;
                }
                if r < n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = q4_k_dot_avx512_inner(row, x) * weight_scale;
                }
            }
            CpuExpertFormat::Q5K => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let p0 = weights.add(r * row_bytes);
                    let (d0, d1) = q5_k_dot_pair_avx512(p0, p0.add(row_bytes), row_bytes, x);
                    *out.add(r) = d0 * weight_scale;
                    *out.add(r + 1) = d1 * weight_scale;
                    r += 2;
                }
                if r < n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = q5_k_dot_avx512_inner(row, x) * weight_scale;
                }
            }
            CpuExpertFormat::Q6K => {
                let mut r = 0usize;
                while r + 2 <= n_rows {
                    let p0 = weights.add(r * row_bytes);
                    let (d0, d1) = q6_k_dot_pair_avx512(p0, p0.add(row_bytes), row_bytes, x);
                    *out.add(r) = d0 * weight_scale;
                    *out.add(r + 1) = d1 * weight_scale;
                    r += 2;
                }
                if r < n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = q6_k_dot_avx512_inner(row, x) * weight_scale;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quant_matvec_rows_avx2_inner(
    format: CpuExpertFormat,
    weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
    weight_scale: f32,
) {
    unsafe {
        match format {
            CpuExpertFormat::MxFp4 => {
                mxfp4_matvec_rows_avx2_inner(
                    weights,
                    row_bytes,
                    x,
                    out,
                    n_rows,
                    0.0,
                    weight_scale,
                    false,
                );
            }
            CpuExpertFormat::Q8_0 => {
                let mut r = 0usize;
                while r + 4 <= n_rows {
                    let p0 = weights.add(r * row_bytes);
                    let d = q8_0_dot_quad_avx2(
                        [
                            p0,
                            p0.add(row_bytes),
                            p0.add(row_bytes * 2),
                            p0.add(row_bytes * 3),
                        ],
                        row_bytes,
                        x,
                    );
                    for (k, &v) in d.iter().enumerate() {
                        *out.add(r + k) = v * weight_scale;
                    }
                    r += 4;
                }
                while r < n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = q8_0_dot_avx2_inner(row, x) * weight_scale;
                    r += 1;
                }
            }
            CpuExpertFormat::Bf16 => {
                let mut r = 0usize;
                while r + 4 <= n_rows {
                    let p0 = weights.add(r * row_bytes);
                    let d = bf16_dot_quad_avx2(
                        [
                            p0,
                            p0.add(row_bytes),
                            p0.add(row_bytes * 2),
                            p0.add(row_bytes * 3),
                        ],
                        row_bytes,
                        x,
                    );
                    for (k, &v) in d.iter().enumerate() {
                        *out.add(r + k) = v * weight_scale;
                    }
                    r += 4;
                }
                while r < n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = bf16_dot_avx2_inner(row, x) * weight_scale;
                    r += 1;
                }
            }
            CpuExpertFormat::F16 => {
                for r in 0..n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = f16_dot_scalar(row, x) * weight_scale;
                }
            }
            CpuExpertFormat::Q4K => {
                for r in 0..n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = q4_k_dot_avx2_inner(row, x) * weight_scale;
                }
            }
            CpuExpertFormat::Q5K => {
                for r in 0..n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = q5_k_dot_avx2_inner(row, x) * weight_scale;
                }
            }
            CpuExpertFormat::Q6K => {
                for r in 0..n_rows {
                    let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
                    *out.add(r) = q6_k_dot_avx2_inner(row, x) * weight_scale;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn quant_matvec_rows_f16_avx2_inner(
    weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
    weight_scale: f32,
) {
    unsafe {
        let mut r = 0usize;
        while r + 4 <= n_rows {
            let p0 = weights.add(r * row_bytes);
            let d = f16_dot_quad_avx2(
                [
                    p0,
                    p0.add(row_bytes),
                    p0.add(row_bytes * 2),
                    p0.add(row_bytes * 3),
                ],
                row_bytes,
                x,
            );
            for (k, &v) in d.iter().enumerate() {
                *out.add(r + k) = v * weight_scale;
            }
            r += 4;
        }
        while r < n_rows {
            let row = std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes);
            *out.add(r) = f16_dot_avx2_inner(row, x) * weight_scale;
            r += 1;
        }
    }
}

pub(crate) fn quant_matvec_rows_fast(
    format: CpuExpertFormat,
    weights: *const u8,
    row_bytes: usize,
    x: &[f32],
    out: *mut f32,
    n_rows: usize,
    weight_scale: f32,
) {
    if n_rows == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            unsafe {
                quant_matvec_rows_avx512_inner(
                    format,
                    weights,
                    row_bytes,
                    x,
                    out,
                    n_rows,
                    weight_scale,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if format == CpuExpertFormat::F16 && std::arch::is_x86_feature_detected!("f16c") {
                unsafe {
                    quant_matvec_rows_f16_avx2_inner(
                        weights,
                        row_bytes,
                        x,
                        out,
                        n_rows,
                        weight_scale,
                    );
                }
                return;
            }
            unsafe {
                quant_matvec_rows_avx2_inner(
                    format,
                    weights,
                    row_bytes,
                    x,
                    out,
                    n_rows,
                    weight_scale,
                );
            }
            return;
        }
    }
    for r in 0..n_rows {
        let row = unsafe { std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes) };
        unsafe {
            *out.add(r) = format.dot_scalar(row, x) * weight_scale;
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
unsafe fn quant_matmul_rows_avx512_inner(
    format: CpuExpertFormat,
    weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
    weight_scale: f32,
) {
    unsafe {
        let mut t_base = 0usize;
        while t_base < batch {
            let rem = (batch - t_base).min(4);
            if rem == 1 {
                let x = std::slice::from_raw_parts(x_base.add(t_base * x_stride), x_stride);
                quant_matvec_rows_avx512_inner(
                    format,
                    weights,
                    row_bytes,
                    x,
                    out_base.add(t_base * out_stride),
                    n_rows,
                    weight_scale,
                );
                break;
            }
            let xs = [
                x_base.add(t_base * x_stride),
                x_base.add((t_base + 1) * x_stride),
                x_base.add((t_base + 2usize.min(rem - 1)) * x_stride),
                x_base.add((t_base + 3usize.min(rem - 1)) * x_stride),
            ];
            for r in 0..n_rows {
                let wr = weights.add(r * row_bytes);
                let dv = match format {
                    CpuExpertFormat::MxFp4 => mxfp4_dot_batch4_avx512(wr, row_bytes, xs),
                    CpuExpertFormat::Q8_0 => q8_0_dot_batch4_avx512(wr, row_bytes, xs),
                    CpuExpertFormat::Q4K => q4_k_dot_batch4_avx512(wr, row_bytes, xs),
                    CpuExpertFormat::Q5K => q5_k_dot_batch4_avx512(wr, row_bytes, xs),
                    CpuExpertFormat::Q6K => q6_k_dot_batch4_avx512(wr, row_bytes, xs),
                    CpuExpertFormat::Bf16 => bf16_dot_batch4_avx512(wr, row_bytes, xs),
                    CpuExpertFormat::F16 => f16_dot_batch4_avx512(wr, row_bytes, xs),
                };
                for (ti, &v) in dv.iter().enumerate().take(rem) {
                    *out_base.add((t_base + ti) * out_stride + r) = v * weight_scale;
                }
            }
            t_base += rem;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_matmul_rows_avx2_inner(
    format: CpuExpertFormat,
    weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
    weight_scale: f32,
) {
    unsafe {
        let mut t_base = 0usize;
        while t_base < batch {
            let rem = (batch - t_base).min(4);
            if rem == 1 {
                let x = std::slice::from_raw_parts(x_base.add(t_base * x_stride), x_stride);
                quant_matvec_rows_avx2_inner(
                    format,
                    weights,
                    row_bytes,
                    x,
                    out_base.add(t_base * out_stride),
                    n_rows,
                    weight_scale,
                );
                break;
            }
            let xs = [
                x_base.add(t_base * x_stride),
                x_base.add((t_base + 1) * x_stride),
                x_base.add((t_base + 2usize.min(rem - 1)) * x_stride),
                x_base.add((t_base + 3usize.min(rem - 1)) * x_stride),
            ];
            for r in 0..n_rows {
                let wr = weights.add(r * row_bytes);
                let dv = match format {
                    CpuExpertFormat::MxFp4 => mxfp4_dot_batch4_avx2(wr, row_bytes, xs),
                    CpuExpertFormat::Q8_0 => q8_0_dot_batch4_avx2(wr, row_bytes, xs),
                    CpuExpertFormat::Q4K => q4_k_dot_batch4_avx2(wr, row_bytes, xs),
                    CpuExpertFormat::Q5K => q5_k_dot_batch4_avx2(wr, row_bytes, xs),
                    CpuExpertFormat::Q6K => q6_k_dot_batch4_avx2(wr, row_bytes, xs),
                    CpuExpertFormat::Bf16 => bf16_dot_batch4_avx2(wr, row_bytes, xs),
                    CpuExpertFormat::F16 => {
                        let ws = std::slice::from_raw_parts(wr, row_bytes);
                        let mut d_out = [0.0f32; 4];
                        for ti in 0..rem {
                            let xt = std::slice::from_raw_parts(xs[ti], x_stride);
                            d_out[ti] = f16_dot_scalar(ws, xt);
                        }
                        d_out
                    }
                };
                for (ti, &v) in dv.iter().enumerate().take(rem) {
                    *out_base.add((t_base + ti) * out_stride + r) = v * weight_scale;
                }
            }
            t_base += rem;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn quant_matmul_rows_f16_avx2_inner(
    weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
    weight_scale: f32,
) {
    unsafe {
        let mut t_base = 0usize;
        while t_base < batch {
            let rem = (batch - t_base).min(4);
            if rem == 1 {
                let x = std::slice::from_raw_parts(x_base.add(t_base * x_stride), x_stride);
                quant_matvec_rows_f16_avx2_inner(
                    weights,
                    row_bytes,
                    x,
                    out_base.add(t_base * out_stride),
                    n_rows,
                    weight_scale,
                );
                break;
            }
            let xs = [
                x_base.add(t_base * x_stride),
                x_base.add((t_base + 1) * x_stride),
                x_base.add((t_base + 2usize.min(rem - 1)) * x_stride),
                x_base.add((t_base + 3usize.min(rem - 1)) * x_stride),
            ];
            for r in 0..n_rows {
                let dv = f16_dot_batch4_avx2(weights.add(r * row_bytes), row_bytes, xs);
                for (ti, &v) in dv.iter().enumerate().take(rem) {
                    *out_base.add((t_base + ti) * out_stride + r) = v * weight_scale;
                }
            }
            t_base += rem;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quant_matmul_rows_fast(
    format: CpuExpertFormat,
    weights: *const u8,
    row_bytes: usize,
    x_base: *const f32,
    x_stride: usize,
    out_base: *mut f32,
    out_stride: usize,
    batch: usize,
    n_rows: usize,
    weight_scale: f32,
) {
    if n_rows == 0 || batch == 0 {
        return;
    }
    if batch == 1 {
        let x = unsafe { std::slice::from_raw_parts(x_base, x_stride) };
        quant_matvec_rows_fast(
            format,
            weights,
            row_bytes,
            x,
            out_base,
            n_rows,
            weight_scale,
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_base() {
            unsafe {
                quant_matmul_rows_avx512_inner(
                    format,
                    weights,
                    row_bytes,
                    x_base,
                    x_stride,
                    out_base,
                    out_stride,
                    batch,
                    n_rows,
                    weight_scale,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if format == CpuExpertFormat::F16 && std::arch::is_x86_feature_detected!("f16c") {
                unsafe {
                    quant_matmul_rows_f16_avx2_inner(
                        weights,
                        row_bytes,
                        x_base,
                        x_stride,
                        out_base,
                        out_stride,
                        batch,
                        n_rows,
                        weight_scale,
                    );
                }
                return;
            }
            unsafe {
                quant_matmul_rows_avx2_inner(
                    format,
                    weights,
                    row_bytes,
                    x_base,
                    x_stride,
                    out_base,
                    out_stride,
                    batch,
                    n_rows,
                    weight_scale,
                );
            }
            return;
        }
    }
    for t in 0..batch {
        let x = unsafe { std::slice::from_raw_parts(x_base.add(t * x_stride), x_stride) };
        for r in 0..n_rows {
            let row = unsafe { std::slice::from_raw_parts(weights.add(r * row_bytes), row_bytes) };
            unsafe {
                *out_base.add(t * out_stride + r) = format.dot_scalar(row, x) * weight_scale;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn swiglu_moe_expert_f32_scalar(
    gate_up_format: CpuExpertFormat,
    down_format: CpuExpertFormat,
    gate_weights: &[u8],
    up_weights: &[u8],
    down_weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    in_dim: usize,
    hidden_dim: usize,
) -> Result<(), CpuError> {
    let up_row_bytes = gate_up_format.checked_row_bytes(in_dim).ok_or_else(|| {
        CpuError::InvalidDimensions(format!(
            "swiglu in_dim {in_dim} incompatible with {gate_up_format:?}"
        ))
    })?;
    let down_row_bytes = down_format.checked_row_bytes(hidden_dim).ok_or_else(|| {
        CpuError::InvalidDimensions(format!(
            "swiglu hidden_dim {hidden_dim} incompatible with {down_format:?}"
        ))
    })?;
    let exp_up = hidden_dim
        .checked_mul(up_row_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("swiglu gate/up size overflow".into()))?;
    let exp_down = in_dim
        .checked_mul(down_row_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("swiglu down size overflow".into()))?;
    if x.len() != in_dim
        || out.len() != in_dim
        || gate_weights.len() != exp_up
        || up_weights.len() != exp_up
        || down_weights.len() != exp_down
    {
        return Err(CpuError::InvalidDimensions(format!(
            "swiglu shape mismatch: in={in_dim} hidden={hidden_dim} gate={} up={} (exp {exp_up}) down={} (exp {exp_down}) x={} out={}",
            gate_weights.len(),
            up_weights.len(),
            down_weights.len(),
            x.len(),
            out.len()
        )));
    }
    let mut hidden = vec![0.0f32; hidden_dim];
    for (r, h) in hidden.iter_mut().enumerate() {
        let gr = &gate_weights[r * up_row_bytes..(r + 1) * up_row_bytes];
        let ur = &up_weights[r * up_row_bytes..(r + 1) * up_row_bytes];
        let g = gate_up_format.dot_scalar(gr, x) as f64;
        let u = gate_up_format.dot_scalar(ur, x) as f64;
        *h = ((g / (1.0 + (-g).exp())) * u) as f32;
    }
    for (c, slot) in out.iter_mut().enumerate() {
        let dr = &down_weights[c * down_row_bytes..(c + 1) * down_row_bytes];
        *slot = down_format.dot_scalar(dr, &hidden);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn swiglu_moe_expert_f32(
    gate_up_format: CpuExpertFormat,
    down_format: CpuExpertFormat,
    gate_weights: &[u8],
    up_weights: &[u8],
    down_weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    in_dim: usize,
    hidden_dim: usize,
) -> Result<(), CpuError> {
    let up_row_bytes = gate_up_format.checked_row_bytes(in_dim).ok_or_else(|| {
        CpuError::InvalidDimensions(format!(
            "swiglu in_dim {in_dim} incompatible with {gate_up_format:?}"
        ))
    })?;
    let down_row_bytes = down_format.checked_row_bytes(hidden_dim).ok_or_else(|| {
        CpuError::InvalidDimensions(format!(
            "swiglu hidden_dim {hidden_dim} incompatible with {down_format:?}"
        ))
    })?;
    let exp_up = hidden_dim
        .checked_mul(up_row_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("swiglu gate/up size overflow".into()))?;
    let exp_down = in_dim
        .checked_mul(down_row_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("swiglu down size overflow".into()))?;
    if x.len() != in_dim
        || out.len() != in_dim
        || gate_weights.len() != exp_up
        || up_weights.len() != exp_up
        || down_weights.len() != exp_down
    {
        return Err(CpuError::InvalidDimensions(format!(
            "swiglu shape mismatch: in={in_dim} hidden={hidden_dim} gate={} up={} (exp {exp_up}) down={} (exp {exp_down}) x={} out={}",
            gate_weights.len(),
            up_weights.len(),
            down_weights.len(),
            x.len(),
            out.len()
        )));
    }
    let mut hidden = vec![0.0f32; hidden_dim];
    swiglu_gate_up_rows_fast(
        gate_up_format,
        gate_weights.as_ptr(),
        up_weights.as_ptr(),
        up_row_bytes,
        x,
        hidden.as_mut_ptr(),
        hidden_dim,
    );
    quant_matvec_rows_fast(
        down_format,
        down_weights.as_ptr(),
        down_row_bytes,
        &hidden,
        out.as_mut_ptr(),
        in_dim,
        1.0,
    );
    Ok(())
}
