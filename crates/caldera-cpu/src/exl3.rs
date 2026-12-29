use crate::CpuError;
use crate::kernels::f16_to_f32;
use std::sync::OnceLock;

pub const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
pub const EXL3_HAD128_SCALE: f32 = 0.088_388_35_f32;
pub const EXL3_K_INV_F16: u16 = 0x1eee;
pub const EXL3_K_BIAS_F16: u16 = 0xc931;
pub const EXL3_MAX_BATCH_N: usize = 8;

#[inline]
pub fn exl3_k_inv() -> f32 {
    f16_to_f32(EXL3_K_INV_F16)
}

#[inline]
pub fn exl3_k_zero() -> f32 {
    1024.0_f32 * f16_to_f32(EXL3_K_INV_F16) + f16_to_f32(EXL3_K_BIAS_F16)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exl3SimdTier {
    Scalar,
    Avx2,
    AvxVnni,
    Avx512,
}

pub fn exl3_tier_supported(tier: Exl3SimdTier) -> bool {
    match tier {
        Exl3SimdTier::Scalar => true,
        #[cfg(target_arch = "x86_64")]
        Exl3SimdTier::Avx2 => {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        }
        #[cfg(target_arch = "x86_64")]
        Exl3SimdTier::AvxVnni => {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
                && std::arch::is_x86_feature_detected!("avxvnni")
        }
        #[cfg(target_arch = "x86_64")]
        Exl3SimdTier::Avx512 => {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        _ => false,
    }
}

pub fn exl3_cpu_tier() -> Exl3SimdTier {
    static TIER: OnceLock<Exl3SimdTier> = OnceLock::new();
    *TIER.get_or_init(|| {
        if exl3_tier_supported(Exl3SimdTier::Avx512) {
            Exl3SimdTier::Avx512
        } else if exl3_tier_supported(Exl3SimdTier::AvxVnni) {
            Exl3SimdTier::AvxVnni
        } else if exl3_tier_supported(Exl3SimdTier::Avx2) {
            Exl3SimdTier::Avx2
        } else {
            Exl3SimdTier::Scalar
        }
    })
}

pub const fn is_valid_exl3_mul1_k2(k2: u16) -> bool {
    matches!(k2, 2 | 4 | 5 | 6 | 8 | 10 | 12 | 14 | 16)
}

pub const fn exl3_align256(n: usize) -> Option<usize> {
    match n.checked_add(255) {
        Some(v) => Some(v & !255usize),
        None => None,
    }
}

pub const fn exl3_tile_bytes_k2(k2: usize) -> Option<usize> {
    if k2 < 2 || k2 > 16 {
        return None;
    }
    k2.checked_mul(16)
}

pub fn exl3_trellis_bytes_k2(k_dim: usize, n_dim: usize, k2: u16) -> Result<usize, CpuError> {
    if k_dim == 0 || n_dim == 0 || !k_dim.is_multiple_of(128) || !n_dim.is_multiple_of(128) {
        return Err(CpuError::InvalidDimensions(format!(
            "EXL3 matrix dims ({k_dim}, {n_dim}) must be non-zero multiples of 128"
        )));
    }
    if !(2..=16).contains(&k2) {
        return Err(CpuError::InvalidDimensions(format!(
            "unsupported EXL3 half-bit rate k2={k2}"
        )));
    }
    let tile_bytes = exl3_tile_bytes_k2(k2 as usize)
        .ok_or_else(|| CpuError::InvalidDimensions(format!("invalid tile bytes for k2={k2}")))?;
    (k_dim / 16)
        .checked_mul(n_dim / 16)
        .and_then(|tiles| tiles.checked_mul(tile_bytes))
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 trellis size overflow".into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exl3MatLayoutDesc {
    pub k_dim: usize,
    pub n_dim: usize,
    pub k2: u16,
    pub trellis_offset: usize,
    pub suh_offset: usize,
    pub svh_offset: usize,
    pub trellis_bytes: usize,
    pub suh_bytes: usize,
    pub svh_bytes: usize,
    pub bytes: usize,
}

impl Exl3MatLayoutDesc {
    pub fn end_offset(&self) -> Option<usize> {
        self.trellis_offset.checked_add(self.bytes)
    }

    pub fn validate(&self) -> Result<(), CpuError> {
        let expected_tr = exl3_trellis_bytes_k2(self.k_dim, self.n_dim, self.k2)?;
        let expected_suh = self
            .k_dim
            .checked_mul(2)
            .ok_or_else(|| CpuError::InvalidDimensions("EXL3 suh size overflow".into()))?;
        let expected_svh = self
            .n_dim
            .checked_mul(2)
            .ok_or_else(|| CpuError::InvalidDimensions("EXL3 svh size overflow".into()))?;
        if self.trellis_bytes != expected_tr
            || self.suh_bytes != expected_suh
            || self.svh_bytes != expected_svh
        {
            return Err(CpuError::InvalidDimensions(
                "EXL3 matrix layout byte lengths mismatch dimensions".into(),
            ));
        }
        Ok(())
    }
}

pub fn exl3_mat_layout_desc(
    k_dim: usize,
    n_dim: usize,
    k2: u16,
    base_offset: usize,
) -> Result<Exl3MatLayoutDesc, CpuError> {
    let trellis_bytes = exl3_trellis_bytes_k2(k_dim, n_dim, k2)?;
    let suh_bytes = k_dim
        .checked_mul(2)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 suh size overflow".into()))?;
    let svh_bytes = n_dim
        .checked_mul(2)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 svh size overflow".into()))?;
    let tr_aligned = exl3_align256(trellis_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 trellis align256 overflow".into()))?;
    let suh_aligned = exl3_align256(suh_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 suh align256 overflow".into()))?;
    let svh_aligned = exl3_align256(svh_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 svh align256 overflow".into()))?;
    let trellis_offset = base_offset;
    let suh_offset = trellis_offset
        .checked_add(tr_aligned)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 suh offset overflow".into()))?;
    let svh_offset = suh_offset
        .checked_add(suh_aligned)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 svh offset overflow".into()))?;
    let end = svh_offset
        .checked_add(svh_aligned)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 matrix end offset overflow".into()))?;
    let bytes = end
        .checked_sub(base_offset)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 matrix bytes underflow".into()))?;
    Ok(Exl3MatLayoutDesc {
        k_dim,
        n_dim,
        k2,
        trellis_offset,
        suh_offset,
        svh_offset,
        trellis_bytes,
        suh_bytes,
        svh_bytes,
        bytes,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exl3ExpertLayoutDesc {
    pub n_embd: usize,
    pub n_ff: usize,
    pub gate: Exl3MatLayoutDesc,
    pub up: Exl3MatLayoutDesc,
    pub down: Exl3MatLayoutDesc,
    pub bytes: usize,
}

impl Exl3ExpertLayoutDesc {
    pub fn from_dims_k2(
        n_embd: usize,
        n_ff: usize,
        k2_gate: u16,
        k2_up: u16,
        k2_down: u16,
    ) -> Result<Self, CpuError> {
        let gate = exl3_mat_layout_desc(n_embd, n_ff, k2_gate, 0)?;
        let up_off = gate.bytes;
        let up = exl3_mat_layout_desc(n_embd, n_ff, k2_up, up_off)?;
        let down_off = up_off
            .checked_add(up.bytes)
            .ok_or_else(|| CpuError::InvalidDimensions("EXL3 expert down_off overflow".into()))?;
        let down = exl3_mat_layout_desc(n_ff, n_embd, k2_down, down_off)?;
        let bytes = down_off.checked_add(down.bytes).ok_or_else(|| {
            CpuError::InvalidDimensions("EXL3 expert total bytes overflow".into())
        })?;
        Ok(Self {
            n_embd,
            n_ff,
            gate,
            up,
            down,
            bytes,
        })
    }

    pub fn validate(&self) -> Result<(), CpuError> {
        self.gate.validate()?;
        self.up.validate()?;
        self.down.validate()?;
        if self.gate.k_dim != self.n_embd
            || self.gate.n_dim != self.n_ff
            || self.up.k_dim != self.n_embd
            || self.up.n_dim != self.n_ff
            || self.down.k_dim != self.n_ff
            || self.down.n_dim != self.n_embd
        {
            return Err(CpuError::InvalidDimensions(
                "EXL3 expert matrix dims inconsistent with n_embd/n_ff".into(),
            ));
        }
        let max_end = [
            self.gate.end_offset(),
            self.up.end_offset(),
            self.down.end_offset(),
        ]
        .into_iter()
        .try_fold(0usize, |acc, opt| {
            opt.map(|e| acc.max(e)).ok_or_else(|| {
                CpuError::InvalidDimensions("EXL3 expert matrix offset overflow".into())
            })
        })?;
        if self.bytes < max_end {
            return Err(CpuError::InvalidDimensions(format!(
                "EXL3 expert bytes {} smaller than matrix span {max_end}",
                self.bytes
            )));
        }
        Ok(())
    }
}

#[repr(align(64))]
struct GenTab {
    i0: [[i32; 16]; 16],
    i1: [[i32; 16]; 16],
    sr: [[i32; 16]; 16],
    sl: [[i32; 16]; 16],
    hi0: [u16; 16],
    hi1: [u16; 16],
}

const fn make_gen_tab(k2: usize) -> GenTab {
    let mut t = GenTab {
        i0: [[0; 16]; 16],
        i1: [[0; 16]; 16],
        sr: [[0; 16]; 16],
        sl: [[0; 16]; 16],
        hi0: [0; 16],
        hi1: [0; 16],
    };
    if k2 < 2 || k2 > 16 {
        return t;
    }
    let ka = k2 / 2;
    let mut s = [0usize; 256];
    let mut acc = 0usize;
    let mut p = 0usize;
    while p < 256 {
        acc += if (k2 & 1) != 0 {
            ka + ((0xAAAAusize >> (p & 15)) & 1)
        } else {
            ka
        };
        s[p] = acc;
        p += 1;
    }
    let r_bits = acc;
    let w_words = r_bits / 32;
    p = 0;
    while p < 256 {
        let lane = p >> 3;
        let j = p & 7;
        let r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
        let c = (lane >> 2) + 8 * (j >> 2);
        let b1 = s[p] + r_bits;
        let w0 = ((b1 - 16) >> 5) % w_words;
        let w1 = ((b1 - 1) >> 5) % w_words;
        let sh = (((b1 - 1) >> 5) + 1) * 32 - b1;
        t.i0[r][c] = w0 as i32;
        t.i1[r][c] = w1 as i32;
        t.sr[r][c] = sh as i32;
        t.sl[r][c] = (32 - sh) as i32;
        if w0 >= 32 {
            t.hi0[r] |= 1u16 << c;
        }
        if w1 >= 32 {
            t.hi1[r] |= 1u16 << c;
        }
        p += 1;
    }
    t
}

fn gen_tab(k2: usize) -> &'static GenTab {
    static TABS: OnceLock<Box<[GenTab; 17]>> = OnceLock::new();
    let tabs = TABS.get_or_init(|| {
        let mut v = Vec::with_capacity(17);
        for k in 0..17 {
            v.push(make_gen_tab(k));
        }
        v.into_boxed_slice().try_into().ok().unwrap()
    });
    &tabs[k2]
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct Avx2Tab {
    sh: [[i32; 2]; 16],
    sl: [[i32; 2]; 16],
    one: [[bool; 2]; 16],
    cls: [[[usize; 2]; 2]; 16],
    ident: [[[bool; 2]; 2]; 16],
    idx: [[[[i32; 8]; 2]; 2]; 16],
    ok: bool,
}

#[cfg(target_arch = "x86_64")]
const fn avx2_slot(k: usize, w: usize) -> usize {
    if (k & 1) != 0 {
        w & 7
    } else if k == 2 {
        (w & 4) | ((w >> 2) & 2) | ((w >> 1) & 1)
    } else if k == 4 {
        (w >> 3) + 4 * ((w >> 2) & 1)
    } else if k == 8 {
        w >> 3
    } else {
        w / k
    }
}

#[cfg(target_arch = "x86_64")]
const fn make_avx2_tab(k: usize) -> Avx2Tab {
    let mut t = Avx2Tab {
        sh: [[0; 2]; 16],
        sl: [[0; 2]; 16],
        one: [[false; 2]; 16],
        cls: [[[0; 2]; 2]; 16],
        ident: [[[false; 2]; 2]; 16],
        idx: [[[[0; 8]; 2]; 2]; 16],
        ok: true,
    };
    if k < 1 || k > 8 {
        t.ok = false;
        return t;
    }
    let gt = make_gen_tab(2 * k);
    let mut r = 0usize;
    while r < 16 {
        let mut h = 0usize;
        while h < 2 {
            let c0 = 8 * h;
            let sh = gt.sr[r][c0];
            t.sh[r][h] = sh;
            t.sl[r][h] = 32 - sh;
            let mut is_one = true;
            let mut c = c0;
            while c < c0 + 8 {
                if gt.sr[r][c] != sh {
                    t.ok = false;
                }
                if gt.i0[r][c] != gt.i1[r][c] {
                    is_one = false;
                }
                c += 1;
            }
            if is_one != (sh <= 16) {
                t.ok = false;
            }
            t.one[r][h] = is_one;
            let mut wd = 0usize;
            while wd < 2 {
                let row_ix = if wd == 0 { &gt.i0[r] } else { &gt.i1[r] };
                let cls = (row_ix[c0] as usize) % k;
                t.cls[r][h][wd] = cls;
                let mut is_ident = true;
                let mut l = 0usize;
                while l < 8 {
                    let w = row_ix[c0 + l] as usize;
                    if w % k != cls {
                        t.ok = false;
                    }
                    let slot = avx2_slot(k, w);
                    t.idx[r][h][wd][l] = slot as i32;
                    if slot != l {
                        is_ident = false;
                    }
                    l += 1;
                }
                t.ident[r][h][wd] = is_ident;
                wd += 1;
            }
            h += 1;
        }
        r += 1;
    }
    t
}

#[cfg(target_arch = "x86_64")]
fn avx2_tab(k: usize) -> &'static Avx2Tab {
    static TABS: OnceLock<Box<[Avx2Tab; 9]>> = OnceLock::new();
    let tabs = TABS.get_or_init(|| {
        let mut v = Vec::with_capacity(9);
        for kk in 0..9 {
            v.push(make_avx2_tab(kk));
        }
        v.into_boxed_slice().try_into().ok().unwrap()
    });
    &tabs[k]
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct HalfTab {
    i0: [[[i32; 8]; 2]; 16],
    i1: [[[i32; 8]; 2]; 16],
    sr: [[[i32; 8]; 2]; 16],
    sl: [[[i32; 8]; 2]; 16],
    m0: [[[[i32; 8]; 8]; 2]; 16],
    m1: [[[[i32; 8]; 8]; 2]; 16],
}

#[cfg(target_arch = "x86_64")]
fn make_half_tab(k2: usize) -> HalfTab {
    let g = gen_tab(k2);
    let mut t = HalfTab {
        i0: [[[0; 8]; 2]; 16],
        i1: [[[0; 8]; 2]; 16],
        sr: [[[0; 8]; 2]; 16],
        sl: [[[0; 8]; 2]; 16],
        m0: [[[[0; 8]; 8]; 2]; 16],
        m1: [[[[0; 8]; 8]; 2]; 16],
    };
    for r in 0..16 {
        for h in 0..2 {
            for l in 0..8 {
                let c = h * 8 + l;
                let w0 = g.i0[r][c];
                let w1 = g.i1[r][c];
                t.i0[r][h][l] = w0;
                t.i1[r][h][l] = w1;
                t.sr[r][h][l] = g.sr[r][c];
                t.sl[r][h][l] = 32 - g.sr[r][c];
                for j in 0..8 {
                    t.m0[r][h][j][l] = if (w0 >> 3) == j as i32 { -1 } else { 0 };
                    t.m1[r][h][j][l] = if (w1 >> 3) == j as i32 { -1 } else { 0 };
                }
            }
        }
    }
    t
}

#[cfg(target_arch = "x86_64")]
fn half_tab(k2: usize) -> &'static HalfTab {
    static TABS: [OnceLock<Box<HalfTab>>; 7] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let idx = (k2 - 3) / 2;
    TABS[idx].get_or_init(|| Box::new(make_half_tab(k2)))
}

#[inline]
pub fn had128_scalar(v: &mut [f32; 128]) {
    let mut h = 1usize;
    while h < 128 {
        let mut i = 0usize;
        while i < 128 {
            for j in i..(i + h) {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += 2 * h;
        }
        h <<= 1;
    }
    for x in v.iter_mut() {
        *x *= EXL3_HAD128_SCALE;
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], idx: usize) -> u16 {
    let off = idx * 2;
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], word_idx: usize) -> u32 {
    let off = word_idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn prepare_block_scalar(suh_bytes: &[u8], x: &[f32], xh: &mut [f32]) -> f64 {
    let mut tmp = [0.0f32; 128];
    for i in 0..128 {
        tmp[i] = x[i] * f16_to_f32(read_u16_le(suh_bytes, i));
    }
    had128_scalar(&mut tmp);
    xh[..128].copy_from_slice(&tmp);
    let mut sum = 0.0f64;
    for &v in &tmp {
        sum += v as f64;
    }
    sum
}

fn band_out_scalar(
    acc: &[f32; 128],
    ki: f32,
    kz: f32,
    svh_bytes: &[u8],
    y: &mut [f32],
    scale: f32,
) {
    let mut tmp = [0.0f32; 128];
    for i in 0..128 {
        tmp[i] = acc[i].mul_add(ki, kz);
    }
    had128_scalar(&mut tmp);
    if scale == 1.0 {
        for i in 0..128 {
            y[i] = tmp[i] * f16_to_f32(read_u16_le(svh_bytes, i));
        }
    } else {
        for i in 0..128 {
            y[i] = tmp[i] * f16_to_f32(read_u16_le(svh_bytes, i)) * scale;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn band_scalar_n(
    trellis: &[u8],
    k_dim: usize,
    n_dim: usize,
    k2: usize,
    xh: &[f32],
    n_tokens: usize,
    c0: usize,
    acc_out: &mut [[f32; 128]],
) {
    let tab = gen_tab(k2);
    let w_words = 4 * k2;
    let ld = n_dim / 16;
    let tc0 = c0 / 16;
    let ks_end = k_dim / 16;
    for tok_acc in acc_out.iter_mut().take(n_tokens) {
        tok_acc.fill(0.0);
    }
    for ks in 0..ks_end {
        for t in 0..8usize {
            let tile_word_base = (ks * ld + tc0 + t) * w_words;
            let tile_bytes = &trellis[tile_word_base * 4..(tile_word_base + w_words) * 4];
            for r in 0..16usize {
                let row_i0 = &tab.i0[r];
                let row_i1 = &tab.i1[r];
                let row_sr = &tab.sr[r];
                for c in 0..16usize {
                    let a = read_u32_le(tile_bytes, row_i0[c] as usize) as u64;
                    let b = read_u32_le(tile_bytes, row_i1[c] as usize) as u64;
                    let st = (((a << 32) | b) >> (row_sr[c] as u32)) as u32 & 0xffff;
                    let x = st.wrapping_mul(EXL3_MUL1_MULT);
                    let sb =
                        ((x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24)) as f32;
                    let col = t * 16 + c;
                    for tok in 0..n_tokens {
                        let xv = xh[tok * k_dim + ks * 16 + r];
                        acc_out[tok][col] = sb.mul_add(xv, acc_out[tok][col]);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub(super) unsafe fn had128_avx2(v: *mut f32) {
        unsafe {
            let mut r = [_mm256_setzero_ps(); 16];
            for (i, reg) in r.iter_mut().enumerate() {
                *reg = _mm256_loadu_ps(v.add(8 * i));
            }
            for reg in r.iter_mut() {
                let t = _mm256_permute_ps::<0b1011_0001>(*reg);
                *reg =
                    _mm256_blend_ps::<0b1010_1010>(_mm256_add_ps(*reg, t), _mm256_sub_ps(t, *reg));
                let t = _mm256_permute_ps::<0b0100_1110>(*reg);
                *reg =
                    _mm256_blend_ps::<0b1100_1100>(_mm256_add_ps(*reg, t), _mm256_sub_ps(t, *reg));
                let t = _mm256_permute2f128_ps::<0x01>(*reg, *reg);
                *reg =
                    _mm256_blend_ps::<0b1111_0000>(_mm256_add_ps(*reg, t), _mm256_sub_ps(t, *reg));
            }
            let mut h = 1usize;
            while h < 16 {
                let mut i = 0usize;
                while i < 16 {
                    for j in i..(i + h) {
                        let a = r[j];
                        let b = r[j + h];
                        r[j] = _mm256_add_ps(a, b);
                        r[j + h] = _mm256_sub_ps(a, b);
                    }
                    i += 2 * h;
                }
                h <<= 1;
            }
            let s = _mm256_set1_ps(EXL3_HAD128_SCALE);
            for (i, &reg) in r.iter().enumerate() {
                _mm256_storeu_ps(v.add(8 * i), _mm256_mul_ps(reg, s));
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub(super) unsafe fn prepare_block_avx2(
        suh_bytes: *const u8,
        x: *const f32,
        xh: *mut f32,
    ) -> f64 {
        unsafe {
            for i in (0..128usize).step_by(8) {
                let sc = _mm256_cvtph_ps(_mm_loadu_si128(suh_bytes.add(i * 2) as *const __m128i));
                _mm256_storeu_ps(xh.add(i), _mm256_mul_ps(_mm256_loadu_ps(x.add(i)), sc));
            }
            had128_avx2(xh);
            let mut s0a = _mm256_setzero_pd();
            let mut s0b = _mm256_setzero_pd();
            let mut s1a = _mm256_setzero_pd();
            let mut s1b = _mm256_setzero_pd();
            for i in (0..128usize).step_by(16) {
                s0a = _mm256_add_pd(s0a, _mm256_cvtps_pd(_mm_loadu_ps(xh.add(i))));
                s0b = _mm256_add_pd(s0b, _mm256_cvtps_pd(_mm_loadu_ps(xh.add(i + 4))));
                s1a = _mm256_add_pd(s1a, _mm256_cvtps_pd(_mm_loadu_ps(xh.add(i + 8))));
                s1b = _mm256_add_pd(s1b, _mm256_cvtps_pd(_mm_loadu_ps(xh.add(i + 12))));
            }
            let lo = _mm256_add_pd(s0a, s1a);
            let hi = _mm256_add_pd(s0b, s1b);
            let t3 = _mm256_add_pd(hi, lo);
            let t6 = _mm_add_pd(_mm256_extractf128_pd::<1>(t3), _mm256_castpd256_pd128(t3));
            _mm_cvtsd_f64(t6) + _mm_cvtsd_f64(_mm_unpackhi_pd(t6, t6))
        }
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub(super) unsafe fn band_out_avx2(
        acc: *const f32,
        ki: f32,
        kz: f32,
        svh_bytes: *const u8,
        y: *mut f32,
        scale: f32,
    ) {
        unsafe {
            let vk = _mm256_set1_ps(ki);
            let vz = _mm256_set1_ps(kz);
            for i in (0..128usize).step_by(8) {
                _mm256_storeu_ps(
                    y.add(i),
                    _mm256_fmadd_ps(_mm256_loadu_ps(acc.add(i)), vk, vz),
                );
            }
            had128_avx2(y);
            if scale == 1.0 {
                for i in (0..128usize).step_by(8) {
                    let sc =
                        _mm256_cvtph_ps(_mm_loadu_si128(svh_bytes.add(i * 2) as *const __m128i));
                    _mm256_storeu_ps(y.add(i), _mm256_mul_ps(_mm256_loadu_ps(y.add(i)), sc));
                }
            } else {
                let vs = _mm256_set1_ps(scale);
                for i in (0..128usize).step_by(8) {
                    let sc =
                        _mm256_cvtph_ps(_mm_loadu_si128(svh_bytes.add(i * 2) as *const __m128i));
                    let v = _mm256_mul_ps(_mm256_loadu_ps(y.add(i)), sc);
                    _mm256_storeu_ps(y.add(i), _mm256_mul_ps(v, vs));
                }
            }
        }
    }

    const fn odd_mask(k: usize, rho: usize, j: usize) -> i32 {
        let mut m = 0i32;
        let mut l = 0usize;
        while l < 8 {
            if (8 * j + l) % k == rho {
                m |= 1 << l;
            }
            l += 1;
        }
        m
    }

    const fn gen_mask(k: usize, rho: usize, j: usize) -> i32 {
        let mut m = 0i32;
        let mut s = 0usize;
        while s < 8 {
            if (rho + k * s) / 8 == j {
                m |= 1 << s;
            }
            s += 1;
        }
        m
    }

    const fn gen_lane(k: usize, rho: usize, j: usize, s: usize) -> i32 {
        if (rho + k * s) / 8 == j {
            ((rho + k * s) % 8) as i32
        } else {
            0
        }
    }

    #[inline(always)]
    unsafe fn avx2_t4(r0: __m256i, r1: __m256i, r2: __m256i, r3: __m256i) -> [__m256i; 4] {
        unsafe {
            let t0 = _mm256_unpacklo_epi32(r0, r1);
            let t1 = _mm256_unpackhi_epi32(r0, r1);
            let t2 = _mm256_unpacklo_epi32(r2, r3);
            let t3 = _mm256_unpackhi_epi32(r2, r3);
            [
                _mm256_unpacklo_epi64(t0, t2),
                _mm256_unpackhi_epi64(t0, t2),
                _mm256_unpacklo_epi64(t1, t3),
                _mm256_unpackhi_epi64(t1, t3),
            ]
        }
    }

    macro_rules! blend_odd_step {
        ($acc:expr, $r:expr, $k:expr, $rho:expr, $j:expr) => {{
            const M: i32 = odd_mask($k, $rho, $j);
            _mm256_blend_epi32::<M>($acc, $r[$j])
        }};
    }

    macro_rules! blend_gen_step {
        ($acc:expr, $r:expr, $k:expr, $rho:expr, $j:expr) => {{
            const M: i32 = gen_mask($k, $rho, $j);
            if M == 0 {
                $acc
            } else {
                let p = _mm256_permutevar8x32_epi32(
                    $r[$j],
                    _mm256_setr_epi32(
                        gen_lane($k, $rho, $j, 0),
                        gen_lane($k, $rho, $j, 1),
                        gen_lane($k, $rho, $j, 2),
                        gen_lane($k, $rho, $j, 3),
                        gen_lane($k, $rho, $j, 4),
                        gen_lane($k, $rho, $j, 5),
                        gen_lane($k, $rho, $j, 6),
                        gen_lane($k, $rho, $j, 7),
                    ),
                );
                _mm256_blend_epi32::<M>($acc, p)
            }
        }};
    }

    #[inline(always)]
    unsafe fn avx2_classes<const K: usize>(w_bytes: *const u8) -> [__m256i; K] {
        unsafe {
            let mut r = [_mm256_setzero_si256(); K];
            for (j, reg) in r.iter_mut().enumerate() {
                *reg = _mm256_loadu_si256(w_bytes.add(j * 32) as *const __m256i);
            }
            let mut c = [_mm256_setzero_si256(); K];
            match K {
                1 => {
                    c[0] = r[0];
                }
                2 => {
                    let a = _mm256_castsi256_ps(r[0]);
                    let b = _mm256_castsi256_ps(r[1]);
                    c[0] = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b));
                    c[1] = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(a, b));
                }
                3 => {
                    c[0] = blend_odd_step!(blend_odd_step!(r[0], r, 3, 0, 1), r, 3, 0, 2);
                    c[1] = blend_odd_step!(blend_odd_step!(r[0], r, 3, 1, 1), r, 3, 1, 2);
                    c[2] = blend_odd_step!(blend_odd_step!(r[0], r, 3, 2, 1), r, 3, 2, 2);
                }
                4 => {
                    let out = avx2_t4(r[0], r[1], r[2], r[3]);
                    c[0] = out[0];
                    c[1] = out[1];
                    c[2] = out[2];
                    c[3] = out[3];
                }
                5 => {
                    macro_rules! odd5 {
                        ($rho:expr) => {{
                            let a = blend_odd_step!(r[0], r, 5, $rho, 1);
                            let a = blend_odd_step!(a, r, 5, $rho, 2);
                            let a = blend_odd_step!(a, r, 5, $rho, 3);
                            blend_odd_step!(a, r, 5, $rho, 4)
                        }};
                    }
                    c[0] = odd5!(0);
                    c[1] = odd5!(1);
                    c[2] = odd5!(2);
                    c[3] = odd5!(3);
                    c[4] = odd5!(4);
                }
                6 => {
                    macro_rules! gen6 {
                        ($rho:expr) => {{
                            let z = _mm256_setzero_si256();
                            let a = blend_gen_step!(z, r, 6, $rho, 0);
                            let a = blend_gen_step!(a, r, 6, $rho, 1);
                            let a = blend_gen_step!(a, r, 6, $rho, 2);
                            let a = blend_gen_step!(a, r, 6, $rho, 3);
                            let a = blend_gen_step!(a, r, 6, $rho, 4);
                            blend_gen_step!(a, r, 6, $rho, 5)
                        }};
                    }
                    c[0] = gen6!(0);
                    c[1] = gen6!(1);
                    c[2] = gen6!(2);
                    c[3] = gen6!(3);
                    c[4] = gen6!(4);
                    c[5] = gen6!(5);
                }
                7 => {
                    macro_rules! odd7 {
                        ($rho:expr) => {{
                            let a = blend_odd_step!(r[0], r, 7, $rho, 1);
                            let a = blend_odd_step!(a, r, 7, $rho, 2);
                            let a = blend_odd_step!(a, r, 7, $rho, 3);
                            let a = blend_odd_step!(a, r, 7, $rho, 4);
                            let a = blend_odd_step!(a, r, 7, $rho, 5);
                            blend_odd_step!(a, r, 7, $rho, 6)
                        }};
                    }
                    c[0] = odd7!(0);
                    c[1] = odd7!(1);
                    c[2] = odd7!(2);
                    c[3] = odd7!(3);
                    c[4] = odd7!(4);
                    c[5] = odd7!(5);
                    c[6] = odd7!(6);
                }
                8 => {
                    let a = avx2_t4(r[0], r[1], r[2], r[3]);
                    let b = avx2_t4(r[4], r[5], r[6], r[7]);
                    for q in 0..4 {
                        c[q] = _mm256_permute2x128_si256::<0x20>(a[q], b[q]);
                        c[q + 4] = _mm256_permute2x128_si256::<0x31>(a[q], b[q]);
                    }
                }
                _ => {}
            }
            c
        }
    }

    #[inline(always)]
    unsafe fn avx2_gather<const K: usize>(
        c: &[__m256i; K],
        tab: &Avx2Tab,
        r: usize,
        h: usize,
        wd: usize,
    ) -> __m256i {
        unsafe {
            let cls = tab.cls[r][h][wd];
            if tab.ident[r][h][wd] {
                c[cls]
            } else {
                _mm256_permutevar8x32_epi32(
                    c[cls],
                    _mm256_loadu_si256(tab.idx[r][h][wd].as_ptr() as *const __m256i),
                )
            }
        }
    }

    #[inline(always)]
    unsafe fn avx2_extract_states<const K: usize>(
        c: &[__m256i; K],
        tab: &Avx2Tab,
        r: usize,
        h: usize,
        low16: __m256i,
    ) -> __m256i {
        unsafe {
            let sh = tab.sh[r][h];
            let b = avx2_gather::<K>(c, tab, r, h, 1);
            if tab.one[r][h] {
                if sh == 16 {
                    _mm256_srli_epi32::<16>(b)
                } else {
                    _mm256_and_si256(_mm256_srlv_epi32(b, _mm256_set1_epi32(sh)), low16)
                }
            } else {
                let a = avx2_gather::<K>(c, tab, r, h, 0);
                let lo = _mm256_srlv_epi32(b, _mm256_set1_epi32(sh));
                let hi = _mm256_sllv_epi32(a, _mm256_set1_epi32(tab.sl[r][h]));
                _mm256_and_si256(_mm256_or_si256(lo, hi), low16)
            }
        }
    }

    macro_rules! define_band_even_fn {
        ($fn_name:ident, [$($feat:literal),+], $sum_expr:expr) => {
            #[target_feature($(enable = $feat),+)]
            unsafe fn $fn_name<const K: usize, const N: usize>(
                trellis: *const u8,
                k_dim: usize,
                n_dim: usize,
                xh: *const f32,
                c0: usize,
                acc_out: &mut [[f32; 128]],
            ) {
                unsafe {
                    let tab = avx2_tab(K);
                    let w_bytes = 32 * K;
                    let ld = n_dim / 16;
                    let row_bytes = ld * w_bytes;
                    let ks_end = k_dim / 16;
                    let tc0 = c0 / 16;
                    let mult = _mm256_set1_epi32(EXL3_MUL1_MULT as i32);
                    let ones8 = _mm256_set1_epi8(1);
                    let ones16 = _mm256_set1_epi16(1);
                    let low16 = _mm256_set1_epi32(0xffff);
                    let _ = ones16;

                    let mut acc = [[[_mm256_setzero_ps(); N]; 2]; 8];
                    let mut row = trellis.add(tc0 * w_bytes);
                    for ks in 0..ks_end {
                        if ks + 4 < ks_end {
                            let pf = row.add(4 * row_bytes);
                            let mut off = 0usize;
                            while off < 8 * w_bytes {
                                _mm_prefetch(pf.add(off) as *const i8, _MM_HINT_T0);
                                off += 64;
                            }
                        }
                        let mut xs = [[0.0f32; 16]; N];
                        for (i, x_row) in xs.iter_mut().enumerate() {
                            std::ptr::copy_nonoverlapping(
                                xh.add(i * k_dim + ks * 16),
                                x_row.as_mut_ptr(),
                                16,
                            );
                        }
                        for (t, acc_t) in acc.iter_mut().enumerate() {
                            let cls = avx2_classes::<K>(row.add(t * w_bytes));
                            if N <= 3 {
                                let mut lo = acc_t[0];
                                let mut hi = acc_t[1];
                                #[allow(clippy::needless_range_loop)]
                    for r in 0..16usize {
                                    let st0 = avx2_extract_states::<K>(&cls, tab, r, 0, low16);
                                    let f0 = $sum_expr(st0, mult, ones8, ones16);
                                    let st1 = avx2_extract_states::<K>(&cls, tab, r, 1, low16);
                                    let f1 = $sum_expr(st1, mult, ones8, ones16);
                                    for i in 0..N {
                                        let xv = _mm256_set1_ps(xs[i][r]);
                                        lo[i] = _mm256_fmadd_ps(f0, xv, lo[i]);
                                        hi[i] = _mm256_fmadd_ps(f1, xv, hi[i]);
                                    }
                                }
                                acc_t[0] = lo;
                                acc_t[1] = hi;
                            } else {
                                let mut a = acc_t[0];
                                #[allow(clippy::needless_range_loop)]
                    for r in 0..16usize {
                                    let st0 = avx2_extract_states::<K>(&cls, tab, r, 0, low16);
                                    let f0 = $sum_expr(st0, mult, ones8, ones16);
                                    for i in 0..N {
                                        a[i] = _mm256_fmadd_ps(f0, _mm256_set1_ps(xs[i][r]), a[i]);
                                    }
                                }
                                acc_t[0] = a;
                                a = acc_t[1];
                                #[allow(clippy::needless_range_loop)]
                    for r in 0..16usize {
                                    let st1 = avx2_extract_states::<K>(&cls, tab, r, 1, low16);
                                    let f1 = $sum_expr(st1, mult, ones8, ones16);
                                    for i in 0..N {
                                        a[i] = _mm256_fmadd_ps(f1, _mm256_set1_ps(xs[i][r]), a[i]);
                                    }
                                }
                                acc_t[1] = a;
                            }
                        }
                        row = row.add(row_bytes);
                    }
                    for (i, dst) in acc_out.iter_mut().take(N).enumerate() {
                        for (t, acc_t) in acc.iter().enumerate() {
                            _mm256_storeu_ps(dst.as_mut_ptr().add(t * 16), acc_t[0][i]);
                            _mm256_storeu_ps(dst.as_mut_ptr().add(t * 16 + 8), acc_t[1][i]);
                        }
                    }
                }
            }
        };
    }

    define_band_even_fn!(
        band_avx2_even_n,
        ["avx2", "fma", "f16c"],
        |st: __m256i, mult: __m256i, ones8: __m256i, ones16: __m256i| {
            _mm256_cvtepi32_ps(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_mullo_epi32(st, mult), ones8),
                ones16,
            ))
        }
    );

    define_band_even_fn!(
        band_vnni_even_n,
        ["avx2", "fma", "f16c", "avxvnni"],
        |st: __m256i, mult: __m256i, ones8: __m256i, _ones16: __m256i| {
            _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(
                _mm256_setzero_si256(),
                _mm256_mullo_epi32(st, mult),
                ones8,
            ))
        }
    );

    #[inline(always)]
    unsafe fn half_pick<const NR: usize>(
        p: &[__m256i; NR],
        ix: __m256i,
        msk: &[[i32; 8]; 8],
    ) -> __m256i {
        unsafe {
            let mut v = _mm256_permutevar8x32_epi32(p[0], ix);
            for j in 1..NR {
                let pj = _mm256_permutevar8x32_epi32(p[j], ix);
                let mj = _mm256_loadu_ps(msk[j].as_ptr() as *const f32);
                v = _mm256_castps_si256(_mm256_blendv_ps(
                    _mm256_castsi256_ps(v),
                    _mm256_castsi256_ps(pj),
                    mj,
                ));
            }
            v
        }
    }

    macro_rules! define_band_half_fn {
        ($fn_name:ident, [$($feat:literal),+], $sum_expr:expr) => {
            #[target_feature($(enable = $feat),+)]
            unsafe fn $fn_name<const K2: usize, const NR: usize, const N: usize>(
                trellis: *const u8,
                k_dim: usize,
                n_dim: usize,
                xh: *const f32,
                c0: usize,
                acc_out: &mut [[f32; 128]],
            ) {
                unsafe {
                    let tab = half_tab(K2);
                    let w_bytes = 16 * K2;
                    let ld = n_dim / 16;
                    let row_bytes = ld * w_bytes;
                    let ks_end = k_dim / 16;
                    let tc0 = c0 / 16;
                    let mult = _mm256_set1_epi32(EXL3_MUL1_MULT as i32);
                    let ones8 = _mm256_set1_epi8(1);
                    let ones16 = _mm256_set1_epi16(1);
                    let low16 = _mm256_set1_epi32(0xffff);
                    let _ = ones16;

                    let mut acc = [[[_mm256_setzero_ps(); N]; 2]; 8];
                    let mut row = trellis.add(tc0 * w_bytes);
                    for ks in 0..ks_end {
                        if ks + 4 < ks_end {
                            let pf = row.add(4 * row_bytes);
                            let mut off = 0usize;
                            while off < 8 * w_bytes {
                                _mm_prefetch(pf.add(off) as *const i8, _MM_HINT_T0);
                                off += 64;
                            }
                        }
                        let mut xs = [[0.0f32; 16]; N];
                        for (i, x_row) in xs.iter_mut().enumerate() {
                            std::ptr::copy_nonoverlapping(
                                xh.add(i * k_dim + ks * 16),
                                x_row.as_mut_ptr(),
                                16,
                            );
                        }
                        for (t, acc_t) in acc.iter_mut().enumerate() {
                            let w = row.add(t * w_bytes);
                            let mut p = [_mm256_setzero_si256(); NR];
                            for j in 0..(NR - 1) {
                                p[j] = _mm256_loadu_si256(w.add(j * 32) as *const __m256i);
                            }
                            p[NR - 1] = _mm256_castsi128_si256(_mm_loadu_si128(
                                w.add((NR - 1) * 32) as *const __m128i,
                            ));
                            let mut a0 = acc_t[0];
                            let mut a1 = acc_t[1];
                            #[allow(clippy::needless_range_loop)]
                    for r in 0..16usize {
                                let wa0 = half_pick::<NR>(
                                    &p,
                                    _mm256_loadu_si256(tab.i0[r][0].as_ptr() as *const __m256i),
                                    &tab.m0[r][0],
                                );
                                let wb0 = half_pick::<NR>(
                                    &p,
                                    _mm256_loadu_si256(tab.i1[r][0].as_ptr() as *const __m256i),
                                    &tab.m1[r][0],
                                );
                                let st0 = _mm256_and_si256(
                                    _mm256_or_si256(
                                        _mm256_srlv_epi32(
                                            wb0,
                                            _mm256_loadu_si256(
                                                tab.sr[r][0].as_ptr() as *const __m256i
                                            ),
                                        ),
                                        _mm256_sllv_epi32(
                                            wa0,
                                            _mm256_loadu_si256(
                                                tab.sl[r][0].as_ptr() as *const __m256i
                                            ),
                                        ),
                                    ),
                                    low16,
                                );
                                let f0 = $sum_expr(st0, mult, ones8, ones16);

                                let wa1 = half_pick::<NR>(
                                    &p,
                                    _mm256_loadu_si256(tab.i0[r][1].as_ptr() as *const __m256i),
                                    &tab.m0[r][1],
                                );
                                let wb1 = half_pick::<NR>(
                                    &p,
                                    _mm256_loadu_si256(tab.i1[r][1].as_ptr() as *const __m256i),
                                    &tab.m1[r][1],
                                );
                                let st1 = _mm256_and_si256(
                                    _mm256_or_si256(
                                        _mm256_srlv_epi32(
                                            wb1,
                                            _mm256_loadu_si256(
                                                tab.sr[r][1].as_ptr() as *const __m256i
                                            ),
                                        ),
                                        _mm256_sllv_epi32(
                                            wa1,
                                            _mm256_loadu_si256(
                                                tab.sl[r][1].as_ptr() as *const __m256i
                                            ),
                                        ),
                                    ),
                                    low16,
                                );
                                let f1 = $sum_expr(st1, mult, ones8, ones16);

                                for i in 0..N {
                                    let xv = _mm256_set1_ps(xs[i][r]);
                                    a0[i] = _mm256_fmadd_ps(f0, xv, a0[i]);
                                    a1[i] = _mm256_fmadd_ps(f1, xv, a1[i]);
                                }
                            }
                            acc_t[0] = a0;
                            acc_t[1] = a1;
                        }
                        row = row.add(row_bytes);
                    }
                    for (i, dst) in acc_out.iter_mut().take(N).enumerate() {
                        for (t, acc_t) in acc.iter().enumerate() {
                            _mm256_storeu_ps(dst.as_mut_ptr().add(t * 16), acc_t[0][i]);
                            _mm256_storeu_ps(dst.as_mut_ptr().add(t * 16 + 8), acc_t[1][i]);
                        }
                    }
                }
            }
        };
    }

    define_band_half_fn!(
        band_avx2_half_n,
        ["avx2", "fma", "f16c"],
        |st: __m256i, mult: __m256i, ones8: __m256i, ones16: __m256i| {
            _mm256_cvtepi32_ps(_mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_mullo_epi32(st, mult), ones8),
                ones16,
            ))
        }
    );

    define_band_half_fn!(
        band_vnni_half_n,
        ["avx2", "fma", "f16c", "avxvnni"],
        |st: __m256i, mult: __m256i, ones8: __m256i, _ones16: __m256i| {
            _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(
                _mm256_setzero_si256(),
                _mm256_mullo_epi32(st, mult),
                ones8,
            ))
        }
    );

    #[target_feature(
        enable = "avx512f",
        enable = "avx512bw",
        enable = "fma",
        enable = "f16c"
    )]
    pub(super) unsafe fn had128_avx512(v: *mut f32) {
        unsafe {
            let mut r = [_mm512_setzero_ps(); 8];
            for (i, reg) in r.iter_mut().enumerate() {
                *reg = _mm512_loadu_ps(v.add(16 * i));
            }
            for reg in r.iter_mut() {
                let t = _mm512_permute_ps::<0b1011_0001>(*reg);
                *reg = _mm512_mask_sub_ps(_mm512_add_ps(*reg, t), 0xAAAAu16, t, *reg);
                let t = _mm512_permute_ps::<0b0100_1110>(*reg);
                *reg = _mm512_mask_sub_ps(_mm512_add_ps(*reg, t), 0xCCCCu16, t, *reg);
                let t = _mm512_shuffle_f32x4::<0b1011_0001>(*reg, *reg);
                *reg = _mm512_mask_sub_ps(_mm512_add_ps(*reg, t), 0xF0F0u16, t, *reg);
                let t = _mm512_shuffle_f32x4::<0b0100_1110>(*reg, *reg);
                *reg = _mm512_mask_sub_ps(_mm512_add_ps(*reg, t), 0xFF00u16, t, *reg);
            }
            let mut h = 1usize;
            while h < 8 {
                let mut i = 0usize;
                while i < 8 {
                    for j in i..(i + h) {
                        let a = r[j];
                        let b = r[j + h];
                        r[j] = _mm512_add_ps(a, b);
                        r[j + h] = _mm512_sub_ps(a, b);
                    }
                    i += 2 * h;
                }
                h <<= 1;
            }
            let s = _mm512_set1_ps(EXL3_HAD128_SCALE);
            for (i, &reg) in r.iter().enumerate() {
                _mm512_storeu_ps(v.add(16 * i), _mm512_mul_ps(reg, s));
            }
        }
    }

    #[target_feature(
        enable = "avx512f",
        enable = "avx512bw",
        enable = "fma",
        enable = "f16c"
    )]
    pub(super) unsafe fn prepare_block_avx512(
        suh_bytes: *const u8,
        x: *const f32,
        xh: *mut f32,
    ) -> f64 {
        unsafe {
            for i in (0..128usize).step_by(16) {
                let sc =
                    _mm512_cvtph_ps(_mm256_loadu_si256(suh_bytes.add(i * 2) as *const __m256i));
                _mm512_storeu_ps(xh.add(i), _mm512_mul_ps(_mm512_loadu_ps(x.add(i)), sc));
            }
            had128_avx512(xh);
            let mut s0 = _mm512_setzero_pd();
            let mut s1 = _mm512_setzero_pd();
            for i in (0..128usize).step_by(16) {
                s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm256_loadu_ps(xh.add(i))));
                s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm256_loadu_ps(xh.add(i + 8))));
            }
            _mm512_reduce_add_pd(_mm512_add_pd(s0, s1))
        }
    }

    #[target_feature(
        enable = "avx512f",
        enable = "avx512bw",
        enable = "fma",
        enable = "f16c"
    )]
    pub(super) unsafe fn band_out_avx512(
        acc: *const f32,
        ki: f32,
        kz: f32,
        svh_bytes: *const u8,
        y: *mut f32,
        scale: f32,
    ) {
        unsafe {
            let vk = _mm512_set1_ps(ki);
            let vz = _mm512_set1_ps(kz);
            for i in (0..128usize).step_by(16) {
                _mm512_storeu_ps(
                    y.add(i),
                    _mm512_fmadd_ps(_mm512_loadu_ps(acc.add(i)), vk, vz),
                );
            }
            had128_avx512(y);
            if scale == 1.0 {
                for i in (0..128usize).step_by(16) {
                    let sc =
                        _mm512_cvtph_ps(_mm256_loadu_si256(svh_bytes.add(i * 2) as *const __m256i));
                    _mm512_storeu_ps(y.add(i), _mm512_mul_ps(_mm512_loadu_ps(y.add(i)), sc));
                }
            } else {
                let vs = _mm512_set1_ps(scale);
                for i in (0..128usize).step_by(16) {
                    let sc =
                        _mm512_cvtph_ps(_mm256_loadu_si256(svh_bytes.add(i * 2) as *const __m256i));
                    let v = _mm512_mul_ps(_mm512_loadu_ps(y.add(i)), sc);
                    _mm512_storeu_ps(y.add(i), _mm512_mul_ps(v, vs));
                }
            }
        }
    }

    const fn ld_mask16(n: isize) -> u16 {
        if n >= 16 {
            0xffffu16
        } else if n <= 0 {
            0u16
        } else {
            ((1u32 << n) - 1) as u16
        }
    }

    #[target_feature(
        enable = "avx512f",
        enable = "avx512bw",
        enable = "fma",
        enable = "f16c"
    )]
    unsafe fn band_avx512_n<const N: usize>(
        trellis: *const u8,
        k_dim: usize,
        n_dim: usize,
        k2: usize,
        xh: *const f32,
        c0: usize,
        acc_out: &mut [[f32; 128]],
    ) {
        unsafe {
            let tab = gen_tab(k2);
            let w_words = 4 * k2;
            let w_bytes = 4 * w_words;
            let ld = n_dim / 16;
            let row_bytes = ld * w_bytes;
            let ks_end = k_dim / 16;
            let tc0 = c0 / 16;
            let m0 = ld_mask16(w_words as isize);
            let m1 = ld_mask16(w_words as isize - 16);
            let m2 = ld_mask16(w_words as isize - 32);
            let m3 = ld_mask16(w_words as isize - 48);
            let mult = _mm512_set1_epi32(EXL3_MUL1_MULT as i32);
            let ones8 = _mm512_set1_epi8(1);
            let ones16 = _mm512_set1_epi16(1);
            let low16 = _mm512_set1_epi32(0xffff);

            let mut acc = [[_mm512_setzero_ps(); N]; 8];
            let mut row = trellis.add(tc0 * w_bytes);
            for ks in 0..ks_end {
                if ks + 4 < ks_end {
                    let pf = row.add(4 * row_bytes);
                    let mut off = 0usize;
                    while off < 8 * w_bytes {
                        _mm_prefetch(pf.add(off) as *const i8, _MM_HINT_T0);
                        off += 64;
                    }
                }
                let mut xs = [[0.0f32; 16]; N];
                for (i, x_row) in xs.iter_mut().enumerate() {
                    std::ptr::copy_nonoverlapping(
                        xh.add(i * k_dim + ks * 16),
                        x_row.as_mut_ptr(),
                        16,
                    );
                }
                for (t, acc_t) in acc.iter_mut().enumerate() {
                    let w = row.add(t * w_bytes);
                    let p0 = _mm512_maskz_loadu_epi32(m0, w as *const i32);
                    let p1 = if m1 != 0 {
                        _mm512_maskz_loadu_epi32(m1, w.add(64) as *const i32)
                    } else {
                        _mm512_setzero_si512()
                    };
                    let p2 = if m2 != 0 {
                        _mm512_maskz_loadu_epi32(m2, w.add(128) as *const i32)
                    } else {
                        _mm512_setzero_si512()
                    };
                    let p3 = if m3 != 0 {
                        _mm512_maskz_loadu_epi32(m3, w.add(192) as *const i32)
                    } else {
                        _mm512_setzero_si512()
                    };
                    let mut a = *acc_t;
                    #[allow(clippy::needless_range_loop)]
                    for r in 0..16usize {
                        let ix0 = _mm512_loadu_si512(tab.i0[r].as_ptr() as *const __m512i);
                        let mut wa = _mm512_permutex2var_epi32(p0, ix0, p1);
                        if w_words > 32 && tab.hi0[r] != 0 {
                            wa = _mm512_mask_blend_epi32(
                                tab.hi0[r],
                                wa,
                                _mm512_permutex2var_epi32(p2, ix0, p3),
                            );
                        }
                        let ix1 = _mm512_loadu_si512(tab.i1[r].as_ptr() as *const __m512i);
                        let mut wb = _mm512_permutex2var_epi32(p0, ix1, p1);
                        if w_words > 32 && tab.hi1[r] != 0 {
                            wb = _mm512_mask_blend_epi32(
                                tab.hi1[r],
                                wb,
                                _mm512_permutex2var_epi32(p2, ix1, p3),
                            );
                        }
                        let st = _mm512_and_si512(
                            _mm512_or_si512(
                                _mm512_srlv_epi32(
                                    wb,
                                    _mm512_loadu_si512(tab.sr[r].as_ptr() as *const __m512i),
                                ),
                                _mm512_sllv_epi32(
                                    wa,
                                    _mm512_loadu_si512(tab.sl[r].as_ptr() as *const __m512i),
                                ),
                            ),
                            low16,
                        );
                        let bs = _mm512_madd_epi16(
                            _mm512_maddubs_epi16(_mm512_mullo_epi32(st, mult), ones8),
                            ones16,
                        );
                        let f = _mm512_cvtepi32_ps(bs);
                        for i in 0..N {
                            a[i] = _mm512_fmadd_ps(f, _mm512_set1_ps(xs[i][r]), a[i]);
                        }
                    }
                    *acc_t = a;
                }
                row = row.add(row_bytes);
            }
            for (i, dst) in acc_out.iter_mut().take(N).enumerate() {
                for (t, acc_t) in acc.iter().enumerate() {
                    _mm512_storeu_ps(dst.as_mut_ptr().add(t * 16), acc_t[i]);
                }
            }
        }
    }

    macro_rules! dispatch_n {
        ($n:expr, $call:ident, $($ty:expr),*; $($arg:expr),*) => {
            match $n {
                1 => $call::<$($ty,)* 1>($($arg),*),
                2 => $call::<$($ty,)* 2>($($arg),*),
                3 => $call::<$($ty,)* 3>($($arg),*),
                4 => $call::<$($ty,)* 4>($($arg),*),
                5 => $call::<$($ty,)* 5>($($arg),*),
                6 => $call::<$($ty,)* 6>($($arg),*),
                7 => $call::<$($ty,)* 7>($($arg),*),
                _ => $call::<$($ty,)* 8>($($arg),*),
            }
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn dispatch_band_x86(
        tier: Exl3SimdTier,
        trellis: &[u8],
        k_dim: usize,
        n_dim: usize,
        k2: usize,
        xh: &[f32],
        n_tokens: usize,
        c0: usize,
        acc_out: &mut [[f32; 128]],
    ) {
        unsafe {
            match tier {
                Exl3SimdTier::Avx512 => {
                    dispatch_n!(
                        n_tokens,
                        band_avx512_n,
                        ;
                        trellis.as_ptr(),
                        k_dim,
                        n_dim,
                        k2,
                        xh.as_ptr(),
                        c0,
                        acc_out
                    );
                }
                Exl3SimdTier::AvxVnni => {
                    if (k2 & 1) == 0 {
                        match k2 / 2 {
                            1 => {
                                dispatch_n!(n_tokens, band_vnni_even_n, 1; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            2 => {
                                dispatch_n!(n_tokens, band_vnni_even_n, 2; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            3 => {
                                dispatch_n!(n_tokens, band_vnni_even_n, 3; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            4 => {
                                dispatch_n!(n_tokens, band_vnni_even_n, 4; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            5 => {
                                dispatch_n!(n_tokens, band_vnni_even_n, 5; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            6 => {
                                dispatch_n!(n_tokens, band_vnni_even_n, 6; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            7 => {
                                dispatch_n!(n_tokens, band_vnni_even_n, 7; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            8 => {
                                dispatch_n!(n_tokens, band_vnni_even_n, 8; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            _ => {
                                band_scalar_n(trellis, k_dim, n_dim, k2, xh, n_tokens, c0, acc_out)
                            }
                        }
                    } else {
                        match k2 {
                            3 => {
                                dispatch_n!(n_tokens, band_vnni_half_n, 3, 2; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            5 => {
                                dispatch_n!(n_tokens, band_vnni_half_n, 5, 3; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            7 => {
                                dispatch_n!(n_tokens, band_vnni_half_n, 7, 4; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            9 => {
                                dispatch_n!(n_tokens, band_vnni_half_n, 9, 5; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            11 => {
                                dispatch_n!(n_tokens, band_vnni_half_n, 11, 6; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            13 => {
                                dispatch_n!(n_tokens, band_vnni_half_n, 13, 7; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            15 => {
                                dispatch_n!(n_tokens, band_vnni_half_n, 15, 8; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            _ => {
                                band_scalar_n(trellis, k_dim, n_dim, k2, xh, n_tokens, c0, acc_out)
                            }
                        }
                    }
                }
                Exl3SimdTier::Avx2 => {
                    if (k2 & 1) == 0 {
                        match k2 / 2 {
                            1 => {
                                dispatch_n!(n_tokens, band_avx2_even_n, 1; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            2 => {
                                dispatch_n!(n_tokens, band_avx2_even_n, 2; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            3 => {
                                dispatch_n!(n_tokens, band_avx2_even_n, 3; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            4 => {
                                dispatch_n!(n_tokens, band_avx2_even_n, 4; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            5 => {
                                dispatch_n!(n_tokens, band_avx2_even_n, 5; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            6 => {
                                dispatch_n!(n_tokens, band_avx2_even_n, 6; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            7 => {
                                dispatch_n!(n_tokens, band_avx2_even_n, 7; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            8 => {
                                dispatch_n!(n_tokens, band_avx2_even_n, 8; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            _ => {
                                band_scalar_n(trellis, k_dim, n_dim, k2, xh, n_tokens, c0, acc_out)
                            }
                        }
                    } else {
                        match k2 {
                            3 => {
                                dispatch_n!(n_tokens, band_avx2_half_n, 3, 2; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            5 => {
                                dispatch_n!(n_tokens, band_avx2_half_n, 5, 3; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            7 => {
                                dispatch_n!(n_tokens, band_avx2_half_n, 7, 4; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            9 => {
                                dispatch_n!(n_tokens, band_avx2_half_n, 9, 5; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            11 => {
                                dispatch_n!(n_tokens, band_avx2_half_n, 11, 6; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            13 => {
                                dispatch_n!(n_tokens, band_avx2_half_n, 13, 7; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            15 => {
                                dispatch_n!(n_tokens, band_avx2_half_n, 15, 8; trellis.as_ptr(), k_dim, n_dim, xh.as_ptr(), c0, acc_out)
                            }
                            _ => {
                                band_scalar_n(trellis, k_dim, n_dim, k2, xh, n_tokens, c0, acc_out)
                            }
                        }
                    }
                }
                Exl3SimdTier::Scalar => {
                    band_scalar_n(trellis, k_dim, n_dim, k2, xh, n_tokens, c0, acc_out);
                }
            }
        }
    }
}

pub fn exl3_prepare_input_with_tier(
    tier: Exl3SimdTier,
    suh_bytes: &[u8],
    x: &[f32],
    k_dim: usize,
    n_tokens: usize,
    xh_out: &mut [f32],
    xsums_out: &mut [f32],
) -> Result<(), CpuError> {
    if k_dim == 0 || !k_dim.is_multiple_of(128) {
        return Err(CpuError::InvalidDimensions(format!(
            "EXL3 prepare k_dim {k_dim} must be a non-zero multiple of 128"
        )));
    }
    let need_suh = k_dim
        .checked_mul(2)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 suh size overflow".into()))?;
    let need_x = n_tokens
        .checked_mul(k_dim)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 x size overflow".into()))?;
    if suh_bytes.len() < need_suh
        || x.len() < need_x
        || xh_out.len() < need_x
        || xsums_out.len() < n_tokens
    {
        return Err(CpuError::InvalidDimensions(
            "EXL3 prepare slice length too short".into(),
        ));
    }
    let effective = if exl3_tier_supported(tier) {
        tier
    } else {
        Exl3SimdTier::Scalar
    };
    for tok in 0..n_tokens {
        let mut total = 0.0f64;
        let x_tok = &x[tok * k_dim..(tok + 1) * k_dim];
        let xh_tok = &mut xh_out[tok * k_dim..(tok + 1) * k_dim];
        for b in (0..k_dim).step_by(128) {
            total += match effective {
                #[cfg(target_arch = "x86_64")]
                Exl3SimdTier::Avx512 => unsafe {
                    x86::prepare_block_avx512(
                        suh_bytes.as_ptr().add(b * 2),
                        x_tok.as_ptr().add(b),
                        xh_tok.as_mut_ptr().add(b),
                    )
                },
                #[cfg(target_arch = "x86_64")]
                Exl3SimdTier::Avx2 | Exl3SimdTier::AvxVnni => unsafe {
                    x86::prepare_block_avx2(
                        suh_bytes.as_ptr().add(b * 2),
                        x_tok.as_ptr().add(b),
                        xh_tok.as_mut_ptr().add(b),
                    )
                },
                _ => prepare_block_scalar(
                    &suh_bytes[b * 2..(b + 128) * 2],
                    &x_tok[b..b + 128],
                    &mut xh_tok[b..b + 128],
                ),
            };
        }
        xsums_out[tok] = total as f32;
    }
    Ok(())
}

pub fn exl3_prepare_input_cpu(
    suh_bytes: &[u8],
    x: &[f32],
    k_dim: usize,
    n_tokens: usize,
    xh_out: &mut [f32],
    xsums_out: &mut [f32],
) -> Result<(), CpuError> {
    exl3_prepare_input_with_tier(
        exl3_cpu_tier(),
        suh_bytes,
        x,
        k_dim,
        n_tokens,
        xh_out,
        xsums_out,
    )
}

fn dispatch_band_out(
    tier: Exl3SimdTier,
    acc: &[f32; 128],
    ki: f32,
    kz: f32,
    svh_bytes: &[u8],
    y: &mut [f32],
    scale: f32,
) {
    match tier {
        #[cfg(target_arch = "x86_64")]
        Exl3SimdTier::Avx512 => unsafe {
            x86::band_out_avx512(
                acc.as_ptr(),
                ki,
                kz,
                svh_bytes.as_ptr(),
                y.as_mut_ptr(),
                scale,
            );
        },
        #[cfg(target_arch = "x86_64")]
        Exl3SimdTier::Avx2 | Exl3SimdTier::AvxVnni => unsafe {
            x86::band_out_avx2(
                acc.as_ptr(),
                ki,
                kz,
                svh_bytes.as_ptr(),
                y.as_mut_ptr(),
                scale,
            );
        },
        _ => band_out_scalar(acc, ki, kz, svh_bytes, y, scale),
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_band_acc_chunk(
    tier: Exl3SimdTier,
    trellis: &[u8],
    k_dim: usize,
    n_dim: usize,
    k2: usize,
    xh_chunk: &[f32],
    chunk_n: usize,
    c0: usize,
    acc_out: &mut [[f32; 128]],
) {
    match tier {
        #[cfg(target_arch = "x86_64")]
        Exl3SimdTier::Avx512 | Exl3SimdTier::AvxVnni | Exl3SimdTier::Avx2 => unsafe {
            x86::dispatch_band_x86(
                tier, trellis, k_dim, n_dim, k2, xh_chunk, chunk_n, c0, acc_out,
            );
        },
        _ => band_scalar_n(trellis, k_dim, n_dim, k2, xh_chunk, chunk_n, c0, acc_out),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_mul1_gemv_bands_with_tier(
    tier: Exl3SimdTier,
    blob: &[u8],
    mat: &Exl3MatLayoutDesc,
    xh: &[f32],
    xsums: &[f32],
    n_tokens: usize,
    col_start: usize,
    col_end: usize,
    out: &mut [f32],
    out_stride: usize,
    scale: f32,
) -> Result<(), CpuError> {
    mat.validate()?;
    if col_start > col_end
        || col_end > mat.n_dim
        || !col_start.is_multiple_of(128)
        || !col_end.is_multiple_of(128)
    {
        return Err(CpuError::InvalidDimensions(format!(
            "EXL3 band range [{col_start}, {col_end}) must be 128-aligned within n_dim={}",
            mat.n_dim
        )));
    }
    if out_stride < col_end {
        return Err(CpuError::InvalidDimensions(format!(
            "EXL3 out_stride {out_stride} smaller than col_end {col_end}"
        )));
    }
    if n_tokens == 0 || col_start == col_end {
        return Ok(());
    }
    let tr_end = mat
        .trellis_offset
        .checked_add(mat.trellis_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 trellis end overflow".into()))?;
    let svh_end = mat
        .svh_offset
        .checked_add(mat.svh_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 svh end overflow".into()))?;
    if blob.len() < tr_end || blob.len() < svh_end {
        return Err(CpuError::InvalidDimensions(format!(
            "EXL3 blob len {} too short for matrix layout",
            blob.len()
        )));
    }
    let need_xh = n_tokens
        .checked_mul(mat.k_dim)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 xh len overflow".into()))?;
    let need_out = n_tokens
        .checked_mul(out_stride)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 out len overflow".into()))?;
    if xh.len() < need_xh || xsums.len() < n_tokens || out.len() < need_out {
        return Err(CpuError::InvalidDimensions(
            "EXL3 band buffers too short".into(),
        ));
    }

    let effective = if exl3_tier_supported(tier) {
        tier
    } else {
        Exl3SimdTier::Scalar
    };
    unsafe {
        exl3_mul1_gemv_bands_ptr(
            effective,
            blob,
            mat,
            xh,
            xsums,
            n_tokens,
            col_start,
            col_end,
            out.as_mut_ptr(),
            out_stride,
            scale,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn exl3_mul1_gemv_bands_ptr(
    tier: Exl3SimdTier,
    blob: &[u8],
    mat: &Exl3MatLayoutDesc,
    xh: &[f32],
    xsums: &[f32],
    n_tokens: usize,
    col_start: usize,
    col_end: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    scale: f32,
) {
    if n_tokens == 0 || col_start >= col_end {
        return;
    }
    let trellis = &blob[mat.trellis_offset..mat.trellis_offset + mat.trellis_bytes];
    let svh = &blob[mat.svh_offset..mat.svh_offset + mat.svh_bytes];
    let ki = exl3_k_inv();
    let kz_base = exl3_k_zero();
    let mut acc_buf = [[0.0f32; 128]; EXL3_MAX_BATCH_N];
    let mut y_band = [0.0f32; 128];

    for t0 in (0..n_tokens).step_by(EXL3_MAX_BATCH_N) {
        let chunk_n = (n_tokens - t0).min(EXL3_MAX_BATCH_N);
        let xh_chunk = &xh[t0 * mat.k_dim..(t0 + chunk_n) * mat.k_dim];
        for c0 in (col_start..col_end).step_by(128) {
            dispatch_band_acc_chunk(
                tier,
                trellis,
                mat.k_dim,
                mat.n_dim,
                mat.k2 as usize,
                xh_chunk,
                chunk_n,
                c0,
                &mut acc_buf[..chunk_n],
            );
            let svh_band = &svh[c0 * 2..(c0 + 128) * 2];
            for (i, acc_i) in acc_buf.iter().enumerate().take(chunk_n) {
                let tok = t0 + i;
                let kz = kz_base * xsums[tok];
                dispatch_band_out(tier, acc_i, ki, kz, svh_band, &mut y_band, scale);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        y_band.as_ptr(),
                        out_ptr.add(tok * out_stride + c0),
                        128,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_mul1_gemv_bands_cpu(
    blob: &[u8],
    mat: &Exl3MatLayoutDesc,
    xh: &[f32],
    xsums: &[f32],
    n_tokens: usize,
    col_start: usize,
    col_end: usize,
    out: &mut [f32],
    out_stride: usize,
    scale: f32,
) -> Result<(), CpuError> {
    exl3_mul1_gemv_bands_with_tier(
        exl3_cpu_tier(),
        blob,
        mat,
        xh,
        xsums,
        n_tokens,
        col_start,
        col_end,
        out,
        out_stride,
        scale,
    )
}

pub fn exl3_mul1_gemv_cpu_with_tier(
    tier: Exl3SimdTier,
    blob: &[u8],
    mat: &Exl3MatLayoutDesc,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
) -> Result<(), CpuError> {
    mat.validate()?;
    if n_tokens == 0 {
        return Ok(());
    }
    let suh_end = mat
        .suh_offset
        .checked_add(mat.suh_bytes)
        .ok_or_else(|| CpuError::InvalidDimensions("EXL3 suh end overflow".into()))?;
    if blob.len() < suh_end {
        return Err(CpuError::InvalidDimensions(
            "EXL3 blob too short for suh".into(),
        ));
    }
    let mut xh = vec![0.0f32; n_tokens * mat.k_dim];
    let mut xsums = vec![0.0f32; n_tokens];
    exl3_prepare_input_with_tier(
        tier,
        &blob[mat.suh_offset..suh_end],
        x,
        mat.k_dim,
        n_tokens,
        &mut xh,
        &mut xsums,
    )?;
    exl3_mul1_gemv_bands_with_tier(
        tier, blob, mat, &xh, &xsums, n_tokens, 0, mat.n_dim, out, mat.n_dim, 1.0,
    )
}

pub fn exl3_mul1_gemv_cpu(
    blob: &[u8],
    mat: &Exl3MatLayoutDesc,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
) -> Result<(), CpuError> {
    exl3_mul1_gemv_cpu_with_tier(exl3_cpu_tier(), blob, mat, x, n_tokens, out)
}

#[inline]
pub fn exl3_clamped_swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32], swiglu_limit: f32) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    if swiglu_limit > 0.0 {
        for i in 0..gate.len() {
            let g = gate[i].min(swiglu_limit);
            let u = up[i].clamp(-swiglu_limit, swiglu_limit);
            out[i] = (g / (1.0 + (-g).exp())) * u;
        }
    } else {
        for i in 0..gate.len() {
            let g = gate[i];
            out[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_expert_gate_up_bands_with_tier(
    tier: Exl3SimdTier,
    blob: &[u8],
    layout: &Exl3ExpertLayoutDesc,
    xh_gate: &[f32],
    xsums_gate: &[f32],
    xh_up: &[f32],
    xsums_up: &[f32],
    n_tokens: usize,
    col_start: usize,
    col_end: usize,
    hidden_out: &mut [f32],
    swiglu_limit: f32,
) -> Result<(), CpuError> {
    layout.validate()?;
    if col_start > col_end
        || col_end > layout.n_ff
        || !col_start.is_multiple_of(128)
        || !col_end.is_multiple_of(128)
    {
        return Err(CpuError::InvalidDimensions(format!(
            "EXL3 gate/up band [{col_start}, {col_end}) invalid for n_ff={}",
            layout.n_ff
        )));
    }
    if n_tokens == 0 || col_start == col_end {
        return Ok(());
    }
    if blob.len() < layout.bytes {
        return Err(CpuError::InvalidDimensions(format!(
            "EXL3 expert blob len {} smaller than layout bytes {}",
            blob.len(),
            layout.bytes
        )));
    }
    let need_xh = n_tokens * layout.n_embd;
    let need_hid = n_tokens * layout.n_ff;
    if xh_gate.len() < need_xh
        || xh_up.len() < need_xh
        || xsums_gate.len() < n_tokens
        || xsums_up.len() < n_tokens
        || hidden_out.len() < need_hid
    {
        return Err(CpuError::InvalidDimensions(
            "EXL3 gate/up band buffers too short".into(),
        ));
    }

    let effective = if exl3_tier_supported(tier) {
        tier
    } else {
        Exl3SimdTier::Scalar
    };
    unsafe {
        exl3_expert_gate_up_bands_ptr(
            effective,
            blob,
            layout,
            xh_gate,
            xsums_gate,
            xh_up,
            xsums_up,
            n_tokens,
            col_start,
            col_end,
            hidden_out.as_mut_ptr(),
            swiglu_limit,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn exl3_expert_gate_up_bands_ptr(
    tier: Exl3SimdTier,
    blob: &[u8],
    layout: &Exl3ExpertLayoutDesc,
    xh_gate: &[f32],
    xsums_gate: &[f32],
    xh_up: &[f32],
    xsums_up: &[f32],
    n_tokens: usize,
    col_start: usize,
    col_end: usize,
    hidden_out_ptr: *mut f32,
    swiglu_limit: f32,
) {
    if n_tokens == 0 || col_start >= col_end {
        return;
    }
    let gate_tr =
        &blob[layout.gate.trellis_offset..layout.gate.trellis_offset + layout.gate.trellis_bytes];
    let gate_svh = &blob[layout.gate.svh_offset..layout.gate.svh_offset + layout.gate.svh_bytes];
    let up_tr = &blob[layout.up.trellis_offset..layout.up.trellis_offset + layout.up.trellis_bytes];
    let up_svh = &blob[layout.up.svh_offset..layout.up.svh_offset + layout.up.svh_bytes];
    let ki = exl3_k_inv();
    let kz_base = exl3_k_zero();
    let mut gate_acc = [[0.0f32; 128]; EXL3_MAX_BATCH_N];
    let mut up_acc = [[0.0f32; 128]; EXL3_MAX_BATCH_N];
    let mut gate_y = [0.0f32; 128];
    let mut up_y = [0.0f32; 128];
    let mut act_y = [0.0f32; 128];

    for t0 in (0..n_tokens).step_by(EXL3_MAX_BATCH_N) {
        let chunk_n = (n_tokens - t0).min(EXL3_MAX_BATCH_N);
        let xh_g_chunk = &xh_gate[t0 * layout.n_embd..(t0 + chunk_n) * layout.n_embd];
        let xh_u_chunk = &xh_up[t0 * layout.n_embd..(t0 + chunk_n) * layout.n_embd];
        for c0 in (col_start..col_end).step_by(128) {
            dispatch_band_acc_chunk(
                tier,
                gate_tr,
                layout.n_embd,
                layout.n_ff,
                layout.gate.k2 as usize,
                xh_g_chunk,
                chunk_n,
                c0,
                &mut gate_acc[..chunk_n],
            );
            dispatch_band_acc_chunk(
                tier,
                up_tr,
                layout.n_embd,
                layout.n_ff,
                layout.up.k2 as usize,
                xh_u_chunk,
                chunk_n,
                c0,
                &mut up_acc[..chunk_n],
            );
            let g_svh_band = &gate_svh[c0 * 2..(c0 + 128) * 2];
            let u_svh_band = &up_svh[c0 * 2..(c0 + 128) * 2];
            for i in 0..chunk_n {
                let tok = t0 + i;
                dispatch_band_out(
                    tier,
                    &gate_acc[i],
                    ki,
                    kz_base * xsums_gate[tok],
                    g_svh_band,
                    &mut gate_y,
                    1.0,
                );
                dispatch_band_out(
                    tier,
                    &up_acc[i],
                    ki,
                    kz_base * xsums_up[tok],
                    u_svh_band,
                    &mut up_y,
                    1.0,
                );
                exl3_clamped_swiglu_f32(&gate_y, &up_y, &mut act_y, swiglu_limit);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        act_y.as_ptr(),
                        hidden_out_ptr.add(tok * layout.n_ff + c0),
                        128,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_expert_gate_up_bands_cpu(
    blob: &[u8],
    layout: &Exl3ExpertLayoutDesc,
    xh_gate: &[f32],
    xsums_gate: &[f32],
    xh_up: &[f32],
    xsums_up: &[f32],
    n_tokens: usize,
    col_start: usize,
    col_end: usize,
    hidden_out: &mut [f32],
    swiglu_limit: f32,
) -> Result<(), CpuError> {
    exl3_expert_gate_up_bands_with_tier(
        exl3_cpu_tier(),
        blob,
        layout,
        xh_gate,
        xsums_gate,
        xh_up,
        xsums_up,
        n_tokens,
        col_start,
        col_end,
        hidden_out,
        swiglu_limit,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exl3_expert_swiglu_cpu_with_tier(
    tier: Exl3SimdTier,
    blob: &[u8],
    layout: &Exl3ExpertLayoutDesc,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
    swiglu_limit: f32,
    weight: f32,
) -> Result<(), CpuError> {
    layout.validate()?;
    if n_tokens == 0 {
        return Ok(());
    }
    if blob.len() < layout.bytes {
        return Err(CpuError::InvalidDimensions(format!(
            "EXL3 expert blob len {} smaller than layout bytes {}",
            blob.len(),
            layout.bytes
        )));
    }
    let need_x = n_tokens * layout.n_embd;
    if x.len() < need_x || out.len() < need_x {
        return Err(CpuError::InvalidDimensions(
            "EXL3 expert x/out buffers too short".into(),
        ));
    }

    let mut xh_gate = vec![0.0f32; need_x];
    let mut xsums_gate = vec![0.0f32; n_tokens];
    let mut xh_up = vec![0.0f32; need_x];
    let mut xsums_up = vec![0.0f32; n_tokens];
    exl3_prepare_input_with_tier(
        tier,
        &blob[layout.gate.suh_offset..layout.gate.suh_offset + layout.gate.suh_bytes],
        x,
        layout.n_embd,
        n_tokens,
        &mut xh_gate,
        &mut xsums_gate,
    )?;
    exl3_prepare_input_with_tier(
        tier,
        &blob[layout.up.suh_offset..layout.up.suh_offset + layout.up.suh_bytes],
        x,
        layout.n_embd,
        n_tokens,
        &mut xh_up,
        &mut xsums_up,
    )?;

    let mut hidden = vec![0.0f32; n_tokens * layout.n_ff];
    exl3_expert_gate_up_bands_with_tier(
        tier,
        blob,
        layout,
        &xh_gate,
        &xsums_gate,
        &xh_up,
        &xsums_up,
        n_tokens,
        0,
        layout.n_ff,
        &mut hidden,
        swiglu_limit,
    )?;

    let mut xh_down = vec![0.0f32; n_tokens * layout.n_ff];
    let mut xsums_down = vec![0.0f32; n_tokens];
    exl3_prepare_input_with_tier(
        tier,
        &blob[layout.down.suh_offset..layout.down.suh_offset + layout.down.suh_bytes],
        &hidden,
        layout.n_ff,
        n_tokens,
        &mut xh_down,
        &mut xsums_down,
    )?;
    exl3_mul1_gemv_bands_with_tier(
        tier,
        blob,
        &layout.down,
        &xh_down,
        &xsums_down,
        n_tokens,
        0,
        layout.n_embd,
        out,
        layout.n_embd,
        weight,
    )
}

pub fn exl3_expert_swiglu_cpu(
    blob: &[u8],
    layout: &Exl3ExpertLayoutDesc,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
    swiglu_limit: f32,
) -> Result<(), CpuError> {
    exl3_expert_swiglu_cpu_with_tier(
        exl3_cpu_tier(),
        blob,
        layout,
        x,
        n_tokens,
        out,
        swiglu_limit,
        1.0,
    )
}

pub fn exl3_expert_swiglu_scaled_cpu(
    blob: &[u8],
    layout: &Exl3ExpertLayoutDesc,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
    swiglu_limit: f32,
    weight: f32,
) -> Result<(), CpuError> {
    exl3_expert_swiglu_cpu_with_tier(
        exl3_cpu_tier(),
        blob,
        layout,
        x,
        n_tokens,
        out,
        swiglu_limit,
        weight,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::f32_to_f16;

    fn fill_exl3_mat(blob: &mut [u8], mat: &Exl3MatLayoutDesc, seed: u64) {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u32 = || -> u32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };
        let n_words = mat.trellis_bytes / 4;
        for w in 0..n_words {
            let val = next_u32();
            let off = mat.trellis_offset + w * 4;
            blob[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        for i in 0..mat.k_dim {
            let v = if (next_u32() & 1) == 0 {
                0.5_f32
            } else {
                -0.5_f32
            };
            let off = mat.suh_offset + i * 2;
            blob[off..off + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        for i in 0..mat.n_dim {
            let sign = if (next_u32() & 1) == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            let mag = 0.015_f32 * (1.0 + ((next_u32() % 11) as f32) * 0.1);
            let off = mat.svh_offset + i * 2;
            blob[off..off + 2].copy_from_slice(&f32_to_f16(sign * mag).to_le_bytes());
        }
    }

    fn make_x(n_tokens: usize, k_dim: usize, seed: usize) -> Vec<f32> {
        (0..n_tokens * k_dim)
            .map(|i| (((i * 29 + seed * 17) % 43) as f32 - 21.0) * 0.05)
            .collect()
    }

    fn reference_exl3_matvec_direct(
        blob: &[u8],
        mat: &Exl3MatLayoutDesc,
        x: &[f32],
        n_tokens: usize,
    ) -> Vec<f32> {
        let k_dim = mat.k_dim;
        let n_dim = mat.n_dim;
        let k2 = mat.k2 as usize;
        let nw = 4 * k2;
        let ld = n_dim / 16;
        let trellis = &blob[mat.trellis_offset..mat.trellis_offset + mat.trellis_bytes];
        let suh = &blob[mat.suh_offset..mat.suh_offset + mat.suh_bytes];
        let svh = &blob[mat.svh_offset..mat.svh_offset + mat.svh_bytes];
        let inv = f16_to_f32(EXL3_K_INV_F16);
        let bias = f16_to_f32(EXL3_K_BIAS_F16);

        let ka = k2 / 2;
        let mut s = [0usize; 256];
        let mut acc = 0usize;
        for (p, slot) in s.iter_mut().enumerate() {
            acc += if (k2 & 1) != 0 {
                ka + ((0xAAAAusize >> (p & 15)) & 1)
            } else {
                ka
            };
            *slot = acc;
        }
        let nbits = acc as isize;

        let mut x_rot = vec![0.0f32; n_tokens * k_dim];
        for tok in 0..n_tokens {
            for b0 in (0..k_dim).step_by(128) {
                let mut blk = [0.0f32; 128];
                for i in 0..128 {
                    blk[i] = x[tok * k_dim + b0 + i] * f16_to_f32(read_u16_le(suh, b0 + i));
                }
                had128_scalar(&mut blk);
                x_rot[tok * k_dim + b0..tok * k_dim + b0 + 128].copy_from_slice(&blk);
            }
        }

        let mut out = vec![0.0f32; n_tokens * n_dim];
        for kr in 0..(k_dim / 16) {
            for nc in 0..ld {
                let tile_idx = kr * ld + nc;
                let tile_bytes = &trellis[tile_idx * nw * 4..(tile_idx + 1) * nw * 4];
                let mut w_tile = [0.0f32; 256];
                for (p, &sp) in s.iter().enumerate() {
                    let b1 = sp as isize;
                    let mut st = 0u32;
                    for i in 0..16isize {
                        let bit_pos = (b1 - 16 + i).rem_euclid(nbits) as usize;
                        let word_idx = bit_pos >> 5;
                        let bit_in_word = 31 - (bit_pos & 31);
                        let word = read_u32_le(tile_bytes, word_idx);
                        st = (st << 1) | ((word >> bit_in_word) & 1);
                    }
                    let prod = st.wrapping_mul(EXL3_MUL1_MULT);
                    let bs =
                        (prod & 0xff) + ((prod >> 8) & 0xff) + ((prod >> 16) & 0xff) + (prod >> 24);
                    let w = (1024.0 + bs as f32) * inv + bias;
                    let lane = p >> 3;
                    let j = p & 7;
                    let r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
                    let c = (lane >> 2) + 8 * (j >> 2);
                    w_tile[r * 16 + c] = w;
                }
                for tok in 0..n_tokens {
                    for r in 0..16 {
                        let xv = x_rot[tok * k_dim + kr * 16 + r];
                        for c in 0..16 {
                            out[tok * n_dim + nc * 16 + c] += xv * w_tile[r * 16 + c];
                        }
                    }
                }
            }
        }
        for tok in 0..n_tokens {
            for b0 in (0..n_dim).step_by(128) {
                let mut blk = [0.0f32; 128];
                blk.copy_from_slice(&out[tok * n_dim + b0..tok * n_dim + b0 + 128]);
                had128_scalar(&mut blk);
                for i in 0..128 {
                    out[tok * n_dim + b0 + i] = blk[i] * f16_to_f32(read_u16_le(svh, b0 + i));
                }
            }
        }
        out
    }

    fn compare_err(got: &[f32], expected: &[f32]) -> (f32, f32) {
        assert_eq!(got.len(), expected.len());
        let mut max_abs = 0.0f32;
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&g, &e) in got.iter().zip(expected.iter()) {
            let d = (g - e).abs();
            if d > max_abs {
                max_abs = d;
            }
            diff_sq += (d as f64) * (d as f64);
            ref_sq += (e as f64) * (e as f64);
        }
        let rel_l2 = if ref_sq > 0.0 {
            (diff_sq.sqrt() / ref_sq.sqrt()) as f32
        } else {
            diff_sq.sqrt() as f32
        };
        (max_abs, rel_l2)
    }

    #[test]
    fn avx2_tables_pass_all_invariants() {
        #[cfg(target_arch = "x86_64")]
        for k in 1..=8usize {
            assert!(avx2_tab(k).ok, "avx2_tab({k}) invariant failed");
        }
    }

    #[test]
    fn exl3_mul1_gemv_simd_matches_scalar_and_direct_reference_all_rates_and_batches() {
        let tiers = [
            Exl3SimdTier::Scalar,
            Exl3SimdTier::Avx2,
            Exl3SimdTier::AvxVnni,
            Exl3SimdTier::Avx512,
        ];
        for k2 in [2u16, 4, 5, 6, 8, 10, 12, 14, 16] {
            let mat = exl3_mat_layout_desc(256, 256, k2, 0).unwrap();
            let mut blob = vec![0u8; mat.bytes];
            fill_exl3_mat(&mut blob, &mat, 100 + k2 as u64);
            for n_tokens in [1usize, 2, 4, 8] {
                let x = make_x(n_tokens, 256, k2 as usize + n_tokens);
                let direct = reference_exl3_matvec_direct(&blob, &mat, &x, n_tokens);
                let mut scalar_out = vec![0.0f32; n_tokens * 256];
                exl3_mul1_gemv_cpu_with_tier(
                    Exl3SimdTier::Scalar,
                    &blob,
                    &mat,
                    &x,
                    n_tokens,
                    &mut scalar_out,
                )
                .unwrap();
                let (max_abs_d, rel_l2_d) = compare_err(&scalar_out, &direct);
                assert!(
                    max_abs_d < 1e-4 && rel_l2_d < 1e-5,
                    "scalar vs direct k2={k2} n={n_tokens}: max_abs={max_abs_d} rel_l2={rel_l2_d}"
                );
                for tier in tiers {
                    if !exl3_tier_supported(tier) {
                        continue;
                    }
                    let mut out = vec![0.0f32; n_tokens * 256];
                    exl3_mul1_gemv_cpu_with_tier(tier, &blob, &mat, &x, n_tokens, &mut out)
                        .unwrap();
                    let (max_abs, rel_l2) = compare_err(&out, &scalar_out);
                    assert!(
                        max_abs < 1e-4 && rel_l2 < 1e-5,
                        "tier={tier:?} vs scalar k2={k2} n={n_tokens}: max_abs={max_abs} rel_l2={rel_l2}"
                    );
                }
            }
        }
    }

    #[test]
    fn exl3_mul1_gemv_real_deepseek41_shapes_simd_vs_scalar() {
        for (k_dim, n_dim) in [(5120usize, 2304usize), (2304usize, 5120usize)] {
            for k2 in [5u16, 6] {
                let mat = exl3_mat_layout_desc(k_dim, n_dim, k2, 0).unwrap();
                let mut blob = vec![0u8; mat.bytes];
                fill_exl3_mat(&mut blob, &mat, (k_dim as u64) * 31 + k2 as u64);
                let x = make_x(2, k_dim, k2 as usize);
                let mut scalar_out = vec![0.0f32; 2 * n_dim];
                let mut fast_out = vec![0.0f32; 2 * n_dim];
                exl3_mul1_gemv_cpu_with_tier(
                    Exl3SimdTier::Scalar,
                    &blob,
                    &mat,
                    &x,
                    2,
                    &mut scalar_out,
                )
                .unwrap();
                exl3_mul1_gemv_cpu(&blob, &mat, &x, 2, &mut fast_out).unwrap();
                let (max_abs, rel_l2) = compare_err(&fast_out, &scalar_out);
                assert!(
                    max_abs < 1e-4 && rel_l2 < 1e-5,
                    "shape=({k_dim},{n_dim}) k2={k2}: max_abs={max_abs} rel_l2={rel_l2}"
                );
            }
        }
    }

    #[test]
    fn exl3_expert_swiglu_cpu_matches_scalar_reference() {
        let layout_k6 = Exl3ExpertLayoutDesc::from_dims_k2(5120, 2304, 6, 6, 6).unwrap();
        assert_eq!(layout_k6.bytes, 13_315_584);
        let layout_k5 = Exl3ExpertLayoutDesc::from_dims_k2(5120, 2304, 5, 5, 5).unwrap();
        assert_eq!(layout_k5.bytes, 11_103_744);

        for k2_triple in [(5u16, 5u16, 5u16), (6, 6, 6), (4, 5, 8)] {
            let layout =
                Exl3ExpertLayoutDesc::from_dims_k2(256, 256, k2_triple.0, k2_triple.1, k2_triple.2)
                    .unwrap();
            let mut blob = vec![0u8; layout.bytes];
            fill_exl3_mat(&mut blob, &layout.gate, 11);
            fill_exl3_mat(&mut blob, &layout.up, 22);
            fill_exl3_mat(&mut blob, &layout.down, 33);

            let x = make_x(3, 256, 7);
            let mut ref_out = vec![0.0f32; 3 * 256];
            let mut fast_out = vec![0.0f32; 3 * 256];
            exl3_expert_swiglu_cpu_with_tier(
                Exl3SimdTier::Scalar,
                &blob,
                &layout,
                &x,
                3,
                &mut ref_out,
                7.0,
                0.75,
            )
            .unwrap();
            exl3_expert_swiglu_scaled_cpu(&blob, &layout, &x, 3, &mut fast_out, 7.0, 0.75).unwrap();
            let (max_abs, rel_l2) = compare_err(&fast_out, &ref_out);
            assert!(
                max_abs < 1e-4 && rel_l2 < 1e-5,
                "expert k2={k2_triple:?}: max_abs={max_abs} rel_l2={rel_l2}"
            );
        }
    }
}
