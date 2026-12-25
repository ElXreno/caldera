use crate::{CapturedLayerOutput, CapturedTrace, ModelError};
use caldera_cpu::{bf16_to_f32, f16_to_f32};
use caldera_cuda::{nvfp4_planes_bytes, nvfp4_planes_scale_offset};
use caldera_formats::{
    Abl4File, Abl4Site, BASALT_FILE_HEADER_BYTES, BASALT_MAGIC, BASALT_SECTION_ALIGN,
    BASALT_SECTION_ENTRY_BYTES, BASALT_TENSOR_ALIGN, BasaltFile, MuseGlimmerDFlashPackMeta,
    MuseGlimmerPackMeta, MuseGlimmerVisionPackMeta, sha256,
};
use caldera_hal::DType;
use caldera_io::{DIRECT_IO_ALIGN, DirectFile, DirectUringReader};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;

const E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
pub fn e4m3_to_f32_cpu(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let man = (b & 0x07) as f32;
    if exp == 0 {
        sign * (man * (1.0f32 / 512.0f32))
    } else if exp == 15 && (b & 0x07) == 7 {
        f32::NAN
    } else {
        sign * (1.0f32 + man * 0.125f32) * 2.0f32.powi(exp - 7)
    }
}

#[inline]
pub fn f32_to_bf16_bits_rn(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 {
        if (bits & 0x007f_ffff) != 0 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let round_bias = 0x0000_7fff + lsb;
    (bits.wrapping_add(round_bias) >> 16) as u16
}

#[inline]
pub fn bf16_round_f32(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_bits_rn(x))
}

#[inline]
pub fn f32_to_f16_bits_rn(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x007f_ffff;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let full = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_bit = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = full & mask;
        let mut q = full >> shift;
        if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let rem = mant & 0x1fff;
    let mut q = (mant >> 13) as u16;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
        if q >= 0x0400 {
            let e = (new_exp + 1) as u16;
            if e >= 31 {
                return sign | 0x7c00;
            }
            return sign | (e << 10);
        }
    }
    sign | ((new_exp as u16) << 10) | q
}

#[inline]
pub fn fp16_round_f32(x: f32) -> f32 {
    f16_to_f32(f32_to_f16_bits_rn(x))
}

#[inline]
pub fn f32_to_ue4m3_rn(x: f32) -> u8 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let v = x.min(448.0);
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7eu8 {
        let d = e4m3_to_f32_cpu(code);
        let err = (d - v).abs();
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best_code = code;
        }
    }
    best_code
}

#[inline]
pub fn f32_to_e2m1_rn(x: f32) -> u8 {
    if !x.is_finite() {
        return 0;
    }
    let sign = if x.is_sign_negative() { 8u8 } else { 0u8 };
    let a = x.abs().min(6.0);
    let mag = if a <= 0.25 {
        0u8
    } else if a < 0.75 {
        1u8
    } else if a <= 1.25 {
        2u8
    } else if a < 1.75 {
        3u8
    } else if a <= 2.5 {
        4u8
    } else if a < 3.5 {
        5u8
    } else if a <= 5.0 {
        6u8
    } else {
        7u8
    };
    sign | mag
}

pub fn quantize_fp16_kv_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = fp16_round_f32(*v);
    }
}

pub fn quantize_nvfp4_kv_inplace(buf: &mut [f32]) {
    assert!(buf.len().is_multiple_of(16));
    for chunk in buf.as_chunks_mut::<16>().0 {
        let mut am = 0.0f32;
        for &v in chunk.iter() {
            am = am.max(v.abs());
        }
        let sb = f32_to_ue4m3_rn(am.max(6.0 * 0.001_953_125) * (1.0 / 6.0));
        let sd = fp16_round_f32(e4m3_to_f32_cpu(sb));
        let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
        for v in chunk.iter_mut() {
            let code = f32_to_e2m1_rn((*v * inv).clamp(-6.0, 6.0));
            *v = fp16_round_f32(E2M1_TABLE[code as usize] * sd);
        }
    }
}

pub fn quantize_nvfp4_act_rows_f32(x: &[f32], m: usize, k: usize, num_terms: usize) -> Vec<f32> {
    assert_eq!(x.len(), m * k);
    assert!(k.is_multiple_of(16));
    if num_terms == 0 {
        return x.to_vec();
    }
    let mut out = vec![0.0f32; m * k];
    for r in 0..m {
        let row_in = &x[r * k..(r + 1) * k];
        let row_out = &mut out[r * k..(r + 1) * k];
        let mut amax = 0.0f32;
        for &v in row_in {
            amax = amax.max(v.abs());
        }
        let g0 = amax * (1.0 / (6.0 * 448.0));
        if g0 <= 0.0 {
            continue;
        }
        for g16 in 0..(k / 16) {
            let base = g16 * 16;
            let mut rem = [0.0f32; 16];
            rem.copy_from_slice(&row_in[base..base + 16]);
            let mut acc = [0.0f32; 16];
            let mut gt = g0;
            for term in 0..num_terms {
                let mut m_sub = 0.0f32;
                for &rv in &rem {
                    m_sub = m_sub.max(rv.abs());
                }
                if gt > 0.0 && m_sub > 0.0 {
                    let raw_ig = 1.0 / gt;
                    let ig = if raw_ig.is_finite() { raw_ig } else { 0.0 };
                    let sb = f32_to_ue4m3_rn(m_sub * ig * (1.0 / 6.0));
                    let sd = e4m3_to_f32_cpu(sb) * gt;
                    let raw_inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
                    let inv = if raw_inv.is_finite() { raw_inv } else { 0.0 };
                    for i in 0..16 {
                        let c = f32_to_e2m1_rn(rem[i] * inv);
                        let dq = E2M1_TABLE[c as usize] * sd;
                        acc[i] += dq;
                        if term + 1 < num_terms {
                            rem[i] -= dq;
                        }
                    }
                }
                gt *= 0.25;
            }
            row_out[base..base + 16].copy_from_slice(&acc);
        }
    }
    out
}

#[inline]
pub fn nvfp4_plane_scale_index(row: usize, k64: usize, n_k64: usize, g_rem: usize) -> usize {
    ((((row >> 7) * n_k64 + k64) << 9) + ((row & 31) << 4) + (((row >> 5) & 3) << 2)) + g_rem
}

pub fn nvfp4_dequant_row_f32(
    planes: &[u8],
    total_rows: usize,
    cols: usize,
    row: usize,
    w_scale: f32,
    out: &mut [f32],
) {
    assert_eq!(out.len(), cols);
    assert!(cols.is_multiple_of(64));
    assert!(row < total_rows);
    let half_k = cols / 2;
    let n_k64 = cols / 64;
    let sc_off = nvfp4_planes_scale_offset(total_rows as u32, cols as u32);
    let code_row = &planes[row * half_k..(row + 1) * half_k];
    let sc_base = &planes[sc_off..];
    for g in 0..(cols / 16) {
        let sb = sc_base[nvfp4_plane_scale_index(row, g >> 2, n_k64, g & 3)];
        let s = e4m3_to_f32_cpu(sb) * w_scale;
        let c0 = g * 8;
        for j in 0..8 {
            let cb = code_row[c0 + j];
            out[g * 16 + 2 * j] = E2M1_TABLE[(cb & 0x0f) as usize] * s;
            out[g * 16 + 2 * j + 1] = E2M1_TABLE[(cb >> 4) as usize] * s;
        }
    }
}

pub fn nvfp4_linear_f32(
    x: &[f32],
    m: usize,
    planes: &[u8],
    n: usize,
    k: usize,
    w_scale: f32,
) -> Vec<f32> {
    assert_eq!(x.len(), m * k);
    assert!(k.is_multiple_of(64));
    let mut out = vec![0.0f32; m * n];
    if m == 0 || n == 0 {
        return out;
    }
    let half_k = k / 2;
    let n_k64 = k / 64;
    let sc_off = nvfp4_planes_scale_offset(n as u32, k as u32);
    let sc_base = &planes[sc_off..];
    let n_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(n.max(1));

    let compute_col_range = |col_start: usize, col_cnt: usize, dst_cols: &mut [f32]| {
        for local_c in 0..col_cnt {
            let r = col_start + local_c;
            let code_row = &planes[r * half_k..(r + 1) * half_k];
            for mi in 0..m {
                let xm = &x[mi * k..(mi + 1) * k];
                let mut total = 0.0f64;
                for g in 0..(k / 16) {
                    let sb = sc_base[nvfp4_plane_scale_index(r, g >> 2, n_k64, g & 3)];
                    let s = (e4m3_to_f32_cpu(sb) as f64) * (w_scale as f64);
                    let c0 = g * 8;
                    let x0 = g * 16;
                    let mut gsum = 0.0f64;
                    for j in 0..8 {
                        let cb = code_row[c0 + j];
                        let w0 = E2M1_TABLE[(cb & 0x0f) as usize] as f64;
                        let w1 = E2M1_TABLE[(cb >> 4) as usize] as f64;
                        gsum += (xm[x0 + 2 * j] as f64) * w0 + (xm[x0 + 2 * j + 1] as f64) * w1;
                    }
                    total += gsum * s;
                }
                dst_cols[local_c * m + mi] = total as f32;
            }
        }
    };

    if n_threads <= 1 || m * n * k < 524_288 {
        let mut col_major = vec![0.0f32; n * m];
        compute_col_range(0, n, &mut col_major);
        for c in 0..n {
            for mi in 0..m {
                out[mi * n + c] = col_major[c * m + mi];
            }
        }
        return out;
    }

    let cols_per = n.div_ceil(n_threads);
    let mut col_major = vec![0.0f32; n * m];
    thread::scope(|scope| {
        for (ti, chunk) in col_major.chunks_mut(cols_per * m).enumerate() {
            let c_start = ti * cols_per;
            let c_cnt = chunk.len() / m;
            scope.spawn(move || {
                compute_col_range(c_start, c_cnt, chunk);
            });
        }
    });
    for c in 0..n {
        for mi in 0..m {
            out[mi * n + c] = col_major[c * m + mi];
        }
    }
    out
}

pub fn bf16_linear_f32(x: &[f32], m: usize, w_bf16: &[u16], n: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), m * k);
    assert_eq!(w_bf16.len(), n * k);
    let mut out = vec![0.0f32; m * n];
    for mi in 0..m {
        let xm = &x[mi * k..(mi + 1) * k];
        for r in 0..n {
            let wr = &w_bf16[r * k..(r + 1) * k];
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += (bf16_round_f32(xm[j]) as f64) * (bf16_to_f32(wr[j]) as f64);
            }
            out[mi * n + r] = acc as f32;
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerDFlashConfig {
    pub block_count: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub block_size: usize,
    pub sliding_window: usize,
    pub mask_token_id: u32,
    pub conv_kernel: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
}

impl From<&MuseGlimmerDFlashPackMeta> for MuseGlimmerDFlashConfig {
    fn from(m: &MuseGlimmerDFlashPackMeta) -> Self {
        Self {
            block_count: m.block_count,
            feed_forward_length: m.feed_forward_length,
            head_count: m.attn_head_count,
            head_count_kv: m.attn_head_count_kv,
            head_dim: m.attn_key_length,
            rms_eps: m.rms_eps,
            rope_theta: m.rope_freq_base,
            block_size: m.block_size,
            sliding_window: m.sliding_window,
            mask_token_id: m.mask_token_id,
            conv_kernel: m.conv_kernel,
            conv_group_size: m.conv_group,
            selector_rank: m.selector_rank,
            selector_top_k: m.selector_top_k,
            target_layer_ids: m.target_layers.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerVisionConfig {
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub layer_norm_eps: f64,
    pub rope_theta: f64,
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub position_grid: usize,
    pub projector_hidden_size: usize,
    pub max_image_tokens: usize,
    pub max_video_frame_tokens: usize,
    pub video_fps: f64,
    pub video_max_frames: usize,
    pub video_compression_ratio: usize,
    pub full_attention_pattern: Vec<bool>,
}

impl From<&MuseGlimmerVisionPackMeta> for MuseGlimmerVisionConfig {
    fn from(m: &MuseGlimmerVisionPackMeta) -> Self {
        Self {
            block_count: m.block_count,
            embedding_length: m.embedding_length,
            feed_forward_length: m.feed_forward_length,
            head_count: m.head_count,
            layer_norm_eps: m.layer_norm_eps,
            rope_theta: m.rope_freq_base,
            patch_size: m.patch_size,
            merge_size: m.merge_size,
            temporal_patch_size: m.temporal_patch_size,
            position_grid: m.position_grid,
            projector_hidden_size: m.projector_hidden_size,
            max_image_tokens: m.max_image_tokens,
            max_video_frame_tokens: m.max_video_frame_tokens,
            video_fps: m.video_fps,
            video_max_frames: m.video_max_frames,
            video_compression_ratio: m.video_compression_ratio,
            full_attention_pattern: m.full_attention_pattern.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerConfig {
    pub model_id: String,
    pub context_length: usize,
    pub hidden_size: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,
    pub vocab_size: usize,
    pub vocab_rows: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub q_scale: f32,
    pub rms_eps: f64,
    pub post_rms_eps: f64,
    pub rope_theta_swa: f64,
    pub rope_theta_full: f64,
    pub rope_dim_full: usize,
    pub logit_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub patch_token_id: u32,
    pub dflash: Option<MuseGlimmerDFlashConfig>,
    pub vision: Option<MuseGlimmerVisionConfig>,
}

impl MuseGlimmerConfig {
    pub fn from_pack_meta(
        model_id: impl Into<String>,
        m: &MuseGlimmerPackMeta,
        vocab_rows: usize,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            context_length: m.context_length,
            hidden_size: m.embedding_length,
            feed_forward_length: m.feed_forward_length,
            block_count: m.block_count,
            vocab_size: m.vocab_size,
            vocab_rows: vocab_rows.max(m.vocab_rows).max(m.vocab_size),
            num_q_heads: m.attn_head_count,
            num_kv_heads: m.attn_head_count_kv,
            head_dim: m.attn_key_length,
            sliding_window: m.sliding_window,
            sliding_window_pattern: m.sliding_window_pattern.clone(),
            q_scale: m.q_scale as f32,
            rms_eps: m.rms_eps,
            post_rms_eps: m.post_norm_eps,
            rope_theta_swa: m.rope_freq_base,
            rope_theta_full: m.rope_freq_base,
            rope_dim_full: 0,
            logit_multiplier: m.output_multiplier as f32,
            final_logit_softcapping: m.final_logit_softcapping as f32,
            bos_token_id: m.bos_token_id,
            eos_token_ids: vec![m.eos_token_id],
            patch_token_id: m.image_token_id.unwrap_or(200_092),
            dflash: m.dflash.as_ref().map(MuseGlimmerDFlashConfig::from),
            vision: m.vision.as_ref().map(MuseGlimmerVisionConfig::from),
        }
    }

    pub fn from_basalt(path: &Path, basalt: &BasaltFile) -> Result<Self, ModelError> {
        let meta = basalt
            .meta
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("missing basalt meta section".to_string()))?;
        let pm = meta.muse_glimmer_config()?;
        let emb = basalt
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".to_string()))?;
        if emb.shape.len() != 2 {
            return Err(ModelError::ShapeMismatch(format!(
                "token_embd.weight expected rank 2, got {:?}",
                emb.shape
            )));
        }
        let vocab_rows = emb.shape[1];
        let model_id = path
            .file_stem()
            .or_else(|| path.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("muse-glimmer")
            .to_string();
        Ok(Self::from_pack_meta(model_id, &pm, vocab_rows))
    }

    #[inline]
    pub fn is_swa_layer(&self, l: usize) -> bool {
        self.sliding_window_pattern.get(l).copied().unwrap_or(false)
    }

    #[inline]
    pub fn layer_rotary_dim(&self, l: usize) -> usize {
        if self.is_swa_layer(l) {
            self.head_dim
        } else {
            self.rope_dim_full
        }
    }

    #[inline]
    pub fn layer_rope_theta(&self, l: usize) -> f32 {
        if self.is_swa_layer(l) {
            self.rope_theta_swa as f32
        } else {
            self.rope_theta_full as f32
        }
    }

    #[inline]
    pub fn attn_scale(&self) -> f32 {
        self.q_scale / (self.head_dim as f32).sqrt()
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_q_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    #[inline]
    pub fn qgkv_rows(&self) -> usize {
        2 * self.q_dim() + 2 * self.kv_dim()
    }

    pub fn num_swa_layers(&self) -> usize {
        self.sliding_window_pattern.iter().filter(|&&b| b).count()
    }

    pub fn num_global_layers(&self) -> usize {
        self.block_count.saturating_sub(self.num_swa_layers())
    }
}

#[derive(Debug, Clone)]
pub struct MuseGlimmerForwardOutput {
    pub hidden_states: Vec<Vec<f32>>,
    pub final_hidden: Vec<f32>,
    pub all_logits: Vec<f32>,
    pub last_logits: Vec<f32>,
    pub dflash_context_dacc: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct MuseGlimmerDraftOutput {
    pub draft_tokens: Vec<u32>,
    pub confidences: Vec<f32>,
    pub raw_logits: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct NvFp4MatCpu {
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    pub planes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct SyntheticMuseGlimmerLayer {
    pub attn_norm_bf16: Vec<u16>,
    pub post_attn_norm_bf16: Vec<u16>,
    pub ffn_norm_bf16: Vec<u16>,
    pub post_ffw_norm_bf16: Vec<u16>,
    pub qgkv: NvFp4MatCpu,
    pub attn_output: NvFp4MatCpu,
    pub ffn_gate: NvFp4MatCpu,
    pub ffn_up: NvFp4MatCpu,
    pub ffn_down: NvFp4MatCpu,
    pub in_gate_up_scale: f32,
    pub in_down_scale: f32,
}

#[derive(Debug, Clone)]
pub struct SyntheticMuseGlimmerDFlashLayer {
    pub attn_norm_bf16: Vec<u16>,
    pub post_attn_norm_bf16: Vec<u16>,
    pub attn_q_norm_bf16: Vec<u16>,
    pub attn_k_norm_bf16: Vec<u16>,
    pub attn_conv_base_bf16: Vec<u16>,
    pub ffn_conv_base_bf16: Vec<u16>,
    pub attn_conv_weight_bf16: Vec<u16>,
    pub ffn_conv_weight_bf16: Vec<u16>,
    pub attn_q: NvFp4MatCpu,
    pub attn_k: NvFp4MatCpu,
    pub attn_v: NvFp4MatCpu,
    pub attn_output: NvFp4MatCpu,
    pub ffn_gate: NvFp4MatCpu,
    pub ffn_up: NvFp4MatCpu,
    pub ffn_down: NvFp4MatCpu,
}

#[derive(Debug, Clone)]
pub struct SyntheticMuseGlimmerDFlash {
    pub fc: Vec<NvFp4MatCpu>,
    pub hidden_norm_bf16: Vec<u16>,
    pub norm_bf16: Vec<u16>,
    pub selector_hidden_bf16: Vec<u16>,
    pub selector_pred_bf16: Vec<u16>,
    pub selector_succ_bf16: Vec<u16>,
    pub layers: Vec<SyntheticMuseGlimmerDFlashLayer>,
}

#[derive(Debug, Clone)]
pub struct SyntheticMuseGlimmerWeights {
    pub token_embd: NvFp4MatCpu,
    pub output_norm_bf16: Vec<u16>,
    pub output: NvFp4MatCpu,
    pub layers: Vec<SyntheticMuseGlimmerLayer>,
    pub dflash: Option<SyntheticMuseGlimmerDFlash>,
}

#[allow(clippy::large_enum_variant)]
enum WeightSource {
    Basalt {
        basalt: BasaltFile,
        parts: HashMap<u8, DirectFile>,
        ring: Mutex<DirectUringReader>,
    },
    Synthetic(SyntheticMuseGlimmerWeights),
}

pub struct CpuMuseGlimmerRef {
    cfg: MuseGlimmerConfig,
    src: WeightSource,
    abl4: Option<(Abl4File, f32)>,
    kv_dtype: DType,
    w4a4_act: bool,
}

fn align_up_u64(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

fn align_up_usize(v: usize, align: usize) -> usize {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

fn read_direct_slice(
    ring: &Mutex<DirectUringReader>,
    df: &DirectFile,
    file_offset: u64,
    byte_len: usize,
) -> Result<Vec<u8>, ModelError> {
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let a = DIRECT_IO_ALIGN as u64;
    let flen = df
        .file_len()
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let aligned_start = (file_offset / a) * a;
    let raw_end = (file_offset + byte_len as u64).min(flen);
    let aligned_cap = align_up_u64(file_offset + byte_len as u64, a) - aligned_start;
    let cap_len = (aligned_cap as usize).max(DIRECT_IO_ALIGN);
    let mut stage = caldera_cuda::HostMmapBuffer::alloc(cap_len + DIRECT_IO_ALIGN, 0)
        .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
    let raw_need = raw_end.saturating_sub(aligned_start) as usize;
    let got = {
        let mut rg = ring.lock().unwrap();
        rg.read_into_mmap(df, aligned_start, &mut stage, 0, raw_need)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?
    };
    let rel = (file_offset - aligned_start) as usize;
    if rel + byte_len > got {
        return Err(ModelError::InvalidConfig("short direct read".to_string()));
    }
    Ok(stage.as_slice()[rel..rel + byte_len].to_vec())
}

fn rms_norm_rows(x: &[f32], rows: usize, dim: usize, eps: f64, w: Option<&[f32]>) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0f64;
        for &v in xr {
            ss += (v as f64) * (v as f64);
        }
        let inv = (1.0 / (ss / (dim as f64) + eps).sqrt()) as f32;
        if let Some(wv) = w {
            for i in 0..dim {
                yr[i] = xr[i] * inv * wv[i];
            }
        } else {
            for i in 0..dim {
                yr[i] = xr[i] * inv;
            }
        }
    }
    out
}

fn apply_neox_rope_head(vec_hd: &mut [f32], rotary_dim: usize, pos: usize, theta: f32) {
    if rotary_dim == 0 {
        return;
    }
    let half = rotary_dim / 2;
    for i in 0..half {
        let freq = (theta as f64).powf(-2.0 * (i as f64) / (rotary_dim as f64));
        let ang = (pos as f64) * freq;
        let (sn, cs) = ang.sin_cos();
        let a = vec_hd[i] as f64;
        let b = vec_hd[i + half] as f64;
        vec_hd[i] = (a * cs - b * sn) as f32;
        vec_hd[i + half] = (b * cs + a * sn) as f32;
    }
}

#[allow(clippy::too_many_arguments)]
fn dyn_conv2_cpu(
    x: &[f32],
    rows: usize,
    hidden_size: usize,
    conv_group: usize,
    base: &[f32],
    base_offset: usize,
    dyn_w: &[f32],
    ld_dyn: usize,
    dyn_col_offset: usize,
) -> Vec<f32> {
    let groups = hidden_size / conv_group;
    let b0 = &base[base_offset..base_offset + hidden_size];
    let b1 = &base[base_offset + hidden_size..base_offset + 2 * hidden_size];
    let mut out = vec![0.0f32; rows * hidden_size];
    for r in 0..rows {
        for c in 0..hidden_size {
            let g = c / conv_group;
            let d0 = dyn_w[r * ld_dyn + dyn_col_offset + g];
            let mut acc = (b0[c] + d0) * x[r * hidden_size + c];
            if r > 0 {
                let d1 = dyn_w[r * ld_dyn + dyn_col_offset + groups + g];
                acc += (b1[c] + d1) * x[(r - 1) * hidden_size + c];
            }
            out[r * hidden_size + c] = acc;
        }
    }
    out
}

impl CpuMuseGlimmerRef {
    pub fn open(path: &Path) -> Result<Self, ModelError> {
        let basalt = BasaltFile::open(path)?;
        let cfg = MuseGlimmerConfig::from_basalt(path, &basalt)?;
        let mut parts = HashMap::new();
        if let Some(gguf) = basalt.gguf_section()
            && let Some(pp) = basalt.part_path(gguf.part)
        {
            let df = DirectFile::open_readonly(pp)
                .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
            parts.insert(gguf.part, df);
        }
        let ring = DirectUringReader::new(8, 64 << 10)
            .map_err(|e| ModelError::InvalidConfig(e.to_string()))?;
        Ok(Self {
            cfg,
            src: WeightSource::Basalt {
                basalt,
                parts,
                ring: Mutex::new(ring),
            },
            abl4: None,
            kv_dtype: DType::NvFp4,
            w4a4_act: true,
        })
    }

    pub fn from_synthetic(cfg: MuseGlimmerConfig, weights: SyntheticMuseGlimmerWeights) -> Self {
        Self {
            cfg,
            src: WeightSource::Synthetic(weights),
            abl4: None,
            kv_dtype: DType::NvFp4,
            w4a4_act: true,
        }
    }

    pub fn config(&self) -> &MuseGlimmerConfig {
        &self.cfg
    }

    pub fn set_abl4(&mut self, abl: Option<Abl4File>, scale: f32) {
        self.abl4 = abl.map(|a| (a, scale));
    }

    pub fn set_kv_dtype(&mut self, kv_dtype: DType) {
        self.kv_dtype = kv_dtype;
    }

    pub fn set_w4a4_act(&mut self, enable: bool) {
        self.w4a4_act = enable;
    }

    fn linear_w4_split(
        &self,
        x: &[f32],
        m: usize,
        prefill_rows: usize,
        mat: &NvFp4MatCpu,
    ) -> Vec<f32> {
        if !self.w4a4_act {
            return nvfp4_linear_f32(x, m, &mat.planes, mat.rows, mat.cols, mat.scale);
        }
        let pf = prefill_rows.min(m);
        let dec = m - pf;
        let mut xq = Vec::with_capacity(m * mat.cols);
        if pf > 0 {
            let q_pf = quantize_nvfp4_act_rows_f32(&x[..pf * mat.cols], pf, mat.cols, 2);
            xq.extend_from_slice(&q_pf);
        }
        if dec > 0 {
            xq.extend(x[pf * mat.cols..].iter().map(|&v| bf16_round_f32(v)));
        }
        nvfp4_linear_f32(&xq, m, &mat.planes, mat.rows, mat.cols, mat.scale)
    }

    fn read_basalt_bytes(&self, name: &str) -> Result<Vec<u8>, ModelError> {
        match &self.src {
            WeightSource::Basalt {
                basalt,
                parts,
                ring,
            } => {
                let loc = basalt.tensor_disk_location(name)?;
                let df = parts.get(&loc.part).ok_or_else(|| {
                    ModelError::InvalidConfig(format!("missing direct part {}", loc.part))
                })?;
                read_direct_slice(ring, df, loc.file_offset, loc.byte_len as usize)
            }
            WeightSource::Synthetic(_) => Err(ModelError::InvalidConfig(
                "read_basalt_bytes called on synthetic source".to_string(),
            )),
        }
    }

    fn read_f32_scalar(&self, name: &str) -> Result<f32, ModelError> {
        let raw = self.read_basalt_bytes(name)?;
        if raw.len() != 4 {
            return Err(ModelError::ShapeMismatch(format!(
                "{name} expected 4 bytes, got {}",
                raw.len()
            )));
        }
        Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn read_bf16_vec(&self, name: &str, expected_len: usize) -> Result<Vec<u16>, ModelError> {
        let raw = self.read_basalt_bytes(name)?;
        if raw.len() != expected_len * 2 {
            return Err(ModelError::ShapeMismatch(format!(
                "{name} expected {} bytes, got {}",
                expected_len * 2,
                raw.len()
            )));
        }
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect())
    }

    fn read_bf16_as_f32(
        &self,
        name: &str,
        expected_len: usize,
        centered: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let bf = self.read_bf16_vec(name, expected_len)?;
        Ok(bf
            .into_iter()
            .map(|u| {
                let v = bf16_to_f32(u);
                if centered { 1.0 + v } else { v }
            })
            .collect())
    }

    fn read_nvfp4_mat(
        &self,
        prefix: &str,
        rows: usize,
        cols: usize,
    ) -> Result<NvFp4MatCpu, ModelError> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scale");
        let planes = self.read_basalt_bytes(&w_name)?;
        let expected = nvfp4_planes_bytes(rows as u32, cols as u32);
        if planes.len() != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "{w_name} expected {expected} bytes, got {}",
                planes.len()
            )));
        }
        let scale = self.read_f32_scalar(&s_name)?;
        Ok(NvFp4MatCpu {
            rows,
            cols,
            scale,
            planes,
        })
    }

    pub fn dequant_token_raw(&self, tok: u32) -> Result<Vec<f32>, ModelError> {
        let e = self.cfg.hidden_size;
        let v_rows = self.cfg.vocab_rows;
        let r = tok as usize;
        if r >= v_rows {
            return Err(ModelError::InvalidConfig(format!(
                "token {tok} >= vocab_rows {v_rows}"
            )));
        }
        let mut row_out = vec![0.0f32; e];
        match &self.src {
            WeightSource::Synthetic(sw) => {
                nvfp4_dequant_row_f32(
                    &sw.token_embd.planes,
                    v_rows,
                    e,
                    r,
                    sw.token_embd.scale,
                    &mut row_out,
                );
            }
            WeightSource::Basalt {
                basalt,
                parts,
                ring,
            } => {
                let loc = basalt.tensor_disk_location("token_embd.weight")?;
                let df = parts.get(&loc.part).ok_or_else(|| {
                    ModelError::InvalidConfig(format!("missing direct part {}", loc.part))
                })?;
                let scale = self.read_f32_scalar("token_embd.scale")?;
                let half_k = e / 2;
                let n_k64 = e / 64;
                let code_bytes =
                    read_direct_slice(ring, df, loc.file_offset + (r * half_k) as u64, half_k)?;
                let sc_off = nvfp4_planes_scale_offset(v_rows as u32, e as u32) as u64;
                let tile_off = (((r >> 7) * n_k64) << 9) as u64;
                let sc_tile =
                    read_direct_slice(ring, df, loc.file_offset + sc_off + tile_off, n_k64 * 512)?;
                for g in 0..(e / 16) {
                    let local_idx =
                        ((g >> 2) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (g & 3);
                    let s = e4m3_to_f32_cpu(sc_tile[local_idx]) * scale;
                    for j in 0..8 {
                        let cb = code_bytes[g * 8 + j];
                        row_out[g * 16 + 2 * j] = E2M1_TABLE[(cb & 0x0f) as usize] * s;
                        row_out[g * 16 + 2 * j + 1] = E2M1_TABLE[(cb >> 4) as usize] * s;
                    }
                }
            }
        }
        Ok(row_out)
    }

    pub fn forward_tokens(&self, tokens: &[u32]) -> Result<MuseGlimmerForwardOutput, ModelError> {
        self.forward_tokens_inner(tokens, tokens.len(), &[], None)
    }

    pub fn forward_prefill_and_decode(
        &self,
        prompt: &[u32],
        decode_tokens: &[u32],
    ) -> Result<MuseGlimmerForwardOutput, ModelError> {
        let mut all = Vec::with_capacity(prompt.len() + decode_tokens.len());
        all.extend_from_slice(prompt);
        all.extend_from_slice(decode_tokens);
        self.forward_tokens_inner(&all, prompt.len(), &[], None)
    }

    pub fn forward_tokens_upto_layer(
        &self,
        tokens: &[u32],
        max_layers: usize,
    ) -> Result<MuseGlimmerForwardOutput, ModelError> {
        self.forward_tokens_inner(tokens, tokens.len(), &[], Some(max_layers))
    }

    pub fn forward_tokens_with_vision(
        &self,
        tokens: &[u32],
        vision_rows_by_pos: &[(usize, Vec<f32>)],
        max_layers_opt: Option<usize>,
    ) -> Result<MuseGlimmerForwardOutput, ModelError> {
        self.forward_tokens_inner(tokens, tokens.len(), vision_rows_by_pos, max_layers_opt)
    }

    fn forward_tokens_inner(
        &self,
        tokens: &[u32],
        prefill_rows: usize,
        vision_rows_by_pos: &[(usize, Vec<f32>)],
        max_layers_opt: Option<usize>,
    ) -> Result<MuseGlimmerForwardOutput, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig("empty token slice".to_string()));
        }
        let t_len = tokens.len();
        let e = self.cfg.hidden_size;
        let f = self.cfg.feed_forward_length;
        let qd = self.cfg.q_dim();
        let kd = self.cfg.kv_dim();
        let qg = self.cfg.qgkv_rows();
        let hd = self.cfg.head_dim;
        let n_head = self.cfg.num_q_heads;
        let n_kv = self.cfg.num_kv_heads;
        let gqa = n_head / n_kv;
        let attn_scale = self.cfg.attn_scale() as f64;
        let max_l = max_layers_opt
            .unwrap_or(self.cfg.block_count)
            .min(self.cfg.block_count);

        let mut x = vec![0.0f32; t_len * e];
        for (ti, &tok) in tokens.iter().enumerate() {
            if let Some((_, vrow)) = vision_rows_by_pos.iter().find(|(p, _)| *p == ti) {
                if vrow.len() != e {
                    return Err(ModelError::ShapeMismatch(format!(
                        "vision row len {} != {e}",
                        vrow.len()
                    )));
                }
                x[ti * e..(ti + 1) * e].copy_from_slice(vrow);
            } else {
                let raw = self.dequant_token_raw(tok)?;
                let normed = rms_norm_rows(&raw, 1, e, self.cfg.rms_eps, None);
                x[ti * e..(ti + 1) * e].copy_from_slice(&normed);
            }
        }

        let mut hidden_states = Vec::with_capacity(max_l);
        let tap_ids: Vec<usize> = self
            .cfg
            .dflash
            .as_ref()
            .map(|d| d.target_layer_ids.clone())
            .unwrap_or_default();
        let mut dacc = if !tap_ids.is_empty() {
            Some(vec![0.0f32; t_len * e])
        } else {
            None
        };

        for l in 0..max_l {
            let (
                attn_norm_w,
                post_attn_w,
                ffn_norm_w,
                post_ffw_w,
                qgkv_mat,
                o_mat,
                gate_mat,
                up_mat,
                down_mat,
            ) = match &self.src {
                WeightSource::Synthetic(sw) => {
                    let sl = &sw.layers[l];
                    let center = |v: &[u16]| -> Vec<f32> {
                        v.iter().map(|&u| 1.0 + bf16_to_f32(u)).collect()
                    };
                    (
                        center(&sl.attn_norm_bf16),
                        center(&sl.post_attn_norm_bf16),
                        center(&sl.ffn_norm_bf16),
                        center(&sl.post_ffw_norm_bf16),
                        sl.qgkv.clone(),
                        sl.attn_output.clone(),
                        sl.ffn_gate.clone(),
                        sl.ffn_up.clone(),
                        sl.ffn_down.clone(),
                    )
                }
                WeightSource::Basalt { .. } => {
                    let pfx = format!("blk.{l}");
                    (
                        self.read_bf16_as_f32(&format!("{pfx}.attn_norm.weight"), e, true)?,
                        self.read_bf16_as_f32(
                            &format!("{pfx}.post_attention_norm.weight"),
                            e,
                            true,
                        )?,
                        self.read_bf16_as_f32(&format!("{pfx}.ffn_norm.weight"), e, true)?,
                        self.read_bf16_as_f32(&format!("{pfx}.post_ffw_norm.weight"), e, true)?,
                        self.read_nvfp4_mat(&format!("{pfx}.attn_qgkv"), qg, e)?,
                        self.read_nvfp4_mat(&format!("{pfx}.attn_output"), e, qd)?,
                        self.read_nvfp4_mat(&format!("{pfx}.ffn_gate"), f, e)?,
                        self.read_nvfp4_mat(&format!("{pfx}.ffn_up"), f, e)?,
                        self.read_nvfp4_mat(&format!("{pfx}.ffn_down"), e, f)?,
                    )
                }
            };

            let act_attn = rms_norm_rows(&x, t_len, e, self.cfg.rms_eps, Some(&attn_norm_w));
            let qgkv = self.linear_w4_split(&act_attn, t_len, prefill_rows, &qgkv_mat);

            let rot_dim = self.cfg.layer_rotary_dim(l);
            let theta = self.cfg.layer_rope_theta(l);
            let is_swa = self.cfg.is_swa_layer(l);
            let win = self.cfg.sliding_window;

            let mut q_all = vec![0.0f32; t_len * qd];
            let mut k_all = vec![0.0f32; t_len * kd];
            let mut v_all = vec![0.0f32; t_len * kd];

            for pos in 0..t_len {
                let row = &qgkv[pos * qg..(pos + 1) * qg];
                for h in 0..n_head {
                    let q_src = &row[h * hd..(h + 1) * hd];
                    let mut q_norm = rms_norm_rows(q_src, 1, hd, self.cfg.rms_eps, None);
                    apply_neox_rope_head(&mut q_norm, rot_dim, pos, theta);
                    q_all[pos * qd + h * hd..pos * qd + (h + 1) * hd].copy_from_slice(&q_norm);
                }
                for kh in 0..n_kv {
                    let k_src = &row[2 * qd + kh * hd..2 * qd + (kh + 1) * hd];
                    let v_src = &row[2 * qd + kd + kh * hd..2 * qd + kd + (kh + 1) * hd];
                    let mut k_norm = rms_norm_rows(k_src, 1, hd, self.cfg.rms_eps, None);
                    apply_neox_rope_head(&mut k_norm, rot_dim, pos, theta);
                    k_all[pos * kd + kh * hd..pos * kd + (kh + 1) * hd].copy_from_slice(&k_norm);
                    v_all[pos * kd + kh * hd..pos * kd + (kh + 1) * hd].copy_from_slice(v_src);
                }
            }
            if is_swa || matches!(self.kv_dtype, DType::F16 | DType::Bf16) {
                quantize_fp16_kv_inplace(&mut k_all);
                quantize_fp16_kv_inplace(&mut v_all);
            } else {
                quantize_nvfp4_kv_inplace(&mut k_all);
                quantize_nvfp4_kv_inplace(&mut v_all);
            }

            let mut attn_out = vec![0.0f32; t_len * qd];
            for pos in 0..t_len {
                let key_lo = if is_swa && win > 0 && (pos + 1) > win {
                    pos + 1 - win
                } else {
                    0
                };
                let gate_row = &qgkv[pos * qg + qd..pos * qg + 2 * qd];
                for h in 0..n_head {
                    let kh = h / gqa;
                    let qh = &q_all[pos * qd + h * hd..pos * qd + (h + 1) * hd];
                    let span = pos + 1 - key_lo;
                    let mut scores = vec![0.0f64; span];
                    let mut mx = f64::NEG_INFINITY;
                    for (si, kp) in (key_lo..=pos).enumerate() {
                        let kh_vec = &k_all[kp * kd + kh * hd..kp * kd + (kh + 1) * hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (qh[d] as f64) * (kh_vec[d] as f64);
                        }
                        let s = dot * attn_scale;
                        scores[si] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut sum = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    for s in &mut scores {
                        *s = fp16_round_f32((*s * inv) as f32) as f64;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (si, kp) in (key_lo..=pos).enumerate() {
                            let vv = v_all[kp * kd + kh * hd + d] as f64;
                            acc += scores[si] * vv;
                        }
                        let g_val = gate_row[h * hd + d] as f64;
                        let sig = 1.0 / (1.0 + (-g_val).exp());
                        attn_out[pos * qd + h * hd + d] = (acc * sig) as f32;
                    }
                }
            }

            let mut tmp = self.linear_w4_split(&attn_out, t_len, prefill_rows, &o_mat);
            if let Some((ref abl, scale)) = self.abl4 {
                for pos in 0..t_len {
                    abl.apply_block_inplace(
                        l,
                        Abl4Site::Attn,
                        &mut tmp[pos * e..(pos + 1) * e],
                        scale,
                    )?;
                }
            }
            let tmp_post = rms_norm_rows(&tmp, t_len, e, self.cfg.post_rms_eps, Some(&post_attn_w));
            for i in 0..x.len() {
                x[i] += tmp_post[i];
            }

            let act_ffn = rms_norm_rows(&x, t_len, e, self.cfg.rms_eps, Some(&ffn_norm_w));
            let gate = self.linear_w4_split(&act_ffn, t_len, prefill_rows, &gate_mat);
            let up = self.linear_w4_split(&act_ffn, t_len, prefill_rows, &up_mat);
            let mut swiglu = vec![0.0f32; t_len * f];
            for i in 0..(t_len * f) {
                let gv = gate[i] as f64;
                let uv = up[i] as f64;
                swiglu[i] = ((gv / (1.0 + (-gv).exp())) * uv) as f32;
            }
            let mut mlp = self.linear_w4_split(&swiglu, t_len, prefill_rows, &down_mat);
            if let Some((ref abl, scale)) = self.abl4 {
                for pos in 0..t_len {
                    abl.apply_block_inplace(
                        l,
                        Abl4Site::Mlp,
                        &mut mlp[pos * e..(pos + 1) * e],
                        scale,
                    )?;
                }
            }
            let mlp_post = rms_norm_rows(&mlp, t_len, e, self.cfg.post_rms_eps, Some(&post_ffw_w));
            for i in 0..x.len() {
                x[i] += mlp_post[i];
            }

            if let Some(ref mut acc_buf) = dacc {
                for (j, &tap_l) in tap_ids.iter().enumerate() {
                    if tap_l == l {
                        let fc_mat = match &self.src {
                            WeightSource::Synthetic(sw) => {
                                sw.dflash.as_ref().map(|df| df.fc[j].clone())
                            }
                            WeightSource::Basalt { .. } => {
                                Some(self.read_nvfp4_mat(&format!("dflash.fc.{j}"), e, e)?)
                            }
                        };
                        if let Some(fc) = fc_mat {
                            let proj = self.linear_w4_split(&x, t_len, prefill_rows, &fc);
                            for i in 0..acc_buf.len() {
                                acc_buf[i] += proj[i];
                            }
                        }
                    }
                }
            }

            hidden_states.push(x.clone());
        }

        if max_l < self.cfg.block_count {
            return Ok(MuseGlimmerForwardOutput {
                hidden_states,
                final_hidden: x,
                all_logits: Vec::new(),
                last_logits: Vec::new(),
                dflash_context_dacc: dacc,
            });
        }

        let (out_norm_w, out_mat) = match &self.src {
            WeightSource::Synthetic(sw) => (
                sw.output_norm_bf16
                    .iter()
                    .map(|&u| bf16_to_f32(u))
                    .collect::<Vec<f32>>(),
                sw.output.clone(),
            ),
            WeightSource::Basalt { .. } => (
                self.read_bf16_as_f32("output_norm.weight", e, false)?,
                self.read_nvfp4_mat("output", self.cfg.vocab_rows, e)?,
            ),
        };

        let xn = rms_norm_rows(&x, t_len, e, self.cfg.rms_eps, Some(&out_norm_w));
        let xnq: Vec<f32> = if self.w4a4_act {
            xn.iter().map(|&v| bf16_round_f32(v)).collect()
        } else {
            xn
        };
        let hraw = nvfp4_linear_f32(
            &xnq,
            t_len,
            &out_mat.planes,
            self.cfg.vocab_rows,
            e,
            out_mat.scale,
        );
        let vs = self.cfg.vocab_size;
        let v_rows = self.cfg.vocab_rows;
        let mult = self.cfg.logit_multiplier;
        let cap = self.cfg.final_logit_softcapping;
        let mut all_logits = vec![0.0f32; t_len * vs];
        for ti in 0..t_len {
            for v in 0..vs {
                let raw = hraw[ti * v_rows + v] * mult;
                all_logits[ti * vs + v] = if cap > 0.0 {
                    cap * (raw / cap).tanh()
                } else {
                    raw
                };
            }
        }
        let last_logits = all_logits[(t_len - 1) * vs..t_len * vs].to_vec();

        Ok(MuseGlimmerForwardOutput {
            hidden_states,
            final_hidden: x,
            all_logits,
            last_logits,
            dflash_context_dacc: dacc,
        })
    }

    pub fn forward_dflash2_block(
        &self,
        context_dacc: &[f32],
        anchor_token: u32,
        depth: usize,
    ) -> Result<MuseGlimmerDraftOutput, ModelError> {
        let df_cfg = self
            .cfg
            .dflash
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("model has no dflash config".to_string()))?
            .clone();
        let e = self.cfg.hidden_size;
        if context_dacc.is_empty() || !context_dacc.len().is_multiple_of(e) {
            return Err(ModelError::InvalidConfig(
                "invalid context_dacc length for dflash2".to_string(),
            ));
        }
        let ctx_len = context_dacc.len() / e;
        let b_len = df_cfg.block_size;
        let eff_depth = depth.min(b_len.saturating_sub(1));
        if eff_depth == 0 {
            return Ok(MuseGlimmerDraftOutput {
                draft_tokens: Vec::new(),
                confidences: Vec::new(),
                raw_logits: Vec::new(),
            });
        }

        let qd = df_cfg.head_count * df_cfg.head_dim;
        let kd = df_cfg.head_count_kv * df_cfg.head_dim;
        let hd = df_cfg.head_dim;
        let gqa = df_cfg.head_count / df_cfg.head_count_kv;
        let groups = e / df_cfg.conv_group_size;
        let dyn_dim = 4 * groups;
        let df_eps = df_cfg.rms_eps;
        let theta = df_cfg.rope_theta as f32;

        let (hidden_norm_w, final_norm_w, sel_h_bf16, pred_bf16, succ_bf16, out_mat) =
            match &self.src {
                WeightSource::Synthetic(sw) => {
                    let df = sw.dflash.as_ref().ok_or_else(|| {
                        ModelError::InvalidConfig("missing synthetic dflash weights".to_string())
                    })?;
                    (
                        df.hidden_norm_bf16
                            .iter()
                            .map(|&u| bf16_to_f32(u))
                            .collect::<Vec<f32>>(),
                        df.norm_bf16
                            .iter()
                            .map(|&u| bf16_to_f32(u))
                            .collect::<Vec<f32>>(),
                        df.selector_hidden_bf16.clone(),
                        df.selector_pred_bf16.clone(),
                        df.selector_succ_bf16.clone(),
                        sw.output.clone(),
                    )
                }
                WeightSource::Basalt { .. } => (
                    self.read_bf16_as_f32("dflash.hidden_norm.weight", e, false)?,
                    self.read_bf16_as_f32("dflash.norm.weight", e, false)?,
                    self.read_bf16_vec("dflash.selector.hidden.weight", df_cfg.selector_rank * e)?,
                    self.read_bf16_vec(
                        "dflash.selector.pred",
                        self.cfg.vocab_size * df_cfg.selector_rank,
                    )?,
                    self.read_bf16_vec(
                        "dflash.selector.succ",
                        self.cfg.vocab_size * df_cfg.selector_rank,
                    )?,
                    self.read_nvfp4_mat("output", self.cfg.vocab_rows, e)?,
                ),
            };

        let mut ctx_norm = rms_norm_rows(context_dacc, ctx_len, e, df_eps, Some(&hidden_norm_w));
        if self.w4a4_act {
            let mut c0 = 0usize;
            while c0 < ctx_len {
                let rows = (ctx_len - c0).min(512);
                let sl = &mut ctx_norm[c0 * e..(c0 + rows) * e];
                if rows <= 32 {
                    for v in sl.iter_mut() {
                        *v = bf16_round_f32(*v);
                    }
                } else {
                    let q = quantize_nvfp4_act_rows_f32(sl, rows, e, 2);
                    sl.copy_from_slice(&q);
                }
                c0 += rows;
            }
        }
        let anchor_raw = self.dequant_token_raw(anchor_token)?;
        let mask_raw = self.dequant_token_raw(df_cfg.mask_token_id)?;
        let mut bx = vec![0.0f32; b_len * e];
        bx[0..e].copy_from_slice(&anchor_raw);
        for t in 1..b_len {
            bx[t * e..(t + 1) * e].copy_from_slice(&mask_raw);
        }

        let total_pos = ctx_len + b_len;
        let win_lo = if df_cfg.sliding_window > 0 && total_pos > df_cfg.sliding_window {
            total_pos - df_cfg.sliding_window
        } else {
            0
        };
        let scale = 1.0 / (hd as f64).sqrt();

        for dl in 0..df_cfg.block_count {
            let (
                attn_norm_w,
                ffn_norm_w,
                q_norm_w,
                k_norm_w,
                base_a,
                base_f,
                conv_a_bf16,
                conv_f_bf16,
                q_mat,
                k_mat,
                v_mat,
                o_mat,
                gate_mat,
                up_mat,
                down_mat,
            ) = match &self.src {
                WeightSource::Synthetic(sw) => {
                    let sl = &sw.dflash.as_ref().unwrap().layers[dl];
                    let to_f32 =
                        |v: &[u16]| -> Vec<f32> { v.iter().map(|&u| bf16_to_f32(u)).collect() };
                    (
                        to_f32(&sl.attn_norm_bf16),
                        to_f32(&sl.post_attn_norm_bf16),
                        to_f32(&sl.attn_q_norm_bf16),
                        to_f32(&sl.attn_k_norm_bf16),
                        to_f32(&sl.attn_conv_base_bf16),
                        to_f32(&sl.ffn_conv_base_bf16),
                        sl.attn_conv_weight_bf16.clone(),
                        sl.ffn_conv_weight_bf16.clone(),
                        sl.attn_q.clone(),
                        sl.attn_k.clone(),
                        sl.attn_v.clone(),
                        sl.attn_output.clone(),
                        sl.ffn_gate.clone(),
                        sl.ffn_up.clone(),
                        sl.ffn_down.clone(),
                    )
                }
                WeightSource::Basalt { .. } => {
                    let pfx = format!("dflash.blk.{dl}");
                    (
                        self.read_bf16_as_f32(&format!("{pfx}.attn_norm.weight"), e, false)?,
                        self.read_bf16_as_f32(
                            &format!("{pfx}.post_attention_norm.weight"),
                            e,
                            false,
                        )?,
                        self.read_bf16_as_f32(&format!("{pfx}.attn_q_norm.weight"), hd, false)?,
                        self.read_bf16_as_f32(&format!("{pfx}.attn_k_norm.weight"), hd, false)?,
                        self.read_bf16_as_f32(&format!("{pfx}.attn_conv.base"), 4 * e, false)?,
                        self.read_bf16_as_f32(&format!("{pfx}.ffn_conv.base"), 4 * e, false)?,
                        self.read_bf16_vec(&format!("{pfx}.attn_conv.weight"), dyn_dim * e)?,
                        self.read_bf16_vec(&format!("{pfx}.ffn_conv.weight"), dyn_dim * e)?,
                        self.read_nvfp4_mat(&format!("{pfx}.attn_q"), qd, e)?,
                        self.read_nvfp4_mat(&format!("{pfx}.attn_k"), kd, e)?,
                        self.read_nvfp4_mat(&format!("{pfx}.attn_v"), kd, e)?,
                        self.read_nvfp4_mat(&format!("{pfx}.attn_output"), e, qd)?,
                        self.read_nvfp4_mat(
                            &format!("{pfx}.ffn_gate"),
                            df_cfg.feed_forward_length,
                            e,
                        )?,
                        self.read_nvfp4_mat(
                            &format!("{pfx}.ffn_up"),
                            df_cfg.feed_forward_length,
                            e,
                        )?,
                        self.read_nvfp4_mat(
                            &format!("{pfx}.ffn_down"),
                            e,
                            df_cfg.feed_forward_length,
                        )?,
                    )
                }
            };

            let mut k_ring = vec![0.0f32; total_pos * kd];
            let mut v_ring = vec![0.0f32; total_pos * kd];
            let ck_raw = nvfp4_linear_f32(&ctx_norm, ctx_len, &k_mat.planes, kd, e, k_mat.scale);
            let cv_raw = nvfp4_linear_f32(&ctx_norm, ctx_len, &v_mat.planes, kd, e, v_mat.scale);
            for pos in 0..ctx_len {
                for kh in 0..df_cfg.head_count_kv {
                    let ks = &ck_raw[pos * kd + kh * hd..pos * kd + (kh + 1) * hd];
                    let mut kn = rms_norm_rows(ks, 1, hd, df_eps, Some(&k_norm_w));
                    apply_neox_rope_head(&mut kn, hd, pos, theta);
                    k_ring[pos * kd + kh * hd..pos * kd + (kh + 1) * hd].copy_from_slice(&kn);
                    v_ring[pos * kd + kh * hd..pos * kd + (kh + 1) * hd]
                        .copy_from_slice(&cv_raw[pos * kd + kh * hd..pos * kd + (kh + 1) * hd]);
                }
            }

            let xn = rms_norm_rows(&bx, b_len, e, df_eps, Some(&attn_norm_w));
            let dyn_a = bf16_linear_f32(&xn, b_len, &conv_a_bf16, dyn_dim, e);
            let mut bh = dyn_conv2_cpu(
                &xn,
                b_len,
                e,
                df_cfg.conv_group_size,
                &base_a,
                0,
                &dyn_a,
                dyn_dim,
                0,
            );
            if self.w4a4_act {
                for v in bh.iter_mut() {
                    *v = bf16_round_f32(*v);
                }
            }
            let bq_raw = nvfp4_linear_f32(&bh, b_len, &q_mat.planes, qd, e, q_mat.scale);
            let bk_raw = nvfp4_linear_f32(&bh, b_len, &k_mat.planes, kd, e, k_mat.scale);
            let bv_raw = nvfp4_linear_f32(&bh, b_len, &v_mat.planes, kd, e, v_mat.scale);

            let mut q_prep = vec![0.0f32; b_len * qd];
            for t in 0..b_len {
                let pos = ctx_len + t;
                for h in 0..df_cfg.head_count {
                    let qs = &bq_raw[t * qd + h * hd..t * qd + (h + 1) * hd];
                    let mut qn = rms_norm_rows(qs, 1, hd, df_eps, Some(&q_norm_w));
                    apply_neox_rope_head(&mut qn, hd, pos, theta);
                    q_prep[t * qd + h * hd..t * qd + (h + 1) * hd].copy_from_slice(&qn);
                }
                for kh in 0..df_cfg.head_count_kv {
                    let ks = &bk_raw[t * kd + kh * hd..t * kd + (kh + 1) * hd];
                    let mut kn = rms_norm_rows(ks, 1, hd, df_eps, Some(&k_norm_w));
                    apply_neox_rope_head(&mut kn, hd, pos, theta);
                    k_ring[pos * kd + kh * hd..pos * kd + (kh + 1) * hd].copy_from_slice(&kn);
                    v_ring[pos * kd + kh * hd..pos * kd + (kh + 1) * hd]
                        .copy_from_slice(&bv_raw[t * kd + kh * hd..t * kd + (kh + 1) * hd]);
                }
            }
            if self.w4a4_act {
                quantize_fp16_kv_inplace(&mut k_ring);
                quantize_fp16_kv_inplace(&mut v_ring);
            }

            let mut battn = vec![0.0f32; b_len * qd];
            let span = total_pos - win_lo;
            for t in 0..b_len {
                for h in 0..df_cfg.head_count {
                    let kh = h / gqa;
                    let qh = &q_prep[t * qd + h * hd..t * qd + (h + 1) * hd];
                    let mut scores = vec![0.0f64; span];
                    let mut mx = f64::NEG_INFINITY;
                    for (si, kp) in (win_lo..total_pos).enumerate() {
                        let kh_vec = &k_ring[kp * kd + kh * hd..kp * kd + (kh + 1) * hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (qh[d] as f64) * (kh_vec[d] as f64);
                        }
                        let s = dot * scale;
                        scores[si] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut sum = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    if self.w4a4_act {
                        for s in &mut scores {
                            *s = fp16_round_f32((*s * inv) as f32) as f64;
                        }
                    } else {
                        for s in &mut scores {
                            *s *= inv;
                        }
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (si, kp) in (win_lo..total_pos).enumerate() {
                            acc += scores[si] * (v_ring[kp * kd + kh * hd + d] as f64);
                        }
                        let out_v = acc as f32;
                        battn[t * qd + h * hd + d] = if self.w4a4_act {
                            bf16_round_f32(out_v)
                        } else {
                            out_v
                        };
                    }
                }
            }

            let bo = nvfp4_linear_f32(&battn, b_len, &o_mat.planes, e, qd, o_mat.scale);
            let post_a = dyn_conv2_cpu(
                &bo,
                b_len,
                e,
                df_cfg.conv_group_size,
                &base_a,
                2 * e,
                &dyn_a,
                dyn_dim,
                2 * groups,
            );
            for i in 0..bx.len() {
                bx[i] += post_a[i];
            }

            let xf = rms_norm_rows(&bx, b_len, e, df_eps, Some(&ffn_norm_w));
            let dyn_f = bf16_linear_f32(&xf, b_len, &conv_f_bf16, dyn_dim, e);
            let mut fh = dyn_conv2_cpu(
                &xf,
                b_len,
                e,
                df_cfg.conv_group_size,
                &base_f,
                0,
                &dyn_f,
                dyn_dim,
                0,
            );
            if self.w4a4_act {
                for v in fh.iter_mut() {
                    *v = bf16_round_f32(*v);
                }
            }
            let f_dim = df_cfg.feed_forward_length;
            let fg = nvfp4_linear_f32(&fh, b_len, &gate_mat.planes, f_dim, e, gate_mat.scale);
            let fu = nvfp4_linear_f32(&fh, b_len, &up_mat.planes, f_dim, e, up_mat.scale);
            let mut f_act = vec![0.0f32; b_len * f_dim];
            for i in 0..f_act.len() {
                let gv = fg[i] as f64;
                let uv = fu[i] as f64;
                let act = ((gv / (1.0 + (-gv).exp())) * uv) as f32;
                f_act[i] = if self.w4a4_act {
                    bf16_round_f32(act)
                } else {
                    act
                };
            }
            let fo = nvfp4_linear_f32(&f_act, b_len, &down_mat.planes, e, f_dim, down_mat.scale);
            let post_f = dyn_conv2_cpu(
                &fo,
                b_len,
                e,
                df_cfg.conv_group_size,
                &base_f,
                2 * e,
                &dyn_f,
                dyn_dim,
                2 * groups,
            );
            for i in 0..bx.len() {
                bx[i] += post_f[i];
            }
        }

        let n_drafts = b_len - 1;
        let mut dn = rms_norm_rows(&bx[e..], n_drafts, e, df_eps, Some(&final_norm_w));
        if self.w4a4_act {
            for v in dn.iter_mut() {
                *v = bf16_round_f32(*v);
            }
        }
        let hraw = nvfp4_linear_f32(
            &dn,
            n_drafts,
            &out_mat.planes,
            self.cfg.vocab_rows,
            e,
            out_mat.scale,
        );
        let sel = bf16_linear_f32(&dn, n_drafts, &sel_h_bf16, df_cfg.selector_rank, e);

        let vs = self.cfg.vocab_size;
        let v_rows = self.cfg.vocab_rows;
        let top_k = df_cfg.selector_top_k.min(vs);
        let rank = df_cfg.selector_rank;

        let mut draft_tokens = Vec::with_capacity(eff_depth);
        let mut confidences = Vec::with_capacity(eff_depth);
        let mut raw_logits = Vec::with_capacity(eff_depth * vs);
        let mut prev_id = anchor_token as usize;

        for p in 0..eff_depth {
            let row = &hraw[p * v_rows..p * v_rows + vs];
            raw_logits.extend_from_slice(row);
            let mut mx = f32::NEG_INFINITY;
            for &v in row {
                if v > mx {
                    mx = v;
                }
            }
            let mut sum_exp = 0.0f64;
            for &v in row {
                sum_exp += ((v - mx) as f64).exp();
            }
            let lse = (mx as f64) + sum_exp.ln();

            let mut used = vec![false; vs];
            let mut cands = Vec::with_capacity(top_k);
            for _ in 0..top_k {
                let mut bv = f32::NEG_INFINITY;
                let mut bi = usize::MAX;
                for (id, &v) in row.iter().enumerate() {
                    if !used[id] && (v > bv || (v == bv && id < bi)) {
                        bv = v;
                        bi = id;
                    }
                }
                if bi == usize::MAX {
                    break;
                }
                used[bi] = true;
                cands.push((bi, ((bv as f64) - lse) as f32));
            }

            let h_row = &sel[p * rank..(p + 1) * rank];
            let pr_row = &pred_bf16[prev_id * rank..(prev_id + 1) * rank];
            let mut scores = Vec::with_capacity(cands.len());
            let mut best_k = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (k_idx, &(cand_id, lp)) in cands.iter().enumerate() {
                let sr_row = &succ_bf16[cand_id * rank..(cand_id + 1) * rank];
                let mut dot = 0.0f32;
                for i in 0..rank {
                    let ph = bf16_to_f32(pr_row[i]) * h_row[i];
                    dot = ph.mul_add(bf16_to_f32(sr_row[i]), dot);
                }
                let sc = lp + dot;
                scores.push(sc);
                if sc > best_s {
                    best_s = sc;
                    best_k = k_idx;
                }
            }
            let mut z = 0.0f32;
            for &sc in &scores {
                z += (sc - best_s).exp();
            }
            let picked = cands[best_k].0 as u32;
            let conf = if z > 0.0 { 1.0 / z } else { 0.0 };
            draft_tokens.push(picked);
            confidences.push(conf);
            prev_id = picked as usize;
        }

        Ok(MuseGlimmerDraftOutput {
            draft_tokens,
            confidences,
            raw_logits,
        })
    }

    pub fn capture_trace(&self, tokens: &[u32]) -> Result<CapturedTrace, ModelError> {
        let out = self.forward_tokens(tokens)?;
        let layers = out
            .hidden_states
            .into_iter()
            .enumerate()
            .map(|(idx, hidden_state)| CapturedLayerOutput {
                layer_idx: idx as u32,
                hidden_state,
                router_logits: None,
                topk_ids: None,
            })
            .collect();
        Ok(CapturedTrace {
            model_id: self.cfg.model_id.clone(),
            prompt_tokens: tokens.to_vec(),
            hidden_size: self.cfg.hidden_size as u32,
            vocab_size: self.cfg.vocab_size as u32,
            layers,
            final_logits: out.last_logits,
        })
    }
}

pub fn make_synthetic_nvfp4_mat(rows: usize, cols: usize, scale: f32, seed: u64) -> NvFp4MatCpu {
    assert!(cols.is_multiple_of(64));
    let total_bytes = nvfp4_planes_bytes(rows as u32, cols as u32);
    let sc_off = nvfp4_planes_scale_offset(rows as u32, cols as u32);
    let mut planes = vec![0u8; total_bytes];
    let half_k = cols / 2;
    let n_k64 = cols / 64;
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_u8 = || -> u8 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st & 0xff) as u8
    };
    for r in 0..rows {
        for j in 0..half_k {
            let b = next_u8();
            let lo = (b & 0x03) | ((b & 0x10) >> 1);
            let hi = ((b >> 2) & 0x03) | ((b & 0x20) >> 2);
            planes[r * half_k + j] = lo | (hi << 4);
        }
        for g in 0..(cols / 16) {
            let idx = sc_off + nvfp4_plane_scale_index(r, g >> 2, n_k64, g & 3);
            let e_code = 0x30u8 + (next_u8() & 0x07);
            planes[idx] = e_code;
        }
    }
    NvFp4MatCpu {
        rows,
        cols,
        scale,
        planes,
    }
}

pub fn make_synthetic_muse_glimmer(
    block_count: usize,
    with_dflash: bool,
) -> (MuseGlimmerConfig, SyntheticMuseGlimmerWeights) {
    let hidden_size = 256usize;
    let feed_forward_length = 512usize;
    let vocab_size = 500usize;
    let vocab_rows = 512usize;
    let num_q_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 128usize;
    let sliding_window = 16usize;
    let sliding_window_pattern: Vec<bool> = (0..block_count).map(|l| l % 4 != 3).collect();

    let dflash_cfg = if with_dflash {
        let mut taps = Vec::new();
        for j in 0..5 {
            taps.push((j * block_count) / 5);
        }
        Some(MuseGlimmerDFlashConfig {
            block_count: 2,
            feed_forward_length: 512,
            head_count: 4,
            head_count_kv: 2,
            head_dim: 128,
            rms_eps: 1e-5,
            rope_theta: 10_000_000.0,
            block_size: 8,
            sliding_window: 32,
            mask_token_id: 499,
            conv_kernel: 2,
            conv_group_size: 64,
            selector_rank: 64,
            selector_top_k: 16,
            target_layer_ids: taps,
        })
    } else {
        None
    };

    let cfg = MuseGlimmerConfig {
        model_id: "synthetic-muse-glimmer".to_string(),
        context_length: 512,
        hidden_size,
        feed_forward_length,
        block_count,
        vocab_size,
        vocab_rows,
        num_q_heads,
        num_kv_heads,
        head_dim,
        sliding_window,
        sliding_window_pattern,
        q_scale: 1.0,
        rms_eps: 1e-5,
        post_rms_eps: 1e-8,
        rope_theta_swa: 500_000.0,
        rope_theta_full: 500_000.0,
        rope_dim_full: 0,
        logit_multiplier: 0.196_116_13,
        final_logit_softcapping: 20.0,
        bos_token_id: 1,
        eos_token_ids: vec![2, 3],
        patch_token_id: 498,
        dflash: dflash_cfg.clone(),
        vision: None,
    };

    let mk_bf16 = |len: usize, base: f32, step: f32, seed: usize| -> Vec<u16> {
        (0..len)
            .map(|i| {
                let v = base + (((i * 7 + seed * 13) % 19) as f32 - 9.0) * step;
                f32_to_bf16_bits_rn(v)
            })
            .collect()
    };

    let token_embd = make_synthetic_nvfp4_mat(vocab_rows, hidden_size, 0.08, 101);
    let output_norm_bf16 = mk_bf16(hidden_size, 1.0, 0.02, 202);
    let output = make_synthetic_nvfp4_mat(vocab_rows, hidden_size, 0.06, 303);

    let qd = cfg.q_dim();
    let qg = cfg.qgkv_rows();
    let mut layers = Vec::with_capacity(block_count);
    for l in 0..block_count {
        let s = (l as u64 + 1) * 1009;
        layers.push(SyntheticMuseGlimmerLayer {
            attn_norm_bf16: mk_bf16(hidden_size, 0.0, 0.03, l * 4 + 1),
            post_attn_norm_bf16: mk_bf16(hidden_size, -0.85, 0.008, l * 4 + 2),
            ffn_norm_bf16: mk_bf16(hidden_size, 0.0, 0.03, l * 4 + 3),
            post_ffw_norm_bf16: mk_bf16(hidden_size, -0.85, 0.008, l * 4 + 4),
            qgkv: make_synthetic_nvfp4_mat(qg, hidden_size, 0.04, s + 1),
            attn_output: make_synthetic_nvfp4_mat(hidden_size, qd, 0.04, s + 2),
            ffn_gate: make_synthetic_nvfp4_mat(feed_forward_length, hidden_size, 0.04, s + 3),
            ffn_up: make_synthetic_nvfp4_mat(feed_forward_length, hidden_size, 0.04, s + 4),
            ffn_down: make_synthetic_nvfp4_mat(hidden_size, feed_forward_length, 0.04, s + 5),
            in_gate_up_scale: 0.05,
            in_down_scale: 0.05,
        });
    }

    let dflash = dflash_cfg.map(|dfc| {
        let fc: Vec<NvFp4MatCpu> = (0..5)
            .map(|j| make_synthetic_nvfp4_mat(hidden_size, hidden_size, 0.03, 9000 + j as u64 * 37))
            .collect();
        let groups = hidden_size / dfc.conv_group_size;
        let dyn_dim = 4 * groups;
        let df_qd = dfc.head_count * dfc.head_dim;
        let df_kd = dfc.head_count_kv * dfc.head_dim;
        let mut df_layers = Vec::with_capacity(dfc.block_count);
        for dl in 0..dfc.block_count {
            let s = 20_000 + (dl as u64) * 503;
            df_layers.push(SyntheticMuseGlimmerDFlashLayer {
                attn_norm_bf16: mk_bf16(hidden_size, 1.0, 0.02, 100 + dl),
                post_attn_norm_bf16: mk_bf16(hidden_size, 1.0, 0.02, 200 + dl),
                attn_q_norm_bf16: mk_bf16(dfc.head_dim, 1.0, 0.02, 300 + dl),
                attn_k_norm_bf16: mk_bf16(dfc.head_dim, 1.0, 0.02, 400 + dl),
                attn_conv_base_bf16: mk_bf16(4 * hidden_size, 0.25, 0.02, 500 + dl),
                ffn_conv_base_bf16: mk_bf16(4 * hidden_size, 0.25, 0.02, 600 + dl),
                attn_conv_weight_bf16: mk_bf16(dyn_dim * hidden_size, 0.0, 0.01, 700 + dl),
                ffn_conv_weight_bf16: mk_bf16(dyn_dim * hidden_size, 0.0, 0.01, 800 + dl),
                attn_q: make_synthetic_nvfp4_mat(df_qd, hidden_size, 0.04, s + 1),
                attn_k: make_synthetic_nvfp4_mat(df_kd, hidden_size, 0.04, s + 2),
                attn_v: make_synthetic_nvfp4_mat(df_kd, hidden_size, 0.04, s + 3),
                attn_output: make_synthetic_nvfp4_mat(hidden_size, df_qd, 0.04, s + 4),
                ffn_gate: make_synthetic_nvfp4_mat(
                    dfc.feed_forward_length,
                    hidden_size,
                    0.04,
                    s + 5,
                ),
                ffn_up: make_synthetic_nvfp4_mat(dfc.feed_forward_length, hidden_size, 0.04, s + 6),
                ffn_down: make_synthetic_nvfp4_mat(
                    hidden_size,
                    dfc.feed_forward_length,
                    0.04,
                    s + 7,
                ),
            });
        }
        SyntheticMuseGlimmerDFlash {
            fc,
            hidden_norm_bf16: mk_bf16(hidden_size, 1.0, 0.02, 910),
            norm_bf16: mk_bf16(hidden_size, 1.0, 0.02, 911),
            selector_hidden_bf16: mk_bf16(dfc.selector_rank * hidden_size, 0.0, 0.01, 912),
            selector_pred_bf16: mk_bf16(vocab_size * dfc.selector_rank, 0.0, 0.01, 913),
            selector_succ_bf16: mk_bf16(vocab_size * dfc.selector_rank, 0.0, 0.01, 914),
            layers: df_layers,
        }
    });

    (
        cfg,
        SyntheticMuseGlimmerWeights {
            token_embd,
            output_norm_bf16,
            output,
            layers,
            dflash,
        },
    )
}

pub fn write_synthetic_muse_glimmer_basalt(
    dir: &Path,
    cfg: &MuseGlimmerConfig,
    w: &SyntheticMuseGlimmerWeights,
) -> Result<PathBuf, ModelError> {
    fs::create_dir_all(dir)?;
    let mut gguf_payload: Vec<u8> = Vec::new();
    let mut tensor_entries: Vec<String> = Vec::new();

    let push_raw = |payload: &mut Vec<u8>,
                    entries: &mut Vec<String>,
                    name: &str,
                    type_id: u32,
                    shape: &[usize],
                    bytes: &[u8]| {
        let off = align_up_usize(payload.len(), BASALT_TENSOR_ALIGN as usize);
        payload.resize(off, 0);
        payload.extend_from_slice(bytes);
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{name}\":{{\"type_id\":{type_id},\"shape\":[{shape_str}],\"offset\":{off},\"bytes\":{}}}",
            bytes.len()
        ));
    };

    let push_bf16 = |payload: &mut Vec<u8>,
                     entries: &mut Vec<String>,
                     name: &str,
                     shape: &[usize],
                     vals: &[u16]| {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        for &u in vals {
            raw.extend_from_slice(&u.to_le_bytes());
        }
        push_raw(payload, entries, name, 30, shape, &raw);
    };

    let push_f32_scalar =
        |payload: &mut Vec<u8>, entries: &mut Vec<String>, name: &str, val: f32| {
            push_raw(payload, entries, name, 0, &[1], &val.to_le_bytes());
        };

    let push_nvfp4 =
        |payload: &mut Vec<u8>, entries: &mut Vec<String>, prefix: &str, mat: &NvFp4MatCpu| {
            push_raw(
                payload,
                entries,
                &format!("{prefix}.weight"),
                45,
                &[mat.cols, mat.rows],
                &mat.planes,
            );
            push_f32_scalar(payload, entries, &format!("{prefix}.scale"), mat.scale);
        };

    push_nvfp4(
        &mut gguf_payload,
        &mut tensor_entries,
        "token_embd",
        &w.token_embd,
    );
    push_bf16(
        &mut gguf_payload,
        &mut tensor_entries,
        "output_norm.weight",
        &[cfg.hidden_size],
        &w.output_norm_bf16,
    );
    push_nvfp4(&mut gguf_payload, &mut tensor_entries, "output", &w.output);

    for (l, sl) in w.layers.iter().enumerate() {
        let pfx = format!("blk.{l}");
        push_bf16(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.attn_norm.weight"),
            &[cfg.hidden_size],
            &sl.attn_norm_bf16,
        );
        push_bf16(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.post_attention_norm.weight"),
            &[cfg.hidden_size],
            &sl.post_attn_norm_bf16,
        );
        push_bf16(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.ffn_norm.weight"),
            &[cfg.hidden_size],
            &sl.ffn_norm_bf16,
        );
        push_bf16(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.post_ffw_norm.weight"),
            &[cfg.hidden_size],
            &sl.post_ffw_norm_bf16,
        );
        push_nvfp4(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.attn_qgkv"),
            &sl.qgkv,
        );
        push_nvfp4(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.attn_output"),
            &sl.attn_output,
        );
        push_nvfp4(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.ffn_gate"),
            &sl.ffn_gate,
        );
        push_nvfp4(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.ffn_up"),
            &sl.ffn_up,
        );
        push_nvfp4(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.ffn_down"),
            &sl.ffn_down,
        );
        push_f32_scalar(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.ffn_gate.in_scale"),
            sl.in_gate_up_scale,
        );
        push_f32_scalar(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.ffn_up.in_scale"),
            sl.in_gate_up_scale,
        );
        push_f32_scalar(
            &mut gguf_payload,
            &mut tensor_entries,
            &format!("{pfx}.ffn_down.in_scale"),
            sl.in_down_scale,
        );
    }

    if let (Some(dfc), Some(dfw)) = (&cfg.dflash, &w.dflash) {
        for (j, fc) in dfw.fc.iter().enumerate() {
            push_nvfp4(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("dflash.fc.{j}"),
                fc,
            );
        }
        push_bf16(
            &mut gguf_payload,
            &mut tensor_entries,
            "dflash.hidden_norm.weight",
            &[cfg.hidden_size],
            &dfw.hidden_norm_bf16,
        );
        push_bf16(
            &mut gguf_payload,
            &mut tensor_entries,
            "dflash.norm.weight",
            &[cfg.hidden_size],
            &dfw.norm_bf16,
        );
        push_bf16(
            &mut gguf_payload,
            &mut tensor_entries,
            "dflash.selector.hidden.weight",
            &[cfg.hidden_size, dfc.selector_rank],
            &dfw.selector_hidden_bf16,
        );
        push_bf16(
            &mut gguf_payload,
            &mut tensor_entries,
            "dflash.selector.pred",
            &[dfc.selector_rank, cfg.vocab_size],
            &dfw.selector_pred_bf16,
        );
        push_bf16(
            &mut gguf_payload,
            &mut tensor_entries,
            "dflash.selector.succ",
            &[dfc.selector_rank, cfg.vocab_size],
            &dfw.selector_succ_bf16,
        );
        let dyn_dim = 4 * (cfg.hidden_size / dfc.conv_group_size);
        for (dl, sl) in dfw.layers.iter().enumerate() {
            let pfx = format!("dflash.blk.{dl}");
            push_nvfp4(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.attn_q"),
                &sl.attn_q,
            );
            push_nvfp4(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.attn_k"),
                &sl.attn_k,
            );
            push_nvfp4(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.attn_v"),
                &sl.attn_v,
            );
            push_nvfp4(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.attn_output"),
                &sl.attn_output,
            );
            push_nvfp4(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.ffn_gate"),
                &sl.ffn_gate,
            );
            push_nvfp4(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.ffn_up"),
                &sl.ffn_up,
            );
            push_nvfp4(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.ffn_down"),
                &sl.ffn_down,
            );
            push_bf16(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.attn_conv.weight"),
                &[cfg.hidden_size, dyn_dim],
                &sl.attn_conv_weight_bf16,
            );
            push_bf16(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.ffn_conv.weight"),
                &[cfg.hidden_size, dyn_dim],
                &sl.ffn_conv_weight_bf16,
            );
            push_bf16(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.attn_norm.weight"),
                &[cfg.hidden_size],
                &sl.attn_norm_bf16,
            );
            push_bf16(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.post_attention_norm.weight"),
                &[cfg.hidden_size],
                &sl.post_attn_norm_bf16,
            );
            push_bf16(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.attn_q_norm.weight"),
                &[dfc.head_dim],
                &sl.attn_q_norm_bf16,
            );
            push_bf16(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.attn_k_norm.weight"),
                &[dfc.head_dim],
                &sl.attn_k_norm_bf16,
            );
            push_bf16(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.attn_conv.base"),
                &[4 * cfg.hidden_size],
                &sl.attn_conv_base_bf16,
            );
            push_bf16(
                &mut gguf_payload,
                &mut tensor_entries,
                &format!("{pfx}.ffn_conv.base"),
                &[4 * cfg.hidden_size],
                &sl.ffn_conv_base_bf16,
            );
        }
    }

    let pat_str = cfg
        .sliding_window_pattern
        .iter()
        .map(|&b| if b { "true" } else { "false" })
        .collect::<Vec<_>>()
        .join(",");
    let eos0 = cfg.eos_token_ids.first().copied().unwrap_or(200_001);

    let mut kv_str = String::new();
    let _ = write!(
        kv_str,
        "\"general.architecture\":\"museglimmer\",\
         \"museglimmer.context_length\":{},\
         \"museglimmer.embedding_length\":{},\
         \"museglimmer.feed_forward_length\":{},\
         \"museglimmer.block_count\":{},\
         \"museglimmer.vocab_size\":{},\
         \"museglimmer.attention.head_count\":{},\
         \"museglimmer.attention.head_count_kv\":{},\
         \"museglimmer.attention.key_length\":{},\
         \"museglimmer.attention.value_length\":{},\
         \"museglimmer.attention.sliding_window\":{},\
         \"museglimmer.attention.sliding_window_pattern\":[{}],\
         \"museglimmer.attention.q_scale\":{:?},\
         \"museglimmer.attention.layer_norm_rms_epsilon\":{:?},\
         \"museglimmer.attention.post_norm_epsilon\":{:?},\
         \"museglimmer.rope.freq_base\":{:?},\
         \"museglimmer.output_multiplier\":{:?},\
         \"museglimmer.final_logit_softcapping\":{:?},\
         \"tokenizer.ggml.bos_token_id\":{},\
         \"tokenizer.ggml.eos_token_id\":{},\
         \"museglimmer.image_token_id\":{}",
        cfg.context_length,
        cfg.hidden_size,
        cfg.feed_forward_length,
        cfg.block_count,
        cfg.vocab_size,
        cfg.num_q_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.head_dim,
        cfg.sliding_window,
        pat_str,
        cfg.q_scale as f64,
        cfg.rms_eps,
        cfg.post_rms_eps,
        cfg.rope_theta_swa,
        cfg.logit_multiplier as f64,
        cfg.final_logit_softcapping as f64,
        cfg.bos_token_id,
        eos0,
        cfg.patch_token_id,
    );

    if let Some(ref dfc) = cfg.dflash {
        let taps_str = dfc
            .target_layer_ids
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let _ = write!(
            kv_str,
            ",\"museglimmer.dflash.block_count\":{},\
             \"museglimmer.dflash.feed_forward_length\":{},\
             \"museglimmer.dflash.attention.head_count\":{},\
             \"museglimmer.dflash.attention.head_count_kv\":{},\
             \"museglimmer.dflash.attention.key_length\":{},\
             \"museglimmer.dflash.attention.layer_norm_rms_epsilon\":{:?},\
             \"museglimmer.dflash.rope.freq_base\":{:?},\
             \"museglimmer.dflash.block_size\":{},\
             \"museglimmer.dflash.sliding_window\":{},\
             \"museglimmer.dflash.mask_token_id\":{},\
             \"museglimmer.dflash.conv_kernel\":{},\
             \"museglimmer.dflash.conv_group\":{},\
             \"museglimmer.dflash.selector_rank\":{},\
             \"museglimmer.dflash.selector_top_k\":{},\
             \"museglimmer.dflash.target_layers\":[{}]",
            dfc.block_count,
            dfc.feed_forward_length,
            dfc.head_count,
            dfc.head_count_kv,
            dfc.head_dim,
            dfc.rms_eps,
            dfc.rope_theta,
            dfc.block_size,
            dfc.sliding_window,
            dfc.mask_token_id,
            dfc.conv_kernel,
            dfc.conv_group_size,
            dfc.selector_rank,
            dfc.selector_top_k,
            taps_str,
        );
    }

    let tensors_str = tensor_entries.join(",");
    let meta_str = format!(
        "{{\"format\":\"basalt\",\"version\":1,\"name\":\"{}\",\"arch\":\"museglimmer\",\"gguf_kv\":{{{kv_str}}},\"tensors\":{{{tensors_str}}}}}",
        cfg.model_id
    );
    let meta_bytes = meta_str.into_bytes();

    let off0 = BASALT_SECTION_ALIGN as usize;
    let off1 = align_up_usize(off0 + gguf_payload.len(), BASALT_SECTION_ALIGN as usize);
    let total_len = off1 + meta_bytes.len();
    let sections = [
        ("gguf", off0 as u64, gguf_payload.as_slice()),
        ("meta", off1 as u64, meta_bytes.as_slice()),
    ];

    let mut file_buf = vec![0u8; total_len];
    file_buf[0..8].copy_from_slice(&BASALT_MAGIC);
    file_buf[8..12].copy_from_slice(&2u32.to_le_bytes());
    file_buf[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    file_buf[16..24].copy_from_slice(&(total_len as u64).to_le_bytes());
    for (i, &(name, offset, data)) in sections.iter().enumerate() {
        let entry_off = BASALT_FILE_HEADER_BYTES + i * BASALT_SECTION_ENTRY_BYTES;
        file_buf[entry_off..entry_off + name.len()].copy_from_slice(name.as_bytes());
        file_buf[entry_off + 64..entry_off + 72].copy_from_slice(&offset.to_le_bytes());
        file_buf[entry_off + 72..entry_off + 80]
            .copy_from_slice(&(data.len() as u64).to_le_bytes());
        file_buf[entry_off + 80..entry_off + 112].copy_from_slice(&sha256(data));
        file_buf[offset as usize..offset as usize + data.len()].copy_from_slice(data);
    }

    let path = dir.join("synthetic_muse_glimmer.basalt");
    fs::write(&path, &file_buf)?;
    Ok(path)
}

#[allow(dead_code)]
fn _assert_dtype_used(_: DType) {}
