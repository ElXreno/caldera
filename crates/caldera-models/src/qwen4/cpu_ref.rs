use crate::{CapturedLayerOutput, CapturedTrace, ModelError};
use caldera_cpu::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use caldera_formats::{
    Abl4File, BASALT_FILE_HEADER_BYTES, BASALT_HEADER_BYTES, BASALT_MAGIC,
    BASALT_SECTION_ENTRY_BYTES, BASALT_TYPE_IQ4_NL, BASALT_TYPE_STQ_P1_N64, BasaltFile,
    Qwen4DenseI8Tensor, Qwen4DenseIndexEntry, Qwen4HcFp8Tensor, Qwen4PackMeta, fp8_e4m3_to_f32,
    parse_qwen4_dense_index, sha256,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Qwen4LayerKind {
    Gdn,
    Qsa,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4DFlash2Config {
    pub layers: usize,
    pub block: usize,
    pub mask_token_id: u32,
    pub target_layers: Vec<usize>,
    pub window: usize,
    pub causal: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff_size: usize,
    pub rope_theta: f64,
    pub eps: f64,
    pub conv_group: usize,
    pub rank: usize,
    pub top_k: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4Config {
    pub model_name: String,
    pub num_layers: usize,
    pub layer_kinds: Vec<Qwen4LayerKind>,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub rotary_dim: usize,
    pub mrope_sections: [usize; 4],
    pub hc_count: usize,
    pub hc_lr: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub expert_ff_size: usize,
    pub shared_ff_size: usize,
    pub expert_weights_norm: bool,
    pub gdn_v_heads: usize,
    pub gdn_qk_heads: usize,
    pub gdn_head_dim: usize,
    pub gdn_conv_kernel: usize,
    pub qsa_q_heads: usize,
    pub qsa_kv_heads: usize,
    pub qsa_head_dim: usize,
    pub qsa_idx_heads: usize,
    pub qsa_idx_dim: usize,
    pub qsa_idx_top_k: usize,
    pub qsa_block_size: usize,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ple_multipliers: [u64; 3],
    pub ple_head_vocab_sizes: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub add_bos_token: bool,
    pub dflash2: Option<Qwen4DFlash2Config>,
    pub has_vision: bool,
}

impl Qwen4Config {
    pub fn from_pack_meta(pm: &Qwen4PackMeta) -> Result<Self, ModelError> {
        if pm.block_count == 0 || pm.recurrent_layers.len() != pm.block_count {
            return Err(ModelError::InvalidConfig(format!(
                "invalid qwen4exp block_count={} recurrent_layers={}",
                pm.block_count,
                pm.recurrent_layers.len()
            )));
        }
        let layer_kinds: Vec<Qwen4LayerKind> = pm
            .recurrent_layers
            .iter()
            .map(|&rec| {
                if rec {
                    Qwen4LayerKind::Gdn
                } else {
                    Qwen4LayerKind::Qsa
                }
            })
            .collect();
        let mut ple_multipliers = [0u64; 3];
        for (i, &m) in pm.ple_multipliers.iter().take(3).enumerate() {
            ple_multipliers[i] = m;
        }
        let dflash2 = pm.dflash2.as_ref().map(|df| Qwen4DFlash2Config {
            layers: df.layers,
            block: df.block,
            mask_token_id: df.mask_token_id,
            target_layers: df.target_layers.clone(),
            window: df.window,
            causal: df.causal,
            heads: df.heads,
            kv_heads: df.kv_heads,
            head_dim: df.head_dim,
            ff_size: df.ff,
            rope_theta: df.rope_theta,
            eps: df.eps,
            conv_group: df.conv_group,
            rank: df.rank,
            top_k: df.top_k,
        });
        Ok(Self {
            model_name: pm.name.clone(),
            num_layers: pm.block_count,
            layer_kinds,
            hidden_size: pm.embedding_length,
            vocab_size: pm.vocab_size,
            context_length: pm.context_length,
            rms_eps: pm.rms_eps,
            rope_theta: pm.rope_freq_base,
            rotary_dim: pm.rope_dim,
            mrope_sections: pm.rope_sections,
            hc_count: pm.hc_count,
            hc_lr: pm.hc_low_rank,
            num_experts: pm.expert_count,
            top_k: pm.expert_used_count,
            expert_ff_size: pm.expert_feed_forward_length,
            shared_ff_size: pm.expert_shared_feed_forward_length,
            expert_weights_norm: pm.expert_weights_norm,
            gdn_v_heads: pm.ssm_time_step_rank,
            gdn_qk_heads: pm.ssm_group_count,
            gdn_head_dim: pm.ssm_state_size,
            gdn_conv_kernel: pm.ssm_conv_kernel,
            qsa_q_heads: pm.attn_head_count,
            qsa_kv_heads: pm.attn_head_count_kv,
            qsa_head_dim: pm.attn_key_length,
            qsa_idx_heads: pm.idx_head_count,
            qsa_idx_dim: pm.idx_key_length,
            qsa_idx_top_k: pm.idx_top_k,
            qsa_block_size: 4,
            ple_layers: pm.ple_layers.clone(),
            ple_ngram_size: pm.ple_ngram_size,
            ple_heads_per_ngram: pm.ple_heads_per_ngram,
            ple_head_dim: pm.ple_dim_per_head,
            ple_conv_kernel: pm.ple_conv_kernel,
            ple_eos_token_id: pm.ple_eos_token_id,
            ple_image_token_id: pm.ple_image_token_id,
            ple_multipliers,
            ple_head_vocab_sizes: pm.ple_head_vocab_sizes.clone(),
            ple_head_offsets: pm.ple_head_offsets.clone(),
            bos_token_id: pm.bos_token_id,
            eos_token_id: pm.eos_token_id,
            add_bos_token: pm.add_bos_token,
            dflash2,
            has_vision: pm.vision_mmproj_section.is_some(),
        })
    }

    pub fn from_basalt(bf: &BasaltFile) -> Result<Self, ModelError> {
        let meta = bf
            .meta
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("missing basalt meta".into()))?;
        let pm = meta.qwen4_config()?;
        Self::from_pack_meta(&pm)
    }

    pub fn synthetic_tiny() -> Self {
        Self {
            model_name: "Qwen4-Synthetic-Tiny".to_string(),
            num_layers: 4,
            layer_kinds: vec![
                Qwen4LayerKind::Gdn,
                Qwen4LayerKind::Gdn,
                Qwen4LayerKind::Gdn,
                Qwen4LayerKind::Qsa,
            ],
            hidden_size: 256,
            vocab_size: 256,
            context_length: 4096,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
            rotary_dim: 64,
            mrope_sections: [11, 11, 10, 0],
            hc_count: 4,
            hc_lr: 64,
            num_experts: 8,
            top_k: 2,
            expert_ff_size: 128,
            shared_ff_size: 128,
            expert_weights_norm: true,
            gdn_v_heads: 2,
            gdn_qk_heads: 1,
            gdn_head_dim: 128,
            gdn_conv_kernel: 4,
            qsa_q_heads: 2,
            qsa_kv_heads: 1,
            qsa_head_dim: 256,
            qsa_idx_heads: 2,
            qsa_idx_dim: 128,
            qsa_idx_top_k: 8,
            qsa_block_size: 4,
            ple_layers: vec![1, 2],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 1,
            ple_head_dim: 128,
            ple_conv_kernel: 4,
            ple_eos_token_id: 2,
            ple_image_token_id: 4,
            ple_multipliers: [42101, 57601, 72533],
            ple_head_vocab_sizes: vec![67, 71],
            ple_head_offsets: vec![0, 67],
            bos_token_id: 1,
            eos_token_id: 2,
            add_bos_token: false,
            dflash2: Some(Qwen4DFlash2Config {
                layers: 2,
                block: 4,
                mask_token_id: 3,
                target_layers: vec![1, 2],
                window: 64,
                causal: true,
                heads: 2,
                kv_heads: 1,
                head_dim: 128,
                ff_size: 256,
                rope_theta: 10_000_000.0,
                eps: 1e-6,
                conv_group: 16,
                rank: 64,
                top_k: 8,
            }),
            has_vision: false,
        }
    }

    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    pub fn ple_num_heads(&self) -> usize {
        self.ple_ngram_size.saturating_sub(1) * self.ple_heads_per_ngram
    }

    pub fn ple_total_dim(&self) -> usize {
        self.ple_num_heads() * self.ple_head_dim
    }

    pub fn gdn_conv_channels(&self) -> usize {
        (2 * self.gdn_qk_heads + self.gdn_v_heads) * self.gdn_head_dim
    }

    pub fn gdn_inner_size(&self) -> usize {
        self.gdn_v_heads * self.gdn_head_dim
    }

    pub fn is_qsa_layer(&self, layer: usize) -> bool {
        self.layer_kinds.get(layer) == Some(&Qwen4LayerKind::Qsa)
    }

    pub fn num_gdn_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == Qwen4LayerKind::Gdn)
            .count()
    }

    pub fn num_qsa_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == Qwen4LayerKind::Qsa)
            .count()
    }

    pub fn expert_blob_bytes(&self) -> usize {
        let gu_mat_bytes = (self.expert_ff_size / 16) * (self.hidden_size / 16) * 128;
        let tail_bytes = 6 * (self.hidden_size + self.expert_ff_size);
        3 * gu_mat_bytes + tail_bytes
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4ForwardOutput {
    pub logits: Vec<f32>,
    pub final_hidden: Vec<f32>,
    pub layers: Vec<CapturedLayerOutput>,
    pub dflash2_taps: Vec<f32>,
}

const IQ4_NL_VALUES: [i32; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

fn rms_norm_f32(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut sq = 0.0f64;
    for &v in x {
        sq += (v as f64) * (v as f64);
    }
    let inv = ((sq / (n as f64)) as f32 + eps).sqrt().recip();
    x.iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| xi * inv * wi)
        .collect()
}

fn pair_bits_n64_cpu(cw: u16) -> (f32, f32) {
    let prod = (cw as u32).wrapping_mul(0xE2C7_FC0Du32);
    let h0 = prod & 0x8F40_8FA0u32;
    let h1 = prod.rotate_left(3) & 0x8FC9_8F11u32;
    let b0 = h0.to_le_bytes();
    let b1 = h1.to_le_bytes();
    let lo_a = u16::from_le_bytes([b0[0], b0[1]]);
    let hi_a = u16::from_le_bytes([b0[2], b0[3]]);
    let lo_b = u16::from_le_bytes([b1[0], b1[1]]);
    let hi_b = u16::from_le_bytes([b1[2], b1[3]]);
    let scale = f16_to_f32(0x6c00);
    let s0 = f16_to_f32(f32_to_f16(f16_to_f32(lo_a) + f16_to_f32(hi_a)));
    let s1 = f16_to_f32(f32_to_f16(f16_to_f32(lo_b) + f16_to_f32(hi_b)));
    (
        f16_to_f32(f32_to_f16(s0 * scale)),
        f16_to_f32(f32_to_f16(s1 * scale)),
    )
}

fn decode_stq_p1_n64_tile16x16(tile_bytes: &[u8]) -> [f32; 256] {
    let mut words = [0u32; 32];
    for i in 0..32 {
        words[i] = u32::from_le_bytes(tile_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
    }
    let mut out = [0.0f32; 256];
    for j in 0..128usize {
        let e = 8 * (j + 1);
        let hi = (e - 1) / 32;
        let lo = (hi + 31) % 32;
        let v64 = ((words[lo] as u64) << 32) | (words[hi] as u64);
        let cw = (v64 >> ((hi + 1) * 32 - e)) as u16;
        let (w0, w1) = pair_bits_n64_cpu(cw);
        let in_col = 2 * ((j / 4) % 4) + 8 * (j % 2);
        let out_row = (j / 16) + 8 * ((j % 4) / 2);
        out[out_row * 16 + in_col] = w0;
        out[out_row * 16 + in_col + 1] = w1;
    }
    out
}

fn fwht128_inplace(v: &mut [f32]) {
    let mut len = 1usize;
    while len < 128 {
        let mut base = 0usize;
        while base < 128 {
            for j in 0..len {
                let a = v[base + j];
                let b = v[base + j + len];
                v[base + j] = a + b;
                v[base + j + len] = a - b;
            }
            base += len * 2;
        }
        len *= 2;
    }
    let sc = 1.0 / (128.0f32).sqrt();
    for x in v.iter_mut() {
        *x *= sc;
    }
}

fn quantize_act_i8_k128(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let nb = x.len().div_ceil(128);
    let mut q = vec![0i8; x.len()];
    let mut scales = vec![0.0f32; nb];
    for (b, sc_dst) in scales.iter_mut().enumerate() {
        let s = b * 128;
        let e = (s + 128).min(x.len());
        let amax = x[s..e].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *sc_dst = sc;
        for i in s..e {
            q[i] = (x[i] * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
        }
    }
    (q, scales)
}

fn quantize_kv_int8_g64_inplace(vec: &mut [f32]) {
    for chunk in vec.chunks_mut(64) {
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc16 = f32_to_f16(if amax > 0.0 { amax / 127.0 } else { 0.0 });
        let sc_rt = f16_to_f32(sc16);
        let inv = if sc_rt > 0.0 { 1.0 / sc_rt } else { 0.0 };
        for v in chunk.iter_mut() {
            let q = (*v * inv).clamp(-127.0, 127.0).round_ties_even() as i8;
            *v = f16_to_f32(f32_to_f16((q as f32) * sc_rt));
        }
    }
}

fn stq_matvec_cpu(
    x: &[f32],
    mat_bytes: &[u8],
    suh_bits: &[u16],
    svh_bits: &[u16],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut xh = vec![0.0f32; in_dim];
    for i in 0..in_dim {
        xh[i] = x[i] * f16_to_f32(suh_bits[i]);
    }
    let nb = in_dim / 128;
    let mut blk_inv = vec![0.0f32; nb];
    let min_live = f32::from_bits(27u32 << 23);
    for (blk, inv_dst) in blk_inv.iter_mut().enumerate() {
        let sl = &mut xh[blk * 128..(blk + 1) * 128];
        fwht128_inplace(sl);
        let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if amax >= min_live {
            let ex = (((amax.to_bits() >> 23) & 0xff) as i32) - 126;
            let s = f32::from_bits(((127 + 6 - ex) as u32) << 23);
            *inv_dst = f32::from_bits(((127 + ex - 6) as u32) << 23);
            for v in sl.iter_mut() {
                *v = f16_to_f32(f32_to_f16(*v * s));
            }
        } else {
            sl.fill(0.0);
        }
    }
    let rt_n = out_dim / 16;
    let kt_n = in_dim / 16;
    let mut y = vec![0.0f32; out_dim];
    for pb in 0..(rt_n / 2) {
        for (b, &inv_b) in blk_inv.iter().enumerate() {
            if inv_b == 0.0 {
                continue;
            }
            let mut dh = [[0.0f32; 16]; 2];
            for kt_sub in 0..8usize {
                let kt = b * 8 + kt_sub;
                let in_base = kt * 16;
                for (sub, dh_sub) in dh.iter_mut().enumerate() {
                    let tile_idx = (pb * kt_n + kt) * 2 + sub;
                    let tile = decode_stq_p1_n64_tile16x16(
                        &mat_bytes[tile_idx * 128..(tile_idx + 1) * 128],
                    );
                    for (r, dhr) in dh_sub.iter_mut().enumerate() {
                        let mut acc = 0.0f32;
                        for c in 0..16usize {
                            acc += tile[r * 16 + c] * xh[in_base + c];
                        }
                        *dhr = f16_to_f32(f32_to_f16(*dhr + acc));
                    }
                }
            }
            for (sub, dh_sub) in dh.iter().enumerate() {
                let out_base = (2 * pb + sub) * 16;
                for (r, &dhr) in dh_sub.iter().enumerate() {
                    y[out_base + r] = dhr.mul_add(inv_b, y[out_base + r]);
                }
            }
        }
    }
    for blk in 0..(out_dim / 128) {
        fwht128_inplace(&mut y[blk * 128..(blk + 1) * 128]);
    }
    for i in 0..out_dim {
        y[i] *= f16_to_f32(svh_bits[i]);
    }
    y
}

fn dequant_q8_0_row(raw: &[u8], cols: usize, out: &mut [f32]) {
    let n_blocks = cols / 32;
    for b in 0..n_blocks {
        let bp = &raw[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([bp[0], bp[1]]));
        for j in 0..32 {
            out[b * 32 + j] = d * ((bp[2 + j] as i8) as f32);
        }
    }
}

fn dequant_iq4_nl_row(raw: &[u8], cols: usize, out: &mut [f32]) {
    let n_blocks = cols / 32;
    for b in 0..n_blocks {
        let bp = &raw[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([bp[0], bp[1]]));
        for j in 0..16 {
            let qb = bp[2 + j];
            out[b * 32 + j] = d * (IQ4_NL_VALUES[(qb & 0x0f) as usize] as f32);
            out[b * 32 + 16 + j] = d * (IQ4_NL_VALUES[(qb >> 4) as usize] as f32);
        }
    }
}

fn neox_mrope_inplace(vec: &mut [f32], rotary_dim: usize, pos3: [i32; 3], rope_theta: f64) {
    let half = rotary_dim / 2;
    for pair in 0..half {
        let rot_p = pos3[pair % 3] as f64;
        let freq = rope_theta.powf(-2.0 * (pair as f64) / (rotary_dim as f64));
        let ang = rot_p * freq;
        let (sn, cs) = ang.sin_cos();
        let a = vec[pair] as f64;
        let b = vec[pair + half] as f64;
        vec[pair] = (a * cs - b * sn) as f32;
        vec[pair + half] = (a * sn + b * cs) as f32;
    }
}

pub struct CpuQwen4Ref {
    pub cfg: Qwen4Config,
    pub basalt: BasaltFile,
    part_files: Vec<File>,
    dense_index: BTreeMap<String, Qwen4DenseIndexEntry>,
    dense_i8: BTreeMap<String, Qwen4DenseI8Tensor>,
    hc_fp8: BTreeMap<String, Qwen4HcFp8Tensor>,
    abl4: Option<Abl4File>,
    abl4_scale: f32,
}

impl CpuQwen4Ref {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let basalt = BasaltFile::open(path)?;
        let cfg = Qwen4Config::from_basalt(&basalt)?;
        let meta = basalt
            .meta
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("missing basalt meta".into()))?;
        let pm = meta.qwen4_config()?;
        let didx_raw = basalt.read_section_bytes("dense.index")?;
        let didx_str = std::str::from_utf8(&didx_raw)
            .map_err(|e| ModelError::InvalidConfig(format!("dense.index utf8: {e}")))?;
        let dense_index = parse_qwen4_dense_index(didx_str)?;
        let mut part_files = Vec::with_capacity(basalt.part_paths.len());
        for pp in &basalt.part_paths {
            part_files.push(File::open(pp)?);
        }
        Ok(Self {
            cfg,
            basalt,
            part_files,
            dense_index,
            dense_i8: pm.dense_i8,
            hc_fp8: pm.hc_fp8,
            abl4: None,
            abl4_scale: 1.0,
        })
    }

    pub fn set_abl4(&mut self, abl4: Option<Abl4File>, scale: f32) {
        self.abl4 = abl4;
        self.abl4_scale = scale;
    }

    fn read_section_slice(
        &self,
        section: &str,
        rel_offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, ModelError> {
        let sec = self
            .basalt
            .section(section)
            .ok_or_else(|| ModelError::MissingTensor(format!("section {section}")))?;
        if rel_offset.saturating_add(len as u64) > sec.bytes {
            return Err(ModelError::ShapeMismatch(format!(
                "slice [{rel_offset}, + {len}) exceeds section {section} ({})",
                sec.bytes
            )));
        }
        let mut out = vec![0u8; len];
        self.part_files[sec.part as usize].read_exact_at(&mut out, sec.offset + rel_offset)?;
        Ok(out)
    }

    fn read_dense_f32(&self, name: &str) -> Result<Vec<f32>, ModelError> {
        let e = self
            .dense_index
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let raw = self.read_section_slice("dense", e.src_off, e.src_bytes as usize)?;
        match e.kind {
            2 => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()),
            4 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect()),
            3 | 5 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect()),
            other => Err(ModelError::InvalidConfig(format!(
                "unsupported dense.index kind {other} on {name}"
            ))),
        }
    }

    fn read_dense_f16_bits(&self, name: &str) -> Result<Vec<u16>, ModelError> {
        let e = self
            .dense_index
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let raw = self.read_section_slice("dense", e.src_off, e.src_bytes as usize)?;
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }

    fn matmul_dense_i8(&self, name: &str, x: &[f32], m: usize) -> Result<Vec<f32>, ModelError> {
        let info = self
            .dense_i8
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let k = info.in_dim;
        let n = info.out_dim;
        let codes = self.read_section_slice("dense_i8", info.offset, n * k)?;
        let sc_raw = self.read_section_slice("dense_i8", info.scales_offset, n * 4)?;
        let scales: Vec<f32> = sc_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let q_acts: Vec<(Vec<i8>, Vec<f32>)> = (0..m)
            .map(|t| quantize_act_i8_k128(&x[t * k..(t + 1) * k]))
            .collect();
        let mut out = vec![0.0f32; m * n];
        let n_threads = std::thread::available_parallelism()
            .map(|p| p.get().min(16))
            .unwrap_or(4);
        let rows_per = n.div_ceil(n_threads).max(1);
        let mut partials: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(n_threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            for ti in 0..n_threads {
                let r0 = ti * rows_per;
                if r0 >= n {
                    break;
                }
                let r1 = (r0 + rows_per).min(n);
                let codes_ref = &codes;
                let scales_ref = &scales;
                let q_acts_ref = &q_acts;
                handles.push(scope.spawn(move || {
                    let width = r1 - r0;
                    let mut local = vec![0.0f32; m * width];
                    for (t, (qx, asc)) in q_acts_ref.iter().enumerate() {
                        let dst_row = &mut local[t * width..(t + 1) * width];
                        for (idx, r) in (r0..r1).enumerate() {
                            let wr = &codes_ref[r * k..(r + 1) * k];
                            let mut acc = 0.0f32;
                            for (b, &bs) in asc.iter().enumerate() {
                                if bs == 0.0 {
                                    continue;
                                }
                                let s = b * 128;
                                let e = (s + 128).min(k);
                                let mut isum = 0i32;
                                for c in s..e {
                                    isum += (qx[c] as i32) * ((wr[c] as i8) as i32);
                                }
                                acc = (isum as f32).mul_add(bs, acc);
                            }
                            dst_row[idx] = acc * scales_ref[r];
                        }
                    }
                    (r0, r1, local)
                }));
            }
            for h in handles {
                partials.push(h.join().expect("matmul_dense_i8 worker panicked"));
            }
        });
        for (r0, r1, local) in partials {
            let width = r1 - r0;
            for t in 0..m {
                out[t * n + r0..t * n + r1].copy_from_slice(&local[t * width..(t + 1) * width]);
            }
        }
        Ok(out)
    }

    fn matmul_bf16_dense(
        &self,
        name: &str,
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let w = self.read_dense_f32(name)?;
        if w.len() != n * k {
            return Err(ModelError::ShapeMismatch(format!(
                "{name} len {} != {}",
                w.len(),
                n * k
            )));
        }
        let mut out = vec![0.0f32; m * n];
        if n >= 64 {
            let n_threads = std::thread::available_parallelism()
                .map(|p| p.get().min(16))
                .unwrap_or(4);
            let rows_per = n.div_ceil(n_threads).max(1);
            let mut partials: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(n_threads);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_threads);
                for ti in 0..n_threads {
                    let r0 = ti * rows_per;
                    if r0 >= n {
                        break;
                    }
                    let r1 = (r0 + rows_per).min(n);
                    let w_ref = &w;
                    handles.push(scope.spawn(move || {
                        let width = r1 - r0;
                        let mut local = vec![0.0f32; m * width];
                        for t in 0..m {
                            let xt = &x[t * k..(t + 1) * k];
                            let dst_row = &mut local[t * width..(t + 1) * width];
                            for (idx, r) in (r0..r1).enumerate() {
                                let wr = &w_ref[r * k..(r + 1) * k];
                                let mut acc = 0.0f32;
                                for c in 0..k {
                                    acc += xt[c] * wr[c];
                                }
                                dst_row[idx] = acc;
                            }
                        }
                        (r0, r1, local)
                    }));
                }
                for h in handles {
                    partials.push(h.join().expect("matmul_bf16_dense worker panicked"));
                }
            });
            for (r0, r1, local) in partials {
                let width = r1 - r0;
                for t in 0..m {
                    out[t * n + r0..t * n + r1].copy_from_slice(&local[t * width..(t + 1) * width]);
                }
            }
        } else {
            for t in 0..m {
                let xt = &x[t * k..(t + 1) * k];
                for r in 0..n {
                    let wr = &w[r * k..(r + 1) * k];
                    let mut acc = 0.0f32;
                    for c in 0..k {
                        acc += xt[c] * wr[c];
                    }
                    out[t * n + r] = acc;
                }
            }
        }
        Ok(out)
    }

    fn matmul_ple_proj(
        &self,
        name: &str,
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, ModelError> {
        if self.dense_i8.contains_key(name) {
            self.matmul_dense_i8(name, x, m)
        } else {
            self.matmul_bf16_dense(name, x, m, n, k)
        }
    }

    fn hc_read_cpu(
        &self,
        r_streams: &[f32],
        num_tokens: usize,
        norm_name: &str,
        down_name: &str,
        up_name: &str,
        inject_name: Option<&str>,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let h = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let lr = self.cfg.hc_lr;
        let hc_dim = hc * h;
        let eps = self.cfg.rms_eps as f32;
        let inv_hc = 1.0f32 / (hc as f32);

        let w_norm = self.read_dense_f32(norm_name)?;
        let dn_info = self
            .hc_fp8
            .get(down_name)
            .ok_or_else(|| ModelError::MissingTensor(down_name.to_string()))?;
        let up_info = self
            .hc_fp8
            .get(up_name)
            .ok_or_else(|| ModelError::MissingTensor(up_name.to_string()))?;
        let dn_codes = self.read_section_slice("hc_fp8", dn_info.codes_offset, lr * hc_dim)?;
        let dn_sc_raw = self.read_section_slice("hc_fp8", dn_info.scales_offset, lr * 2)?;
        let up_codes = self.read_section_slice("hc_fp8", up_info.codes_offset, hc_dim * lr)?;
        let up_sc_raw = self.read_section_slice("hc_fp8", up_info.scales_offset, hc_dim * 2)?;

        let dn_sc: Vec<f32> = dn_sc_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
            .collect();
        let up_sc: Vec<f32> = up_sc_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
            .collect();
        let inj_w = match inject_name {
            Some(iname) => Some(self.read_dense_f32(iname)?),
            None => None,
        };

        let mut mixed = vec![0.0f32; num_tokens * h];
        let mut inj_scale = vec![0.0f32; num_tokens * hc];

        for t in 0..num_tokens {
            let mut xn = vec![0.0f32; hc_dim];
            for c in 0..hc {
                let s_in = &r_streams[t * hc_dim + c * h..t * hc_dim + (c + 1) * h];
                let wn = &w_norm[c * h..(c + 1) * h];
                let normed = rms_norm_f32(s_in, wn, eps);
                xn[c * h..(c + 1) * h].copy_from_slice(&normed);
            }
            let mut lo = vec![0.0f32; lr];
            for r in 0..lr {
                let wr = &dn_codes[r * hc_dim..(r + 1) * hc_dim];
                let mut acc = 0.0f32;
                for col in 0..hc_dim {
                    let xv = if num_tokens > 16 {
                        f16_to_f32(f32_to_f16(xn[col]))
                    } else {
                        xn[col]
                    };
                    acc += fp8_e4m3_to_f32(wr[col]) * xv;
                }
                lo[r] = silu(acc * dn_sc[r] * inv_hc);
            }
            let mut gates = vec![0.0f32; hc_dim];
            for col in 0..hc_dim {
                let wr = &up_codes[col * lr..(col + 1) * lr];
                let mut acc = 0.0f32;
                for r in 0..lr {
                    let lv = if num_tokens > 16 {
                        f16_to_f32(f32_to_f16(lo[r]))
                    } else {
                        lo[r]
                    };
                    acc += fp8_e4m3_to_f32(wr[r]) * lv;
                }
                gates[col] = sigmoid(acc * up_sc[col]);
            }
            for d in 0..h {
                let mut sum = 0.0f32;
                for c in 0..hc {
                    let xv = if num_tokens > 16 {
                        f16_to_f32(f32_to_f16(xn[c * h + d]))
                    } else {
                        xn[c * h + d]
                    };
                    sum += xv * gates[c * h + d];
                }
                mixed[t * h + d] = sum * inv_hc;
            }
            if let Some(ref iw) = inj_w {
                for c in 0..hc {
                    let wr = &iw[c * hc_dim..(c + 1) * hc_dim];
                    let mut acc = 0.0f32;
                    for col in 0..hc_dim {
                        acc += wr[col] * xn[col];
                    }
                    inj_scale[t * hc + c] = 2.0 * sigmoid(acc * inv_hc);
                }
            }
        }
        Ok((mixed, inj_scale))
    }

    fn apply_abl_inplace(&self, y: &mut [f32], num_tokens: usize, layer: usize, site: usize) {
        let Some(ref abl) = self.abl4 else {
            return;
        };
        if self.abl4_scale == 0.0 || layer >= abl.layers.len() {
            return;
        }
        let rec = &abl.layers[layer];
        if rec.rank == 0 {
            return;
        }
        let h = self.cfg.hidden_size;
        let rmax = rec.max_rank;
        let mat = if site == 0 {
            &rec.attn_matrix
        } else {
            &rec.mlp_matrix
        };
        for t in 0..num_tokens {
            let row = &mut y[t * h..(t + 1) * h];
            let mut dots = vec![0.0f32; rec.rank];
            for (r, dot_dst) in dots.iter_mut().enumerate().take(rec.rank) {
                let mut d = 0.0f32;
                for (col, &rv) in row.iter().enumerate().take(h) {
                    d += rv * rec.basis[col * rmax + r];
                }
                *dot_dst = d;
            }
            let mut proj = vec![0.0f32; rec.rank];
            for (r, proj_dst) in proj.iter_mut().enumerate().take(rec.rank) {
                let mut acc = 0.0f32;
                for (j, &dj) in dots.iter().enumerate().take(rec.rank) {
                    acc += mat[r * rmax + j] * dj;
                }
                *proj_dst = self.abl4_scale * acc;
            }
            for (r, &pr) in proj.iter().enumerate().take(rec.rank) {
                for (col, rv) in row.iter_mut().enumerate().take(h) {
                    *rv -= pr * rec.basis[col * rmax + r];
                }
            }
        }
    }

    pub fn forward_tokens(&self, tokens: &[u32]) -> Result<Qwen4ForwardOutput, ModelError> {
        self.forward_layers(tokens, self.cfg.num_layers, true)
    }

    pub fn forward_layers(
        &self,
        tokens: &[u32],
        max_layers: usize,
        compute_logits: bool,
    ) -> Result<Qwen4ForwardOutput, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig("empty token slice".into()));
        }
        let num_tokens = tokens.len();
        let h = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let hc_dim = hc * h;
        let eps = self.cfg.rms_eps as f32;

        let emb_loc = self.basalt.tensor_disk_location("token_embd.weight")?;
        let q8_row_bytes = (h / 32) * 34;
        let mut r_streams = vec![0.0f32; num_tokens * hc_dim];
        let mut emb_row = vec![0.0f32; h];
        for (t, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.cfg.vocab_size.saturating_sub(1));
            let mut raw = vec![0u8; q8_row_bytes];
            self.part_files[emb_loc.part as usize].read_exact_at(
                &mut raw,
                emb_loc.file_offset + (tid as u64) * (q8_row_bytes as u64),
            )?;
            dequant_q8_0_row(&raw, h, &mut emb_row);
            for c in 0..hc {
                r_streams[t * hc_dim + c * h..t * hc_dim + (c + 1) * h].copy_from_slice(&emb_row);
            }
        }

        let ple_emb_all = if !self.cfg.ple_layers.is_empty()
            && self.basalt.tensor("per_layer_token_embd.weight").is_some()
        {
            let ple_loc = self
                .basalt
                .tensor_disk_location("per_layer_token_embd.weight")?;
            let nh = self.cfg.ple_num_heads();
            let hd = self.cfg.ple_head_dim;
            let total_d = nh * hd;
            let row_bytes = (hd / 32) * 18;
            let eos = self.cfg.ple_eos_token_id as i64;
            let [m0, m1, m2] = self.cfg.ple_multipliers;
            let half_h = nh / 2;
            let mut out = vec![0.0f32; num_tokens * total_d];
            let mut raw = vec![0u8; row_bytes];
            for t in 0..num_tokens {
                let cur = tokens[t] as i64;
                let p1 = if t >= 1 { tokens[t - 1] as i64 } else { -1 };
                let p2 = if t >= 2 { tokens[t - 2] as i64 } else { -1 };
                let cut1 = p1 < 0 || p1 == eos;
                let ctx1 = if cut1 { eos } else { p1 };
                let cut2 = cut1 || p2 < 0 || p2 == eos;
                let ctx2 = if cut2 { eos } else { p2 };
                let mix2 = (cur as u64).wrapping_mul(m0) ^ (ctx1 as u64).wrapping_mul(m1);
                let mix3 = mix2 ^ (ctx2 as u64).wrapping_mul(m2);
                for head in 0..nh {
                    let mx = if head < half_h { mix2 } else { mix3 };
                    let row_idx = (mx % self.cfg.ple_head_vocab_sizes[head])
                        + self.cfg.ple_head_offsets[head];
                    self.part_files[ple_loc.part as usize].read_exact_at(
                        &mut raw,
                        ple_loc.file_offset + row_idx * (row_bytes as u64),
                    )?;
                    dequant_iq4_nl_row(
                        &raw,
                        hd,
                        &mut out[t * total_d + head * hd..t * total_d + (head + 1) * hd],
                    );
                }
            }
            Some(out)
        } else {
            None
        };

        let df_targets = self
            .cfg
            .dflash2
            .as_ref()
            .map(|d| d.target_layers.clone())
            .unwrap_or_default();
        let df_tap_dim = df_targets.len() * h;
        let mut dflash2_taps = vec![0.0f32; num_tokens * df_tap_dim];

        let run_layers = max_layers.min(self.cfg.num_layers);
        let mut captured_layers = Vec::with_capacity(run_layers);

        for l in 0..run_layers {
            let pfx = format!("blk.{l}.");
            if self.cfg.ple_layers.contains(&l)
                && let Some(ref ple_emb) = ple_emb_all
            {
                let ple_d = self.cfg.ple_total_dim();
                let key_proj = self.matmul_ple_proj(
                    &format!("{pfx}ple_key.weight"),
                    ple_emb,
                    num_tokens,
                    hc_dim,
                    ple_d,
                )?;
                let val_proj = self.matmul_ple_proj(
                    &format!("{pfx}ple_value.weight"),
                    ple_emb,
                    num_tokens,
                    h,
                    ple_d,
                )?;
                let norm_k = self.read_dense_f32(&format!("{pfx}ple_norm_key.weight"))?;
                let norm_q = self.read_dense_f32(&format!("{pfx}ple_norm_query.weight"))?;
                let norm_c = self.read_dense_f32(&format!("{pfx}ple_norm_conv.weight"))?;
                let conv_f16 = self.read_dense_f16_bits(&format!("{pfx}ple_conv1d.weight"))?;
                let inv_sqrt_d = 1.0f32 / (h as f32).sqrt();
                let mut nv_seq = vec![0.0f32; num_tokens * hc_dim];
                for c in 0..hc {
                    let w_off = c * h;
                    for t in 0..num_tokens {
                        let base = t * hc_dim + w_off;
                        let kn =
                            rms_norm_f32(&key_proj[base..base + h], &norm_k[w_off..w_off + h], eps);
                        let qn = rms_norm_f32(
                            &r_streams[base..base + h],
                            &norm_q[w_off..w_off + h],
                            eps,
                        );
                        let dot_kq: f32 = kn.iter().zip(qn.iter()).map(|(a, b)| a * b).sum();
                        let s = dot_kq * inv_sqrt_d;
                        let mag = s.abs().max(eps).sqrt();
                        let signed_sqrt = if s < 0.0 { -mag } else { mag };
                        let g = sigmoid(signed_sqrt);
                        let gated: Vec<f32> = val_proj[t * h..(t + 1) * h]
                            .iter()
                            .map(|&v| v * g)
                            .collect();
                        let nv = rms_norm_f32(&gated, &norm_c[w_off..w_off + h], eps);
                        nv_seq[base..base + h].copy_from_slice(&nv);
                        for d in 0..h {
                            let ch = w_off + d;
                            let t0 = if t >= 9 {
                                nv_seq[(t - 9) * hc_dim + ch]
                            } else {
                                0.0
                            };
                            let t1 = if t >= 6 {
                                nv_seq[(t - 6) * hc_dim + ch]
                            } else {
                                0.0
                            };
                            let t2 = if t >= 3 {
                                nv_seq[(t - 3) * hc_dim + ch]
                            } else {
                                0.0
                            };
                            let t3 = nv[d];
                            let cv = f16_to_f32(conv_f16[ch * 4]) * t0
                                + f16_to_f32(conv_f16[ch * 4 + 1]) * t1
                                + f16_to_f32(conv_f16[ch * 4 + 2]) * t2
                                + f16_to_f32(conv_f16[ch * 4 + 3]) * t3;
                            r_streams[base + d] += gated[d] + silu(cv);
                        }
                    }
                }
            }

            let (mixed_attn, inj_attn) = self.hc_read_cpu(
                &r_streams,
                num_tokens,
                &format!("{pfx}hc_attn_norm.weight"),
                &format!("{pfx}hc_attn_down.weight"),
                &format!("{pfx}hc_attn_up.weight"),
                Some(&format!("{pfx}hc_attn_inject.weight")),
            )?;

            for (slot_idx, &tl) in df_targets.iter().enumerate() {
                if tl + 1 == l {
                    for t in 0..num_tokens {
                        dflash2_taps
                            [t * df_tap_dim + slot_idx * h..t * df_tap_dim + (slot_idx + 1) * h]
                            .copy_from_slice(&mixed_attn[t * h..(t + 1) * h]);
                    }
                }
            }

            let mut attn_out = if !self.cfg.is_qsa_layer(l) {
                let conv_ch = self.cfg.gdn_conv_channels();
                let v_heads = self.cfg.gdn_v_heads;
                let k_heads = self.cfg.gdn_qk_heads;
                let gdn_hd = self.cfg.gdn_head_dim;
                let inner = v_heads * gdn_hd;

                let qkv = self.matmul_dense_i8(
                    &format!("{pfx}attn_qkv.weight"),
                    &mixed_attn,
                    num_tokens,
                )?;
                let z = self.matmul_dense_i8(
                    &format!("{pfx}attn_gate.weight"),
                    &mixed_attn,
                    num_tokens,
                )?;
                let conv_w = self.read_dense_f32(&format!("{pfx}ssm_conv1d.weight"))?;
                let dt_bias = self.read_dense_f32(&format!("{pfx}ssm_dt.bias"))?;
                let ssm_a = self.read_dense_f32(&format!("{pfx}ssm_a"))?;
                let ssm_norm = self.read_dense_f32(&format!("{pfx}ssm_norm.weight"))?;
                let alpha = self.matmul_bf16_dense(
                    &format!("{pfx}ssm_alpha.weight"),
                    &mixed_attn,
                    num_tokens,
                    v_heads,
                    h,
                )?;
                let beta_raw = self.matmul_bf16_dense(
                    &format!("{pfx}ssm_beta.weight"),
                    &mixed_attn,
                    num_tokens,
                    v_heads,
                    h,
                )?;

                let mut conv_out = vec![0.0f32; num_tokens * conv_ch];
                for ch in 0..conv_ch {
                    let w0 = conv_w[ch * 4];
                    let w1 = conv_w[ch * 4 + 1];
                    let w2 = conv_w[ch * 4 + 2];
                    let w3 = conv_w[ch * 4 + 3];
                    for t in 0..num_tokens {
                        let x0 = if t >= 3 {
                            qkv[(t - 3) * conv_ch + ch]
                        } else {
                            0.0
                        };
                        let x1 = if t >= 2 {
                            qkv[(t - 2) * conv_ch + ch]
                        } else {
                            0.0
                        };
                        let x2 = if t >= 1 {
                            qkv[(t - 1) * conv_ch + ch]
                        } else {
                            0.0
                        };
                        let x3 = qkv[t * conv_ch + ch];
                        conv_out[t * conv_ch + ch] = silu(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
                    }
                }
                for t in 0..num_tokens {
                    for qkh in 0..(2 * k_heads) {
                        let base = t * conv_ch + qkh * gdn_hd;
                        let sq: f32 = conv_out[base..base + gdn_hd].iter().map(|v| v * v).sum();
                        let inv = (sq + eps).sqrt().recip();
                        for v in &mut conv_out[base..base + gdn_hd] {
                            *v *= inv;
                        }
                    }
                }

                let mut s_state = vec![0.0f32; v_heads * gdn_hd * gdn_hd];
                let mut y = vec![0.0f32; num_tokens * inner];
                let q_scale = 1.0f32 / (gdn_hd as f32).sqrt();
                for t in 0..num_tokens {
                    for vh in 0..v_heads {
                        let kh = vh % k_heads;
                        let g = (softplus(alpha[t * v_heads + vh] + dt_bias[vh]) * ssm_a[vh]).exp();
                        let b = sigmoid(beta_raw[t * v_heads + vh]);
                        let q_vec =
                            &conv_out[t * conv_ch + kh * gdn_hd..t * conv_ch + (kh + 1) * gdn_hd];
                        let k_vec = &conv_out[t * conv_ch + (k_heads + kh) * gdn_hd
                            ..t * conv_ch + (k_heads + kh + 1) * gdn_hd];
                        let v_vec = &conv_out[t * conv_ch + (2 * k_heads + vh) * gdn_hd
                            ..t * conv_ch + (2 * k_heads + vh + 1) * gdn_hd];
                        let st = &mut s_state[vh * gdn_hd * gdn_hd..(vh + 1) * gdn_hd * gdn_hd];
                        for x in st.iter_mut() {
                            *x *= g;
                        }
                        let mut sk = vec![0.0f32; gdn_hd];
                        for r in 0..gdn_hd {
                            let kr = k_vec[r];
                            for c in 0..gdn_hd {
                                sk[c] += st[r * gdn_hd + c] * kr;
                            }
                        }
                        for r in 0..gdn_hd {
                            let kr = k_vec[r];
                            for c in 0..gdn_hd {
                                let delta = b * (v_vec[c] - sk[c]);
                                st[r * gdn_hd + c] += kr * delta;
                            }
                        }
                        let mut o = vec![0.0f32; gdn_hd];
                        for r in 0..gdn_hd {
                            let qr = q_vec[r] * q_scale;
                            for c in 0..gdn_hd {
                                o[c] += st[r * gdn_hd + c] * qr;
                            }
                        }
                        let on = rms_norm_f32(&o, &ssm_norm, eps);
                        for c in 0..gdn_hd {
                            y[t * inner + vh * gdn_hd + c] =
                                on[c] * sigmoid(z[t * inner + vh * gdn_hd + c]);
                        }
                    }
                }
                self.matmul_dense_i8(&format!("{pfx}ssm_out.weight"), &y, num_tokens)?
            } else {
                let nq = self.cfg.qsa_q_heads;
                let nkv = self.cfg.qsa_kv_heads;
                let hd = self.cfg.qsa_head_dim;
                let idx_h = self.cfg.qsa_idx_heads;
                let idx_d = self.cfg.qsa_idx_dim;
                let rot = self.cfg.rotary_dim;

                let q_full =
                    self.matmul_dense_i8(&format!("{pfx}attn_q.weight"), &mixed_attn, num_tokens)?;
                let k_raw =
                    self.matmul_dense_i8(&format!("{pfx}attn_k.weight"), &mixed_attn, num_tokens)?;
                let v_raw =
                    self.matmul_dense_i8(&format!("{pfx}attn_v.weight"), &mixed_attn, num_tokens)?;
                let idx_q_raw = if self
                    .dense_i8
                    .contains_key(&format!("{pfx}indexer.q_proj.weight"))
                {
                    self.matmul_dense_i8(
                        &format!("{pfx}indexer.q_proj.weight"),
                        &mixed_attn,
                        num_tokens,
                    )?
                } else {
                    self.matmul_bf16_dense(
                        &format!("{pfx}indexer.q_proj.weight"),
                        &mixed_attn,
                        num_tokens,
                        idx_h * idx_d,
                        h,
                    )?
                };
                let idx_k_raw = if self
                    .dense_i8
                    .contains_key(&format!("{pfx}indexer.k_proj.weight"))
                {
                    self.matmul_dense_i8(
                        &format!("{pfx}indexer.k_proj.weight"),
                        &mixed_attn,
                        num_tokens,
                    )?
                } else {
                    self.matmul_bf16_dense(
                        &format!("{pfx}indexer.k_proj.weight"),
                        &mixed_attn,
                        num_tokens,
                        idx_d,
                        h,
                    )?
                };
                let q_norm = self.read_dense_f32(&format!("{pfx}attn_q_norm.weight"))?;
                let k_norm = self.read_dense_f32(&format!("{pfx}attn_k_norm.weight"))?;
                let iq_norm = self.read_dense_f32(&format!("{pfx}indexer.q_norm.weight"))?;
                let ik_norm = self.read_dense_f32(&format!("{pfx}indexer.k_norm.weight"))?;

                let mut q_rot = vec![0.0f32; num_tokens * nq * hd];
                let mut q_gate = vec![0.0f32; num_tokens * nq * hd];
                let mut k_rot = vec![0.0f32; num_tokens * nkv * hd];
                let mut v_quant = v_raw;
                for t in 0..num_tokens {
                    let pos = t as i32;
                    for qh in 0..nq {
                        let src = &q_full
                            [t * nq * 2 * hd + qh * 2 * hd..t * nq * 2 * hd + (qh + 1) * 2 * hd];
                        let mut qv = rms_norm_f32(&src[..hd], &q_norm, eps);
                        neox_mrope_inplace(&mut qv, rot, [pos, pos, pos], self.cfg.rope_theta);
                        for v in &mut qv {
                            *v = bf16_to_f32(f32_to_bf16(*v));
                        }
                        q_rot[(t * nq + qh) * hd..(t * nq + qh + 1) * hd].copy_from_slice(&qv);
                        for (dst, &gv) in q_gate[(t * nq + qh) * hd..(t * nq + qh + 1) * hd]
                            .iter_mut()
                            .zip(src[hd..2 * hd].iter())
                        {
                            *dst = bf16_to_f32(f32_to_bf16(gv));
                        }
                    }
                    for kvh in 0..nkv {
                        let src = &k_raw[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                        let mut kv = rms_norm_f32(src, &k_norm, eps);
                        neox_mrope_inplace(&mut kv, rot, [pos, pos, pos], self.cfg.rope_theta);
                        quantize_kv_int8_g64_inplace(&mut kv);
                        k_rot[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd].copy_from_slice(&kv);
                        quantize_kv_int8_g64_inplace(
                            &mut v_quant[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd],
                        );
                    }
                }

                let mut idx_q = vec![0.0f32; num_tokens * idx_h * idx_d];
                let mut idx_tail = vec![0.0f32; 3 * idx_d];
                let mut idx_pooled = vec![0.0f32; (num_tokens / 4 + 1) * idx_d];
                for t in 0..num_tokens {
                    let pos = t as i32;
                    for ih in 0..idx_h {
                        let src =
                            &idx_q_raw[(t * idx_h + ih) * idx_d..(t * idx_h + ih + 1) * idx_d];
                        let mut qv = rms_norm_f32(src, &iq_norm, eps);
                        neox_mrope_inplace(&mut qv, rot, [pos, pos, pos], self.cfg.rope_theta);
                        idx_q[(t * idx_h + ih) * idx_d..(t * idx_h + ih + 1) * idx_d]
                            .copy_from_slice(&qv);
                    }
                    let slot = t & 3;
                    if slot < 3 {
                        idx_tail[slot * idx_d..(slot + 1) * idx_d]
                            .copy_from_slice(&idx_k_raw[t * idx_d..(t + 1) * idx_d]);
                    } else {
                        let blk = t >> 2;
                        let mut mean_k = vec![0.0f32; idx_d];
                        for d in 0..idx_d {
                            mean_k[d] = 0.25
                                * (idx_tail[d]
                                    + idx_tail[idx_d + d]
                                    + idx_tail[2 * idx_d + d]
                                    + idx_k_raw[t * idx_d + d]);
                        }
                        let mut pk = rms_norm_f32(&mean_k, &ik_norm, eps);
                        let bpos = (blk * 4) as i32;
                        neox_mrope_inplace(&mut pk, rot, [bpos, bpos, bpos], self.cfg.rope_theta);
                        idx_pooled[blk * idx_d..(blk + 1) * idx_d].copy_from_slice(&pk);
                    }
                }

                let max_w = self.cfg.qsa_idx_top_k + 3;
                let gqa_group = nq / nkv;
                let sc = 1.0f32 / (hd as f32).sqrt();
                let mut out = vec![0.0f32; num_tokens * nq * hd];
                for t in 0..num_tokens {
                    let n_kv = t + 1;
                    let sel: Vec<usize> = if n_kv <= max_w {
                        (0..n_kv).collect()
                    } else {
                        let n_bid = n_kv >> 2;
                        let tail_s = n_bid << 2;
                        let tail_c = n_kv - tail_s;
                        let rem = max_w - tail_c;
                        let need_b = rem.div_ceil(4);
                        let part_last = rem & 3;
                        let mut b_sc: Vec<(f32, usize)> = (0..n_bid)
                            .map(|b| {
                                let mut tot = 0.0f32;
                                for ih in 0..idx_h {
                                    let qv = &idx_q
                                        [(t * idx_h + ih) * idx_d..(t * idx_h + ih + 1) * idx_d];
                                    let kv = &idx_pooled[b * idx_d..(b + 1) * idx_d];
                                    let dot: f32 =
                                        qv.iter().zip(kv.iter()).map(|(a, c)| a * c).sum();
                                    tot += dot.max(0.0);
                                }
                                (tot, b)
                            })
                            .collect();
                        b_sc.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        let mut picked: Vec<(usize, bool)> = b_sc[..need_b]
                            .iter()
                            .enumerate()
                            .map(|(i, &(_, b))| (b, i + 1 == need_b && part_last != 0))
                            .collect();
                        picked.sort_by_key(|x| x.0);
                        let mut cells = Vec::with_capacity(max_w);
                        for (b, is_part) in picked {
                            let take = if is_part { part_last } else { 4 };
                            for j in 0..take {
                                cells.push(b * 4 + j);
                            }
                        }
                        for j in 0..tail_c {
                            cells.push(tail_s + j);
                        }
                        cells
                    };

                    for qh in 0..nq {
                        let kvh = qh / gqa_group;
                        let qv: Vec<f32> = q_rot[(t * nq + qh) * hd..(t * nq + qh + 1) * hd]
                            .iter()
                            .map(|&v| f16_to_f32(f32_to_f16(v * sc)))
                            .collect();
                        let logits: Vec<f32> = sel
                            .iter()
                            .map(|&c| {
                                let kv = &k_rot[(c * nkv + kvh) * hd..(c * nkv + kvh + 1) * hd];
                                qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>()
                            })
                            .collect();
                        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
                        let sum_e: f32 = exps.iter().sum();
                        let p_f16: Vec<f32> =
                            exps.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
                        let gv = &q_gate[(t * nq + qh) * hd..(t * nq + qh + 1) * hd];
                        for d in 0..hd {
                            let mut acc = 0.0f32;
                            for (si, &c) in sel.iter().enumerate() {
                                acc += p_f16[si] * v_quant[(c * nkv + kvh) * hd + d];
                            }
                            out[(t * nq + qh) * hd + d] = (acc / sum_e) * sigmoid(gv[d]);
                        }
                    }
                }
                self.matmul_dense_i8(&format!("{pfx}attn_output.weight"), &out, num_tokens)?
            };

            self.apply_abl_inplace(&mut attn_out, num_tokens, l, 0);
            for t in 0..num_tokens {
                for c in 0..hc {
                    let isc = inj_attn[t * hc + c];
                    for d in 0..h {
                        r_streams[t * hc_dim + c * h + d] += isc * attn_out[t * h + d];
                    }
                }
            }

            let (mixed_ffn, inj_ffn) = self.hc_read_cpu(
                &r_streams,
                num_tokens,
                &format!("{pfx}hc_ffn_norm.weight"),
                &format!("{pfx}hc_ffn_down.weight"),
                &format!("{pfx}hc_ffn_up.weight"),
                Some(&format!("{pfx}hc_ffn_inject.weight")),
            )?;

            let router_logits_all = self.matmul_bf16_dense(
                &format!("{pfx}ffn_gate_inp.weight"),
                &mixed_ffn,
                num_tokens,
                self.cfg.num_experts,
                h,
            )?;
            let shexp_gate_raw = self.matmul_bf16_dense(
                &format!("{pfx}ffn_gate_inp_shexp.weight"),
                &mixed_ffn,
                num_tokens,
                1,
                h,
            )?;
            let sh_g = self.matmul_dense_i8(
                &format!("{pfx}ffn_gate_shexp.weight"),
                &mixed_ffn,
                num_tokens,
            )?;
            let sh_u =
                self.matmul_dense_i8(&format!("{pfx}ffn_up_shexp.weight"), &mixed_ffn, num_tokens)?;
            let sh_act: Vec<f32> = sh_g
                .iter()
                .zip(sh_u.iter())
                .map(|(&g, &u)| silu(g) * u)
                .collect();
            let sh_dn =
                self.matmul_dense_i8(&format!("{pfx}ffn_down_shexp.weight"), &sh_act, num_tokens)?;

            let ff = self.cfg.expert_ff_size;
            let gu_mat_bytes = (ff / 16) * (h / 16) * 128;
            let mut expert_cache: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
            let mut ffn_out = vec![0.0f32; num_tokens * h];
            let mut last_topk_ids = Vec::with_capacity(self.cfg.top_k);
            let ne = self.cfg.num_experts;
            let tk = self.cfg.top_k;

            let mut per_tok_top: Vec<Vec<(usize, f32)>> = Vec::with_capacity(num_tokens);
            for t in 0..num_tokens {
                let rlog = &router_logits_all[t * ne..(t + 1) * ne];
                let mx = rlog.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = rlog.iter().map(|&v| (v - mx).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                let probs: Vec<f32> = exps.iter().map(|&v| v / sum_e).collect();
                let mut order: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut top = order[..tk].to_vec();
                if self.cfg.expert_weights_norm {
                    let s: f32 = top.iter().map(|x| x.1).sum();
                    if s > 0.0 {
                        for x in &mut top {
                            x.1 /= s;
                        }
                    }
                }
                if t + 1 == num_tokens {
                    last_topk_ids = top.iter().map(|x| x.0 as u32).collect();
                }
                for &(eid, _) in &top {
                    if let std::collections::btree_map::Entry::Vacant(ent) = expert_cache.entry(eid)
                    {
                        let loc = self.basalt.expert_disk_location(l, eid)?;
                        let mut blob = vec![0u8; loc.blob_bytes as usize];
                        self.part_files[loc.part as usize]
                            .read_exact_at(&mut blob, loc.file_offset)?;
                        ent.insert(blob);
                    }
                }
                per_tok_top.push(top);
            }

            std::thread::scope(|scope| {
                for (t, ffn_row) in ffn_out.chunks_mut(h).enumerate() {
                    let xt = &mixed_ffn[t * h..(t + 1) * h];
                    let top = &per_tok_top[t];
                    let cache_ref = &expert_cache;
                    let g_sh = sigmoid(shexp_gate_raw[t]);
                    let sh_row = &sh_dn[t * h..(t + 1) * h];
                    scope.spawn(move || {
                        let mut acc = vec![0.0f64; h];
                        for &(eid, w) in top {
                            let blob = &cache_ref[&eid];
                            let vec_base = 3 * gu_mat_bytes;
                            let read_f16 = |byte_off: usize, n: usize| -> Vec<u16> {
                                (0..n)
                                    .map(|i| {
                                        u16::from_le_bytes([
                                            blob[vec_base + byte_off + i * 2],
                                            blob[vec_base + byte_off + i * 2 + 1],
                                        ])
                                    })
                                    .collect()
                            };
                            let g_out = stq_matvec_cpu(
                                xt,
                                &blob[..gu_mat_bytes],
                                &read_f16(0, h),
                                &read_f16(2 * h, ff),
                                ff,
                                h,
                            );
                            let u_out = stq_matvec_cpu(
                                xt,
                                &blob[gu_mat_bytes..2 * gu_mat_bytes],
                                &read_f16(2 * (h + ff), h),
                                &read_f16(2 * (2 * h + ff), ff),
                                ff,
                                h,
                            );
                            let h_act: Vec<f32> = g_out
                                .iter()
                                .zip(u_out.iter())
                                .map(|(&g, &u)| silu(g) * u)
                                .collect();
                            let d_out = stq_matvec_cpu(
                                &h_act,
                                &blob[2 * gu_mat_bytes..3 * gu_mat_bytes],
                                &read_f16(4 * (h + ff), ff),
                                &read_f16(4 * (h + ff) + 2 * ff, h),
                                h,
                                ff,
                            );
                            for d in 0..h {
                                acc[d] += (w as f64) * (d_out[d] as f64);
                            }
                        }
                        for d in 0..h {
                            acc[d] += (sh_row[d] * g_sh) as f64;
                            ffn_row[d] = acc[d] as f32;
                        }
                    });
                }
            });

            self.apply_abl_inplace(&mut ffn_out, num_tokens, l, 1);
            for t in 0..num_tokens {
                for c in 0..hc {
                    let isc = inj_ffn[t * hc + c];
                    for d in 0..h {
                        r_streams[t * hc_dim + c * h + d] += isc * ffn_out[t * h + d];
                    }
                }
            }

            let last_t = num_tokens - 1;
            let mut tap_hidden = vec![0.0f32; h];
            for d in 0..h {
                let mut s = 0.0f32;
                for c in 0..hc {
                    s += r_streams[last_t * hc_dim + c * h + d];
                }
                tap_hidden[d] = s / (hc as f32);
            }
            captured_layers.push(CapturedLayerOutput {
                layer_idx: l as u32,
                hidden_state: tap_hidden,
                router_logits: Some(router_logits_all[last_t * ne..(last_t + 1) * ne].to_vec()),
                topk_ids: Some(last_topk_ids),
            });
        }

        let (final_hidden, _) = if run_layers == self.cfg.num_layers {
            let (fh, isc) = self.hc_read_cpu(
                &r_streams,
                num_tokens,
                "output_hc_norm.weight",
                "output_hc_down.weight",
                "output_hc_up.weight",
                None,
            )?;
            for (slot_idx, &tl) in df_targets.iter().enumerate() {
                if tl + 1 == self.cfg.num_layers {
                    for t in 0..num_tokens {
                        dflash2_taps
                            [t * df_tap_dim + slot_idx * h..t * df_tap_dim + (slot_idx + 1) * h]
                            .copy_from_slice(&fh[t * h..(t + 1) * h]);
                    }
                }
            }
            (fh, isc)
        } else {
            let mut fh = vec![0.0f32; num_tokens * h];
            for t in 0..num_tokens {
                for d in 0..h {
                    let mut s = 0.0f32;
                    for c in 0..hc {
                        s += r_streams[t * hc_dim + c * h + d];
                    }
                    fh[t * h + d] = s / (hc as f32);
                }
            }
            (fh, Vec::new())
        };

        let logits = if compute_logits && run_layers == self.cfg.num_layers {
            let pm = self.basalt.meta.as_ref().unwrap().qwen4_config()?;
            let head = pm
                .head_i8
                .ok_or_else(|| ModelError::MissingTensor("head_i8".into()))?;
            let v = head.out_dim;
            let k = head.in_dim;
            let (qx_last, asc_last) =
                quantize_act_i8_k128(&final_hidden[(num_tokens - 1) * k..num_tokens * k]);
            let sc_raw = self.read_section_slice("head_i8", head.scales_offset, v * 4)?;
            let scales: Vec<f32> = sc_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let codes = self.read_section_slice("head_i8", 0, v * k)?;
            let mut out = vec![0.0f32; v];
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(4);
            let rows_per = v.div_ceil(n_threads).max(1);
            std::thread::scope(|scope| {
                for (ti, chunk) in out.chunks_mut(rows_per).enumerate() {
                    let r0 = ti * rows_per;
                    let codes_ref = &codes;
                    let scales_ref = &scales;
                    let qx_ref = &qx_last;
                    let asc_ref = &asc_last;
                    scope.spawn(move || {
                        for (lr, dst) in chunk.iter_mut().enumerate() {
                            let r = r0 + lr;
                            let wr = &codes_ref[r * k..(r + 1) * k];
                            let mut acc = 0.0f32;
                            for (b, &bs) in asc_ref.iter().enumerate() {
                                if bs == 0.0 {
                                    continue;
                                }
                                let s = b * 128;
                                let e = (s + 128).min(k);
                                let mut isum = 0i32;
                                for c in s..e {
                                    isum += (qx_ref[c] as i32) * ((wr[c] as i8) as i32);
                                }
                                acc = (isum as f32).mul_add(bs, acc);
                            }
                            *dst = acc * scales_ref[r];
                        }
                    });
                }
            });
            out
        } else {
            Vec::new()
        };

        Ok(Qwen4ForwardOutput {
            logits,
            final_hidden,
            layers: captured_layers,
            dflash2_taps,
        })
    }

    pub fn capture_trace(&self, tokens: &[u32]) -> Result<CapturedTrace, ModelError> {
        let out = self.forward_tokens(tokens)?;
        Ok(CapturedTrace {
            model_id: self.cfg.model_name.clone(),
            prompt_tokens: tokens.to_vec(),
            hidden_size: self.cfg.hidden_size as u32,
            vocab_size: self.cfg.vocab_size as u32,
            layers: out.layers,
            final_logits: out.logits,
        })
    }
}

fn lcg_next(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 32) as u32
}

fn lcg_f32(seed: &mut u64) -> f32 {
    ((lcg_next(seed) as f64) / (u32::MAX as f64) * 2.0 - 1.0) as f32
}

fn align_vec(buf: &mut Vec<u8>, align: usize) -> u64 {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
    buf.len() as u64
}

fn pack_q8_0_matrix(rows: usize, cols: usize, scale: f32, seed: &mut u64) -> Vec<u8> {
    let n_blocks = cols / 32;
    let mut out = Vec::with_capacity(rows * n_blocks * 34);
    for _ in 0..rows {
        for _ in 0..n_blocks {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for v in &mut vals {
                *v = lcg_f32(seed) * scale;
                amax = amax.max(v.abs());
            }
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let d16 = f32_to_f16(d);
            let d_rt = f16_to_f32(d16);
            let inv = if d_rt > 0.0 { 1.0 / d_rt } else { 0.0 };
            out.extend_from_slice(&d16.to_le_bytes());
            for &v in &vals {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    out
}

fn pack_iq4_nl_matrix(rows: usize, cols: usize, scale: f32, seed: &mut u64) -> Vec<u8> {
    let n_blocks = cols / 32;
    let mut out = Vec::with_capacity(rows * n_blocks * 18);
    for _ in 0..rows {
        for _ in 0..n_blocks {
            let d16 = f32_to_f16((lcg_f32(seed).abs() + 0.05) * scale / 127.0);
            out.extend_from_slice(&d16.to_le_bytes());
            for _ in 0..16 {
                let lo = (lcg_next(seed) & 0x0f) as u8;
                let hi = (lcg_next(seed) & 0x0f) as u8;
                out.push(lo | (hi << 4));
            }
        }
    }
    out
}

fn f32_to_fp8_e4m3_byte(x: f32) -> u8 {
    if x == 0.0 || !x.is_finite() {
        return 0;
    }
    let mut best_b = 0u8;
    let mut best_err = f32::INFINITY;
    let sign_bit = if x < 0.0 { 0x80u8 } else { 0x00u8 };
    for code in 0..127u8 {
        let b = sign_bit | code;
        let v = fp8_e4m3_to_f32(b);
        if v.is_finite() {
            let err = (v - x).abs();
            if err < best_err {
                best_err = err;
                best_b = b;
            }
        }
    }
    best_b
}

pub fn write_synthetic_qwen4_abl2(
    path: &Path,
    cfg: &Qwen4Config,
    seed: u64,
) -> Result<(), ModelError> {
    let mut rng = seed ^ 0xAB12_2026_55AA;
    let h = cfg.hidden_size;
    let nl = cfg.num_layers;
    let kmax = 2usize;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"ABL2");
    buf.extend_from_slice(&(h as u32).to_le_bytes());
    buf.extend_from_slice(&(nl as u32).to_le_bytes());
    buf.extend_from_slice(&(kmax as u32).to_le_bytes());
    for l in 0..nl {
        let rank = if l % 2 == 1 { 2u32 } else { 0u32 };
        let sl = if rank > 0 { 1.15f32 } else { 0.0f32 };
        buf.extend_from_slice(&rank.to_le_bytes());
        buf.extend_from_slice(&sl.to_le_bytes());
        let mut u0 = vec![0.0f32; h];
        let mut u1 = vec![0.0f32; h];
        if rank > 0 {
            for v in &mut u0 {
                *v = lcg_f32(&mut rng);
            }
            let n0: f32 = u0.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for v in &mut u0 {
                *v /= n0;
            }
            for v in &mut u1 {
                *v = lcg_f32(&mut rng);
            }
            let dot: f32 = u0.iter().zip(u1.iter()).map(|(a, b)| a * b).sum();
            for (v, &a) in u1.iter_mut().zip(u0.iter()) {
                *v -= dot * a;
            }
            let n1: f32 = u1.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for v in &mut u1 {
                *v /= n1;
            }
        }
        for col in 0..h {
            buf.extend_from_slice(&u0[col].to_le_bytes());
            buf.extend_from_slice(&u1[col].to_le_bytes());
        }
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, &buf)?;
    Ok(())
}

pub fn write_synthetic_qwen4_basalt(
    path: &Path,
    cfg: &Qwen4Config,
    seed: u64,
) -> Result<(), ModelError> {
    let mut rng = seed;
    let h = cfg.hidden_size;
    let hc = cfg.hc_count;
    let lr = cfg.hc_lr;
    let hc_dim = hc * h;
    let v = cfg.vocab_size;

    let mut dense_sec = Vec::<u8>::new();
    let mut dense_idx_lines = Vec::<String>::new();
    dense_idx_lines.push("# dense index v3".to_string());

    fn add_dense_f32(
        sec: &mut Vec<u8>,
        lines: &mut Vec<String>,
        name: &str,
        vals: &[f32],
        ne0: usize,
        ne1: usize,
    ) {
        let off = align_vec(sec, 256);
        for &val in vals {
            sec.extend_from_slice(&val.to_le_bytes());
        }
        let bytes = vals.len() * 4;
        let d0 = ne0.max(1);
        let d1 = ne1.max(1);
        lines.push(format!(
            "{name} 0 2 {off} {bytes} {off} {bytes} {d0} {d1} 0 0 1 0 0 0 0 0 0 0"
        ));
    }
    fn add_dense_bf16(
        sec: &mut Vec<u8>,
        lines: &mut Vec<String>,
        name: &str,
        vals: &[f32],
        ne0: usize,
        ne1: usize,
    ) {
        let off = align_vec(sec, 256);
        for &val in vals {
            sec.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
        }
        let bytes = vals.len() * 2;
        let d0 = ne0.max(1);
        let d1 = ne1.max(1);
        lines.push(format!(
            "{name} 0 4 {off} {bytes} {off} {bytes} {d0} {d1} 0 0 1 0 0 0 0 0 0 0"
        ));
    }
    fn add_dense_f16(
        sec: &mut Vec<u8>,
        lines: &mut Vec<String>,
        name: &str,
        vals: &[f32],
        ne0: usize,
        ne1: usize,
    ) {
        let off = align_vec(sec, 256);
        for &val in vals {
            sec.extend_from_slice(&f32_to_f16(val).to_le_bytes());
        }
        let bytes = vals.len() * 2;
        let d0 = ne0.max(1);
        let d1 = ne1.max(1);
        lines.push(format!(
            "{name} 0 5 {off} {bytes} {off} {bytes} {d0} {d1} 0 0 1 0 0 0 0 0 0 0"
        ));
    }

    let mut dense_i8_sec = Vec::<u8>::new();
    let mut dense_i8_entries = Vec::<String>::new();
    let mut add_dense_i8 = |name: &str,
                            out_dim: usize,
                            in_dim: usize,
                            scale: f32,
                            rng: &mut u64| {
        let off = align_vec(&mut dense_i8_sec, 256);
        let mut scales = Vec::with_capacity(out_dim);
        for _ in 0..out_dim {
            let mut row = vec![0.0f32; in_dim];
            let mut amax = 0.0f32;
            for val in &mut row {
                *val = lcg_f32(rng) * scale;
                amax = amax.max(val.abs());
            }
            let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            scales.push(sc);
            for &val in &row {
                let q = (val * inv).round().clamp(-127.0, 127.0) as i8;
                dense_i8_sec.push(q as u8);
            }
        }
        let sc_off = align_vec(&mut dense_i8_sec, 256);
        for sc in scales {
            dense_i8_sec.extend_from_slice(&sc.to_le_bytes());
        }
        dense_i8_entries.push(format!(
                "\"{name}\":{{\"offset\":{off},\"in\":{in_dim},\"out\":{out_dim},\"scales_offset\":{sc_off},\"scales_zero\":0}}"
            ));
    };

    let mut hc_fp8_sec = Vec::<u8>::new();
    let mut hc_fp8_entries = Vec::<String>::new();
    let mut add_hc_fp8 = |name: &str, rows: usize, cols: usize, scale: f32, rng: &mut u64| {
        let codes_off = align_vec(&mut hc_fp8_sec, 256);
        let mut row_scales = Vec::with_capacity(rows);
        for _ in 0..rows {
            let sc_b16 = f32_to_bf16((lcg_f32(rng).abs() + 0.2) * scale);
            row_scales.push(sc_b16);
            for _ in 0..cols {
                hc_fp8_sec.push(f32_to_fp8_e4m3_byte(lcg_f32(rng) * 1.5));
            }
        }
        let scales_off = align_vec(&mut hc_fp8_sec, 256);
        for sc in row_scales {
            hc_fp8_sec.extend_from_slice(&sc.to_le_bytes());
        }
        hc_fp8_entries.push(format!(
            "\"{name}\":{{\"rows\":{rows},\"cols\":{cols},\"codes\":{codes_off},\"scales\":{scales_off}}}"
        ));
    };

    for l in 0..cfg.num_layers {
        let pfx = format!("blk.{l}.");
        let norm_a: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        let norm_f: Vec<f32> = (0..hc_dim)
            .map(|_| 0.8 + 0.4 * lcg_f32(&mut rng).abs())
            .collect();
        add_dense_f32(
            &mut dense_sec,
            &mut dense_idx_lines,
            &format!("{pfx}hc_attn_norm.weight"),
            &norm_a,
            hc_dim,
            0,
        );
        add_dense_f32(
            &mut dense_sec,
            &mut dense_idx_lines,
            &format!("{pfx}hc_ffn_norm.weight"),
            &norm_f,
            hc_dim,
            0,
        );

        let inj_a: Vec<f32> = (0..hc * hc_dim).map(|_| lcg_f32(&mut rng) * 0.1).collect();
        let inj_f: Vec<f32> = (0..hc * hc_dim).map(|_| lcg_f32(&mut rng) * 0.1).collect();
        add_dense_bf16(
            &mut dense_sec,
            &mut dense_idx_lines,
            &format!("{pfx}hc_attn_inject.weight"),
            &inj_a,
            hc_dim,
            hc,
        );
        add_dense_bf16(
            &mut dense_sec,
            &mut dense_idx_lines,
            &format!("{pfx}hc_ffn_inject.weight"),
            &inj_f,
            hc_dim,
            hc,
        );

        add_hc_fp8(
            &format!("{pfx}hc_attn_down.weight"),
            lr,
            hc_dim,
            0.05,
            &mut rng,
        );
        add_hc_fp8(
            &format!("{pfx}hc_attn_up.weight"),
            hc_dim,
            lr,
            0.05,
            &mut rng,
        );
        add_hc_fp8(
            &format!("{pfx}hc_ffn_down.weight"),
            lr,
            hc_dim,
            0.05,
            &mut rng,
        );
        add_hc_fp8(
            &format!("{pfx}hc_ffn_up.weight"),
            hc_dim,
            lr,
            0.05,
            &mut rng,
        );

        if cfg.ple_layers.contains(&l) {
            let ple_d = cfg.ple_total_dim();
            let pk: Vec<f32> = (0..hc_dim * ple_d)
                .map(|_| lcg_f32(&mut rng) * 0.15)
                .collect();
            let pv: Vec<f32> = (0..h * ple_d).map(|_| lcg_f32(&mut rng) * 0.15).collect();
            let pnk: Vec<f32> = (0..hc_dim)
                .map(|_| 0.9 + 0.2 * lcg_f32(&mut rng).abs())
                .collect();
            let pnq: Vec<f32> = (0..hc_dim)
                .map(|_| 0.9 + 0.2 * lcg_f32(&mut rng).abs())
                .collect();
            let pnc: Vec<f32> = (0..hc_dim)
                .map(|_| 0.9 + 0.2 * lcg_f32(&mut rng).abs())
                .collect();
            let pcv: Vec<f32> = (0..hc_dim * 4).map(|_| lcg_f32(&mut rng) * 0.2).collect();
            add_dense_bf16(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ple_key.weight"),
                &pk,
                ple_d,
                hc_dim,
            );
            add_dense_bf16(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ple_value.weight"),
                &pv,
                ple_d,
                h,
            );
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ple_norm_key.weight"),
                &pnk,
                hc_dim,
                0,
            );
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ple_norm_query.weight"),
                &pnq,
                hc_dim,
                0,
            );
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ple_norm_conv.weight"),
                &pnc,
                hc_dim,
                0,
            );
            add_dense_f16(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ple_conv1d.weight"),
                &pcv,
                4,
                hc_dim,
            );
        }

        if !cfg.is_qsa_layer(l) {
            let conv_ch = cfg.gdn_conv_channels();
            let inner = cfg.gdn_inner_size();
            let vh = cfg.gdn_v_heads;
            add_dense_i8(&format!("{pfx}attn_qkv.weight"), conv_ch, h, 0.15, &mut rng);
            add_dense_i8(&format!("{pfx}attn_gate.weight"), inner, h, 0.15, &mut rng);
            add_dense_i8(&format!("{pfx}ssm_out.weight"), h, inner, 0.15, &mut rng);
            let cw: Vec<f32> = (0..conv_ch * 4).map(|_| lcg_f32(&mut rng) * 0.25).collect();
            let dt: Vec<f32> = (0..vh).map(|_| lcg_f32(&mut rng) * 0.3).collect();
            let sa: Vec<f32> = (0..vh).map(|_| -1.5 - lcg_f32(&mut rng).abs()).collect();
            let sn: Vec<f32> = (0..cfg.gdn_head_dim)
                .map(|_| 0.9 + 0.2 * lcg_f32(&mut rng).abs())
                .collect();
            let wa: Vec<f32> = (0..vh * h).map(|_| lcg_f32(&mut rng) * 0.15).collect();
            let wb: Vec<f32> = (0..vh * h).map(|_| lcg_f32(&mut rng) * 0.15).collect();
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ssm_conv1d.weight"),
                &cw,
                4,
                conv_ch,
            );
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ssm_dt.bias"),
                &dt,
                vh,
                0,
            );
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ssm_a"),
                &sa,
                vh,
                0,
            );
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ssm_norm.weight"),
                &sn,
                cfg.gdn_head_dim,
                0,
            );
            add_dense_bf16(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ssm_alpha.weight"),
                &wa,
                h,
                vh,
            );
            add_dense_bf16(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}ssm_beta.weight"),
                &wb,
                h,
                vh,
            );
        } else {
            let nq = cfg.qsa_q_heads;
            let nkv = cfg.qsa_kv_heads;
            let hd = cfg.qsa_head_dim;
            let idx_h = cfg.qsa_idx_heads;
            let idx_d = cfg.qsa_idx_dim;
            add_dense_i8(
                &format!("{pfx}attn_q.weight"),
                nq * 2 * hd,
                h,
                0.15,
                &mut rng,
            );
            add_dense_i8(&format!("{pfx}attn_k.weight"), nkv * hd, h, 0.15, &mut rng);
            add_dense_i8(&format!("{pfx}attn_v.weight"), nkv * hd, h, 0.15, &mut rng);
            add_dense_i8(
                &format!("{pfx}indexer.q_proj.weight"),
                idx_h * idx_d,
                h,
                0.15,
                &mut rng,
            );
            add_dense_i8(
                &format!("{pfx}indexer.k_proj.weight"),
                idx_d,
                h,
                0.15,
                &mut rng,
            );
            add_dense_i8(
                &format!("{pfx}attn_output.weight"),
                h,
                nq * hd,
                0.15,
                &mut rng,
            );
            let qn: Vec<f32> = (0..hd)
                .map(|_| 0.9 + 0.2 * lcg_f32(&mut rng).abs())
                .collect();
            let kn: Vec<f32> = (0..hd)
                .map(|_| 0.9 + 0.2 * lcg_f32(&mut rng).abs())
                .collect();
            let iqn: Vec<f32> = (0..idx_d)
                .map(|_| 0.9 + 0.2 * lcg_f32(&mut rng).abs())
                .collect();
            let ikn: Vec<f32> = (0..idx_d)
                .map(|_| 0.9 + 0.2 * lcg_f32(&mut rng).abs())
                .collect();
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}attn_q_norm.weight"),
                &qn,
                hd,
                0,
            );
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}attn_k_norm.weight"),
                &kn,
                hd,
                0,
            );
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}indexer.q_norm.weight"),
                &iqn,
                idx_d,
                0,
            );
            add_dense_f32(
                &mut dense_sec,
                &mut dense_idx_lines,
                &format!("{pfx}indexer.k_norm.weight"),
                &ikn,
                idx_d,
                0,
            );
        }

        let rw: Vec<f32> = (0..cfg.num_experts * h)
            .map(|_| lcg_f32(&mut rng) * 0.2)
            .collect();
        let sw: Vec<f32> = (0..h).map(|_| lcg_f32(&mut rng) * 0.2).collect();
        add_dense_bf16(
            &mut dense_sec,
            &mut dense_idx_lines,
            &format!("{pfx}ffn_gate_inp.weight"),
            &rw,
            h,
            cfg.num_experts,
        );
        add_dense_bf16(
            &mut dense_sec,
            &mut dense_idx_lines,
            &format!("{pfx}ffn_gate_inp_shexp.weight"),
            &sw,
            h,
            1,
        );
        add_dense_i8(
            &format!("{pfx}ffn_gate_shexp.weight"),
            cfg.shared_ff_size,
            h,
            0.15,
            &mut rng,
        );
        add_dense_i8(
            &format!("{pfx}ffn_up_shexp.weight"),
            cfg.shared_ff_size,
            h,
            0.15,
            &mut rng,
        );
        add_dense_i8(
            &format!("{pfx}ffn_down_shexp.weight"),
            h,
            cfg.shared_ff_size,
            0.15,
            &mut rng,
        );
    }

    let out_norm: Vec<f32> = (0..hc_dim)
        .map(|_| 0.9 + 0.2 * lcg_f32(&mut rng).abs())
        .collect();
    add_dense_f32(
        &mut dense_sec,
        &mut dense_idx_lines,
        "output_hc_norm.weight",
        &out_norm,
        hc_dim,
        0,
    );
    add_hc_fp8("output_hc_down.weight", lr, hc_dim, 0.05, &mut rng);
    add_hc_fp8("output_hc_up.weight", hc_dim, lr, 0.05, &mut rng);

    let mut head_i8_sec = Vec::<u8>::new();
    let mut head_scales = Vec::with_capacity(v);
    for _ in 0..v {
        let mut row = vec![0.0f32; h];
        let mut amax = 0.0f32;
        for val in &mut row {
            *val = lcg_f32(&mut rng) * 0.15;
            amax = amax.max(val.abs());
        }
        let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        head_scales.push(sc);
        for &val in &row {
            head_i8_sec.push(((val * inv).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
    let head_sc_off = align_vec(&mut head_i8_sec, 256);
    for sc in head_scales {
        head_i8_sec.extend_from_slice(&sc.to_le_bytes());
    }

    let mut gguf_sec = Vec::<u8>::new();
    let tok_emb_bytes = pack_q8_0_matrix(v, h, 0.4, &mut rng);
    let tok_emb_off = 0u64;
    let tok_emb_len = tok_emb_bytes.len() as u64;
    gguf_sec.extend_from_slice(&tok_emb_bytes);
    let ple_rows_total: u64 = cfg.ple_head_vocab_sizes.iter().sum();
    let ple_off = align_vec(&mut gguf_sec, 256);
    let ple_bytes_vec =
        pack_iq4_nl_matrix(ple_rows_total as usize, cfg.ple_head_dim, 0.4, &mut rng);
    let ple_len = ple_bytes_vec.len() as u64;
    gguf_sec.extend_from_slice(&ple_bytes_vec);

    let ff = cfg.expert_ff_size;
    let gu_mat_bytes = (ff / 16) * (h / 16) * 128;
    let blob_bytes = cfg.expert_blob_bytes();
    let total_experts = cfg.num_layers * cfg.num_experts;
    let mut experts_sec = vec![0u8; total_experts * blob_bytes];
    let mut layout_lines = Vec::with_capacity(1 + cfg.num_layers + total_experts);
    layout_lines.push(format!(
        "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert {}, total {})",
        cfg.num_experts,
        experts_sec.len()
    ));
    for l in 0..cfg.num_layers {
        let layer_off = l * cfg.num_experts * blob_bytes;
        layout_lines.push(format!(
            "{l} {t} {t} {layer_off} {blob_bytes} {t}",
            t = BASALT_TYPE_STQ_P1_N64
        ));
        for e in 0..cfg.num_experts {
            layout_lines.push(format!(
                "e {l} {e} {t} {t} {t} {blob_bytes}",
                t = BASALT_TYPE_STQ_P1_N64
            ));
            let base = (l * cfg.num_experts + e) * blob_bytes;
            for b in &mut experts_sec[base..base + 3 * gu_mat_bytes] {
                *b = (lcg_next(&mut rng) & 0xff) as u8;
            }
            let vec_count = 3 * (h + ff);
            for vi in 0..vec_count {
                let s16 = f32_to_f16(0.12 + 0.08 * lcg_f32(&mut rng));
                let pos = base + 3 * gu_mat_bytes + vi * 2;
                experts_sec[pos..pos + 2].copy_from_slice(&s16.to_le_bytes());
            }
        }
    }
    let experts_layout_bytes = layout_lines.join("\n").into_bytes();

    let mut dflash2_sec = Vec::<u8>::new();
    let dflash2_json_str = if let Some(ref df) = cfg.dflash2 {
        let mut t_entries = Vec::<String>::new();
        let fmt_usize_slice = |xs: &[usize]| -> String {
            let parts: Vec<String> = xs.iter().map(ToString::to_string).collect();
            format!("[{}]", parts.join(","))
        };
        fn add_df_bf16(
            sec: &mut Vec<u8>,
            entries: &mut Vec<String>,
            name: &str,
            shape: &[usize],
            scale: f32,
            rng: &mut u64,
        ) {
            let off = align_vec(sec, 256);
            let elems: usize = shape.iter().product();
            for _ in 0..elems {
                let b16 = f32_to_bf16(lcg_f32(rng) * scale);
                sec.extend_from_slice(&b16.to_le_bytes());
            }
            let bytes = elems * 2;
            let parts: Vec<String> = shape.iter().map(ToString::to_string).collect();
            entries.push(format!(
                "\"{name}\":{{\"shape\":[{}],\"offset\":{off},\"bytes\":{bytes},\"type\":\"BF16\"}}",
                parts.join(",")
            ));
        }
        fn add_df_q8(
            sec: &mut Vec<u8>,
            entries: &mut Vec<String>,
            name: &str,
            rows: usize,
            cols: usize,
            scale: f32,
            rng: &mut u64,
        ) {
            let off = align_vec(sec, 256);
            let raw = pack_q8_0_matrix(rows, cols, scale, rng);
            let bytes = raw.len();
            sec.extend_from_slice(&raw);
            entries.push(format!(
                "\"{name}\":{{\"shape\":[{rows},{cols}],\"offset\":{off},\"bytes\":{bytes},\"type\":\"Q8_0\"}}"
            ));
        }

        add_df_bf16(
            &mut dflash2_sec,
            &mut t_entries,
            "candidate_selector.hidden_projection.weight",
            &[df.rank, h],
            0.15,
            &mut rng,
        );
        add_df_bf16(
            &mut dflash2_sec,
            &mut t_entries,
            "candidate_selector.predecessor_codebook",
            &[v, df.rank],
            0.15,
            &mut rng,
        );
        add_df_bf16(
            &mut dflash2_sec,
            &mut t_entries,
            "candidate_selector.successor_codebook",
            &[v, df.rank],
            0.15,
            &mut rng,
        );
        add_df_q8(
            &mut dflash2_sec,
            &mut t_entries,
            "fc.weight",
            h,
            df.target_layers.len() * h,
            0.15,
            &mut rng,
        );
        add_df_bf16(
            &mut dflash2_sec,
            &mut t_entries,
            "hidden_norm.weight",
            &[h],
            0.9,
            &mut rng,
        );
        let groups = h / df.conv_group;
        let q_dim = df.heads * df.head_dim;
        let kv_dim = df.kv_heads * df.head_dim;
        for dl in 0..df.layers {
            let lp = format!("layers.{dl}.");
            add_df_bf16(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}attention_conv.base_kernel"),
                &[2, 2, h],
                0.1,
                &mut rng,
            );
            add_df_bf16(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}attention_conv.kernel_projection.weight"),
                &[4 * groups, h],
                0.1,
                &mut rng,
            );
            add_df_bf16(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}input_layernorm.weight"),
                &[h],
                0.9,
                &mut rng,
            );
            add_df_q8(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}mlp.down_proj.weight"),
                h,
                df.ff_size,
                0.15,
                &mut rng,
            );
            add_df_q8(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}mlp.gate_proj.weight"),
                df.ff_size,
                h,
                0.15,
                &mut rng,
            );
            add_df_q8(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}mlp.up_proj.weight"),
                df.ff_size,
                h,
                0.15,
                &mut rng,
            );
            add_df_bf16(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}mlp_conv.base_kernel"),
                &[2, 2, h],
                0.1,
                &mut rng,
            );
            add_df_bf16(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}mlp_conv.kernel_projection.weight"),
                &[4 * groups, h],
                0.1,
                &mut rng,
            );
            add_df_bf16(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}post_attention_layernorm.weight"),
                &[h],
                0.9,
                &mut rng,
            );
            add_df_bf16(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}self_attn.k_norm.weight"),
                &[df.head_dim],
                0.9,
                &mut rng,
            );
            add_df_q8(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}self_attn.k_proj.weight"),
                kv_dim,
                h,
                0.15,
                &mut rng,
            );
            add_df_q8(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}self_attn.o_proj.weight"),
                h,
                q_dim,
                0.15,
                &mut rng,
            );
            add_df_bf16(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}self_attn.q_norm.weight"),
                &[df.head_dim],
                0.9,
                &mut rng,
            );
            add_df_q8(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}self_attn.q_proj.weight"),
                q_dim,
                h,
                0.15,
                &mut rng,
            );
            add_df_q8(
                &mut dflash2_sec,
                &mut t_entries,
                &format!("{lp}self_attn.v_proj.weight"),
                kv_dim,
                h,
                0.15,
                &mut rng,
            );
        }
        add_df_bf16(
            &mut dflash2_sec,
            &mut t_entries,
            "norm.weight",
            &[h],
            0.9,
            &mut rng,
        );
        let tl_str = fmt_usize_slice(&df.target_layers);
        format!(
            ",\"dflash2\":{{\"section\":\"dflash2\",\"format\":\"tensors\",\"layers\":{},\"block\":{},\"mask_token_id\":{},\"target_layers\":{},\"window\":{},\"causal\":{},\"heads\":{},\"kv_heads\":{},\"head_dim\":{},\"ff\":{},\"rope_theta\":{},\"eps\":{},\"conv_group\":{},\"rank\":{},\"top_k\":{},\"bytes\":{},\"tensors\":{{{}}}}}",
            df.layers,
            df.block,
            df.mask_token_id,
            tl_str,
            df.window,
            df.causal,
            df.heads,
            df.kv_heads,
            df.head_dim,
            df.ff_size,
            df.rope_theta,
            df.eps,
            df.conv_group,
            df.rank,
            df.top_k,
            dflash2_sec.len(),
            t_entries.join(",")
        )
    } else {
        String::new()
    };

    let fmt_bools = |xs: &[bool]| -> String {
        let p: Vec<&str> = xs
            .iter()
            .map(|&b| if b { "true" } else { "false" })
            .collect();
        format!("[{}]", p.join(","))
    };
    let fmt_usizes = |xs: &[usize]| -> String {
        let p: Vec<String> = xs.iter().map(ToString::to_string).collect();
        format!("[{}]", p.join(","))
    };
    let fmt_u64s = |xs: &[u64]| -> String {
        let p: Vec<String> = xs.iter().map(ToString::to_string).collect();
        format!("[{}]", p.join(","))
    };
    let recurrent_flags: Vec<bool> = cfg
        .layer_kinds
        .iter()
        .map(|&k| k == Qwen4LayerKind::Gdn)
        .collect();
    let compress_ratios: Vec<usize> = recurrent_flags
        .iter()
        .map(|&r| if r { 0 } else { 4 })
        .collect();
    let meta_str = format!(
        "{{\"format\":\"basalt\",\"version\":2,\"name\":\"{}\",\"arch\":\"qwen4exp\",\"gguf_kv\":{{\"general.architecture\":\"qwen4exp\",\"qwen4exp.block_count\":{},\"qwen4exp.context_length\":{},\"qwen4exp.embedding_length\":{},\"qwen4exp.vocab_size\":{},\"qwen4exp.attention.layer_norm_rms_epsilon\":{},\"qwen4exp.attention.head_count\":{},\"qwen4exp.attention.head_count_kv\":{},\"qwen4exp.attention.key_length\":{},\"qwen4exp.attention.value_length\":{},\"qwen4exp.attention.recurrent_layers\":{},\"qwen4exp.attention.compress_ratios\":{},\"qwen4exp.attention.indexer.head_count\":{},\"qwen4exp.attention.indexer.key_length\":{},\"qwen4exp.attention.indexer.top_k\":{},\"qwen4exp.rope.dimension_count\":{},\"qwen4exp.rope.freq_base\":{},\"qwen4exp.rope.dimension_sections\":{},\"qwen4exp.rope.mrope_interleaved\":true,\"qwen4exp.ssm.conv_kernel\":{},\"qwen4exp.ssm.group_count\":{},\"qwen4exp.ssm.inner_size\":{},\"qwen4exp.ssm.state_size\":{},\"qwen4exp.ssm.time_step_rank\":{},\"qwen4exp.hyper_connection.count\":{},\"qwen4exp.hyper_connection.low_rank\":{},\"qwen4exp.expert_count\":{},\"qwen4exp.expert_used_count\":{},\"qwen4exp.expert_feed_forward_length\":{},\"qwen4exp.expert_shared_feed_forward_length\":{},\"qwen4exp.expert_weights_norm\":{},\"qwen4exp.ple.layers\":{},\"qwen4exp.ple.ngram_size\":{},\"qwen4exp.ple.heads_per_ngram\":{},\"qwen4exp.embedding_length_per_layer_input\":{},\"qwen4exp.ple.conv_kernel\":{},\"qwen4exp.ple.eos_token_id\":{},\"qwen4exp.ple.image_token_id\":{},\"qwen4exp.ple.layer_multipliers\":{},\"qwen4exp.ple.head_vocab_sizes\":{},\"qwen4exp.ple.head_offsets\":{},\"tokenizer.ggml.bos_token_id\":{},\"tokenizer.ggml.eos_token_id\":{},\"tokenizer.ggml.add_bos_token\":{}}},\"tensors\":{{\"token_embd.weight\":{{\"type\":\"Q8_0\",\"type_id\":8,\"shape\":[{h},{v}],\"bytes\":{tok_emb_len},\"offset\":{tok_emb_off}}},\"per_layer_token_embd.weight\":{{\"type\":\"IQ4_NL\",\"type_id\":{},\"shape\":[{},{ple_rows_total}],\"bytes\":{ple_len},\"offset\":{ple_off}}}}},\"dense_i8\":{{\"tensors\":{{{}}}}},\"hc_fp8\":{{\"tensors\":{{{}}}}},\"head_i8\":{{\"section\":\"head_i8\",\"bytes\":{},\"in\":{h},\"out\":{v},\"scales_offset\":{head_sc_off}}}{}}}",
        cfg.model_name,
        cfg.num_layers,
        cfg.context_length,
        cfg.hidden_size,
        cfg.vocab_size,
        cfg.rms_eps,
        cfg.qsa_q_heads,
        cfg.qsa_kv_heads,
        cfg.qsa_head_dim,
        cfg.qsa_head_dim,
        fmt_bools(&recurrent_flags),
        fmt_usizes(&compress_ratios),
        cfg.qsa_idx_heads,
        cfg.qsa_idx_dim,
        cfg.qsa_idx_top_k,
        cfg.rotary_dim,
        cfg.rope_theta,
        fmt_usizes(&cfg.mrope_sections),
        cfg.gdn_conv_kernel,
        cfg.gdn_qk_heads,
        cfg.gdn_inner_size(),
        cfg.gdn_head_dim,
        cfg.gdn_v_heads,
        cfg.hc_count,
        cfg.hc_lr,
        cfg.num_experts,
        cfg.top_k,
        cfg.expert_ff_size,
        cfg.shared_ff_size,
        cfg.expert_weights_norm,
        fmt_usizes(&cfg.ple_layers),
        cfg.ple_ngram_size,
        cfg.ple_heads_per_ngram,
        cfg.ple_head_dim,
        cfg.ple_conv_kernel,
        cfg.ple_eos_token_id,
        cfg.ple_image_token_id,
        fmt_u64s(&cfg.ple_multipliers),
        fmt_u64s(&cfg.ple_head_vocab_sizes),
        fmt_u64s(&cfg.ple_head_offsets),
        cfg.bos_token_id,
        cfg.eos_token_id,
        cfg.add_bos_token,
        BASALT_TYPE_IQ4_NL,
        cfg.ple_head_dim,
        dense_i8_entries.join(","),
        hc_fp8_entries.join(","),
        head_i8_sec.len(),
        dflash2_json_str
    );
    let meta_bytes = meta_str.into_bytes();
    let dense_idx_bytes = dense_idx_lines.join("\n").into_bytes();

    let mut sections: Vec<(&str, Vec<u8>)> = vec![
        ("dense", dense_sec),
        ("dense.index", dense_idx_bytes),
        ("gguf", gguf_sec),
        ("dense_i8", dense_i8_sec),
        ("hc_fp8", hc_fp8_sec),
        ("head_i8", head_i8_sec),
        ("experts.layout", experts_layout_bytes),
        ("experts", experts_sec),
        ("meta", meta_bytes),
    ];
    if !dflash2_sec.is_empty() {
        sections.push(("dflash2", dflash2_sec));
    }

    let mut cur_off = BASALT_HEADER_BYTES;
    let mut offsets = Vec::with_capacity(sections.len());
    for (_, data) in &sections {
        cur_off = (cur_off + 4095) & !4095;
        offsets.push(cur_off);
        cur_off += data.len();
    }
    let total_len = (cur_off + 4095) & !4095;
    let mut file_buf = vec![0u8; total_len];
    file_buf[0..8].copy_from_slice(&BASALT_MAGIC);
    file_buf[8..12].copy_from_slice(&2u32.to_le_bytes());
    file_buf[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    file_buf[16..24].copy_from_slice(&(total_len as u64).to_le_bytes());
    file_buf[24] = 0;
    file_buf[25] = 0;

    for (i, (name, data)) in sections.iter().enumerate() {
        let off = BASALT_FILE_HEADER_BYTES + i * BASALT_SECTION_ENTRY_BYTES;
        let nb = name.as_bytes();
        file_buf[off..off + nb.len()].copy_from_slice(nb);
        file_buf[off + 64..off + 72].copy_from_slice(&(offsets[i] as u64).to_le_bytes());
        file_buf[off + 72..off + 80].copy_from_slice(&(data.len() as u64).to_le_bytes());
        let digest = sha256(data);
        file_buf[off + 80..off + 112].copy_from_slice(&digest);
        file_buf[off + 112] = 0;
        file_buf[offsets[i]..offsets[i] + data.len()].copy_from_slice(data);
    }
    let sec_hash = sha256(
        &file_buf[BASALT_FILE_HEADER_BYTES
            ..BASALT_FILE_HEADER_BYTES + sections.len() * BASALT_SECTION_ENTRY_BYTES],
    );
    file_buf[32..64].copy_from_slice(&sec_hash);

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, &file_buf)?;
    Ok(())
}
