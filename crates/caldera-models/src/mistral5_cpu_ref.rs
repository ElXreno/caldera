use crate::{CapturedLayerOutput, CapturedTrace, ModelError};
use caldera_formats::{
    Abl4File, Abl4Site, BasaltDiskSlice, BasaltFile, DenseLoraFile, DenseLoraTarget,
    Mistral5PackMeta, Mistral5VisionPackMeta, e8m0_to_f32, fp8_e4m3_to_f32,
};
use caldera_hal::DType;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

const E2M1_F64_LUT: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mistral5BlockKind {
    Gdp,
    Sdsa,
    Mlp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mistral5BlockSpec {
    pub block_idx: usize,
    pub layer_idx: usize,
    pub kind: Mistral5BlockKind,
    pub mixer_block: usize,
    pub gdp_idx: Option<usize>,
    pub sdsa_idx: Option<usize>,
    pub moe_idx: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mistral5Config {
    pub name: String,
    pub arch: String,
    pub block_count: usize,
    pub layer_pattern: String,
    pub blocks: Vec<Mistral5BlockSpec>,
    pub context_length: usize,
    pub hidden_size: usize,
    pub feed_forward_length: usize,
    pub vocab_size: usize,
    pub rms_eps: f64,
    pub attn_head_count: usize,
    pub attn_head_count_kv: usize,
    pub attn_head_dim: usize,
    pub idx_head_count: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub idx_layer_norm_eps: f64,
    pub gdp_head_count: usize,
    pub gdp_key_dim: usize,
    pub gdp_value_dim: usize,
    pub gdp_householder_count: usize,
    pub gdp_conv_kernel: usize,
    pub residual_stream_count: usize,
    pub residual_max_forget: f64,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_shared_count: usize,
    pub expert_feed_forward_length: usize,
    pub expert_latent_length: usize,
    pub expert_weights_scale: f64,
    pub expert_layer_count: usize,
    pub activation_clamp: f64,
    pub nextn_predict_layers: usize,
    pub nextn_depth: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub padding_token_id: Option<u32>,
    pub unknown_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub tokenizer_pattern: Option<String>,
    pub tokenizer_version: Option<String>,
    #[serde(default)]
    pub vision: Option<Mistral5VisionPackMeta>,
}

pub type BasaltModelConfig = Mistral5Config;

impl Mistral5Config {
    pub fn parse_layer_pattern(pattern: &str) -> Result<Vec<Mistral5BlockSpec>, ModelError> {
        let mut blocks: Vec<Mistral5BlockSpec> = Vec::new();
        let mut mixer_count = 0usize;
        let mut gdp_count = 0usize;
        let mut sdsa_count = 0usize;
        let mut moe_count = 0usize;

        for (layer_idx, ch) in pattern.chars().enumerate() {
            match ch {
                'M' => {
                    let block_idx = blocks.len();
                    blocks.push(Mistral5BlockSpec {
                        block_idx,
                        layer_idx,
                        kind: Mistral5BlockKind::Gdp,
                        mixer_block: mixer_count,
                        gdp_idx: Some(gdp_count),
                        sdsa_idx: None,
                        moe_idx: None,
                    });
                    mixer_count += 1;
                    gdp_count += 1;
                }
                '*' => {
                    let block_idx = blocks.len();
                    blocks.push(Mistral5BlockSpec {
                        block_idx,
                        layer_idx,
                        kind: Mistral5BlockKind::Sdsa,
                        mixer_block: mixer_count,
                        gdp_idx: None,
                        sdsa_idx: Some(sdsa_count),
                        moe_idx: None,
                    });
                    mixer_count += 1;
                    sdsa_count += 1;
                }
                '-' => {
                    let block_idx = blocks.len();
                    blocks.push(Mistral5BlockSpec {
                        block_idx,
                        layer_idx,
                        kind: Mistral5BlockKind::Mlp,
                        mixer_block: mixer_count.saturating_sub(1),
                        gdp_idx: None,
                        sdsa_idx: None,
                        moe_idx: None,
                    });
                }
                'E' => {
                    let prev = blocks.last_mut().ok_or_else(|| {
                        ModelError::InvalidConfig("leading 'E' in mistral5 layer_pattern".into())
                    })?;
                    if prev.kind == Mistral5BlockKind::Mlp || prev.moe_idx.is_some() {
                        return Err(ModelError::InvalidConfig(format!(
                            "invalid 'E' placement at pattern index {layer_idx}"
                        )));
                    }
                    prev.moe_idx = Some(moe_count);
                    moe_count += 1;
                }
                other => {
                    return Err(ModelError::InvalidConfig(format!(
                        "unsupported char '{other}' in mistral5 layer_pattern"
                    )));
                }
            }
        }

        if blocks.is_empty() {
            return Err(ModelError::InvalidConfig(
                "empty mistral5 layer_pattern".into(),
            ));
        }
        Ok(blocks)
    }

    pub fn from_pack_meta(pack: &Mistral5PackMeta) -> Result<Self, ModelError> {
        let blocks = Self::parse_layer_pattern(&pack.layer_pattern)?;
        if pack.layer_pattern.chars().count() != pack.block_count {
            return Err(ModelError::InvalidConfig(format!(
                "layer_pattern length {} != block_count {}",
                pack.layer_pattern.chars().count(),
                pack.block_count
            )));
        }
        let moe_blocks = blocks.iter().filter(|b| b.moe_idx.is_some()).count();
        if moe_blocks != pack.expert_layer_count {
            return Err(ModelError::InvalidConfig(format!(
                "pattern MoE count {moe_blocks} != expert_layer_count {}",
                pack.expert_layer_count
            )));
        }
        if pack.residual_stream_count != 3 {
            return Err(ModelError::InvalidConfig(format!(
                "expected 3 residual streams, got {}",
                pack.residual_stream_count
            )));
        }
        Ok(Self {
            name: pack.name.clone(),
            arch: pack.arch.clone(),
            block_count: pack.block_count,
            layer_pattern: pack.layer_pattern.clone(),
            blocks,
            context_length: pack.context_length,
            hidden_size: pack.embedding_length,
            feed_forward_length: pack.feed_forward_length,
            vocab_size: pack.vocab_size,
            rms_eps: pack.rms_eps,
            attn_head_count: pack.attn_head_count,
            attn_head_count_kv: pack.attn_head_count_kv,
            attn_head_dim: pack.attn_key_length,
            idx_head_count: pack.idx_head_count,
            idx_head_dim: pack.idx_key_length,
            idx_top_k: pack.idx_top_k,
            idx_layer_norm_eps: pack.idx_layer_norm_eps,
            gdp_head_count: pack.gdp_head_count,
            gdp_key_dim: pack.gdp_key_length,
            gdp_value_dim: pack.gdp_value_length,
            gdp_householder_count: pack.gdp_householder_count,
            gdp_conv_kernel: pack.gdp_conv_kernel,
            residual_stream_count: pack.residual_stream_count,
            residual_max_forget: pack.residual_max_forget,
            expert_count: pack.expert_count,
            expert_used_count: pack.expert_used_count,
            expert_shared_count: pack.expert_shared_count,
            expert_feed_forward_length: pack.expert_feed_forward_length,
            expert_latent_length: pack.expert_latent_length,
            expert_weights_scale: pack.expert_weights_scale,
            expert_layer_count: pack.expert_layer_count,
            activation_clamp: pack.activation_clamp,
            nextn_predict_layers: pack.nextn_predict_layers,
            nextn_depth: pack.nextn_depth,
            bos_token_id: pack.bos_token_id,
            eos_token_id: pack.eos_token_id,
            padding_token_id: pack.padding_token_id,
            unknown_token_id: pack.unknown_token_id,
            add_bos_token: pack.add_bos_token,
            tokenizer_pattern: pack.tokenizer_pattern.clone(),
            tokenizer_version: pack.tokenizer_version.clone(),
            vision: pack.vision.clone(),
        })
    }

    pub fn from_basalt(bf: &BasaltFile) -> Result<Self, ModelError> {
        let meta = bf
            .meta
            .as_ref()
            .ok_or_else(|| ModelError::InvalidConfig("basalt file missing meta section".into()))?;
        let pack = meta.mistral5_config()?;
        Self::from_pack_meta(&pack)
    }

    pub fn num_logical_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn num_gdp_layers(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.kind == Mistral5BlockKind::Gdp)
            .count()
    }

    pub fn num_sdsa_layers(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.kind == Mistral5BlockKind::Sdsa)
            .count()
    }

    pub fn gdp_conv_cols(&self) -> usize {
        let q = self.gdp_head_count * self.gdp_key_dim;
        let k = self.gdp_head_count * self.gdp_householder_count * self.gdp_key_dim;
        let v = self.gdp_head_count * self.gdp_householder_count * self.gdp_value_dim;
        q + k + v
    }

    pub fn gdp_z_dim(&self) -> usize {
        self.gdp_head_count * self.gdp_value_dim
    }

    pub fn gdp_checkpoint_bytes_per_slot(&self) -> usize {
        let n_gdp = self.num_gdp_layers();
        let state_bytes = self.gdp_head_count * self.gdp_value_dim * self.gdp_key_dim * 4;
        let conv_bytes = self.gdp_conv_kernel.saturating_sub(1) * self.gdp_conv_cols() * 4;
        n_gdp * (state_bytes + conv_bytes)
    }
}

#[derive(Debug, Clone)]
pub struct Mistral5ForwardOutput {
    pub logits: Vec<f32>,
    pub h_final: Vec<f32>,
    pub layers: Vec<CapturedLayerOutput>,
}

#[derive(Debug, Clone)]
pub struct Mistral5MtpOutput {
    pub draft_tokens: Vec<u32>,
    pub logits_per_step: Vec<Vec<f32>>,
    pub h_final_per_step: Vec<Vec<f32>>,
}

struct WeightMatrix {
    dtype: DType,
    cols: usize,
    rows: usize,
    raw: Vec<u8>,
}

#[derive(Clone)]
struct SdsaKvRow {
    k_codes: Vec<u8>,
    v_codes: Vec<u8>,
    k_scale: Vec<f32>,
    v_scale: Vec<f32>,
}

#[derive(Clone)]
struct SdsaIdxRow {
    k_codes: Vec<u8>,
    s_k: f32,
}

#[inline(always)]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline(always)]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline(always)]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

#[inline(always)]
fn relu2_clamped_f64(z: f64, clamp: f64) -> f64 {
    if z <= 0.0 || clamp <= 0.0 {
        return 0.0;
    }
    let v = (clamp * (z / clamp).tanh()).max(0.0);
    v * v
}

#[inline(always)]
fn bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits((bits as u32) << 16) as f64
}

fn pow2_scale(amax: f32) -> f32 {
    if amax <= 0.0 || !amax.is_finite() {
        return 0.0;
    }
    let x = amax / 448.0;
    let bits = x.to_bits();
    if (bits & 0x7f80_0000) == 0 {
        let mut p = f32::from_bits(0x0080_0000);
        while p * 0.5 >= x {
            p *= 0.5;
        }
        if p < x { p * 2.0 } else { p }
    } else if (bits & 0x007f_ffff) == 0 {
        x
    } else {
        let exp = ((bits >> 23) & 0xff) + 1;
        if exp >= 255 {
            f32::from_bits(0x7f00_0000)
        } else {
            f32::from_bits(exp << 23)
        }
    }
}

pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7f;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs_val = val.abs();
    if abs_val == 0.0 {
        return sign;
    }
    if abs_val >= 448.0 {
        return sign | 0x7e;
    }
    if abs_val < (1.0f32 / 64.0f32) {
        let scaled = (abs_val as f64) * 512.0;
        let m = scaled.round_ties_even() as u8;
        if m == 0 {
            return sign;
        }
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | m;
    }
    let bits = abs_val.to_bits();
    let exp_f32 = ((bits >> 23) & 0xff) as i32 - 127;
    let mant_f32 = bits & 0x007f_ffff;
    let mut e4m3_exp = exp_f32 + 7;
    let rem = mant_f32 & 0x000f_ffff;
    let half = 0x0008_0000u32;
    let mut m3 = mant_f32 >> 20;
    if rem > half || (rem == half && (m3 & 1) == 1) {
        m3 += 1;
        if m3 == 8 {
            m3 = 0;
            e4m3_exp += 1;
        }
    }
    if e4m3_exp > 15 || (e4m3_exp == 15 && m3 >= 7) {
        return sign | 0x7e;
    }
    sign | ((e4m3_exp as u8) << 3) | (m3 as u8)
}

struct QuantLuts {
    e8m0: [f64; 256],
    fp8: [f64; 256],
}

impl QuantLuts {
    fn new() -> Self {
        let mut e8m0 = [0.0f64; 256];
        let mut fp8 = [0.0f64; 256];
        for i in 0..256 {
            e8m0[i] = e8m0_to_f32(i as u8) as f64;
            fp8[i] = fp8_e4m3_to_f32(i as u8) as f64;
        }
        Self { e8m0, fp8 }
    }
}

fn rmsnorm_f64(x: &[f32], weight: &[f32], eps: f64, out: &mut [f32]) {
    let n = x.len();
    let mut sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sq += vf * vf;
    }
    let inv = 1.0f64 / (sq / (n as f64) + eps).sqrt();
    for i in 0..n {
        out[i] = ((x[i] as f64) * inv * (weight[i] as f64)) as f32;
    }
}

fn layernorm_f64(x: &[f32], weight: &[f32], bias: &[f32], eps: f64, out: &mut [f32]) {
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x {
        sum += v as f64;
    }
    let mean = sum / (n as f64);
    let mut var = 0.0f64;
    for &v in x {
        let d = (v as f64) - mean;
        var += d * d;
    }
    let inv = 1.0f64 / (var / (n as f64) + eps).sqrt();
    for i in 0..n {
        let norm = ((x[i] as f64) - mean) * inv;
        out[i] = (norm * (weight[i] as f64) + (bias[i] as f64)) as f32;
    }
}

fn row_byte_stride(dtype: DType, cols: usize) -> Result<usize, ModelError> {
    match dtype {
        DType::F32 => Ok(cols * 4),
        DType::Bf16 | DType::F16 => Ok(cols * 2),
        DType::MxFp8 => {
            if !cols.is_multiple_of(128) {
                return Err(ModelError::ShapeMismatch(format!(
                    "mxfp8 cols {cols} not divisible by 128"
                )));
            }
            Ok((cols / 128) * 132)
        }
        DType::MxFp4 => {
            if !cols.is_multiple_of(32) {
                return Err(ModelError::ShapeMismatch(format!(
                    "mxfp4 cols {cols} not divisible by 32"
                )));
            }
            Ok((cols / 32) * 17)
        }
        other => Err(ModelError::InvalidConfig(format!(
            "unsupported matrix dtype {other:?}"
        ))),
    }
}

#[inline]
fn dot_row_f64(dtype: DType, row: &[u8], x: &[f32], luts: &QuantLuts) -> f32 {
    match dtype {
        DType::F32 => {
            let mut acc = 0.0f64;
            for (c, &xv) in row.as_chunks::<4>().0.iter().zip(x.iter()) {
                acc += (f32::from_le_bytes(*c) as f64) * (xv as f64);
            }
            acc as f32
        }
        DType::Bf16 => {
            let mut acc = 0.0f64;
            for (c, &xv) in row.as_chunks::<2>().0.iter().zip(x.iter()) {
                acc += bf16_to_f64(u16::from_le_bytes(*c)) * (xv as f64);
            }
            acc as f32
        }
        DType::F16 => {
            let mut acc = 0.0f64;
            for (c, &xv) in row.as_chunks::<2>().0.iter().zip(x.iter()) {
                acc += (caldera_cpu::f16_to_f32(u16::from_le_bytes(*c)) as f64) * (xv as f64);
            }
            acc as f32
        }
        DType::MxFp8 => {
            let mut acc = 0.0f64;
            for (blk, x_blk) in row
                .as_chunks::<132>()
                .0
                .iter()
                .zip(x.as_chunks::<128>().0.iter())
            {
                let scales = &blk[0..4];
                let codes = &blk[4..132];
                for g in 0..4 {
                    let s = luts.e8m0[scales[g] as usize];
                    let gc = &codes[g * 32..(g + 1) * 32];
                    let gx = &x_blk[g * 32..(g + 1) * 32];
                    let mut sub = 0.0f64;
                    for j in 0..32 {
                        sub += luts.fp8[gc[j] as usize] * (gx[j] as f64);
                    }
                    acc += s * sub;
                }
            }
            acc as f32
        }
        DType::MxFp4 => {
            let mut acc = 0.0f64;
            for (blk, x_blk) in row
                .as_chunks::<17>()
                .0
                .iter()
                .zip(x.as_chunks::<32>().0.iter())
            {
                let s = luts.e8m0[blk[0] as usize];
                let nibs = &blk[1..17];
                let mut sub = 0.0f64;
                for i in 0..16 {
                    let b = nibs[i];
                    let lo = E2M1_F64_LUT[(b & 0x0f) as usize];
                    let hi = E2M1_F64_LUT[(b >> 4) as usize];
                    sub += lo * (x_blk[i] as f64) + hi * (x_blk[i + 16] as f64);
                }
                acc += s * sub;
            }
            acc as f32
        }
        _ => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn matvec_raw(
    dtype: DType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    luts: &QuantLuts,
    threads: usize,
) -> Result<(), ModelError> {
    if x.len() != cols || out.len() != rows {
        return Err(ModelError::ShapeMismatch(format!(
            "matvec shape mismatch: rows={rows} cols={cols} x={} out={}",
            x.len(),
            out.len()
        )));
    }
    let stride = row_byte_stride(dtype, cols)?;
    if raw.len() != rows * stride {
        return Err(ModelError::ShapeMismatch(format!(
            "matvec raw len {} != expected {}",
            raw.len(),
            rows * stride
        )));
    }
    let n_threads = threads.max(1);
    if n_threads == 1 || rows * cols < 131_072 {
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &raw[r * stride..(r + 1) * stride];
            *slot = dot_row_f64(dtype, row, x, luts);
        }
        return Ok(());
    }
    let chunk_rows = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let r_start = chunk_idx * chunk_rows;
            let raw_slice = &raw[r_start * stride..(r_start + out_chunk.len()) * stride];
            s.spawn(move || {
                for (local_r, slot) in out_chunk.iter_mut().enumerate() {
                    let row = &raw_slice[local_r * stride..(local_r + 1) * stride];
                    *slot = dot_row_f64(dtype, row, x, luts);
                }
            });
        }
    });
    Ok(())
}

impl WeightMatrix {
    fn matvec(
        &self,
        x: &[f32],
        out: &mut [f32],
        luts: &QuantLuts,
        threads: usize,
    ) -> Result<(), ModelError> {
        matvec_raw(
            self.dtype, &self.raw, self.rows, self.cols, x, out, luts, threads,
        )
    }
}

pub struct CpuMistral5Ref {
    config: Mistral5Config,
    basalt: BasaltFile,
    part_files: Vec<File>,
    token_embd_loc: BasaltDiskSlice,
    output_loc: BasaltDiskSlice,
    readout_weights: Vec<f32>,
    output_norm: Vec<f32>,
    abl4: Option<Abl4File>,
    abl4_scale: f32,
    lora: Option<DenseLoraFile>,
    lora_scale: f32,
    gdp_states: Vec<Vec<f32>>,
    gdp_conv_states: Vec<Vec<f32>>,
    sdsa_kv_caches: Vec<Vec<SdsaKvRow>>,
    sdsa_idx_caches: Vec<Vec<SdsaIdxRow>>,
    mtp_kv_cache: Vec<SdsaKvRow>,
    mtp_idx_cache: Vec<SdsaIdxRow>,
    pos: usize,
    mtp_pos: usize,
    luts: QuantLuts,
    worker_threads: usize,
}

impl CpuMistral5Ref {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let basalt = BasaltFile::open(path)?;
        let config = Mistral5Config::from_basalt(&basalt)?;
        let mut part_files = Vec::with_capacity(basalt.part_paths.len());
        for p in &basalt.part_paths {
            part_files.push(File::open(p)?);
        }

        let token_embd_loc = basalt
            .tensor_disk_location("token_embd")
            .map_err(ModelError::Format)?;
        if token_embd_loc.shape != vec![config.hidden_size, config.vocab_size] {
            return Err(ModelError::ShapeMismatch(format!(
                "token_embd shape {:?} != [{}, {}]",
                token_embd_loc.shape, config.hidden_size, config.vocab_size
            )));
        }

        let output_loc = basalt
            .tensor_disk_location("output")
            .map_err(ModelError::Format)?;
        if output_loc.shape != vec![config.hidden_size, config.vocab_size] {
            return Err(ModelError::ShapeMismatch(format!(
                "output shape {:?} != [{}, {}]",
                output_loc.shape, config.hidden_size, config.vocab_size
            )));
        }

        let luts = QuantLuts::new();
        let worker_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16);

        let mut instance = Self {
            config,
            basalt,
            part_files,
            token_embd_loc,
            output_loc,
            readout_weights: Vec::new(),
            output_norm: Vec::new(),
            abl4: None,
            abl4_scale: 1.0,
            lora: None,
            lora_scale: 1.0,
            gdp_states: Vec::new(),
            gdp_conv_states: Vec::new(),
            sdsa_kv_caches: Vec::new(),
            sdsa_idx_caches: Vec::new(),
            mtp_kv_cache: Vec::new(),
            mtp_idx_cache: Vec::new(),
            pos: 0,
            mtp_pos: 0,
            luts,
            worker_threads,
        };
        instance.readout_weights = instance.read_tensor_f32("readout")?;
        instance.output_norm = instance.read_tensor_f32("output_norm")?;
        if instance.readout_weights.len() != instance.config.residual_stream_count {
            return Err(ModelError::ShapeMismatch(format!(
                "readout len {} != {}",
                instance.readout_weights.len(),
                instance.config.residual_stream_count
            )));
        }
        if instance.output_norm.len() != instance.config.hidden_size {
            return Err(ModelError::ShapeMismatch(format!(
                "output_norm len {} != {}",
                instance.output_norm.len(),
                instance.config.hidden_size
            )));
        }
        instance.reset_state();
        Ok(instance)
    }

    pub fn config(&self) -> &Mistral5Config {
        &self.config
    }

    pub fn basalt(&self) -> &BasaltFile {
        &self.basalt
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn reset_state(&mut self) {
        let n_gdp = self.config.num_gdp_layers();
        let n_sdsa = self.config.num_sdsa_layers();
        let state_elems =
            self.config.gdp_head_count * self.config.gdp_value_dim * self.config.gdp_key_dim;
        let conv_elems =
            self.config.gdp_conv_kernel.saturating_sub(1) * self.config.gdp_conv_cols();

        self.gdp_states = (0..n_gdp).map(|_| vec![0.0f32; state_elems]).collect();
        self.gdp_conv_states = (0..n_gdp).map(|_| vec![0.0f32; conv_elems]).collect();
        self.sdsa_kv_caches = (0..n_sdsa).map(|_| Vec::new()).collect();
        self.sdsa_idx_caches = (0..n_sdsa).map(|_| Vec::new()).collect();
        self.mtp_kv_cache.clear();
        self.mtp_idx_cache.clear();
        self.pos = 0;
        self.mtp_pos = 0;
    }

    pub fn set_abl4(&mut self, abl: Option<Abl4File>, scale: f32) {
        self.abl4 = abl;
        self.abl4_scale = scale;
    }

    pub fn set_lora(&mut self, lora: Option<DenseLoraFile>, scale: f32) {
        self.lora = lora;
        self.lora_scale = scale;
    }

    fn read_range(&self, part: u8, file_offset: u64, dst: &mut [u8]) -> Result<(), ModelError> {
        let file = self
            .part_files
            .get(part as usize)
            .ok_or_else(|| ModelError::InvalidConfig(format!("missing basalt part {part}")))?;
        file.read_exact_at(dst, file_offset)?;
        Ok(())
    }

    fn read_weight_matrix(&self, name: &str) -> Result<WeightMatrix, ModelError> {
        let loc = self
            .basalt
            .tensor_disk_location(name)
            .map_err(|_| ModelError::MissingTensor(name.to_string()))?;
        if loc.shape.len() != 2 {
            return Err(ModelError::ShapeMismatch(format!(
                "{name} expected 2D shape, got {:?}",
                loc.shape
            )));
        }
        let byte_len = usize::try_from(loc.byte_len)
            .map_err(|_| ModelError::InvalidConfig(format!("{name} byte_len overflow")))?;
        let mut raw = vec![0u8; byte_len];
        self.read_range(loc.part, loc.file_offset, &mut raw)?;
        Ok(WeightMatrix {
            dtype: loc.dtype,
            cols: loc.shape[0],
            rows: loc.shape[1],
            raw,
        })
    }

    fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, ModelError> {
        let loc = self
            .basalt
            .tensor_disk_location(name)
            .map_err(|_| ModelError::MissingTensor(name.to_string()))?;
        let byte_len = usize::try_from(loc.byte_len)
            .map_err(|_| ModelError::InvalidConfig(format!("{name} byte_len overflow")))?;
        let mut raw = vec![0u8; byte_len];
        self.read_range(loc.part, loc.file_offset, &mut raw)?;
        match loc.dtype {
            DType::F32 => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            DType::Bf16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| caldera_cpu::bf16_to_f32(u16::from_le_bytes(c)))
                .collect()),
            DType::F16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| caldera_cpu::f16_to_f32(u16::from_le_bytes(c)))
                .collect()),
            other => Err(ModelError::InvalidConfig(format!(
                "cannot decode 1D/F32 tensor {name} of dtype {other:?}"
            ))),
        }
    }

    fn read_token_embd_row(&self, tok: u32, dst: &mut [f32]) -> Result<(), ModelError> {
        let e = self.config.hidden_size;
        if dst.len() != e {
            return Err(ModelError::ShapeMismatch(format!(
                "token_embd dst len {} != {e}",
                dst.len()
            )));
        }
        if (tok as usize) >= self.config.vocab_size {
            dst.fill(0.0);
            return Ok(());
        }
        let row_bytes = match self.token_embd_loc.dtype {
            DType::Bf16 | DType::F16 => e * 2,
            DType::F32 => e * 4,
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported token_embd dtype {other:?}"
                )));
            }
        };
        let off = self.token_embd_loc.file_offset + (tok as u64) * (row_bytes as u64);
        let mut raw = vec![0u8; row_bytes];
        self.read_range(self.token_embd_loc.part, off, &mut raw)?;
        match self.token_embd_loc.dtype {
            DType::Bf16 => {
                for (i, &c) in raw.as_chunks::<2>().0.iter().enumerate() {
                    dst[i] = caldera_cpu::bf16_to_f32(u16::from_le_bytes(c));
                }
            }
            DType::F16 => {
                for (i, &c) in raw.as_chunks::<2>().0.iter().enumerate() {
                    dst[i] = caldera_cpu::f16_to_f32(u16::from_le_bytes(c));
                }
            }
            DType::F32 => {
                for (i, &c) in raw.as_chunks::<4>().0.iter().enumerate() {
                    dst[i] = f32::from_le_bytes(c);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_abl4_if_active(
        &self,
        mixer_block: usize,
        site: Abl4Site,
        row: &mut [f32],
    ) -> Result<(), ModelError> {
        if let Some(ref abl) = self.abl4 {
            abl.apply_block_inplace(mixer_block, site, row, self.abl4_scale)?;
        }
        Ok(())
    }

    fn apply_lora_if_present(
        &self,
        layer_index: usize,
        target: DenseLoraTarget,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), ModelError> {
        if let Some(ref lora) = self.lora
            && let Some(layer) = lora.layer(layer_index, target)
        {
            layer.apply_row(input, output, self.lora_scale)?;
        }
        Ok(())
    }

    fn read_streams(&self, streams: &[f32], logit: &[f32], norm_w: &[f32], out: &mut [f32]) {
        let e = self.config.hidden_size;
        let eps = self.config.rms_eps;
        let f0 = sigmoid_f64(logit[0] as f64);
        let f1 = sigmoid_f64(logit[1] as f64);
        let f2 = sigmoid_f64(logit[2] as f64);
        let s0 = &streams[0..e];
        let s1 = &streams[e..2 * e];
        let s2 = &streams[2 * e..3 * e];

        let mut sq = 0.0f64;
        for i in 0..e {
            let o = f0 * (s0[i] as f64) + f1 * (s1[i] as f64) + f2 * (s2[i] as f64);
            out[i] = o as f32;
            sq += o * o;
        }
        let inv = 1.0f64 / (sq / (e as f64) + eps).sqrt();
        for i in 0..e {
            out[i] = ((out[i] as f64) * inv * (norm_w[i] as f64)) as f32;
        }
    }

    fn write_streams(
        &self,
        streams: &mut [f32],
        update: &[f32],
        update2: Option<&[f32]>,
        write_w: &[f32],
        retain_w: &[f32],
    ) {
        let e = self.config.hidden_size;
        let max_forget = self.config.residual_max_forget;
        let wr = [
            2.0 * sigmoid_f64(write_w[0] as f64),
            2.0 * sigmoid_f64(write_w[1] as f64),
            2.0 * sigmoid_f64(write_w[2] as f64),
        ];
        let ret = [
            1.0 - max_forget * sigmoid_f64(-(retain_w[0] as f64)),
            1.0 - max_forget * sigmoid_f64(-(retain_w[1] as f64)),
            1.0 - max_forget * sigmoid_f64(-(retain_w[2] as f64)),
        ];

        for (s, (&r, &w)) in ret.iter().zip(wr.iter()).enumerate() {
            let dst = &mut streams[s * e..(s + 1) * e];
            if let Some(u2) = update2 {
                for i in 0..e {
                    let u = (update[i] as f64) + (u2[i] as f64);
                    dst[i] = ((dst[i] as f64) * r + u * w) as f32;
                }
            } else {
                for i in 0..e {
                    let u = update[i] as f64;
                    dst[i] = ((dst[i] as f64) * r + u * w) as f32;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gdp_token(
        &mut self,
        gdp_idx: usize,
        layer_idx: usize,
        x_attn: &[f32],
        gdp_in: &WeightMatrix,
        gdp_ab: &WeightMatrix,
        gdp_conv: &[f32],
        gdp_a_log: &[f32],
        gdp_dt_bias: &[f32],
        gdp_norm: &[f32],
        gdp_out: &WeightMatrix,
        upd_out: &mut [f32],
    ) -> Result<(), ModelError> {
        let h_cnt = self.config.gdp_head_count;
        let k_dim = self.config.gdp_key_dim;
        let v_dim = self.config.gdp_value_dim;
        let n_hh = self.config.gdp_householder_count;
        let kernel = self.config.gdp_conv_kernel;
        let q_dim = h_cnt * k_dim;
        let k_dim_total = h_cnt * n_hh * k_dim;
        let conv_cols = self.config.gdp_conv_cols();
        let z_dim = self.config.gdp_z_dim();
        let eps = self.config.rms_eps;

        let mut proj = vec![0.0f32; conv_cols + z_dim];
        gdp_in.matvec(x_attn, &mut proj, &self.luts, self.worker_threads)?;
        self.apply_lora_if_present(layer_idx, DenseLoraTarget::GdpIn, x_attn, &mut proj)?;

        let mut ab = vec![0.0f32; h_cnt * (1 + n_hh)];
        gdp_ab.matvec(x_attn, &mut ab, &self.luts, 1)?;
        self.apply_lora_if_present(layer_idx, DenseLoraTarget::GdpAb, x_attn, &mut ab)?;

        let conv_state = &mut self.gdp_conv_states[gdp_idx];
        let hist_len = kernel.saturating_sub(1);
        let mut y = vec![0.0f32; conv_cols];
        for c in 0..conv_cols {
            let mut acc = 0.0f64;
            let tap_base = c * kernel;
            for t in 0..hist_len {
                acc += (gdp_conv[tap_base + t] as f64) * (conv_state[t * conv_cols + c] as f64);
            }
            if kernel > 0 {
                acc += (gdp_conv[tap_base + hist_len] as f64) * (proj[c] as f64);
            }
            y[c] = silu_f64(acc) as f32;
        }
        if hist_len > 0 {
            for t in 0..(hist_len - 1) {
                let (dst_part, src_part) = conv_state.split_at_mut((t + 1) * conv_cols);
                dst_part[t * conv_cols..(t + 1) * conv_cols]
                    .copy_from_slice(&src_part[..conv_cols]);
            }
            let last_off = (hist_len - 1) * conv_cols;
            conv_state[last_off..last_off + conv_cols].copy_from_slice(&proj[..conv_cols]);
        }

        let state = &mut self.gdp_states[gdp_idx];
        let mut gn = vec![0.0f32; z_dim];
        let inv_sqrt_k = 1.0f64 / (k_dim as f64).sqrt();

        for h in 0..h_cnt {
            let yq = &y[h * k_dim..(h + 1) * k_dim];
            let mut q_sq = 0.0f64;
            for &val in yq {
                let vf = val as f64;
                q_sq += vf * vf;
            }
            let inv_qn = 1.0f64 / (q_sq + 1e-6).sqrt();
            let mut q_norm = vec![0.0f64; k_dim];
            for d in 0..k_dim {
                q_norm[d] = (yq[d] as f64) * inv_qn;
            }

            let mut k_norm = vec![0.0f64; n_hh * k_dim];
            for j in 0..n_hh {
                let k_off = q_dim + (h * n_hh + j) * k_dim;
                let yk = &y[k_off..k_off + k_dim];
                let mut k_sq = 0.0f64;
                for &val in yk {
                    let vf = val as f64;
                    k_sq += vf * vf;
                }
                let inv_kn = 1.0f64 / (k_sq + 1e-6).sqrt();
                for d in 0..k_dim {
                    k_norm[j * k_dim + d] = (yk[d] as f64) * inv_kn;
                }
            }

            let sp = softplus_f64((ab[h] as f64) + (gdp_dt_bias[h] as f64));
            let decay = (-(gdp_a_log[h] as f64).exp() * sp).exp();

            let head_state = &mut state[h * v_dim * k_dim..(h + 1) * v_dim * k_dim];
            for sv in head_state.iter_mut() {
                *sv = ((*sv as f64) * decay) as f32;
            }

            for j in 0..n_hh {
                let beta = sigmoid_f64(ab[h_cnt + h * n_hh + j] as f64);
                let kj = &k_norm[j * k_dim..(j + 1) * k_dim];
                let v_off = q_dim + k_dim_total + (h * n_hh + j) * v_dim;
                let vj = &y[v_off..v_off + v_dim];
                for v_i in 0..v_dim {
                    let row = &mut head_state[v_i * k_dim..(v_i + 1) * k_dim];
                    let mut sk = 0.0f64;
                    for d in 0..k_dim {
                        sk += (row[d] as f64) * kj[d];
                    }
                    let delta = beta * ((vj[v_i] as f64) - sk);
                    for d in 0..k_dim {
                        row[d] = ((row[d] as f64) + delta * kj[d]) as f32;
                    }
                }
            }

            let z_h = &proj[conv_cols + h * v_dim..conv_cols + (h + 1) * v_dim];
            let mut gated = vec![0.0f64; v_dim];
            let mut sq = 0.0f64;
            for v_i in 0..v_dim {
                let row = &head_state[v_i * k_dim..(v_i + 1) * k_dim];
                let mut o_val = 0.0f64;
                for d in 0..k_dim {
                    o_val += (row[d] as f64) * q_norm[d];
                }
                o_val *= inv_sqrt_k;
                let t = o_val * silu_f64(z_h[v_i] as f64);
                gated[v_i] = t;
                sq += t * t;
            }
            let inv_rms = 1.0f64 / (sq / (v_dim as f64) + eps).sqrt();
            let norm_h = &gdp_norm[h * v_dim..(h + 1) * v_dim];
            let gn_h = &mut gn[h * v_dim..(h + 1) * v_dim];
            for i in 0..v_dim {
                gn_h[i] = (gated[i] * inv_rms * (norm_h[i] as f64)) as f32;
            }
        }

        gdp_out.matvec(&gn, upd_out, &self.luts, self.worker_threads)?;
        self.apply_lora_if_present(layer_idx, DenseLoraTarget::GdpOut, &gn, upd_out)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sdsa_token(
        config: &Mistral5Config,
        luts: &QuantLuts,
        worker_threads: usize,
        lora: Option<&DenseLoraFile>,
        lora_scale: f32,
        layer_idx_for_lora: Option<usize>,
        kv_cache: &mut Vec<SdsaKvRow>,
        idx_cache: &mut Vec<SdsaIdxRow>,
        x_attn: &[f32],
        attn_qkv: &WeightMatrix,
        attn_out: &WeightMatrix,
        idx_q: &WeightMatrix,
        idx_kw: &WeightMatrix,
        idx_q_norm: &[f32],
        idx_q_norm_b: &[f32],
        idx_k_norm: &[f32],
        idx_k_norm_b: &[f32],
        upd_out: &mut [f32],
    ) -> Result<(), ModelError> {
        let n_heads = config.attn_head_count;
        let hd = config.attn_head_dim;
        let q_dim = n_heads * hd;
        let kv_dim = config.attn_head_count_kv * hd;
        let idx_heads = config.idx_head_count;
        let idx_dim = config.idx_head_dim;
        let idx_eps = config.idx_layer_norm_eps;
        let e = config.hidden_size;

        let mut qkv = vec![0.0f32; q_dim + 2 * kv_dim];
        attn_qkv.matvec(x_attn, &mut qkv, luts, worker_threads)?;
        if let (Some(lf), Some(li)) = (lora, layer_idx_for_lora)
            && let Some(l) = lf.layer(li, DenseLoraTarget::AttnQkv)
        {
            l.apply_row(x_attn, &mut qkv, lora_scale)?;
        }

        let q = &qkv[0..q_dim];
        let k_raw = &qkv[q_dim..q_dim + kv_dim];
        let v_raw = &qkv[q_dim + kv_dim..q_dim + 2 * kv_dim];

        let n_groups = hd / 128;
        let mut k_codes = vec![0u8; kv_dim];
        let mut v_codes = vec![0u8; kv_dim];
        let mut k_scale = vec![0.0f32; config.attn_head_count_kv * n_groups];
        let mut v_scale = vec![0.0f32; config.attn_head_count_kv * n_groups];

        for g in 0..(config.attn_head_count_kv * n_groups) {
            let ks = &k_raw[g * 128..(g + 1) * 128];
            let vs = &v_raw[g * 128..(g + 1) * 128];
            let mut amax_k = 0.0f32;
            let mut amax_v = 0.0f32;
            for i in 0..128 {
                amax_k = amax_k.max(ks[i].abs());
                amax_v = amax_v.max(vs[i].abs());
            }
            let sk = pow2_scale(amax_k);
            let sv = pow2_scale(amax_v);
            k_scale[g] = sk;
            v_scale[g] = sv;
            let inv_k = if sk == 0.0 { 0.0 } else { 1.0 / sk };
            let inv_v = if sv == 0.0 { 0.0 } else { 1.0 / sv };
            for i in 0..128 {
                k_codes[g * 128 + i] = if sk == 0.0 {
                    0
                } else {
                    f32_to_fp8_e4m3(ks[i] * inv_k)
                };
                v_codes[g * 128 + i] = if sv == 0.0 {
                    0
                } else {
                    f32_to_fp8_e4m3(vs[i] * inv_v)
                };
            }
        }
        kv_cache.push(SdsaKvRow {
            k_codes,
            v_codes,
            k_scale,
            v_scale,
        });

        let mut ln_q = vec![0.0f32; e];
        layernorm_f64(x_attn, idx_q_norm, idx_q_norm_b, idx_eps, &mut ln_q);

        let mut q_idx = vec![0.0f32; idx_heads * idx_dim];
        idx_q.matvec(&ln_q, &mut q_idx, luts, worker_threads)?;
        if let (Some(lf), Some(li)) = (lora, layer_idx_for_lora)
            && let Some(l) = lf.layer(li, DenseLoraTarget::IdxQ)
        {
            l.apply_row(&ln_q, &mut q_idx, lora_scale)?;
        }

        let mut kw = vec![0.0f32; idx_kw.rows];
        idx_kw.matvec(x_attn, &mut kw, luts, worker_threads)?;
        if let (Some(lf), Some(li)) = (lora, layer_idx_for_lora)
            && let Some(l) = lf.layer(li, DenseLoraTarget::IdxKw)
        {
            l.apply_row(x_attn, &mut kw, lora_scale)?;
        }

        let k_idx_raw = &kw[0..idx_dim];
        let w_raw = &kw[idx_dim..idx_dim + idx_heads];

        let mut k_idx_norm = vec![0.0f32; idx_dim];
        layernorm_f64(
            k_idx_raw,
            idx_k_norm,
            idx_k_norm_b,
            idx_eps,
            &mut k_idx_norm,
        );
        let amax_k_idx = k_idx_norm.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let s_k = pow2_scale(amax_k_idx);
        let mut idx_k_codes = vec![0u8; idx_dim];
        if s_k != 0.0 {
            let inv = 1.0 / s_k;
            for d in 0..idx_dim {
                idx_k_codes[d] = f32_to_fp8_e4m3(k_idx_norm[d] * inv);
            }
        }
        idx_cache.push(SdsaIdxRow {
            k_codes: idx_k_codes,
            s_k,
        });

        let qw_denom = ((idx_dim as f64).sqrt()) * ((idx_heads as f64).sqrt());
        let mut qf = vec![0.0f64; idx_heads * idx_dim];
        let mut qw = vec![0.0f64; idx_heads];
        for h in 0..idx_heads {
            let qh = &q_idx[h * idx_dim..(h + 1) * idx_dim];
            let amax_q = qh.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let s_q = pow2_scale(amax_q);
            if s_q != 0.0 {
                let inv = 1.0 / s_q;
                for d in 0..idx_dim {
                    let code = f32_to_fp8_e4m3(qh[d] * inv);
                    qf[h * idx_dim + d] = luts.fp8[code as usize];
                }
                qw[h] = (w_raw[h] as f64) * (s_q as f64) / qw_denom;
            }
        }

        let seq_len = kv_cache.len();
        let k_sel = seq_len.min(config.idx_top_k);
        let mut scores: Vec<(f64, usize)> = Vec::with_capacity(seq_len);
        for (t, row) in idx_cache.iter().enumerate() {
            let mut sum_h = 0.0f64;
            for h in 0..idx_heads {
                let qfh = &qf[h * idx_dim..(h + 1) * idx_dim];
                let mut dot = 0.0f64;
                for (&qv, &kc) in qfh.iter().zip(row.k_codes.iter()) {
                    dot += qv * luts.fp8[kc as usize];
                }
                sum_h += qw[h] * dot.max(0.0);
            }
            let score = (row.s_k as f64) * sum_h;
            scores.push((score, t));
        }
        scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scores.truncate(k_sel);

        let attn_scale = 1.0f64 / (hd as f64).sqrt();
        let mut attn_cat = vec![0.0f32; q_dim];
        let mut k_deq = vec![0.0f64; hd];
        let mut v_deq = vec![0.0f64; hd];
        let mut logits_sel = vec![0.0f64; k_sel];

        for qh in 0..n_heads {
            let q_slice = &q[qh * hd..(qh + 1) * hd];
            let mut max_l = f64::NEG_INFINITY;
            for (idx_pos, &(_, t)) in scores.iter().enumerate() {
                let kv_row = &kv_cache[t];
                for g in 0..n_groups {
                    let sk = kv_row.k_scale[g] as f64;
                    for i in 0..128 {
                        let c = kv_row.k_codes[g * 128 + i];
                        k_deq[g * 128 + i] = luts.fp8[c as usize] * sk;
                    }
                }
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += (q_slice[d] as f64) * k_deq[d];
                }
                let l = dot * attn_scale;
                logits_sel[idx_pos] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum_p = 0.0f64;
            for l in &mut logits_sel {
                *l = (*l - max_l).exp();
                sum_p += *l;
            }
            let mut head_out = vec![0.0f64; hd];
            for (idx_pos, &(_, t)) in scores.iter().enumerate() {
                let w = logits_sel[idx_pos] / sum_p;
                let kv_row = &kv_cache[t];
                for g in 0..n_groups {
                    let sv = kv_row.v_scale[g] as f64;
                    for i in 0..128 {
                        let c = kv_row.v_codes[g * 128 + i];
                        v_deq[g * 128 + i] = luts.fp8[c as usize] * sv;
                    }
                }
                for d in 0..hd {
                    head_out[d] += w * v_deq[d];
                }
            }
            for d in 0..hd {
                attn_cat[qh * hd + d] = head_out[d] as f32;
            }
        }

        attn_out.matvec(&attn_cat, upd_out, luts, worker_threads)?;
        if let (Some(lf), Some(li)) = (lora, layer_idx_for_lora)
            && let Some(l) = lf.layer(li, DenseLoraTarget::AttnOut)
        {
            l.apply_row(&attn_cat, upd_out, lora_scale)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_routed_moe_token(
        &self,
        expert_layer: usize,
        lora_layer_idx: Option<usize>,
        x_routed: &[f32],
        moe_router: &WeightMatrix,
        moe_router_bias: &[f32],
        moe_lat_down: &WeightMatrix,
        moe_lat_norm: &[f32],
        moe_lat_up: &WeightMatrix,
        expert_buf: &mut Vec<u8>,
        routed_out: &mut [f32],
    ) -> Result<(Vec<f32>, Vec<u32>), ModelError> {
        let n_exp = self.config.expert_count;
        let top_k = self.config.expert_used_count;
        let lat_dim = self.config.expert_latent_length;
        let exp_ff = self.config.expert_feed_forward_length;
        let clamp = self.config.activation_clamp;
        let scale = self.config.expert_weights_scale;
        let eps = self.config.rms_eps;

        let mut router_logits = vec![0.0f32; n_exp];
        moe_router.matvec(x_routed, &mut router_logits, &self.luts, 1)?;

        let mut probs = vec![0.0f64; n_exp];
        let mut ranked: Vec<(f64, usize)> = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let s = sigmoid_f64(router_logits[e] as f64);
            probs[e] = s;
            let biased = s + (moe_router_bias[e] as f64);
            ranked.push((biased, e));
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(top_k);

        let topk_ids: Vec<u32> = ranked.iter().map(|&(_, e)| e as u32).collect();
        let mut w_sum = 0.0f64;
        for &(_, e) in &ranked {
            w_sum += probs[e];
        }
        let rw_denom = w_sum + 1e-20;

        let mut lat = vec![0.0f32; lat_dim];
        moe_lat_down.matvec(x_routed, &mut lat, &self.luts, self.worker_threads)?;
        if let Some(li) = lora_layer_idx {
            self.apply_lora_if_present(li, DenseLoraTarget::MoeLatDown, x_routed, &mut lat)?;
        }

        let mut lat_sum = vec![0.0f64; lat_dim];
        let mut exp_h = vec![0.0f32; exp_ff];
        let mut exp_y = vec![0.0f32; lat_dim];
        for &(_, eid) in &ranked {
            let loc = self
                .basalt
                .expert_disk_location(expert_layer, eid)
                .map_err(ModelError::Format)?;
            let blob_len = usize::try_from(loc.blob_bytes)
                .map_err(|_| ModelError::InvalidConfig("expert blob overflow".into()))?;
            if expert_buf.len() != blob_len {
                expert_buf.resize(blob_len, 0);
            }
            self.read_range(loc.part, loc.file_offset, expert_buf)?;
            let up_len = loc.up_bytes as usize;
            let (up_raw, down_raw) = expert_buf.split_at(up_len);
            let down_raw = &down_raw[..loc.down_bytes as usize];

            matvec_raw(
                loc.gu_dtype,
                up_raw,
                exp_ff,
                lat_dim,
                &lat,
                &mut exp_h,
                &self.luts,
                self.worker_threads,
            )?;
            for h_val in &mut exp_h {
                *h_val = relu2_clamped_f64(*h_val as f64, clamp) as f32;
            }
            matvec_raw(
                loc.d_dtype,
                down_raw,
                lat_dim,
                exp_ff,
                &exp_h,
                &mut exp_y,
                &self.luts,
                self.worker_threads,
            )?;

            let rw = (probs[eid] / rw_denom) * scale;
            for d in 0..lat_dim {
                lat_sum[d] += rw * (exp_y[d] as f64);
            }
        }

        let lat_sum_f32: Vec<f32> = lat_sum.into_iter().map(|v| v as f32).collect();
        let mut lat_normed = vec![0.0f32; lat_dim];
        rmsnorm_f64(&lat_sum_f32, moe_lat_norm, eps, &mut lat_normed);

        moe_lat_up.matvec(&lat_normed, routed_out, &self.luts, self.worker_threads)?;
        if let Some(li) = lora_layer_idx {
            self.apply_lora_if_present(li, DenseLoraTarget::MoeLatUp, &lat_normed, routed_out)?;
        }

        Ok((router_logits, topk_ids))
    }

    fn run_shared_expert_token(
        &self,
        lora_layer_idx: Option<usize>,
        x_ffn: &[f32],
        shexp_up: &WeightMatrix,
        shexp_down: &WeightMatrix,
        sh_out: &mut [f32],
    ) -> Result<(), ModelError> {
        let exp_ff = self.config.expert_feed_forward_length;
        let clamp = self.config.activation_clamp;
        let mut sh_h = vec![0.0f32; exp_ff];
        shexp_up.matvec(x_ffn, &mut sh_h, &self.luts, self.worker_threads)?;
        if let Some(li) = lora_layer_idx {
            self.apply_lora_if_present(li, DenseLoraTarget::ShexpUp, x_ffn, &mut sh_h)?;
        }
        for v in &mut sh_h {
            *v = relu2_clamped_f64(*v as f64, clamp) as f32;
        }
        shexp_down.matvec(&sh_h, sh_out, &self.luts, self.worker_threads)?;
        if let Some(li) = lora_layer_idx {
            self.apply_lora_if_present(li, DenseLoraTarget::ShexpDown, &sh_h, sh_out)?;
        }
        Ok(())
    }

    fn stream_output_logits(&self, h_final: &[f32]) -> Result<Vec<f32>, ModelError> {
        let cols = self.config.hidden_size;
        let rows = self.config.vocab_size;
        let stride = row_byte_stride(self.output_loc.dtype, cols)?;
        let chunk_rows = 4096usize.min(rows).max(1);
        let mut buf = vec![0u8; chunk_rows * stride];
        let mut logits = vec![0.0f32; rows];
        let mut row_start = 0usize;
        while row_start < rows {
            let count = (rows - row_start).min(chunk_rows);
            let bytes = count * stride;
            let file_off = self.output_loc.file_offset + (row_start as u64) * (stride as u64);
            self.read_range(self.output_loc.part, file_off, &mut buf[..bytes])?;
            matvec_raw(
                self.output_loc.dtype,
                &buf[..bytes],
                count,
                cols,
                h_final,
                &mut logits[row_start..row_start + count],
                &self.luts,
                self.worker_threads,
            )?;
            row_start += count;
        }
        Ok(logits)
    }

    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<Mistral5ForwardOutput, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig("tokens must not be empty".into()));
        }
        let t_count = tokens.len();
        let e = self.config.hidden_size;
        let s_cnt = self.config.residual_stream_count;
        let stream_stride = s_cnt * e;

        let mut all_streams = vec![0.0f32; t_count * stream_stride];
        let mut emb = vec![0.0f32; e];
        for (t_idx, &tok) in tokens.iter().enumerate() {
            self.read_token_embd_row(tok, &mut emb)?;
            let base = t_idx * stream_stride;
            for s in 0..s_cnt {
                all_streams[base + s * e..base + (s + 1) * e].copy_from_slice(&emb);
            }
        }

        let mut layers_out = Vec::with_capacity(self.config.blocks.len());
        let mut expert_buf = Vec::new();
        let blocks = self.config.blocks.clone();

        for b in blocks {
            let pfx = format!("blk.{}.", b.layer_idx);
            let mut last_router_logits: Option<Vec<f32>> = None;
            let mut last_topk_ids: Option<Vec<u32>> = None;

            match b.kind {
                Mistral5BlockKind::Gdp => {
                    let gdp_idx = b.gdp_idx.unwrap();
                    let attn_read = self.read_tensor_f32(&format!("{pfx}attn_read"))?;
                    let attn_norm = self.read_tensor_f32(&format!("{pfx}attn_norm"))?;
                    let attn_write = self.read_tensor_f32(&format!("{pfx}attn_write"))?;
                    let attn_retain = self.read_tensor_f32(&format!("{pfx}attn_retain"))?;
                    let gdp_in = self.read_weight_matrix(&format!("{pfx}gdp_in"))?;
                    let gdp_ab = self.read_weight_matrix(&format!("{pfx}gdp_ab"))?;
                    let gdp_conv = self.read_tensor_f32(&format!("{pfx}gdp_conv"))?;
                    let gdp_a_log = self.read_tensor_f32(&format!("{pfx}gdp_a_log"))?;
                    let gdp_dt_bias = self.read_tensor_f32(&format!("{pfx}gdp_dt_bias"))?;
                    let gdp_norm = self.read_tensor_f32(&format!("{pfx}gdp_norm"))?;
                    let gdp_out = self.read_weight_matrix(&format!("{pfx}gdp_out"))?;

                    let moe_weights = if b.moe_idx.is_some() {
                        Some((
                            self.read_tensor_f32(&format!("{pfx}moe_read"))?,
                            self.read_tensor_f32(&format!("{pfx}moe_norm"))?,
                            self.read_weight_matrix(&format!("{pfx}moe_router"))?,
                            self.read_tensor_f32(&format!("{pfx}moe_router_bias"))?,
                            self.read_weight_matrix(&format!("{pfx}moe_lat_down"))?,
                            self.read_tensor_f32(&format!("{pfx}moe_lat_norm"))?,
                            self.read_weight_matrix(&format!("{pfx}moe_lat_up"))?,
                            self.read_tensor_f32(&format!("{pfx}ffn_read"))?,
                            self.read_tensor_f32(&format!("{pfx}ffn_norm"))?,
                            self.read_tensor_f32(&format!("{pfx}ffn_write"))?,
                            self.read_tensor_f32(&format!("{pfx}ffn_retain"))?,
                            self.read_weight_matrix(&format!("{pfx}shexp_up"))?,
                            self.read_weight_matrix(&format!("{pfx}shexp_down"))?,
                        ))
                    } else {
                        None
                    };

                    let mut x_attn = vec![0.0f32; e];
                    let mut x_routed = vec![0.0f32; e];
                    let mut x_ffn = vec![0.0f32; e];
                    let mut w_upd = vec![0.0f32; e];
                    let mut routed_out = vec![0.0f32; e];
                    let mut sh_out = vec![0.0f32; e];

                    for t_idx in 0..t_count {
                        let st =
                            &mut all_streams[t_idx * stream_stride..(t_idx + 1) * stream_stride];
                        self.read_streams(st, &attn_read, &attn_norm, &mut x_attn);
                        if let Some(moe_idx) = b.moe_idx {
                            let mw = moe_weights.as_ref().unwrap();
                            self.read_streams(st, &mw.0, &mw.1, &mut x_routed);
                            let (rl, tk) = self.run_routed_moe_token(
                                moe_idx,
                                Some(b.layer_idx),
                                &x_routed,
                                &mw.2,
                                &mw.3,
                                &mw.4,
                                &mw.5,
                                &mw.6,
                                &mut expert_buf,
                                &mut routed_out,
                            )?;
                            if t_idx + 1 == t_count {
                                last_router_logits = Some(rl);
                                last_topk_ids = Some(tk);
                            }
                            self.run_gdp_token(
                                gdp_idx,
                                b.layer_idx,
                                &x_attn,
                                &gdp_in,
                                &gdp_ab,
                                &gdp_conv,
                                &gdp_a_log,
                                &gdp_dt_bias,
                                &gdp_norm,
                                &gdp_out,
                                &mut w_upd,
                            )?;
                            self.apply_abl4_if_active(b.mixer_block, Abl4Site::Attn, &mut w_upd)?;
                            self.write_streams(st, &w_upd, None, &attn_write, &attn_retain);

                            self.read_streams(st, &mw.7, &mw.8, &mut x_ffn);
                            self.run_shared_expert_token(
                                Some(b.layer_idx),
                                &x_ffn,
                                &mw.11,
                                &mw.12,
                                &mut sh_out,
                            )?;
                            self.apply_abl4_if_active(b.mixer_block, Abl4Site::Mlp, &mut sh_out)?;
                            self.apply_abl4_if_active(
                                b.mixer_block,
                                Abl4Site::Mlp,
                                &mut routed_out,
                            )?;
                            self.write_streams(st, &sh_out, Some(&routed_out), &mw.9, &mw.10);
                        } else {
                            self.run_gdp_token(
                                gdp_idx,
                                b.layer_idx,
                                &x_attn,
                                &gdp_in,
                                &gdp_ab,
                                &gdp_conv,
                                &gdp_a_log,
                                &gdp_dt_bias,
                                &gdp_norm,
                                &gdp_out,
                                &mut w_upd,
                            )?;
                            self.apply_abl4_if_active(b.mixer_block, Abl4Site::Attn, &mut w_upd)?;
                            self.write_streams(st, &w_upd, None, &attn_write, &attn_retain);
                        }
                    }
                }
                Mistral5BlockKind::Sdsa => {
                    let sdsa_idx = b.sdsa_idx.unwrap();
                    let attn_read = self.read_tensor_f32(&format!("{pfx}attn_read"))?;
                    let attn_norm = self.read_tensor_f32(&format!("{pfx}attn_norm"))?;
                    let attn_write = self.read_tensor_f32(&format!("{pfx}attn_write"))?;
                    let attn_retain = self.read_tensor_f32(&format!("{pfx}attn_retain"))?;
                    let attn_qkv = self.read_weight_matrix(&format!("{pfx}attn_qkv"))?;
                    let attn_out = self.read_weight_matrix(&format!("{pfx}attn_out"))?;
                    let idx_q = self.read_weight_matrix(&format!("{pfx}idx_q"))?;
                    let idx_kw = self.read_weight_matrix(&format!("{pfx}idx_kw"))?;
                    let idx_q_norm = self.read_tensor_f32(&format!("{pfx}idx_q_norm"))?;
                    let idx_q_norm_b = self.read_tensor_f32(&format!("{pfx}idx_q_norm_b"))?;
                    let idx_k_norm = self.read_tensor_f32(&format!("{pfx}idx_k_norm"))?;
                    let idx_k_norm_b = self.read_tensor_f32(&format!("{pfx}idx_k_norm_b"))?;

                    let moe_weights = if b.moe_idx.is_some() {
                        Some((
                            self.read_tensor_f32(&format!("{pfx}moe_read"))?,
                            self.read_tensor_f32(&format!("{pfx}moe_norm"))?,
                            self.read_weight_matrix(&format!("{pfx}moe_router"))?,
                            self.read_tensor_f32(&format!("{pfx}moe_router_bias"))?,
                            self.read_weight_matrix(&format!("{pfx}moe_lat_down"))?,
                            self.read_tensor_f32(&format!("{pfx}moe_lat_norm"))?,
                            self.read_weight_matrix(&format!("{pfx}moe_lat_up"))?,
                            self.read_tensor_f32(&format!("{pfx}ffn_read"))?,
                            self.read_tensor_f32(&format!("{pfx}ffn_norm"))?,
                            self.read_tensor_f32(&format!("{pfx}ffn_write"))?,
                            self.read_tensor_f32(&format!("{pfx}ffn_retain"))?,
                            self.read_weight_matrix(&format!("{pfx}shexp_up"))?,
                            self.read_weight_matrix(&format!("{pfx}shexp_down"))?,
                        ))
                    } else {
                        None
                    };

                    let mut x_attn = vec![0.0f32; e];
                    let mut x_routed = vec![0.0f32; e];
                    let mut x_ffn = vec![0.0f32; e];
                    let mut w_upd = vec![0.0f32; e];
                    let mut routed_out = vec![0.0f32; e];
                    let mut sh_out = vec![0.0f32; e];

                    for t_idx in 0..t_count {
                        let st =
                            &mut all_streams[t_idx * stream_stride..(t_idx + 1) * stream_stride];
                        self.read_streams(st, &attn_read, &attn_norm, &mut x_attn);
                        if let Some(moe_idx) = b.moe_idx {
                            let mw = moe_weights.as_ref().unwrap();
                            self.read_streams(st, &mw.0, &mw.1, &mut x_routed);
                            let (rl, tk) = self.run_routed_moe_token(
                                moe_idx,
                                Some(b.layer_idx),
                                &x_routed,
                                &mw.2,
                                &mw.3,
                                &mw.4,
                                &mw.5,
                                &mw.6,
                                &mut expert_buf,
                                &mut routed_out,
                            )?;
                            if t_idx + 1 == t_count {
                                last_router_logits = Some(rl);
                                last_topk_ids = Some(tk);
                            }
                            Self::run_sdsa_token(
                                &self.config,
                                &self.luts,
                                self.worker_threads,
                                self.lora.as_ref(),
                                self.lora_scale,
                                Some(b.layer_idx),
                                &mut self.sdsa_kv_caches[sdsa_idx],
                                &mut self.sdsa_idx_caches[sdsa_idx],
                                &x_attn,
                                &attn_qkv,
                                &attn_out,
                                &idx_q,
                                &idx_kw,
                                &idx_q_norm,
                                &idx_q_norm_b,
                                &idx_k_norm,
                                &idx_k_norm_b,
                                &mut w_upd,
                            )?;
                            self.apply_abl4_if_active(b.mixer_block, Abl4Site::Attn, &mut w_upd)?;
                            self.write_streams(st, &w_upd, None, &attn_write, &attn_retain);

                            self.read_streams(st, &mw.7, &mw.8, &mut x_ffn);
                            self.run_shared_expert_token(
                                Some(b.layer_idx),
                                &x_ffn,
                                &mw.11,
                                &mw.12,
                                &mut sh_out,
                            )?;
                            self.apply_abl4_if_active(b.mixer_block, Abl4Site::Mlp, &mut sh_out)?;
                            self.apply_abl4_if_active(
                                b.mixer_block,
                                Abl4Site::Mlp,
                                &mut routed_out,
                            )?;
                            self.write_streams(st, &sh_out, Some(&routed_out), &mw.9, &mw.10);
                        } else {
                            Self::run_sdsa_token(
                                &self.config,
                                &self.luts,
                                self.worker_threads,
                                self.lora.as_ref(),
                                self.lora_scale,
                                Some(b.layer_idx),
                                &mut self.sdsa_kv_caches[sdsa_idx],
                                &mut self.sdsa_idx_caches[sdsa_idx],
                                &x_attn,
                                &attn_qkv,
                                &attn_out,
                                &idx_q,
                                &idx_kw,
                                &idx_q_norm,
                                &idx_q_norm_b,
                                &idx_k_norm,
                                &idx_k_norm_b,
                                &mut w_upd,
                            )?;
                            self.apply_abl4_if_active(b.mixer_block, Abl4Site::Attn, &mut w_upd)?;
                            self.write_streams(st, &w_upd, None, &attn_write, &attn_retain);
                        }
                    }
                }
                Mistral5BlockKind::Mlp => {
                    let ffn_read = self.read_tensor_f32(&format!("{pfx}ffn_read"))?;
                    let ffn_norm = self.read_tensor_f32(&format!("{pfx}ffn_norm"))?;
                    let ffn_write = self.read_tensor_f32(&format!("{pfx}ffn_write"))?;
                    let ffn_retain = self.read_tensor_f32(&format!("{pfx}ffn_retain"))?;
                    let ffn_up = self.read_weight_matrix(&format!("{pfx}ffn_up"))?;
                    let ffn_down = self.read_weight_matrix(&format!("{pfx}ffn_down"))?;

                    let ff = self.config.feed_forward_length;
                    let clamp = self.config.activation_clamp;
                    let mut x_ffn = vec![0.0f32; e];
                    let mut h = vec![0.0f32; ff];
                    let mut w_upd = vec![0.0f32; e];

                    for t_idx in 0..t_count {
                        let st =
                            &mut all_streams[t_idx * stream_stride..(t_idx + 1) * stream_stride];
                        self.read_streams(st, &ffn_read, &ffn_norm, &mut x_ffn);
                        ffn_up.matvec(&x_ffn, &mut h, &self.luts, self.worker_threads)?;
                        self.apply_lora_if_present(
                            b.layer_idx,
                            DenseLoraTarget::FfnUp,
                            &x_ffn,
                            &mut h,
                        )?;
                        for hv in &mut h {
                            *hv = relu2_clamped_f64(*hv as f64, clamp) as f32;
                        }
                        ffn_down.matvec(&h, &mut w_upd, &self.luts, self.worker_threads)?;
                        self.apply_lora_if_present(
                            b.layer_idx,
                            DenseLoraTarget::FfnDown,
                            &h,
                            &mut w_upd,
                        )?;
                        self.apply_abl4_if_active(b.mixer_block, Abl4Site::Mlp, &mut w_upd)?;
                        self.write_streams(st, &w_upd, None, &ffn_write, &ffn_retain);
                    }
                }
            }

            let last_slice = &all_streams[(t_count - 1) * stream_stride..t_count * stream_stride];
            layers_out.push(CapturedLayerOutput {
                layer_idx: b.block_idx as u32,
                hidden_state: last_slice.to_vec(),
                router_logits: last_router_logits,
                topk_ids: last_topk_ids,
            });
        }

        self.pos += t_count;
        let last_streams = &all_streams[(t_count - 1) * stream_stride..t_count * stream_stride];
        let mut h_final = vec![0.0f32; e];
        self.read_streams(
            last_streams,
            &self.readout_weights,
            &self.output_norm,
            &mut h_final,
        );
        let logits = self.stream_output_logits(&h_final)?;

        Ok(Mistral5ForwardOutput {
            logits,
            h_final,
            layers: layers_out,
        })
    }

    pub fn capture_trace(&mut self, tokens: &[u32]) -> Result<CapturedTrace, ModelError> {
        let out = self.forward_tokens(tokens)?;
        Ok(CapturedTrace {
            model_id: self.config.name.clone(),
            prompt_tokens: tokens.to_vec(),
            hidden_size: (self.config.residual_stream_count * self.config.hidden_size) as u32,
            vocab_size: self.config.vocab_size as u32,
            layers: out.layers,
            final_logits: out.logits,
        })
    }

    pub fn forward_mtp(
        &mut self,
        h_last: &[f32],
        start_tok: u32,
        depth: usize,
    ) -> Result<Mistral5MtpOutput, ModelError> {
        let e = self.config.hidden_size;
        if h_last.len() != e {
            return Err(ModelError::ShapeMismatch(format!(
                "h_last len {} != {e}",
                h_last.len()
            )));
        }
        let eps = self.config.rms_eps;
        let enorm = self.read_tensor_f32("mtp.enorm")?;
        let hnorm = self.read_tensor_f32("mtp.hnorm")?;
        let eh_proj = self.read_weight_matrix("mtp.eh_proj")?;
        let attn_norm = self.read_tensor_f32("mtp.attn_norm")?;
        let attn_qkv = self.read_weight_matrix("mtp.attn_qkv")?;
        let attn_out = self.read_weight_matrix("mtp.attn_out")?;
        let idx_q = self.read_weight_matrix("mtp.idx_q")?;
        let idx_kw = self.read_weight_matrix("mtp.idx_kw")?;
        let idx_q_norm = self.read_tensor_f32("mtp.idx_q_norm")?;
        let idx_q_norm_b = self.read_tensor_f32("mtp.idx_q_norm_b")?;
        let idx_k_norm = self.read_tensor_f32("mtp.idx_k_norm")?;
        let idx_k_norm_b = self.read_tensor_f32("mtp.idx_k_norm_b")?;
        let ffn_norm = self.read_tensor_f32("mtp.ffn_norm")?;
        let moe_norm = self.read_tensor_f32("mtp.moe_norm")?;
        let moe_router = self.read_weight_matrix("mtp.moe_router")?;
        let moe_router_bias = self.read_tensor_f32("mtp.moe_router_bias")?;
        let moe_lat_down = self.read_weight_matrix("mtp.moe_lat_down")?;
        let moe_lat_norm = self.read_tensor_f32("mtp.moe_lat_norm")?;
        let moe_lat_up = self.read_weight_matrix("mtp.moe_lat_up")?;
        let shexp_up = self.read_weight_matrix("mtp.shexp_up")?;
        let shexp_down = self.read_weight_matrix("mtp.shexp_down")?;
        let mtp_norm = self.read_tensor_f32("mtp.norm")?;

        let mtp_expert_layer = self.config.expert_layer_count;
        let mut h_prev = h_last.to_vec();
        let mut tok = start_tok;
        let mut emb = vec![0.0f32; e];
        let mut cat = vec![0.0f32; 2 * e];
        let mut x = vec![0.0f32; e];
        let mut x_r = vec![0.0f32; e];
        let mut x_a = vec![0.0f32; e];
        let mut x_f = vec![0.0f32; e];
        let mut routed = vec![0.0f32; e];
        let mut attn_upd = vec![0.0f32; e];
        let mut sh_upd = vec![0.0f32; e];
        let mut res = vec![0.0f32; e];
        let mut pre_norm = vec![0.0f32; e];
        let mut expert_buf = Vec::new();

        let mut draft_tokens = Vec::with_capacity(depth);
        let mut logits_per_step = Vec::with_capacity(depth);
        let mut h_final_per_step = Vec::with_capacity(depth);

        for _ in 0..depth {
            self.read_token_embd_row(tok, &mut emb)?;
            rmsnorm_f64(&emb, &enorm, eps, &mut cat[..e]);
            rmsnorm_f64(&h_prev, &hnorm, eps, &mut cat[e..2 * e]);
            eh_proj.matvec(&cat, &mut x, &self.luts, self.worker_threads)?;
            self.apply_lora_if_present(0, DenseLoraTarget::MtpEhProj, &cat, &mut x)?;

            rmsnorm_f64(&x, &moe_norm, eps, &mut x_r);
            let _ = self.run_routed_moe_token(
                mtp_expert_layer,
                None,
                &x_r,
                &moe_router,
                &moe_router_bias,
                &moe_lat_down,
                &moe_lat_norm,
                &moe_lat_up,
                &mut expert_buf,
                &mut routed,
            )?;

            rmsnorm_f64(&x, &attn_norm, eps, &mut x_a);
            Self::run_sdsa_token(
                &self.config,
                &self.luts,
                self.worker_threads,
                None,
                1.0,
                None,
                &mut self.mtp_kv_cache,
                &mut self.mtp_idx_cache,
                &x_a,
                &attn_qkv,
                &attn_out,
                &idx_q,
                &idx_kw,
                &idx_q_norm,
                &idx_q_norm_b,
                &idx_k_norm,
                &idx_k_norm_b,
                &mut attn_upd,
            )?;

            for i in 0..e {
                res[i] = ((x[i] as f64) + (attn_upd[i] as f64)) as f32;
            }
            rmsnorm_f64(&res, &ffn_norm, eps, &mut x_f);
            self.run_shared_expert_token(None, &x_f, &shexp_up, &shexp_down, &mut sh_upd)?;

            for i in 0..e {
                pre_norm[i] = ((res[i] as f64) + (sh_upd[i] as f64) + (routed[i] as f64)) as f32;
            }
            let mut mtp_hn = vec![0.0f32; e];
            rmsnorm_f64(&pre_norm, &mtp_norm, eps, &mut mtp_hn);

            let logits = self.stream_output_logits(&mtp_hn)?;
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &lv) in logits.iter().enumerate() {
                if lv > best_val {
                    best_val = lv;
                    best_id = i as u32;
                }
            }

            self.mtp_pos += 1;
            tok = best_id;
            h_prev = mtp_hn.clone();
            draft_tokens.push(best_id);
            logits_per_step.push(logits);
            h_final_per_step.push(mtp_hn);
        }

        Ok(Mistral5MtpOutput {
            draft_tokens,
            logits_per_step,
            h_final_per_step,
        })
    }
}

pub fn write_synthetic_mistral5_basalt(
    path: &Path,
    context_length: usize,
) -> Result<(), ModelError> {
    use caldera_formats::{
        BASALT_FILE_HEADER_BYTES, BASALT_MAGIC, BASALT_SECTION_ALIGN, BASALT_SECTION_ENTRY_BYTES,
        BASALT_TENSOR_ALIGN, sha256,
    };

    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let align_up_val = |v: usize, align: usize| v.div_ceil(align) * align;
    let encode_f32 = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let encode_bf16 = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&caldera_cpu::f32_to_bf16(v).to_le_bytes());
        }
        out
    };
    let encode_mxfp8 = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity((vals.len() / 128) * 132);
        for blk in vals.as_chunks::<128>().0 {
            let mut scales = [127u8; 4];
            let mut codes = [0u8; 128];
            for g in 0..4 {
                let sub = &blk[g * 32..(g + 1) * 32];
                let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let exp: u8 = if amax == 0.0 {
                    127
                } else {
                    let s = (amax / 448.0).log2().ceil() as i32;
                    (s + 127).clamp(1, 254) as u8
                };
                scales[g] = exp;
                let scale = e8m0_to_f32(exp);
                for j in 0..32 {
                    codes[g * 32 + j] = f32_to_fp8_e4m3(sub[j] / scale);
                }
            }
            out.extend_from_slice(&scales);
            out.extend_from_slice(&codes);
        }
        out
    };
    let encode_mxfp4 = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity((vals.len() / 32) * 17);
        for blk in vals.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let exp: u8 = if amax == 0.0 {
                127
            } else {
                let s = (amax / 6.0).log2().ceil() as i32;
                (s + 127).clamp(1, 254) as u8
            };
            let scale = e8m0_to_f32(exp);
            out.push(exp);
            let mut nibs = [0u8; 32];
            for (i, &v) in blk.iter().enumerate() {
                let target = v / scale;
                let mut best_idx = 0usize;
                let mut best_err = f32::MAX;
                for (ni, &cand) in E2M1.iter().enumerate() {
                    let err = (cand - target).abs();
                    if err < best_err {
                        best_err = err;
                        best_idx = ni;
                    }
                }
                nibs[i] = best_idx as u8;
            }
            for i in 0..16 {
                out.push((nibs[i] & 0x0f) | ((nibs[i + 16] & 0x0f) << 4));
            }
        }
        out
    };

    let e = 128usize;
    let ff = 128usize;
    let vocab = 128usize;
    let n_exp = 4usize;
    let exp_used = 2usize;
    let exp_ff = 128usize;
    let exp_lat = 128usize;
    let gdp_h = 2usize;
    let gdp_k = 64usize;
    let gdp_v = 64usize;
    let gdp_hh = 3usize;
    let gdp_conv_k = 4usize;
    let gdp_in_out = gdp_h * (gdp_k + gdp_hh * gdp_k + gdp_hh * gdp_v + gdp_v);
    let gdp_conv_cols = gdp_h * (gdp_k + gdp_hh * gdp_k + gdp_hh * gdp_v);
    let gdp_z = gdp_h * gdp_v;
    let attn_h = 1usize;
    let attn_kv = 1usize;
    let attn_d = 256usize;
    let idx_h = 2usize;
    let idx_d = 128usize;

    let mut gguf_payload: Vec<u8> = Vec::new();
    let mut tensor_entries: Vec<String> = Vec::new();

    let mut add_tensor = |name: &str,
                          type_id: u32,
                          type_name: &str,
                          shape: Vec<usize>,
                          bytes: Vec<u8>| {
        let aligned_off = align_up_val(gguf_payload.len(), BASALT_TENSOR_ALIGN as usize);
        gguf_payload.resize(aligned_off, 0);
        let byte_len = bytes.len() as u64;
        gguf_payload.extend_from_slice(&bytes);
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        tensor_entries.push(format!(
                "\"{name}\":{{\"type\":\"{type_name}\",\"type_id\":{type_id},\"shape\":[{shape_str}],\"bytes\":{byte_len},\"offset\":{aligned_off}}}"
            ));
    };

    let mut emb_vals = vec![0.0f32; vocab * e];
    for r in 0..vocab {
        for c in 0..e {
            emb_vals[r * e + c] = (((r * 7 + c * 3) % 11) as f32 - 5.0) * 0.05;
        }
    }
    add_tensor(
        "token_embd",
        30,
        "BF16",
        vec![e, vocab],
        encode_bf16(&emb_vals),
    );

    let mut out_raw = Vec::new();
    for r in 0..vocab {
        let mut row = vec![0.0f32; e];
        row[r % e] = 1.0;
        row[(r + 1) % e] = -0.25;
        out_raw.extend_from_slice(&encode_mxfp8(&row));
    }
    add_tensor("output", 46, "MXFP8", vec![e, vocab], out_raw);
    add_tensor(
        "output_norm",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![1.0f32; e]),
    );
    add_tensor("readout", 0, "F32", vec![3], encode_f32(&[0.5, 0.25, 0.25]));

    let make_mxfp8_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut raw = Vec::new();
        for r in 0..rows {
            let mut row = vec![0.0f32; cols];
            row[(r + seed) % cols] = 0.25;
            row[(r * 3 + seed + 1) % cols] += -0.125;
            raw.extend_from_slice(&encode_mxfp8(&row));
        }
        raw
    };
    let make_bf16_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut vals = vec![0.0f32; rows * cols];
        for r in 0..rows {
            vals[r * cols + (r + seed) % cols] = 0.25;
        }
        encode_bf16(&vals)
    };

    add_tensor(
        "blk.0.attn_read",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.2, 0.3, 0.5]),
    );
    add_tensor(
        "blk.0.attn_norm",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![1.0; e]),
    );
    add_tensor(
        "blk.0.attn_write",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.1, 0.2, 0.3]),
    );
    add_tensor(
        "blk.0.attn_retain",
        0,
        "F32",
        vec![3],
        encode_f32(&[1.0, 1.0, 1.0]),
    );
    add_tensor(
        "blk.0.gdp_in",
        46,
        "MXFP8",
        vec![e, gdp_in_out],
        make_mxfp8_mat(gdp_in_out, e, 1),
    );
    add_tensor(
        "blk.0.gdp_ab",
        30,
        "BF16",
        vec![e, gdp_h * (1 + gdp_hh)],
        make_bf16_mat(gdp_h * (1 + gdp_hh), e, 2),
    );
    add_tensor(
        "blk.0.gdp_conv",
        0,
        "F32",
        vec![gdp_conv_k, gdp_conv_cols],
        encode_f32(&vec![0.25; gdp_conv_cols * gdp_conv_k]),
    );
    add_tensor(
        "blk.0.gdp_a_log",
        0,
        "F32",
        vec![gdp_h],
        encode_f32(&vec![-1.0; gdp_h]),
    );
    add_tensor(
        "blk.0.gdp_dt_bias",
        0,
        "F32",
        vec![gdp_h],
        encode_f32(&vec![0.0; gdp_h]),
    );
    add_tensor(
        "blk.0.gdp_norm",
        0,
        "F32",
        vec![gdp_z],
        encode_f32(&vec![1.0; gdp_z]),
    );
    add_tensor(
        "blk.0.gdp_out",
        46,
        "MXFP8",
        vec![gdp_z, e],
        make_mxfp8_mat(e, gdp_z, 3),
    );

    add_tensor(
        "blk.1.attn_read",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.5, 0.0, 0.0]),
    );
    add_tensor(
        "blk.1.attn_norm",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.attn_write",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.0, 0.5, 0.0]),
    );
    add_tensor(
        "blk.1.attn_retain",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.5, 0.5, 0.5]),
    );
    add_tensor(
        "blk.1.attn_qkv",
        46,
        "MXFP8",
        vec![e, attn_h * attn_d + 2 * attn_kv * attn_d],
        make_mxfp8_mat(attn_h * attn_d + 2 * attn_kv * attn_d, e, 4),
    );
    add_tensor(
        "blk.1.attn_out",
        46,
        "MXFP8",
        vec![attn_h * attn_d, e],
        make_mxfp8_mat(e, attn_h * attn_d, 5),
    );
    add_tensor(
        "blk.1.idx_q",
        46,
        "MXFP8",
        vec![e, idx_h * idx_d],
        make_mxfp8_mat(idx_h * idx_d, e, 6),
    );
    add_tensor(
        "blk.1.idx_kw",
        30,
        "BF16",
        vec![e, idx_d + 16],
        make_bf16_mat(idx_d + 16, e, 7),
    );
    add_tensor(
        "blk.1.idx_q_norm",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.idx_q_norm_b",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![0.0; e]),
    );
    add_tensor(
        "blk.1.idx_k_norm",
        0,
        "F32",
        vec![idx_d],
        encode_f32(&vec![1.0; idx_d]),
    );
    add_tensor(
        "blk.1.idx_k_norm_b",
        0,
        "F32",
        vec![idx_d],
        encode_f32(&vec![0.0; idx_d]),
    );
    add_tensor(
        "blk.1.moe_read",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.1, 0.2, 0.3]),
    );
    add_tensor(
        "blk.1.moe_norm",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.moe_router",
        30,
        "BF16",
        vec![e, n_exp],
        make_bf16_mat(n_exp, e, 8),
    );
    add_tensor(
        "blk.1.moe_router_bias",
        0,
        "F32",
        vec![n_exp],
        encode_f32(&[0.1, -0.1, 0.2, 0.0]),
    );
    add_tensor(
        "blk.1.moe_lat_down",
        30,
        "BF16",
        vec![e, exp_lat],
        make_bf16_mat(exp_lat, e, 9),
    );
    add_tensor(
        "blk.1.moe_lat_norm",
        0,
        "F32",
        vec![exp_lat],
        encode_f32(&vec![1.0; exp_lat]),
    );
    add_tensor(
        "blk.1.moe_lat_up",
        30,
        "BF16",
        vec![exp_lat, e],
        make_bf16_mat(e, exp_lat, 10),
    );
    add_tensor(
        "blk.1.ffn_read",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.0, 0.0, 0.5]),
    );
    add_tensor(
        "blk.1.ffn_norm",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![1.0; e]),
    );
    add_tensor(
        "blk.1.ffn_write",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.2, 0.2, 0.2]),
    );
    add_tensor(
        "blk.1.ffn_retain",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.5, 0.5, 0.5]),
    );
    add_tensor(
        "blk.1.shexp_up",
        46,
        "MXFP8",
        vec![e, exp_ff],
        make_mxfp8_mat(exp_ff, e, 11),
    );
    add_tensor(
        "blk.1.shexp_down",
        46,
        "MXFP8",
        vec![exp_ff, e],
        make_mxfp8_mat(e, exp_ff, 12),
    );

    add_tensor(
        "blk.3.ffn_read",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.3, 0.3, 0.3]),
    );
    add_tensor(
        "blk.3.ffn_norm",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![1.0; e]),
    );
    add_tensor(
        "blk.3.ffn_write",
        0,
        "F32",
        vec![3],
        encode_f32(&[0.1, 0.1, 0.1]),
    );
    add_tensor(
        "blk.3.ffn_retain",
        0,
        "F32",
        vec![3],
        encode_f32(&[1.0, 1.0, 1.0]),
    );
    add_tensor(
        "blk.3.ffn_up",
        46,
        "MXFP8",
        vec![e, ff],
        make_mxfp8_mat(ff, e, 13),
    );
    add_tensor(
        "blk.3.ffn_down",
        46,
        "MXFP8",
        vec![ff, e],
        make_mxfp8_mat(e, ff, 14),
    );

    add_tensor("mtp.enorm", 0, "F32", vec![e], encode_f32(&vec![1.0; e]));
    add_tensor("mtp.hnorm", 0, "F32", vec![e], encode_f32(&vec![1.0; e]));
    add_tensor(
        "mtp.eh_proj",
        46,
        "MXFP8",
        vec![2 * e, e],
        make_mxfp8_mat(e, 2 * e, 15),
    );
    add_tensor(
        "mtp.attn_norm",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![1.0; e]),
    );
    add_tensor(
        "mtp.attn_qkv",
        46,
        "MXFP8",
        vec![e, attn_h * attn_d + 2 * attn_kv * attn_d],
        make_mxfp8_mat(attn_h * attn_d + 2 * attn_kv * attn_d, e, 16),
    );
    add_tensor(
        "mtp.attn_out",
        46,
        "MXFP8",
        vec![attn_h * attn_d, e],
        make_mxfp8_mat(e, attn_h * attn_d, 17),
    );
    add_tensor(
        "mtp.idx_q",
        46,
        "MXFP8",
        vec![e, idx_h * idx_d],
        make_mxfp8_mat(idx_h * idx_d, e, 18),
    );
    add_tensor(
        "mtp.idx_kw",
        30,
        "BF16",
        vec![e, idx_d + 16],
        make_bf16_mat(idx_d + 16, e, 19),
    );
    add_tensor(
        "mtp.idx_q_norm",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![1.0; e]),
    );
    add_tensor(
        "mtp.idx_q_norm_b",
        0,
        "F32",
        vec![e],
        encode_f32(&vec![0.0; e]),
    );
    add_tensor(
        "mtp.idx_k_norm",
        0,
        "F32",
        vec![idx_d],
        encode_f32(&vec![1.0; idx_d]),
    );
    add_tensor(
        "mtp.idx_k_norm_b",
        0,
        "F32",
        vec![idx_d],
        encode_f32(&vec![0.0; idx_d]),
    );
    add_tensor("mtp.ffn_norm", 0, "F32", vec![e], encode_f32(&vec![1.0; e]));
    add_tensor("mtp.moe_norm", 0, "F32", vec![e], encode_f32(&vec![1.0; e]));
    add_tensor(
        "mtp.moe_router",
        30,
        "BF16",
        vec![e, n_exp],
        make_bf16_mat(n_exp, e, 20),
    );
    add_tensor(
        "mtp.moe_router_bias",
        0,
        "F32",
        vec![n_exp],
        encode_f32(&[0.0, 0.2, 0.1, -0.1]),
    );
    add_tensor(
        "mtp.moe_lat_down",
        30,
        "BF16",
        vec![e, exp_lat],
        make_bf16_mat(exp_lat, e, 21),
    );
    add_tensor(
        "mtp.moe_lat_norm",
        0,
        "F32",
        vec![exp_lat],
        encode_f32(&vec![1.0; exp_lat]),
    );
    add_tensor(
        "mtp.moe_lat_up",
        30,
        "BF16",
        vec![exp_lat, e],
        make_bf16_mat(e, exp_lat, 22),
    );
    add_tensor(
        "mtp.shexp_up",
        46,
        "MXFP8",
        vec![e, exp_ff],
        make_mxfp8_mat(exp_ff, e, 23),
    );
    add_tensor(
        "mtp.shexp_down",
        46,
        "MXFP8",
        vec![exp_ff, e],
        make_mxfp8_mat(e, exp_ff, 24),
    );
    add_tensor("mtp.norm", 0, "F32", vec![e], encode_f32(&vec![1.0; e]));

    let up_bytes = exp_ff * (exp_lat / 32) * 17;
    let down_bytes = exp_lat * (exp_ff / 32) * 17;
    let blob_bytes = up_bytes + down_bytes;
    let mut experts_payload = Vec::new();
    for layer in 0..2usize {
        for eid in 0..n_exp {
            let mut up_data = Vec::with_capacity(up_bytes);
            for r in 0..exp_ff {
                let mut row = vec![0.0f32; exp_lat];
                row[(r + eid + layer) % exp_lat] = 0.5;
                up_data.extend_from_slice(&encode_mxfp4(&row));
            }
            let mut down_data = Vec::with_capacity(down_bytes);
            for r in 0..exp_lat {
                let mut row = vec![0.0f32; exp_ff];
                row[(r + eid + layer * 2) % exp_ff] = 0.25;
                down_data.extend_from_slice(&encode_mxfp4(&row));
            }
            experts_payload.extend_from_slice(&up_data);
            experts_payload.extend_from_slice(&down_data);
        }
    }
    let layer_bytes = n_exp * blob_bytes;
    let layout_text = format!(
        "# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_exp}, total {})\n\
         0 39 39 0 {blob_bytes}\n\
         1 39 39 {layer_bytes} {blob_bytes}\n",
        2 * layer_bytes
    );

    let meta_str = format!(
        "{{\
            \"format\":\"basalt\",\
            \"version\":2,\
            \"name\":\"Synthetic-Mistral5-Tiny\",\
            \"arch\":\"mistral5\",\
            \"gguf_kv\":{{\
                \"general.architecture\":\"mistral5\",\
                \"mistral5.block_count\":4,\
                \"mistral5.layer_pattern\":\"M*E-\",\
                \"mistral5.context_length\":{context_length},\
                \"mistral5.embedding_length\":{e},\
                \"mistral5.feed_forward_length\":{ff},\
                \"mistral5.vocab_size\":{vocab},\
                \"mistral5.attention.layer_norm_rms_epsilon\":1e-5,\
                \"mistral5.attention.head_count\":{attn_h},\
                \"mistral5.attention.head_count_kv\":{attn_kv},\
                \"mistral5.attention.key_length\":{attn_d},\
                \"mistral5.attention.indexer.head_count\":{idx_h},\
                \"mistral5.attention.indexer.key_length\":{idx_d},\
                \"mistral5.attention.indexer.top_k\":4,\
                \"mistral5.attention.indexer.layer_norm_epsilon\":1e-6,\
                \"mistral5.gdp.head_count\":{gdp_h},\
                \"mistral5.gdp.key_length\":{gdp_k},\
                \"mistral5.gdp.value_length\":{gdp_v},\
                \"mistral5.gdp.householder_count\":{gdp_hh},\
                \"mistral5.gdp.conv_kernel\":{gdp_conv_k},\
                \"mistral5.residual.stream_count\":3,\
                \"mistral5.residual.max_forget\":0.1,\
                \"mistral5.expert_count\":{n_exp},\
                \"mistral5.expert_used_count\":{exp_used},\
                \"mistral5.expert_shared_count\":1,\
                \"mistral5.expert_feed_forward_length\":{exp_ff},\
                \"mistral5.expert_latent_length\":{exp_lat},\
                \"mistral5.expert_weights_scale\":3.16,\
                \"mistral5.expert_layer_count\":1,\
                \"mistral5.activation_clamp\":16.0,\
                \"mistral5.nextn_predict_layers\":1,\
                \"mistral5.nextn_depth\":2\
            }},\
            \"tensors\":{{{}}}\
        }}",
        tensor_entries.join(",")
    );
    let meta_bytes = meta_str.into_bytes();
    let layout_bytes = layout_text.into_bytes();

    let off0 = BASALT_SECTION_ALIGN as usize;
    let off1 = align_up_val(off0 + experts_payload.len(), BASALT_SECTION_ALIGN as usize);
    let off2 = align_up_val(off1 + layout_bytes.len(), BASALT_SECTION_ALIGN as usize);
    let off3 = align_up_val(off2 + gguf_payload.len(), BASALT_SECTION_ALIGN as usize);
    let total_len = off3 + meta_bytes.len();

    let sections = [
        ("experts", off0 as u64, experts_payload.as_slice()),
        ("experts.layout", off1 as u64, layout_bytes.as_slice()),
        ("gguf", off2 as u64, gguf_payload.as_slice()),
        ("meta", off3 as u64, meta_bytes.as_slice()),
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

    std::fs::write(path, &file_buf)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_formats::{
        Abl4Header, Abl4Layer, BASALT_FILE_HEADER_BYTES, BASALT_MAGIC, BASALT_SECTION_ALIGN,
        BASALT_SECTION_ENTRY_BYTES, BASALT_TENSOR_ALIGN, sha256,
    };
    use std::fs;
    use std::path::PathBuf;

    struct RemoveDirOnDrop(PathBuf);

    impl Drop for RemoveDirOnDrop {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn encode_mxfp4_row(vals: &[f32]) -> Vec<u8> {
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        assert!(vals.len().is_multiple_of(32));
        let mut out = Vec::with_capacity((vals.len() / 32) * 17);
        for blk in vals.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let exp: u8 = if amax == 0.0 {
                127
            } else {
                let s = (amax / 6.0).log2().ceil() as i32;
                (s + 127).clamp(1, 254) as u8
            };
            let scale = e8m0_to_f32(exp);
            out.push(exp);
            let mut nibs = [0u8; 32];
            for (i, &v) in blk.iter().enumerate() {
                let target = v / scale;
                let mut best_idx = 0usize;
                let mut best_err = f32::MAX;
                for (ni, &cand) in E2M1.iter().enumerate() {
                    let err = (cand - target).abs();
                    if err < best_err {
                        best_err = err;
                        best_idx = ni;
                    }
                }
                nibs[i] = best_idx as u8;
            }
            for i in 0..16 {
                out.push((nibs[i] & 0x0f) | ((nibs[i + 16] & 0x0f) << 4));
            }
        }
        out
    }

    fn encode_mxfp8_row(vals: &[f32]) -> Vec<u8> {
        assert!(vals.len().is_multiple_of(128));
        let mut out = Vec::with_capacity((vals.len() / 128) * 132);
        for blk in vals.as_chunks::<128>().0 {
            let mut scales = [127u8; 4];
            let mut codes = [0u8; 128];
            for g in 0..4 {
                let sub = &blk[g * 32..(g + 1) * 32];
                let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let exp: u8 = if amax == 0.0 {
                    127
                } else {
                    let s = (amax / 448.0).log2().ceil() as i32;
                    (s + 127).clamp(1, 254) as u8
                };
                scales[g] = exp;
                let scale = e8m0_to_f32(exp);
                for j in 0..32 {
                    codes[g * 32 + j] = f32_to_fp8_e4m3(sub[j] / scale);
                }
            }
            out.extend_from_slice(&scales);
            out.extend_from_slice(&codes);
        }
        out
    }

    fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&caldera_cpu::f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn align_up(v: usize, align: usize) -> usize {
        v.div_ceil(align) * align
    }

    fn build_synthetic_mistral5_basalt(dir: &Path) -> PathBuf {
        let e = 128usize;
        let ff = 128usize;
        let vocab = 128usize;
        let n_exp = 4usize;
        let exp_used = 2usize;
        let exp_ff = 128usize;
        let exp_lat = 128usize;
        let gdp_h = 2usize;
        let gdp_k = 64usize;
        let gdp_v = 64usize;
        let gdp_hh = 3usize;
        let gdp_conv_k = 4usize;
        let gdp_in_out = gdp_h * (gdp_k + gdp_hh * gdp_k + gdp_hh * gdp_v + gdp_v);
        let gdp_conv_cols = gdp_h * (gdp_k + gdp_hh * gdp_k + gdp_hh * gdp_v);
        let gdp_z = gdp_h * gdp_v;
        let attn_h = 1usize;
        let attn_kv = 1usize;
        let attn_d = 128usize;
        let idx_h = 2usize;
        let idx_d = 128usize;

        let mut gguf_payload: Vec<u8> = Vec::new();
        let mut tensor_entries: Vec<String> = Vec::new();

        let mut add_tensor = |name: &str,
                              type_id: u32,
                              type_name: &str,
                              shape: Vec<usize>,
                              bytes: Vec<u8>| {
            let aligned_off = align_up(gguf_payload.len(), BASALT_TENSOR_ALIGN as usize);
            gguf_payload.resize(aligned_off, 0);
            let byte_len = bytes.len() as u64;
            gguf_payload.extend_from_slice(&bytes);
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            tensor_entries.push(format!(
                    "\"{name}\":{{\"type\":\"{type_name}\",\"type_id\":{type_id},\"shape\":[{shape_str}],\"bytes\":{byte_len},\"offset\":{aligned_off}}}"
                ));
        };

        let mut emb_vals = vec![0.0f32; vocab * e];
        for r in 0..vocab {
            for c in 0..e {
                emb_vals[r * e + c] = (((r * 7 + c * 3) % 11) as f32 - 5.0) * 0.05;
            }
        }
        add_tensor(
            "token_embd",
            30,
            "BF16",
            vec![e, vocab],
            encode_bf16_bytes(&emb_vals),
        );

        let mut out_raw = Vec::new();
        for r in 0..vocab {
            let mut row = vec![0.0f32; e];
            row[r % e] = 1.0;
            row[(r + 1) % e] = -0.25;
            out_raw.extend_from_slice(&encode_mxfp8_row(&row));
        }
        add_tensor("output", 46, "MXFP8", vec![e, vocab], out_raw);
        add_tensor(
            "output_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0f32; e]),
        );
        add_tensor(
            "readout",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.5, 0.25, 0.25]),
        );

        let make_mxfp8_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let mut raw = Vec::new();
            for r in 0..rows {
                let mut row = vec![0.0f32; cols];
                row[(r + seed) % cols] = 0.25;
                row[(r * 3 + seed + 1) % cols] += -0.125;
                raw.extend_from_slice(&encode_mxfp8_row(&row));
            }
            raw
        };
        let make_bf16_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let mut vals = vec![0.0f32; rows * cols];
            for r in 0..rows {
                vals[r * cols + (r + seed) % cols] = 0.25;
            }
            encode_bf16_bytes(&vals)
        };

        add_tensor(
            "blk.0.attn_read",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.2, 0.3, 0.5]),
        );
        add_tensor(
            "blk.0.attn_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "blk.0.attn_write",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.1, 0.2, 0.3]),
        );
        add_tensor(
            "blk.0.attn_retain",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[1.0, 1.0, 1.0]),
        );
        add_tensor(
            "blk.0.gdp_in",
            46,
            "MXFP8",
            vec![e, gdp_in_out],
            make_mxfp8_mat(gdp_in_out, e, 1),
        );
        add_tensor(
            "blk.0.gdp_ab",
            30,
            "BF16",
            vec![e, gdp_h * (1 + gdp_hh)],
            make_bf16_mat(gdp_h * (1 + gdp_hh), e, 2),
        );
        add_tensor(
            "blk.0.gdp_conv",
            0,
            "F32",
            vec![gdp_conv_k, gdp_conv_cols],
            encode_f32_bytes(&vec![0.25; gdp_conv_cols * gdp_conv_k]),
        );
        add_tensor(
            "blk.0.gdp_a_log",
            0,
            "F32",
            vec![gdp_h],
            encode_f32_bytes(&vec![-1.0; gdp_h]),
        );
        add_tensor(
            "blk.0.gdp_dt_bias",
            0,
            "F32",
            vec![gdp_h],
            encode_f32_bytes(&vec![0.0; gdp_h]),
        );
        add_tensor(
            "blk.0.gdp_norm",
            0,
            "F32",
            vec![gdp_z],
            encode_f32_bytes(&vec![1.0; gdp_z]),
        );
        add_tensor(
            "blk.0.gdp_out",
            46,
            "MXFP8",
            vec![gdp_z, e],
            make_mxfp8_mat(e, gdp_z, 3),
        );

        add_tensor(
            "blk.1.attn_read",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.5, 0.0, 0.0]),
        );
        add_tensor(
            "blk.1.attn_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "blk.1.attn_write",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.0, 0.5, 0.0]),
        );
        add_tensor(
            "blk.1.attn_retain",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.5, 0.5, 0.5]),
        );
        add_tensor(
            "blk.1.attn_qkv",
            46,
            "MXFP8",
            vec![e, attn_h * attn_d + 2 * attn_kv * attn_d],
            make_mxfp8_mat(attn_h * attn_d + 2 * attn_kv * attn_d, e, 4),
        );
        add_tensor(
            "blk.1.attn_out",
            46,
            "MXFP8",
            vec![attn_h * attn_d, e],
            make_mxfp8_mat(e, attn_h * attn_d, 5),
        );
        add_tensor(
            "blk.1.idx_q",
            46,
            "MXFP8",
            vec![e, idx_h * idx_d],
            make_mxfp8_mat(idx_h * idx_d, e, 6),
        );
        add_tensor(
            "blk.1.idx_kw",
            30,
            "BF16",
            vec![e, idx_d + 16],
            make_bf16_mat(idx_d + 16, e, 7),
        );
        add_tensor(
            "blk.1.idx_q_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "blk.1.idx_q_norm_b",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![0.0; e]),
        );
        add_tensor(
            "blk.1.idx_k_norm",
            0,
            "F32",
            vec![idx_d],
            encode_f32_bytes(&vec![1.0; idx_d]),
        );
        add_tensor(
            "blk.1.idx_k_norm_b",
            0,
            "F32",
            vec![idx_d],
            encode_f32_bytes(&vec![0.0; idx_d]),
        );
        add_tensor(
            "blk.1.moe_read",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.1, 0.2, 0.3]),
        );
        add_tensor(
            "blk.1.moe_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "blk.1.moe_router",
            30,
            "BF16",
            vec![e, n_exp],
            make_bf16_mat(n_exp, e, 8),
        );
        add_tensor(
            "blk.1.moe_router_bias",
            0,
            "F32",
            vec![n_exp],
            encode_f32_bytes(&[0.1, -0.1, 0.2, 0.0]),
        );
        add_tensor(
            "blk.1.moe_lat_down",
            30,
            "BF16",
            vec![e, exp_lat],
            make_bf16_mat(exp_lat, e, 9),
        );
        add_tensor(
            "blk.1.moe_lat_norm",
            0,
            "F32",
            vec![exp_lat],
            encode_f32_bytes(&vec![1.0; exp_lat]),
        );
        add_tensor(
            "blk.1.moe_lat_up",
            30,
            "BF16",
            vec![exp_lat, e],
            make_bf16_mat(e, exp_lat, 10),
        );
        add_tensor(
            "blk.1.ffn_read",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.0, 0.0, 0.5]),
        );
        add_tensor(
            "blk.1.ffn_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "blk.1.ffn_write",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.2, 0.2, 0.2]),
        );
        add_tensor(
            "blk.1.ffn_retain",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.5, 0.5, 0.5]),
        );
        add_tensor(
            "blk.1.shexp_up",
            46,
            "MXFP8",
            vec![e, exp_ff],
            make_mxfp8_mat(exp_ff, e, 11),
        );
        add_tensor(
            "blk.1.shexp_down",
            46,
            "MXFP8",
            vec![exp_ff, e],
            make_mxfp8_mat(e, exp_ff, 12),
        );

        add_tensor(
            "blk.3.ffn_read",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.3, 0.3, 0.3]),
        );
        add_tensor(
            "blk.3.ffn_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "blk.3.ffn_write",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[0.1, 0.1, 0.1]),
        );
        add_tensor(
            "blk.3.ffn_retain",
            0,
            "F32",
            vec![3],
            encode_f32_bytes(&[1.0, 1.0, 1.0]),
        );
        add_tensor(
            "blk.3.ffn_up",
            46,
            "MXFP8",
            vec![e, ff],
            make_mxfp8_mat(ff, e, 13),
        );
        add_tensor(
            "blk.3.ffn_down",
            46,
            "MXFP8",
            vec![ff, e],
            make_mxfp8_mat(e, ff, 14),
        );

        add_tensor(
            "mtp.enorm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "mtp.hnorm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "mtp.eh_proj",
            46,
            "MXFP8",
            vec![2 * e, e],
            make_mxfp8_mat(e, 2 * e, 15),
        );
        add_tensor(
            "mtp.attn_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "mtp.attn_qkv",
            46,
            "MXFP8",
            vec![e, attn_h * attn_d + 2 * attn_kv * attn_d],
            make_mxfp8_mat(attn_h * attn_d + 2 * attn_kv * attn_d, e, 16),
        );
        add_tensor(
            "mtp.attn_out",
            46,
            "MXFP8",
            vec![attn_h * attn_d, e],
            make_mxfp8_mat(e, attn_h * attn_d, 17),
        );
        add_tensor(
            "mtp.idx_q",
            46,
            "MXFP8",
            vec![e, idx_h * idx_d],
            make_mxfp8_mat(idx_h * idx_d, e, 18),
        );
        add_tensor(
            "mtp.idx_kw",
            30,
            "BF16",
            vec![e, idx_d + 16],
            make_bf16_mat(idx_d + 16, e, 19),
        );
        add_tensor(
            "mtp.idx_q_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "mtp.idx_q_norm_b",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![0.0; e]),
        );
        add_tensor(
            "mtp.idx_k_norm",
            0,
            "F32",
            vec![idx_d],
            encode_f32_bytes(&vec![1.0; idx_d]),
        );
        add_tensor(
            "mtp.idx_k_norm_b",
            0,
            "F32",
            vec![idx_d],
            encode_f32_bytes(&vec![0.0; idx_d]),
        );
        add_tensor(
            "mtp.ffn_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "mtp.moe_norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );
        add_tensor(
            "mtp.moe_router",
            30,
            "BF16",
            vec![e, n_exp],
            make_bf16_mat(n_exp, e, 20),
        );
        add_tensor(
            "mtp.moe_router_bias",
            0,
            "F32",
            vec![n_exp],
            encode_f32_bytes(&[0.0, 0.2, 0.1, -0.1]),
        );
        add_tensor(
            "mtp.moe_lat_down",
            30,
            "BF16",
            vec![e, exp_lat],
            make_bf16_mat(exp_lat, e, 21),
        );
        add_tensor(
            "mtp.moe_lat_norm",
            0,
            "F32",
            vec![exp_lat],
            encode_f32_bytes(&vec![1.0; exp_lat]),
        );
        add_tensor(
            "mtp.moe_lat_up",
            30,
            "BF16",
            vec![exp_lat, e],
            make_bf16_mat(e, exp_lat, 22),
        );
        add_tensor(
            "mtp.shexp_up",
            46,
            "MXFP8",
            vec![e, exp_ff],
            make_mxfp8_mat(exp_ff, e, 23),
        );
        add_tensor(
            "mtp.shexp_down",
            46,
            "MXFP8",
            vec![exp_ff, e],
            make_mxfp8_mat(e, exp_ff, 24),
        );
        add_tensor(
            "mtp.norm",
            0,
            "F32",
            vec![e],
            encode_f32_bytes(&vec![1.0; e]),
        );

        let up_bytes = exp_ff * (exp_lat / 32) * 17;
        let down_bytes = exp_lat * (exp_ff / 32) * 17;
        let blob_bytes = up_bytes + down_bytes;
        let mut experts_payload = Vec::new();
        for layer in 0..2usize {
            for eid in 0..n_exp {
                let mut up_data = Vec::with_capacity(up_bytes);
                for r in 0..exp_ff {
                    let mut row = vec![0.0f32; exp_lat];
                    row[(r + eid + layer) % exp_lat] = 0.5;
                    up_data.extend_from_slice(&encode_mxfp4_row(&row));
                }
                let mut down_data = Vec::with_capacity(down_bytes);
                for r in 0..exp_lat {
                    let mut row = vec![0.0f32; exp_ff];
                    row[(r + eid + layer * 2) % exp_ff] = 0.25;
                    down_data.extend_from_slice(&encode_mxfp4_row(&row));
                }
                experts_payload.extend_from_slice(&up_data);
                experts_payload.extend_from_slice(&down_data);
            }
        }
        let layer_bytes = n_exp * blob_bytes;
        let layout_text = format!(
            "# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_exp}, total {})\n\
             0 39 39 0 {blob_bytes}\n\
             1 39 39 {layer_bytes} {blob_bytes}\n",
            2 * layer_bytes
        );

        let meta_str = format!(
            "{{\
                \"format\":\"basalt\",\
                \"version\":2,\
                \"name\":\"Synthetic-Mistral5-Tiny\",\
                \"arch\":\"mistral5\",\
                \"gguf_kv\":{{\
                    \"general.architecture\":\"mistral5\",\
                    \"mistral5.block_count\":4,\
                    \"mistral5.layer_pattern\":\"M*E-\",\
                    \"mistral5.context_length\":4096,\
                    \"mistral5.embedding_length\":{e},\
                    \"mistral5.feed_forward_length\":{ff},\
                    \"mistral5.vocab_size\":{vocab},\
                    \"mistral5.attention.layer_norm_rms_epsilon\":1e-5,\
                    \"mistral5.attention.head_count\":{attn_h},\
                    \"mistral5.attention.head_count_kv\":{attn_kv},\
                    \"mistral5.attention.key_length\":{attn_d},\
                    \"mistral5.attention.indexer.head_count\":{idx_h},\
                    \"mistral5.attention.indexer.key_length\":{idx_d},\
                    \"mistral5.attention.indexer.top_k\":4,\
                    \"mistral5.attention.indexer.layer_norm_epsilon\":1e-6,\
                    \"mistral5.gdp.head_count\":{gdp_h},\
                    \"mistral5.gdp.key_length\":{gdp_k},\
                    \"mistral5.gdp.value_length\":{gdp_v},\
                    \"mistral5.gdp.householder_count\":{gdp_hh},\
                    \"mistral5.gdp.conv_kernel\":{gdp_conv_k},\
                    \"mistral5.residual.stream_count\":3,\
                    \"mistral5.residual.max_forget\":0.1,\
                    \"mistral5.expert_count\":{n_exp},\
                    \"mistral5.expert_used_count\":{exp_used},\
                    \"mistral5.expert_shared_count\":1,\
                    \"mistral5.expert_feed_forward_length\":{exp_ff},\
                    \"mistral5.expert_latent_length\":{exp_lat},\
                    \"mistral5.expert_weights_scale\":3.16,\
                    \"mistral5.expert_layer_count\":1,\
                    \"mistral5.activation_clamp\":16.0,\
                    \"mistral5.nextn_predict_layers\":1,\
                    \"mistral5.nextn_depth\":2\
                }},\
                \"tensors\":{{{}}}\
            }}",
            tensor_entries.join(",")
        );
        let meta_bytes = meta_str.into_bytes();
        let layout_bytes = layout_text.as_bytes().to_vec();

        let off0 = BASALT_SECTION_ALIGN as usize;
        let off1 = align_up(off0 + experts_payload.len(), BASALT_SECTION_ALIGN as usize);
        let off2 = align_up(off1 + layout_bytes.len(), BASALT_SECTION_ALIGN as usize);
        let off3 = align_up(off2 + gguf_payload.len(), BASALT_SECTION_ALIGN as usize);
        let total_len = off3 + meta_bytes.len();

        let sections = [
            ("experts", off0 as u64, experts_payload.as_slice()),
            ("experts.layout", off1 as u64, layout_bytes.as_slice()),
            ("gguf", off2 as u64, gguf_payload.as_slice()),
            ("meta", off3 as u64, meta_bytes.as_slice()),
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

        let path = dir.join("synthetic_mistral5.basalt");
        fs::write(&path, &file_buf).unwrap();
        path
    }

    #[test]
    fn fp8_e4m3_encode_roundtrips_all_finite_codes() {
        for b in 0..=255u8 {
            if (b & 0x7f) == 0x7f {
                assert_eq!(f32_to_fp8_e4m3(fp8_e4m3_to_f32(b)), 0x7f);
                continue;
            }
            let f = fp8_e4m3_to_f32(b);
            let enc = f32_to_fp8_e4m3(f);
            assert_eq!(enc, b, "mismatch at byte {b:#04x} (val {f})");
        }
        assert_eq!(pow2_scale(0.0), 0.0);
        assert_eq!(pow2_scale(448.0), 1.0);
        assert_eq!(pow2_scale(449.0), 2.0);
        assert_eq!(pow2_scale(224.0), 0.5);
    }

    #[test]
    fn synthetic_mistral5_cpu_ref_forward_abl4_and_mtp() {
        let dir = std::env::temp_dir().join(format!("caldera_m5_ref_test_{}", std::process::id()));
        let _guard = RemoveDirOnDrop(dir.clone());
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let basalt_path = build_synthetic_mistral5_basalt(&dir);
        let mut cpu = CpuMistral5Ref::open(&basalt_path).unwrap();
        assert_eq!(cpu.config().num_logical_blocks(), 3);
        assert_eq!(cpu.config().num_gdp_layers(), 1);
        assert_eq!(cpu.config().num_sdsa_layers(), 1);
        assert_eq!(cpu.config().expert_layer_count, 1);

        let trace = cpu.capture_trace(&[1, 5, 12]).unwrap();
        assert_eq!(trace.hidden_size, 3 * 128);
        assert_eq!(trace.vocab_size, 128);
        assert_eq!(trace.layers.len(), 3);
        assert!(trace.layers[0].router_logits.is_none());
        assert!(trace.layers[1].router_logits.as_ref().unwrap().len() == 4);
        assert!(trace.layers[1].topk_ids.as_ref().unwrap().len() == 2);
        assert!(trace.layers[2].router_logits.is_none());
        assert_eq!(trace.final_logits.len(), 128);
        assert!(trace.final_logits.iter().all(|v| v.is_finite()));
        for l in &trace.layers {
            assert_eq!(l.hidden_state.len(), 3 * 128);
            assert!(l.hidden_state.iter().all(|v| v.is_finite()));
        }

        cpu.reset_state();
        let out_p1 = cpu.forward_tokens(&[1, 5]).unwrap();
        let out_p2 = cpu.forward_tokens(&[12]).unwrap();
        assert_eq!(out_p2.logits.len(), 128);
        for (a, b) in trace.final_logits.iter().zip(out_p2.logits.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(out_p1.h_final.len(), 128);

        let mtp = cpu.forward_mtp(&out_p2.h_final, 7, 2).unwrap();
        assert_eq!(mtp.draft_tokens.len(), 2);
        assert_eq!(mtp.logits_per_step.len(), 2);
        assert!(mtp.logits_per_step[0].iter().all(|v| v.is_finite()));

        let abl = Abl4File {
            path: None,
            header: Abl4Header {
                hidden_size: 128,
                num_layers: 2,
                max_rank: 2,
            },
            layers: vec![
                Abl4Layer {
                    layer_index: 0,
                    rank: 1,
                    hidden_size: 128,
                    max_rank: 2,
                    attn_matrix: vec![1.0, 0.0, 0.0, 0.0],
                    mlp_matrix: vec![0.0; 4],
                    basis: {
                        let mut b = vec![0.0f32; 128 * 2];
                        b[0] = 1.0;
                        b
                    },
                },
                Abl4Layer {
                    layer_index: 1,
                    rank: 1,
                    hidden_size: 128,
                    max_rank: 2,
                    attn_matrix: vec![0.5, 0.0, 0.0, 0.0],
                    mlp_matrix: vec![0.5, 0.0, 0.0, 0.0],
                    basis: {
                        let mut b = vec![0.0f32; 128 * 2];
                        b[2] = 1.0;
                        b
                    },
                },
            ],
        };
        cpu.reset_state();
        cpu.set_abl4(Some(abl), 1.0);
        let trace_abl = cpu.capture_trace(&[1, 5, 12]).unwrap();
        let diff: f32 = trace
            .final_logits
            .iter()
            .zip(trace_abl.final_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-5);

        let lora = DenseLoraFile {
            path: None,
            rank: 1,
            alpha: 2.0,
            layers: vec![caldera_formats::DenseLoraLayer {
                layer_index: 3,
                target: DenseLoraTarget::FfnDown,
                in_features: 128,
                out_features: 128,
                rank: 1,
                alpha: 2.0,
                scale: 2.0,
                lora_a: vec![0.1; 128],
                lora_b: vec![0.2; 128],
            }],
        };
        cpu.reset_state();
        cpu.set_lora(Some(lora), 1.0);
        let trace_lora = cpu.capture_trace(&[1, 5, 12]).unwrap();
        let diff_lora: f32 = trace_abl
            .final_logits
            .iter()
            .zip(trace_lora.final_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff_lora > 1e-5);
    }

    #[test]
    fn real_mistral5_basalt_smoke_forward_and_rss_budget() {
        let Some(model_raw) = std::env::var_os("CALDERA_TEST_MISTRAL5_MODEL") else {
            return;
        };
        let model_path = Path::new(&model_raw);
        if !model_path.exists() {
            return;
        }
        let Some(abl_raw) = std::env::var_os("CALDERA_TEST_MISTRAL5_ABL") else {
            return;
        };
        let abl_path = Path::new(&abl_raw);
        if !abl_path.exists() {
            return;
        }
        let mut cpu = CpuMistral5Ref::open(model_path).unwrap();
        let abl = Abl4File::open(abl_path).unwrap();
        cpu.set_abl4(Some(abl), 1.0);

        let trace = cpu.capture_trace(&[1]).unwrap();
        assert_eq!(trace.hidden_size, 9216);
        assert_eq!(trace.vocab_size, 262_144);
        assert_eq!(trace.layers.len(), 44);

        let mut moe_count = 0usize;
        for (idx, l) in trace.layers.iter().enumerate() {
            assert_eq!(l.layer_idx, idx as u32);
            assert_eq!(l.hidden_state.len(), 9216);
            assert!(l.hidden_state.iter().all(|v| v.is_finite()));
            if let Some(ref rl) = l.router_logits {
                moe_count += 1;
                assert_eq!(rl.len(), 512);
                assert!(rl.iter().all(|v| v.is_finite()));
                let tk = l.topk_ids.as_ref().unwrap();
                assert_eq!(tk.len(), 10);
                for &id in tk {
                    assert!((id as usize) < 512);
                }
            }
        }
        assert_eq!(moe_count, 28);
        assert_eq!(trace.final_logits.len(), 262_144);
        assert!(trace.final_logits.iter().all(|v| v.is_finite()));

        let mut min_l = f32::INFINITY;
        let mut max_l = f32::NEG_INFINITY;
        let mut top_id = 0usize;
        for (i, &v) in trace.final_logits.iter().enumerate() {
            if v < min_l {
                min_l = v;
            }
            if v > max_l {
                max_l = v;
                top_id = i;
            }
        }
        assert!(max_l > min_l + 1.0);
        assert!(top_id < 262_144);

        let mut indexed: Vec<(usize, f32)> =
            trace.final_logits.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top5 = &indexed[..5];
        assert!(top5[0].1 >= top5[4].1);

        let status = fs::read_to_string("/proc/self/status").unwrap();
        let vm_hwm_kib = status
            .lines()
            .find_map(|line| {
                line.strip_prefix("VmHWM:")
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|n| n.parse::<u64>().ok())
            })
            .unwrap();
        eprintln!(
            "mistral5 smoke: top5={top5:?}, min_logit={min_l:.3}, max_logit={max_l:.3}, vm_hwm_mib={}",
            vm_hwm_kib / 1024
        );
        assert!(
            vm_hwm_kib < 3 * 1024 * 1024,
            "VmHWM {vm_hwm_kib} KiB exceeded 3 GiB"
        );
    }
}
