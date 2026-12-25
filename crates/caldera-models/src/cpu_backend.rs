use crate::backend::{
    EncodedMediaSpan, ForwardStepOutput, ModelBackend, ModelTopology, PosEncodingKind,
    StepBatchItem, compute_argmax_and_pmax,
};
use crate::{Model, ModelArch, ModelConfig, ModelError};
use caldera_cpu::{
    bf16_dot, bf16_to_f32, dequant_q4_k_row, dequant_q5_k_row, dequant_q6_k_row, dequant_q8_0_row,
    f16_dot, f16_to_f32, mxfp4_dot, q4_k_dot, q5_k_dot, q6_k_dot, q8_0_dot,
};
use caldera_formats::{GgufFile, HfModelFamily, SafetensorsModel, WeightFormat};
use caldera_hal::{DType, allowed_cpu_set};
use caldera_kv::{KvSlotKind, KvSlotSchema, RunningStateSchema};
use std::collections::HashSet;
use std::path::Path;
use std::thread;

const CPU_PREFILL_CHUNK_TOKENS: usize = 32;
const CPU_PARALLEL_MIN_OPS: usize = 16_384;
const CPU_MAX_BATCH_SLOTS: usize = 2;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub fn dequantize_row_to_f32(
    format: WeightFormat,
    row_bytes: &[u8],
    cols: usize,
    out: &mut [f32],
) -> Result<(), ModelError> {
    if out.len() < cols {
        return Err(ModelError::ShapeMismatch(format!(
            "dequantize output len {} < cols {cols}",
            out.len()
        )));
    }
    let expected = format.checked_row_bytes(cols)?;
    if row_bytes.len() < expected {
        return Err(ModelError::ShapeMismatch(format!(
            "row bytes {} < expected {expected} for {format:?} cols={cols}",
            row_bytes.len()
        )));
    }
    match format {
        WeightFormat::F32 => {
            for (i, &c) in row_bytes[..cols * 4].as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes(c);
            }
        }
        WeightFormat::F16 => {
            for (i, &c) in row_bytes[..cols * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes(c));
            }
        }
        WeightFormat::Bf16 => {
            for (i, &c) in row_bytes[..cols * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes(c));
            }
        }
        WeightFormat::Q8_0 => {
            dequant_q8_0_row(&row_bytes[..expected], &mut out[..cols])
                .map_err(|e| ModelError::ShapeMismatch(e.to_string()))?;
        }
        WeightFormat::Iq4Nl => {
            let nb = cols / 32;
            for b in 0..nb {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    dst[j] = d * (KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32);
                    dst[j + 16] = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
                }
            }
        }
        WeightFormat::Q4K => {
            dequant_q4_k_row(&row_bytes[..expected], &mut out[..cols])
                .map_err(|e| ModelError::ShapeMismatch(e.to_string()))?;
        }
        WeightFormat::Q5K => {
            dequant_q5_k_row(&row_bytes[..expected], &mut out[..cols])
                .map_err(|e| ModelError::ShapeMismatch(e.to_string()))?;
        }
        WeightFormat::Q6K => {
            dequant_q6_k_row(&row_bytes[..expected], &mut out[..cols])
                .map_err(|e| ModelError::ShapeMismatch(e.to_string()))?;
        }
        other => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported CPU dequantization weight format {other:?}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn f32_bytes_dot(row_bytes: &[u8], x: &[f32]) -> f32 {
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

#[inline]
fn iq4_nl_dot(row_bytes: &[u8], x: &[f32]) -> f32 {
    let nb = row_bytes.len() / 18;
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &row_bytes[b * 18..(b + 1) * 18];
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

#[inline]
pub fn dot_row_f32(format: WeightFormat, row_bytes: &[u8], x: &[f32]) -> f32 {
    match format {
        WeightFormat::F32 => f32_bytes_dot(row_bytes, x),
        WeightFormat::F16 => f16_dot(row_bytes, x),
        WeightFormat::Bf16 => bf16_dot(row_bytes, x),
        WeightFormat::Q8_0 => q8_0_dot(row_bytes, x),
        WeightFormat::Q4K => q4_k_dot(row_bytes, x),
        WeightFormat::Q5K => q5_k_dot(row_bytes, x),
        WeightFormat::Q6K => q6_k_dot(row_bytes, x),
        WeightFormat::MxFp4 => mxfp4_dot(row_bytes, x),
        WeightFormat::Iq4Nl => iq4_nl_dot(row_bytes, x),
        _ => 0.0,
    }
}

pub(crate) fn is_supported_cpu_weight_format(wf: WeightFormat) -> bool {
    matches!(
        wf,
        WeightFormat::F32
            | WeightFormat::F16
            | WeightFormat::Bf16
            | WeightFormat::Q8_0
            | WeightFormat::Q4K
            | WeightFormat::Q5K
            | WeightFormat::Q6K
            | WeightFormat::Iq4Nl
    )
}

pub(crate) struct CpuMatrix {
    pub(crate) format: WeightFormat,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_bytes: usize,
    pub(crate) data: Vec<u8>,
}

impl CpuMatrix {
    pub(crate) fn from_gguf(
        gguf: &GgufFile,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ModelError> {
        let meta = gguf
            .tensor_meta(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        if meta.shape != [cols, rows] {
            return Err(ModelError::ShapeMismatch(format!(
                "GGUF tensor {name} expected shape [{cols}, {rows}], got {:?}",
                meta.shape
            )));
        }
        if !is_supported_cpu_weight_format(meta.weight_format) {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported CPU weight format {:?} for {name}",
                meta.weight_format
            )));
        }
        let row_bytes = meta.weight_format.checked_row_bytes(cols)?;
        let expected = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::ShapeMismatch(format!("matrix byte overflow for {name}")))?;
        let data = gguf.read_tensor_bytes(name)?;
        if data.len() != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "GGUF tensor {name} bytes {} != expected {expected}",
                data.len()
            )));
        }
        Ok(Self {
            format: meta.weight_format,
            rows,
            cols,
            row_bytes,
            data,
        })
    }

    pub(crate) fn from_safetensors(
        st: &SafetensorsModel,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ModelError> {
        let tref = st
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        if tref.desc.shape != [rows, cols] {
            return Err(ModelError::ShapeMismatch(format!(
                "safetensors tensor {name} expected shape [{rows}, {cols}], got {:?}",
                tref.desc.shape
            )));
        }
        let format = match tref.desc.dtype {
            DType::F32 => WeightFormat::F32,
            DType::F16 => WeightFormat::F16,
            DType::Bf16 => WeightFormat::Bf16,
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported safetensors CPU weight dtype {other:?} for {name}"
                )));
            }
        };
        let row_bytes = format.checked_row_bytes(cols)?;
        let expected = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::ShapeMismatch(format!("matrix byte overflow for {name}")))?;
        let data = st.read_tensor_bytes(name)?;
        if data.len() != expected {
            return Err(ModelError::ShapeMismatch(format!(
                "safetensors tensor {name} bytes {} != expected {expected}",
                data.len()
            )));
        }
        Ok(Self {
            format,
            rows,
            cols,
            row_bytes,
            data,
        })
    }

    pub(crate) fn byte_len(&self) -> usize {
        self.data.len()
    }

    pub(crate) fn row_f32(&self, row: usize, out: &mut [f32]) {
        if row >= self.rows {
            out[..self.cols].fill(0.0);
            return;
        }
        let base = row * self.row_bytes;
        let _ = dequantize_row_to_f32(
            self.format,
            &self.data[base..base + self.row_bytes],
            self.cols,
            out,
        );
    }

    pub(crate) fn matvec(&self, x: &[f32], out: &mut [f32], max_threads: usize) {
        let rows = self.rows;
        let rb = self.row_bytes;
        let fmt = self.format;
        let data = self.data.as_slice();
        let threads = max_threads.clamp(1, rows.max(1));
        if rows * self.cols < CPU_PARALLEL_MIN_OPS || threads <= 1 {
            for (r, slot) in out.iter_mut().enumerate().take(rows) {
                let row = &data[r * rb..(r + 1) * rb];
                *slot = dot_row_f32(fmt, row, x);
            }
            return;
        }
        let chunk_rows = rows.div_ceil(threads);
        thread::scope(|s| {
            for (ti, out_chunk) in out[..rows].chunks_mut(chunk_rows).enumerate() {
                let r_start = ti * chunk_rows;
                let w_slice = &data[r_start * rb..(r_start + out_chunk.len()) * rb];
                s.spawn(move || {
                    for (r, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = dot_row_f32(fmt, &w_slice[r * rb..(r + 1) * rb], x);
                    }
                });
            }
        });
    }

    pub(crate) fn matmul_batch(
        &self,
        x_flat: &[f32],
        num_tokens: usize,
        out_flat: &mut [f32],
        max_threads: usize,
    ) {
        if num_tokens == 0 {
            return;
        }
        if num_tokens == 1 {
            self.matvec(
                &x_flat[..self.cols],
                &mut out_flat[..self.rows],
                max_threads,
            );
            return;
        }
        let rows = self.rows;
        let cols = self.cols;
        let rb = self.row_bytes;
        let fmt = self.format;
        let data = self.data.as_slice();
        let threads = max_threads.clamp(1, rows.max(1));
        if rows * cols * num_tokens < CPU_PARALLEL_MIN_OPS || threads <= 1 {
            for r in 0..rows {
                let row = &data[r * rb..(r + 1) * rb];
                for t in 0..num_tokens {
                    out_flat[t * rows + r] =
                        dot_row_f32(fmt, row, &x_flat[t * cols..(t + 1) * cols]);
                }
            }
            return;
        }
        let chunk_rows = rows.div_ceil(threads);
        let n_chunks = rows.div_ceil(chunk_rows);
        let mut partials: Vec<Vec<f32>> = (0..n_chunks)
            .map(|ci| {
                let r_start = ci * chunk_rows;
                let r_len = (rows - r_start).min(chunk_rows);
                vec![0.0f32; num_tokens * r_len]
            })
            .collect();
        thread::scope(|s| {
            for (ci, part) in partials.iter_mut().enumerate() {
                let r_start = ci * chunk_rows;
                let r_len = (rows - r_start).min(chunk_rows);
                let w_slice = &data[r_start * rb..(r_start + r_len) * rb];
                s.spawn(move || {
                    for lr in 0..r_len {
                        let row = &w_slice[lr * rb..(lr + 1) * rb];
                        for t in 0..num_tokens {
                            part[t * r_len + lr] =
                                dot_row_f32(fmt, row, &x_flat[t * cols..(t + 1) * cols]);
                        }
                    }
                });
            }
        });
        for (ci, part) in partials.iter().enumerate() {
            let r_start = ci * chunk_rows;
            let r_len = (rows - r_start).min(chunk_rows);
            for t in 0..num_tokens {
                out_flat[t * rows + r_start..t * rows + r_start + r_len]
                    .copy_from_slice(&part[t * r_len..(t + 1) * r_len]);
            }
        }
    }
}

pub(crate) fn read_gguf_vec_f32(
    gguf: &GgufFile,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, ModelError> {
    let meta = gguf
        .tensor_meta(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
    let elems: usize = meta.shape.iter().product();
    if elems != expected_len {
        return Err(ModelError::ShapeMismatch(format!(
            "GGUF vector {name} elems {elems} != expected {expected_len}"
        )));
    }
    let raw = gguf.read_tensor_bytes(name)?;
    let mut out = vec![0.0f32; expected_len];
    dequantize_row_to_f32(meta.weight_format, &raw, expected_len, &mut out)?;
    Ok(out)
}

fn read_safetensors_vec_f32(
    st: &SafetensorsModel,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, ModelError> {
    let tref = st
        .get(name)
        .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
    let elems: usize = tref.desc.shape.iter().product();
    if elems != expected_len {
        return Err(ModelError::ShapeMismatch(format!(
            "safetensors vector {name} elems {elems} != expected {expected_len}"
        )));
    }
    let format = match tref.desc.dtype {
        DType::F32 => WeightFormat::F32,
        DType::F16 => WeightFormat::F16,
        DType::Bf16 => WeightFormat::Bf16,
        other => {
            return Err(ModelError::InvalidConfig(format!(
                "unsupported vector dtype {other:?} for {name}"
            )));
        }
    };
    let raw = st.read_tensor_bytes(name)?;
    let mut out = vec![0.0f32; expected_len];
    dequantize_row_to_f32(format, &raw, expected_len, &mut out)?;
    Ok(out)
}

pub(crate) fn rmsnorm_f32(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0f32 / (sq / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] * inv) * w[i];
    }
}

pub(crate) fn rope_inplace_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f64],
    interleaved: bool,
) {
    let half = inv_freq.len();
    for h in 0..num_heads {
        let base = h * head_dim;
        if interleaved {
            for (i, &freq) in inv_freq.iter().enumerate() {
                let angle = (pos as f64) * freq;
                let c = angle.cos() as f32;
                let s = angle.sin() as f32;
                let idx0 = base + 2 * i;
                let idx1 = idx0 + 1;
                let x0 = vec[idx0];
                let x1 = vec[idx1];
                vec[idx0] = x0 * c - x1 * s;
                vec[idx1] = x0 * s + x1 * c;
            }
        } else {
            for (i, &freq) in inv_freq.iter().enumerate() {
                let angle = (pos as f64) * freq;
                let c = angle.cos() as f32;
                let s = angle.sin() as f32;
                let idx0 = base + i;
                let idx1 = base + i + half;
                let x0 = vec[idx0];
                let x1 = vec[idx1];
                vec[idx0] = x0 * c - x1 * s;
                vec[idx1] = x0 * s + x1 * c;
            }
        }
    }
}

pub(crate) fn detect_gguf_rope_interleaved(gguf: &GgufFile, arch: &str) -> bool {
    let key = format!("{arch}.rope.type");
    if let Some(s) = gguf.meta_str(&key) {
        let lower = s.to_ascii_lowercase();
        if lower.contains("neox") {
            return false;
        }
        if lower.contains("norm") {
            return true;
        }
    }
    if let Some(v) = gguf.meta_u32(&key) {
        if v == 2 {
            return false;
        }
        if v == 0 {
            return true;
        }
    }
    matches!(
        arch.to_ascii_lowercase().as_str(),
        "llama" | "mistral" | "mixtral" | "mistral3"
    )
}

pub(crate) fn gguf_dense_model_config(
    gguf: &GgufFile,
    ctx_size: usize,
) -> Result<(ModelConfig, WeightFormat, usize, bool), ModelError> {
    let arch = gguf
        .architecture()
        .ok_or_else(|| ModelError::InvalidConfig("GGUF missing general.architecture".into()))?;
    let hf = gguf.to_hf_config()?;
    if hf.num_local_experts > 0 {
        return Err(ModelError::UnsupportedArch(format!(
            "dense GQA loader does not support MoE model ({arch}, {} experts)",
            hf.num_local_experts
        )));
    }
    let q0_meta = gguf
        .tensor_meta("blk.0.attn_q.weight")
        .ok_or_else(|| ModelError::MissingTensor("blk.0.attn_q.weight".into()))?;
    let primary_wf = q0_meta.weight_format;
    if !is_supported_cpu_weight_format(primary_wf) {
        return Err(ModelError::InvalidConfig(format!(
            "unsupported GGUF weight format {primary_wf:?} for dense GQA"
        )));
    }
    let model_id = gguf
        .meta_str("general.name")
        .map(ToOwned::to_owned)
        .or_else(|| {
            gguf.path
                .as_ref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .map(ToOwned::to_owned)
        })
        .unwrap_or_else(|| format!("gguf-{arch}"));
    let max_context_len = if ctx_size > 0 {
        ctx_size
    } else {
        hf.max_position_embeddings.max(1)
    };
    let attention_bias = gguf.tensor("blk.0.attn_q.bias").is_some();
    let qk_norm = gguf.tensor("blk.0.attn_q_norm.weight").is_some()
        && gguf.tensor("blk.0.attn_k_norm.weight").is_some();
    let tie_word_embeddings = gguf.tensor("output.weight").is_none();
    let rotary_dim = gguf
        .meta(&format!("{arch}.rope.dimension_count"))
        .and_then(|v| v.as_usize())
        .filter(|&d| d > 0 && d <= hf.head_dim && d.is_multiple_of(2))
        .unwrap_or(hf.head_dim);
    let rope_interleaved = detect_gguf_rope_interleaved(gguf, arch);

    let cfg = ModelConfig {
        model_id,
        arch: ModelArch::LlamaDense,
        model_family: hf.model_family,
        vocab_size: hf.vocab_size,
        hidden_size: hf.hidden_size,
        intermediate_size: hf.intermediate_size,
        moe_intermediate_size: None,
        num_layers: hf.num_hidden_layers,
        num_q_heads: hf.num_attention_heads,
        num_kv_heads: hf.num_key_value_heads,
        head_dim: hf.head_dim,
        rms_norm_eps: hf.rms_norm_eps,
        rope_theta: hf.rope_theta,
        tie_word_embeddings,
        attention_bias,
        qk_norm,
        sliding_window: hf.sliding_window,
        tensor_prefix: "blk.".to_string(),
        num_experts: 0,
        top_k: 0,
        num_gdp_layers: 0,
        num_sparse_mqa_layers: 0,
        sparse_top_k: 0,
        max_context_len,
        weight_dtype: primary_wf.to_dtype().unwrap_or(DType::Q8_0),
        kv_dtype: DType::F32,
    };
    Ok((cfg, primary_wf, rotary_dim, rope_interleaved))
}

struct CpuGqaLayer {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_proj: CpuMatrix,
    k_proj: CpuMatrix,
    v_proj: CpuMatrix,
    o_proj: CpuMatrix,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    gate_proj: CpuMatrix,
    up_proj: CpuMatrix,
    down_proj: CpuMatrix,
}

impl CpuGqaLayer {
    fn byte_len(&self) -> usize {
        let vec_b = |v: &Vec<f32>| v.len() * 4;
        let opt_b = |o: &Option<Vec<f32>>| o.as_ref().map_or(0, vec_b);
        vec_b(&self.input_norm)
            + vec_b(&self.post_attn_norm)
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.o_proj.byte_len()
            + opt_b(&self.q_bias)
            + opt_b(&self.k_bias)
            + opt_b(&self.v_bias)
            + opt_b(&self.q_norm)
            + opt_b(&self.k_norm)
            + self.gate_proj.byte_len()
            + self.up_proj.byte_len()
            + self.down_proj.byte_len()
    }
}

struct CpuKvSlot {
    seq_len: usize,
    k_layers: Vec<Vec<f32>>,
    v_layers: Vec<Vec<f32>>,
}

impl CpuKvSlot {
    fn new(num_layers: usize) -> Self {
        Self {
            seq_len: 0,
            k_layers: (0..num_layers).map(|_| Vec::new()).collect(),
            v_layers: (0..num_layers).map(|_| Vec::new()).collect(),
        }
    }

    fn byte_len(&self) -> usize {
        let k_b: usize = self.k_layers.iter().map(|v| v.capacity() * 4).sum();
        let v_b: usize = self.v_layers.iter().map(|v| v.capacity() * 4).sum();
        k_b + v_b
    }

    fn clear(&mut self) {
        self.seq_len = 0;
        for k in &mut self.k_layers {
            k.clear();
            k.shrink_to_fit();
        }
        for v in &mut self.v_layers {
            v.clear();
            v.shrink_to_fit();
        }
    }
}

fn build_cpu_topology(config: &ModelConfig, max_batch_slots: usize) -> ModelTopology {
    let kv_slot = KvSlotSchema {
        name: "cpu_gqa_kv".to_string(),
        layer_indices: (0..config.num_layers).collect(),
        kind: KvSlotKind::SeparateKv {
            k_dtype: DType::F32,
            v_dtype: DType::F32,
            kv_heads: config.num_kv_heads.max(1),
            head_dim: config.head_dim.max(1),
            k_bits: 32,
            v_bits: 32,
        },
        page_tokens: 16,
        sliding_window: config.sliding_window,
    };
    ModelTopology {
        model_id: config.model_id.clone(),
        num_weight_layers: config.num_layers,
        num_exec_slots: config.num_layers,
        residual_streams: 1,
        max_batch_slots: max_batch_slots.max(1),
        max_context_len: config.max_context_len,
        vocab_size: config.vocab_size,
        pos_encoding: PosEncodingKind::Linear1D,
        kv_slots: vec![kv_slot],
        running_state: RunningStateSchema::default(),
        side_tables: Vec::new(),
        expert_layout: None,
    }
}

pub struct CpuDenseGqaBackend {
    config: ModelConfig,
    topology: ModelTopology,
    weight_format: WeightFormat,
    rope_interleaved: bool,
    rope_inv_freq: Vec<f64>,
    num_threads: usize,
    embed_tokens: CpuMatrix,
    final_norm: Vec<f32>,
    lm_head: Option<CpuMatrix>,
    layers: Vec<CpuGqaLayer>,
    weights_bytes: usize,
    slots: Vec<CpuKvSlot>,
}

impl CpuDenseGqaBackend {
    pub fn load_gguf(path: impl AsRef<Path>, ctx_size: usize) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf(&gguf, ctx_size)
    }

    pub fn from_gguf(gguf: &GgufFile, ctx_size: usize) -> Result<Self, ModelError> {
        let (config, weight_format, rotary_dim, rope_interleaved) =
            gguf_dense_model_config(gguf, ctx_size)?;
        let h = config.hidden_size;
        let qd = config.q_dim();
        let kvd = config.kv_dim();
        let inter = config.intermediate_size;
        let hd = config.head_dim;

        let embed_tokens = CpuMatrix::from_gguf(gguf, "token_embd.weight", config.vocab_size, h)?;
        let final_norm = read_gguf_vec_f32(gguf, "output_norm.weight", h)?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(CpuMatrix::from_gguf(
                gguf,
                "output.weight",
                config.vocab_size,
                h,
            )?)
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let lp = format!("blk.{l}");
            let q_bias = if config.attention_bias {
                Some(read_gguf_vec_f32(gguf, &format!("{lp}.attn_q.bias"), qd)?)
            } else {
                None
            };
            let k_bias = if config.attention_bias {
                Some(read_gguf_vec_f32(gguf, &format!("{lp}.attn_k.bias"), kvd)?)
            } else {
                None
            };
            let v_bias = if config.attention_bias {
                Some(read_gguf_vec_f32(gguf, &format!("{lp}.attn_v.bias"), kvd)?)
            } else {
                None
            };
            let (q_norm, k_norm) = if config.qk_norm {
                (
                    Some(read_gguf_vec_f32(
                        gguf,
                        &format!("{lp}.attn_q_norm.weight"),
                        hd,
                    )?),
                    Some(read_gguf_vec_f32(
                        gguf,
                        &format!("{lp}.attn_k_norm.weight"),
                        hd,
                    )?),
                )
            } else {
                (None, None)
            };
            layers.push(CpuGqaLayer {
                input_norm: read_gguf_vec_f32(gguf, &format!("{lp}.attn_norm.weight"), h)?,
                post_attn_norm: read_gguf_vec_f32(gguf, &format!("{lp}.ffn_norm.weight"), h)?,
                q_proj: CpuMatrix::from_gguf(gguf, &format!("{lp}.attn_q.weight"), qd, h)?,
                k_proj: CpuMatrix::from_gguf(gguf, &format!("{lp}.attn_k.weight"), kvd, h)?,
                v_proj: CpuMatrix::from_gguf(gguf, &format!("{lp}.attn_v.weight"), kvd, h)?,
                o_proj: CpuMatrix::from_gguf(gguf, &format!("{lp}.attn_output.weight"), h, qd)?,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                gate_proj: CpuMatrix::from_gguf(gguf, &format!("{lp}.ffn_gate.weight"), inter, h)?,
                up_proj: CpuMatrix::from_gguf(gguf, &format!("{lp}.ffn_up.weight"), inter, h)?,
                down_proj: CpuMatrix::from_gguf(gguf, &format!("{lp}.ffn_down.weight"), h, inter)?,
            });
        }

        Ok(Self::finish_init(
            config,
            weight_format,
            rotary_dim,
            rope_interleaved,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
        ))
    }

    pub fn load_safetensors(
        st: &SafetensorsModel,
        mut config: ModelConfig,
        ctx_size: usize,
    ) -> Result<Self, ModelError> {
        if config.num_experts > 0 {
            return Err(ModelError::UnsupportedArch(
                "CpuDenseGqaBackend does not support MoE safetensors models".into(),
            ));
        }
        if ctx_size > 0 {
            config.max_context_len = ctx_size;
        }
        config.kv_dtype = DType::F32;

        let pfx = &config.tensor_prefix;
        let h = config.hidden_size;
        let qd = config.q_dim();
        let kvd = config.kv_dim();
        let inter = config.intermediate_size;
        let hd = config.head_dim;

        let embed_tokens = CpuMatrix::from_safetensors(
            st,
            &format!("{pfx}embed_tokens.weight"),
            config.vocab_size,
            h,
        )?;
        let final_norm = read_safetensors_vec_f32(st, &format!("{pfx}norm.weight"), h)?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            let lm_name = if st.get("lm_head.weight").is_some() {
                "lm_head.weight".to_string()
            } else {
                format!("{pfx}lm_head.weight")
            };
            Some(CpuMatrix::from_safetensors(
                st,
                &lm_name,
                config.vocab_size,
                h,
            )?)
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let lp = format!("{pfx}layers.{l}");
            let (q_bias, k_bias, v_bias) = if config.attention_bias {
                (
                    Some(read_safetensors_vec_f32(
                        st,
                        &format!("{lp}.self_attn.q_proj.bias"),
                        qd,
                    )?),
                    Some(read_safetensors_vec_f32(
                        st,
                        &format!("{lp}.self_attn.k_proj.bias"),
                        kvd,
                    )?),
                    Some(read_safetensors_vec_f32(
                        st,
                        &format!("{lp}.self_attn.v_proj.bias"),
                        kvd,
                    )?),
                )
            } else {
                (None, None, None)
            };
            let (q_norm, k_norm) = if config.qk_norm {
                (
                    Some(read_safetensors_vec_f32(
                        st,
                        &format!("{lp}.self_attn.q_norm.weight"),
                        hd,
                    )?),
                    Some(read_safetensors_vec_f32(
                        st,
                        &format!("{lp}.self_attn.k_norm.weight"),
                        hd,
                    )?),
                )
            } else {
                (None, None)
            };
            layers.push(CpuGqaLayer {
                input_norm: read_safetensors_vec_f32(
                    st,
                    &format!("{lp}.input_layernorm.weight"),
                    h,
                )?,
                post_attn_norm: read_safetensors_vec_f32(
                    st,
                    &format!("{lp}.post_attention_layernorm.weight"),
                    h,
                )?,
                q_proj: CpuMatrix::from_safetensors(
                    st,
                    &format!("{lp}.self_attn.q_proj.weight"),
                    qd,
                    h,
                )?,
                k_proj: CpuMatrix::from_safetensors(
                    st,
                    &format!("{lp}.self_attn.k_proj.weight"),
                    kvd,
                    h,
                )?,
                v_proj: CpuMatrix::from_safetensors(
                    st,
                    &format!("{lp}.self_attn.v_proj.weight"),
                    kvd,
                    h,
                )?,
                o_proj: CpuMatrix::from_safetensors(
                    st,
                    &format!("{lp}.self_attn.o_proj.weight"),
                    h,
                    qd,
                )?,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                gate_proj: CpuMatrix::from_safetensors(
                    st,
                    &format!("{lp}.mlp.gate_proj.weight"),
                    inter,
                    h,
                )?,
                up_proj: CpuMatrix::from_safetensors(
                    st,
                    &format!("{lp}.mlp.up_proj.weight"),
                    inter,
                    h,
                )?,
                down_proj: CpuMatrix::from_safetensors(
                    st,
                    &format!("{lp}.mlp.down_proj.weight"),
                    h,
                    inter,
                )?,
            });
        }

        let weight_format = layers
            .first()
            .map_or(embed_tokens.format, |l| l.q_proj.format);
        let rotary_dim = config.head_dim;
        Ok(Self::finish_init(
            config,
            weight_format,
            rotary_dim,
            false,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        config: ModelConfig,
        weight_format: WeightFormat,
        rotary_dim: usize,
        rope_interleaved: bool,
        embed_tokens: CpuMatrix,
        final_norm: Vec<f32>,
        lm_head: Option<CpuMatrix>,
        layers: Vec<CpuGqaLayer>,
    ) -> Self {
        let weights_bytes = embed_tokens.byte_len()
            + final_norm.len() * 4
            + lm_head.as_ref().map_or(0, CpuMatrix::byte_len)
            + layers.iter().map(CpuGqaLayer::byte_len).sum::<usize>();
        let half = rotary_dim / 2;
        let rope_inv_freq: Vec<f64> = (0..half)
            .map(|i| {
                config
                    .rope_theta
                    .powf(-2.0 * (i as f64) / (rotary_dim as f64))
            })
            .collect();
        let num_threads = allowed_cpu_set().len().max(1);
        let topology = build_cpu_topology(&config, CPU_MAX_BATCH_SLOTS);
        let slots = (0..CPU_MAX_BATCH_SLOTS)
            .map(|_| CpuKvSlot::new(config.num_layers))
            .collect();
        Self {
            config,
            topology,
            weight_format,
            rope_interleaved,
            rope_inv_freq,
            num_threads,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            weights_bytes,
            slots,
        }
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn weight_format(&self) -> WeightFormat {
        self.weight_format
    }

    pub fn rope_interleaved(&self) -> bool {
        self.rope_interleaved
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn model_family(&self) -> HfModelFamily {
        self.config.model_family
    }

    pub fn forward_tokens_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.run_slot_tokens(slot, tokens)
    }

    fn kv_ram_bytes(&self) -> usize {
        self.slots.iter().map(CpuKvSlot::byte_len).sum()
    }

    fn validate_slot(&self, seq_slot: usize) -> Result<(), ModelError> {
        if seq_slot >= self.slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {}",
                self.slots.len()
            )));
        }
        Ok(())
    }

    fn run_slot_tokens(&mut self, seq_slot: usize, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.validate_slot(seq_slot)?;
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "CpuDenseGqaBackend requires at least 1 token".into(),
            ));
        }
        let past_len = self.slots[seq_slot].seq_len;
        let new_len = past_len
            .checked_add(tokens.len())
            .ok_or_else(|| ModelError::InvalidConfig("sequence length overflow".into()))?;
        if new_len > self.config.max_context_len {
            return Err(ModelError::InvalidConfig(format!(
                "sequence length {new_len} exceeds max_context_len {}",
                self.config.max_context_len
            )));
        }

        let h = self.config.hidden_size;
        let qd = self.config.q_dim();
        let kvd = self.config.kv_dim();
        let inter = self.config.intermediate_size;
        let hd = self.config.head_dim;
        let n_qh = self.config.num_q_heads;
        let n_kvh = self.config.num_kv_heads;
        let gqa = n_qh / n_kvh;
        let eps = self.config.rms_norm_eps as f32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let sliding = self.config.sliding_window;
        let threads = self.num_threads;

        let mut last_hidden = vec![0.0f32; h];
        let mut cur_past = past_len;
        let mut offset = 0usize;

        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(CPU_PREFILL_CHUNK_TOKENS);
            let chunk = &tokens[offset..offset + chunk_len];

            let mut hidden = vec![0.0f32; chunk_len * h];
            for (t, &tok) in chunk.iter().enumerate() {
                if (tok as usize) < self.config.vocab_size {
                    self.embed_tokens
                        .row_f32(tok as usize, &mut hidden[t * h..(t + 1) * h]);
                }
            }

            let mut norm_x = vec![0.0f32; chunk_len * h];
            let mut q = vec![0.0f32; chunk_len * qd];
            let mut k = vec![0.0f32; chunk_len * kvd];
            let mut v = vec![0.0f32; chunk_len * kvd];
            let mut attn_out = vec![0.0f32; chunk_len * qd];
            let mut attn_proj = vec![0.0f32; chunk_len * h];
            let mut gate = vec![0.0f32; chunk_len * inter];
            let mut up = vec![0.0f32; chunk_len * inter];
            let mut mlp_out = vec![0.0f32; chunk_len * h];
            let mut tmp_hd = vec![0.0f32; hd];

            for l in 0..self.config.num_layers {
                let layer = &self.layers[l];
                for t in 0..chunk_len {
                    rmsnorm_f32(
                        &hidden[t * h..(t + 1) * h],
                        &layer.input_norm,
                        eps,
                        &mut norm_x[t * h..(t + 1) * h],
                    );
                }

                layer
                    .q_proj
                    .matmul_batch(&norm_x, chunk_len, &mut q, threads);
                layer
                    .k_proj
                    .matmul_batch(&norm_x, chunk_len, &mut k, threads);
                layer
                    .v_proj
                    .matmul_batch(&norm_x, chunk_len, &mut v, threads);

                if let Some(ref b) = layer.q_bias {
                    for t in 0..chunk_len {
                        let qs = &mut q[t * qd..(t + 1) * qd];
                        for i in 0..qd {
                            qs[i] += b[i];
                        }
                    }
                }
                if let Some(ref b) = layer.k_bias {
                    for t in 0..chunk_len {
                        let ks = &mut k[t * kvd..(t + 1) * kvd];
                        for i in 0..kvd {
                            ks[i] += b[i];
                        }
                    }
                }
                if let Some(ref b) = layer.v_bias {
                    for t in 0..chunk_len {
                        let vs = &mut v[t * kvd..(t + 1) * kvd];
                        for i in 0..kvd {
                            vs[i] += b[i];
                        }
                    }
                }

                if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                    for t in 0..chunk_len {
                        let qs = &mut q[t * qd..(t + 1) * qd];
                        for head in 0..n_qh {
                            let s = head * hd;
                            rmsnorm_f32(&qs[s..s + hd], qn, eps, &mut tmp_hd);
                            qs[s..s + hd].copy_from_slice(&tmp_hd);
                        }
                        let ks = &mut k[t * kvd..(t + 1) * kvd];
                        for head in 0..n_kvh {
                            let s = head * hd;
                            rmsnorm_f32(&ks[s..s + hd], kn, eps, &mut tmp_hd);
                            ks[s..s + hd].copy_from_slice(&tmp_hd);
                        }
                    }
                }

                for t in 0..chunk_len {
                    let pos = cur_past + t;
                    rope_inplace_f32(
                        &mut q[t * qd..(t + 1) * qd],
                        n_qh,
                        hd,
                        pos,
                        &self.rope_inv_freq,
                        self.rope_interleaved,
                    );
                    rope_inplace_f32(
                        &mut k[t * kvd..(t + 1) * kvd],
                        n_kvh,
                        hd,
                        pos,
                        &self.rope_inv_freq,
                        self.rope_interleaved,
                    );
                }

                let slot_ref = &mut self.slots[seq_slot];
                slot_ref.k_layers[l].extend_from_slice(&k);
                slot_ref.v_layers[l].extend_from_slice(&v);
                let k_cache = &slot_ref.k_layers[l];
                let v_cache = &slot_ref.v_layers[l];

                for t in 0..chunk_len {
                    let kv_len = cur_past + t + 1;
                    let kv_start = sliding.map_or(0, |w| kv_len.saturating_sub(w));
                    let q_tok = &q[t * qd..(t + 1) * qd];
                    let out_tok = &mut attn_out[t * qd..(t + 1) * qd];
                    gqa_attention_token(
                        q_tok, k_cache, v_cache, kv_start, kv_len, n_qh, gqa, kvd, hd, scale,
                        out_tok,
                    );
                }

                layer
                    .o_proj
                    .matmul_batch(&attn_out, chunk_len, &mut attn_proj, threads);
                for i in 0..chunk_len * h {
                    hidden[i] += attn_proj[i];
                }

                for t in 0..chunk_len {
                    rmsnorm_f32(
                        &hidden[t * h..(t + 1) * h],
                        &layer.post_attn_norm,
                        eps,
                        &mut norm_x[t * h..(t + 1) * h],
                    );
                }

                layer
                    .gate_proj
                    .matmul_batch(&norm_x, chunk_len, &mut gate, threads);
                layer
                    .up_proj
                    .matmul_batch(&norm_x, chunk_len, &mut up, threads);
                for i in 0..chunk_len * inter {
                    let g = gate[i];
                    gate[i] = (g / (1.0f32 + (-g).exp())) * up[i];
                }
                layer
                    .down_proj
                    .matmul_batch(&gate, chunk_len, &mut mlp_out, threads);
                for i in 0..chunk_len * h {
                    hidden[i] += mlp_out[i];
                }
            }

            if offset + chunk_len == tokens.len() {
                last_hidden.copy_from_slice(&hidden[(chunk_len - 1) * h..chunk_len * h]);
            }
            cur_past += chunk_len;
            offset += chunk_len;
        }

        self.slots[seq_slot].seq_len = new_len;

        let mut normed = vec![0.0f32; h];
        rmsnorm_f32(&last_hidden, &self.final_norm, eps, &mut normed);
        let mut logits = vec![0.0f32; self.config.vocab_size];
        let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        head.matvec(&normed, &mut logits, threads);
        Ok(logits)
    }

    fn run_distinct_decode_batch(
        &mut self,
        items: &[StepBatchItem<'_>],
        want_logits: bool,
    ) -> Result<Vec<ForwardStepOutput>, ModelError> {
        let b = items.len();
        let mut positions = Vec::with_capacity(b);
        for item in items {
            self.validate_slot(item.seq_slot)?;
            let pos = self.slots[item.seq_slot].seq_len;
            let next_len = pos
                .checked_add(1)
                .ok_or_else(|| ModelError::InvalidConfig("sequence length overflow".into()))?;
            if next_len > self.config.max_context_len {
                return Err(ModelError::InvalidConfig(format!(
                    "sequence length {next_len} exceeds max_context_len {}",
                    self.config.max_context_len
                )));
            }
            positions.push(pos);
        }

        let h = self.config.hidden_size;
        let qd = self.config.q_dim();
        let kvd = self.config.kv_dim();
        let inter = self.config.intermediate_size;
        let hd = self.config.head_dim;
        let n_qh = self.config.num_q_heads;
        let n_kvh = self.config.num_kv_heads;
        let gqa = n_qh / n_kvh;
        let eps = self.config.rms_norm_eps as f32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let sliding = self.config.sliding_window;
        let threads = self.num_threads;

        let mut hidden = vec![0.0f32; b * h];
        for (bi, item) in items.iter().enumerate() {
            if (item.token as usize) < self.config.vocab_size {
                self.embed_tokens
                    .row_f32(item.token as usize, &mut hidden[bi * h..(bi + 1) * h]);
            }
        }

        let mut norm_x = vec![0.0f32; b * h];
        let mut q = vec![0.0f32; b * qd];
        let mut k = vec![0.0f32; b * kvd];
        let mut v = vec![0.0f32; b * kvd];
        let mut attn_out = vec![0.0f32; b * qd];
        let mut attn_proj = vec![0.0f32; b * h];
        let mut gate = vec![0.0f32; b * inter];
        let mut up = vec![0.0f32; b * inter];
        let mut mlp_out = vec![0.0f32; b * h];
        let mut tmp_hd = vec![0.0f32; hd];

        for l in 0..self.config.num_layers {
            let layer = &self.layers[l];
            for bi in 0..b {
                rmsnorm_f32(
                    &hidden[bi * h..(bi + 1) * h],
                    &layer.input_norm,
                    eps,
                    &mut norm_x[bi * h..(bi + 1) * h],
                );
            }

            layer.q_proj.matmul_batch(&norm_x, b, &mut q, threads);
            layer.k_proj.matmul_batch(&norm_x, b, &mut k, threads);
            layer.v_proj.matmul_batch(&norm_x, b, &mut v, threads);

            if let Some(ref bias) = layer.q_bias {
                for bi in 0..b {
                    let qs = &mut q[bi * qd..(bi + 1) * qd];
                    for i in 0..qd {
                        qs[i] += bias[i];
                    }
                }
            }
            if let Some(ref bias) = layer.k_bias {
                for bi in 0..b {
                    let ks = &mut k[bi * kvd..(bi + 1) * kvd];
                    for i in 0..kvd {
                        ks[i] += bias[i];
                    }
                }
            }
            if let Some(ref bias) = layer.v_bias {
                for bi in 0..b {
                    let vs = &mut v[bi * kvd..(bi + 1) * kvd];
                    for i in 0..kvd {
                        vs[i] += bias[i];
                    }
                }
            }

            if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                for bi in 0..b {
                    let qs = &mut q[bi * qd..(bi + 1) * qd];
                    for head in 0..n_qh {
                        let s = head * hd;
                        rmsnorm_f32(&qs[s..s + hd], qn, eps, &mut tmp_hd);
                        qs[s..s + hd].copy_from_slice(&tmp_hd);
                    }
                    let ks = &mut k[bi * kvd..(bi + 1) * kvd];
                    for head in 0..n_kvh {
                        let s = head * hd;
                        rmsnorm_f32(&ks[s..s + hd], kn, eps, &mut tmp_hd);
                        ks[s..s + hd].copy_from_slice(&tmp_hd);
                    }
                }
            }

            for (bi, item) in items.iter().enumerate() {
                let pos = positions[bi];
                rope_inplace_f32(
                    &mut q[bi * qd..(bi + 1) * qd],
                    n_qh,
                    hd,
                    pos,
                    &self.rope_inv_freq,
                    self.rope_interleaved,
                );
                rope_inplace_f32(
                    &mut k[bi * kvd..(bi + 1) * kvd],
                    n_kvh,
                    hd,
                    pos,
                    &self.rope_inv_freq,
                    self.rope_interleaved,
                );
                let slot_ref = &mut self.slots[item.seq_slot];
                slot_ref.k_layers[l].extend_from_slice(&k[bi * kvd..(bi + 1) * kvd]);
                slot_ref.v_layers[l].extend_from_slice(&v[bi * kvd..(bi + 1) * kvd]);

                let kv_len = pos + 1;
                let kv_start = sliding.map_or(0, |w| kv_len.saturating_sub(w));
                gqa_attention_token(
                    &q[bi * qd..(bi + 1) * qd],
                    &slot_ref.k_layers[l],
                    &slot_ref.v_layers[l],
                    kv_start,
                    kv_len,
                    n_qh,
                    gqa,
                    kvd,
                    hd,
                    scale,
                    &mut attn_out[bi * qd..(bi + 1) * qd],
                );
            }

            layer
                .o_proj
                .matmul_batch(&attn_out, b, &mut attn_proj, threads);
            for i in 0..b * h {
                hidden[i] += attn_proj[i];
            }

            for bi in 0..b {
                rmsnorm_f32(
                    &hidden[bi * h..(bi + 1) * h],
                    &layer.post_attn_norm,
                    eps,
                    &mut norm_x[bi * h..(bi + 1) * h],
                );
            }

            layer.gate_proj.matmul_batch(&norm_x, b, &mut gate, threads);
            layer.up_proj.matmul_batch(&norm_x, b, &mut up, threads);
            for i in 0..b * inter {
                let g = gate[i];
                gate[i] = (g / (1.0f32 + (-g).exp())) * up[i];
            }
            layer
                .down_proj
                .matmul_batch(&gate, b, &mut mlp_out, threads);
            for i in 0..b * h {
                hidden[i] += mlp_out[i];
            }
        }

        for (bi, item) in items.iter().enumerate() {
            self.slots[item.seq_slot].seq_len = positions[bi] + 1;
            rmsnorm_f32(
                &hidden[bi * h..(bi + 1) * h],
                &self.final_norm,
                eps,
                &mut norm_x[bi * h..(bi + 1) * h],
            );
        }

        let vocab = self.config.vocab_size;
        let mut logits_all = vec![0.0f32; b * vocab];
        let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        head.matmul_batch(&norm_x, b, &mut logits_all, threads);

        let mut outs = Vec::with_capacity(b);
        for (bi, item) in items.iter().enumerate() {
            let mut logits = logits_all[bi * vocab..(bi + 1) * vocab].to_vec();
            for &banned in item.banned_tokens {
                if let Some(s) = logits.get_mut(banned as usize) {
                    *s = f32::NEG_INFINITY;
                }
            }
            let (argmax_token, p_max) = compute_argmax_and_pmax(&logits, &[]);
            outs.push(ForwardStepOutput {
                logits_f32: want_logits.then_some(logits),
                argmax_token,
                p_max,
                expert_hits: 0,
                expert_misses: 0,
            });
        }
        Ok(outs)
    }
}

#[allow(clippy::too_many_arguments)]
fn gqa_attention_token(
    q_tok: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_start: usize,
    kv_len: usize,
    num_q_heads: usize,
    gqa_ratio: usize,
    kv_dim: usize,
    head_dim: usize,
    scale: f32,
    out_tok: &mut [f32],
) {
    let span = kv_len - kv_start;
    let mut scores = vec![0.0f32; span];
    for qh in 0..num_q_heads {
        let kvh = qh / gqa_ratio;
        let q_sl = &q_tok[qh * head_dim..(qh + 1) * head_dim];
        let kv_col = kvh * head_dim;
        let mut max_s = f32::NEG_INFINITY;
        for (idx, pos) in (kv_start..kv_len).enumerate() {
            let k_sl = &k_cache[pos * kv_dim + kv_col..pos * kv_dim + kv_col + head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_sl[d] * k_sl[d];
            }
            let s = dot * scale;
            if s > max_s {
                max_s = s;
            }
            scores[idx] = s;
        }
        let mut sum_p = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_p += *s;
        }
        let inv_sum = if sum_p > 0.0 { 1.0f32 / sum_p } else { 0.0 };
        let out_sl = &mut out_tok[qh * head_dim..(qh + 1) * head_dim];
        out_sl.fill(0.0);
        for (idx, pos) in (kv_start..kv_len).enumerate() {
            let w = scores[idx] * inv_sum;
            let v_sl = &v_cache[pos * kv_dim + kv_col..pos * kv_dim + kv_col + head_dim];
            for d in 0..head_dim {
                out_sl[d] += w * v_sl[d];
            }
        }
    }
}

impl Model for CpuDenseGqaBackend {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn estimated_cold_weights_bytes(&self) -> u64 {
        self.weights_bytes as u64
    }

    fn estimated_kv_bytes_per_token(&self) -> usize {
        self.config.num_layers * 2 * self.config.kv_dim() * 4
    }
}

impl ModelBackend for CpuDenseGqaBackend {
    fn topology(&self) -> &ModelTopology {
        &self.topology
    }

    fn seq_len(&self, seq_slot: usize) -> usize {
        self.slots.get(seq_slot).map_or(0, |s| s.seq_len)
    }

    fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        self.validate_slot(seq_slot)?;
        self.slots[seq_slot].clear();
        Ok(())
    }

    fn rewind_seq(&mut self, seq_slot: usize, target_len: usize) -> Result<bool, ModelError> {
        self.validate_slot(seq_slot)?;
        let cur_len = self.slots[seq_slot].seq_len;
        if target_len > cur_len {
            return Ok(false);
        }
        if target_len == cur_len {
            return Ok(true);
        }
        let kvd = self.config.kv_dim();
        let target_elems = target_len * kvd;
        let slot = &mut self.slots[seq_slot];
        for l in 0..self.config.num_layers {
            slot.k_layers[l].truncate(target_elems);
            slot.v_layers[l].truncate(target_elems);
        }
        slot.seq_len = target_len;
        Ok(true)
    }

    fn clone_seq_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<bool, ModelError> {
        self.validate_slot(src_slot)?;
        self.validate_slot(dst_slot)?;
        if src_slot == dst_slot {
            return self.rewind_seq(src_slot, prefix_len);
        }
        if prefix_len > self.slots[src_slot].seq_len {
            return Ok(false);
        }
        let kvd = self.config.kv_dim();
        let copy_elems = prefix_len * kvd;
        let mut cloned_k = Vec::with_capacity(self.config.num_layers);
        let mut cloned_v = Vec::with_capacity(self.config.num_layers);
        for l in 0..self.config.num_layers {
            cloned_k.push(self.slots[src_slot].k_layers[l][..copy_elems].to_vec());
            cloned_v.push(self.slots[src_slot].v_layers[l][..copy_elems].to_vec());
        }
        self.slots[dst_slot].k_layers = cloned_k;
        self.slots[dst_slot].v_layers = cloned_v;
        self.slots[dst_slot].seq_len = prefix_len;
        Ok(true)
    }

    fn prefill_chunk(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        media: &[EncodedMediaSpan],
    ) -> Result<ForwardStepOutput, ModelError> {
        if !media.is_empty() {
            return Err(ModelError::UnsupportedArch(
                "CpuDenseGqaBackend does not support multimodal vision spans".into(),
            ));
        }
        let logits = self.run_slot_tokens(seq_slot, tokens)?;
        let (argmax_token, p_max) = compute_argmax_and_pmax(&logits, &[]);
        Ok(ForwardStepOutput {
            logits_f32: Some(logits),
            argmax_token,
            p_max,
            expert_hits: 0,
            expert_misses: 0,
        })
    }

    fn decode_one(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        let logits = self.run_slot_tokens(seq_slot, std::slice::from_ref(&token))?;
        let (argmax_token, p_max) = compute_argmax_and_pmax(&logits, &[]);
        Ok(ForwardStepOutput {
            logits_f32: want_logits.then_some(logits),
            argmax_token,
            p_max,
            expert_hits: 0,
            expert_misses: 0,
        })
    }

    fn decode_batch(
        &mut self,
        items: &[StepBatchItem<'_>],
        want_logits: bool,
    ) -> Result<Vec<ForwardStepOutput>, ModelError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut seen = HashSet::with_capacity(items.len());
        let all_distinct = items.iter().all(|it| seen.insert(it.seq_slot));
        if items.len() > 1 && all_distinct {
            return self.run_distinct_decode_batch(items, want_logits);
        }
        let mut outs = Vec::with_capacity(items.len());
        for item in items {
            let need_logits = want_logits || !item.banned_tokens.is_empty();
            let mut step = self.decode_one(item.seq_slot, item.token, need_logits)?;
            if !item.banned_tokens.is_empty()
                && let Some(ref mut logits) = step.logits_f32
            {
                for &b in item.banned_tokens {
                    if let Some(slot) = logits.get_mut(b as usize) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
                let (argmax, p_max) = compute_argmax_and_pmax(logits, &[]);
                step.argmax_token = argmax;
                step.p_max = p_max;
                if !want_logits {
                    step.logits_f32 = None;
                }
            }
            outs.push(step);
        }
        Ok(outs)
    }

    fn bind_current_thread(&self) -> Result<(), ModelError> {
        Ok(())
    }

    fn sync_streams(&self) -> Result<(), ModelError> {
        Ok(())
    }

    fn vram_used_bytes(&self) -> usize {
        0
    }

    fn host_ram_used_bytes(&self) -> usize {
        self.weights_bytes + self.kv_ram_bytes()
    }
}
