use crate::backend::{
    EncodedMediaSpan, ForwardStepOutput, ModelBackend, ModelTopology, PosEncodingKind,
    StepBatchItem, compute_argmax_and_pmax,
};
use crate::{Model, ModelArch, ModelConfig, ModelError};
use caldera_cpu::{
    CpuComputePool, CpuGemmScratch, CpuWeightFormat, VarlenQuerySpec, bf16_to_f32,
    cpu_add_inplace_f32, cpu_add_rmsnorm_batch_f32, cpu_gemm_batch_f32_with_scratch,
    cpu_gqa_attention_queries_f32, cpu_qknorm_rope_heads_f32, cpu_qknorm_rope_qkv_f32,
    cpu_rmsnorm_batch_f32, cpu_swiglu_gate_up_f32, cpu_swiglu_separate_f32, dequant_q4_k_row,
    dequant_q5_k_row, dequant_q6_k_row, dequant_q8_0_row, f16_to_f32, precompute_rope_cos_sin_f32,
    rmsnorm_row_f32_simd,
};
use caldera_formats::{GgufFile, HfModelFamily, SafetensorsModel, WeightFormat};
use caldera_hal::DType;
use caldera_kv::{KvSlotKind, KvSlotSchema, RunningStateSchema};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

const CPU_PREFILL_CHUNK_TOKENS: usize = 256;
const CPU_MAX_BATCH_SLOTS: usize = 2;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
pub(crate) fn cpu_weight_format(wf: WeightFormat) -> Option<CpuWeightFormat> {
    match wf {
        WeightFormat::F32 => Some(CpuWeightFormat::F32),
        WeightFormat::F16 => Some(CpuWeightFormat::F16),
        WeightFormat::Bf16 => Some(CpuWeightFormat::Bf16),
        WeightFormat::Q8_0 => Some(CpuWeightFormat::Q8_0),
        WeightFormat::Q4K => Some(CpuWeightFormat::Q4K),
        WeightFormat::Q5K => Some(CpuWeightFormat::Q5K),
        WeightFormat::Q6K => Some(CpuWeightFormat::Q6K),
        WeightFormat::MxFp4 => Some(CpuWeightFormat::MxFp4),
        WeightFormat::Iq4Nl => Some(CpuWeightFormat::Iq4Nl),
        _ => None,
    }
}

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
pub fn dot_row_f32(format: WeightFormat, row_bytes: &[u8], x: &[f32]) -> f32 {
    cpu_weight_format(format).map_or(0.0, |cf| cf.dot_row_f32(row_bytes, x))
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
    pub(crate) cpu_format: CpuWeightFormat,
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
        let cpu_format = cpu_weight_format(meta.weight_format).ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "unsupported CPU weight format {:?} for {name}",
                meta.weight_format
            ))
        })?;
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
            cpu_format,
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
        let (format, cpu_format) = match tref.desc.dtype {
            DType::F32 => (WeightFormat::F32, CpuWeightFormat::F32),
            DType::F16 => (WeightFormat::F16, CpuWeightFormat::F16),
            DType::Bf16 => (WeightFormat::Bf16, CpuWeightFormat::Bf16),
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
            cpu_format,
            rows,
            cols,
            row_bytes,
            data,
        })
    }

    pub(crate) fn try_concat_rows(parts: &[&Self]) -> Option<Self> {
        let first = *parts.first()?;
        for &p in &parts[1..] {
            if p.format != first.format || p.cols != first.cols || p.row_bytes != first.row_bytes {
                return None;
            }
        }
        let total_rows: usize = parts.iter().map(|p| p.rows).sum();
        let total_bytes: usize = parts.iter().map(|p| p.data.len()).sum();
        let mut data = Vec::with_capacity(total_bytes);
        for &p in parts {
            data.extend_from_slice(&p.data);
        }
        Some(Self {
            format: first.format,
            cpu_format: first.cpu_format,
            rows: total_rows,
            cols: first.cols,
            row_bytes: first.row_bytes,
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

    pub(crate) fn matmul_batch_pool(
        &self,
        pool: &CpuComputePool,
        x_flat: &[f32],
        num_tokens: usize,
        out_flat: &mut [f32],
        bias: Option<&[f32]>,
        scratch: Option<&mut CpuGemmScratch>,
    ) {
        cpu_gemm_batch_f32_with_scratch(
            pool,
            self.cpu_format,
            &self.data,
            self.rows,
            self.cols,
            x_flat,
            num_tokens,
            out_flat,
            bias,
            scratch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_subrows_batch_pool(
        &self,
        pool: &CpuComputePool,
        row_offset: usize,
        sub_rows: usize,
        x_flat: &[f32],
        num_tokens: usize,
        out_flat: &mut [f32],
        bias: Option<&[f32]>,
        scratch: Option<&mut CpuGemmScratch>,
    ) {
        let byte_start = row_offset * self.row_bytes;
        let byte_end = (row_offset + sub_rows) * self.row_bytes;
        cpu_gemm_batch_f32_with_scratch(
            pool,
            self.cpu_format,
            &self.data[byte_start..byte_end],
            sub_rows,
            self.cols,
            x_flat,
            num_tokens,
            out_flat,
            bias,
            scratch,
        );
    }

    #[allow(dead_code)]
    pub(crate) fn matvec(&self, x: &[f32], out: &mut [f32], _max_threads: usize) {
        self.matmul_batch_pool(
            CpuComputePool::global(),
            &x[..self.cols],
            1,
            &mut out[..self.rows],
            None,
            None,
        );
    }

    #[allow(dead_code)]
    pub(crate) fn matmul_batch(
        &self,
        x_flat: &[f32],
        num_tokens: usize,
        out_flat: &mut [f32],
        _max_threads: usize,
    ) {
        self.matmul_batch_pool(
            CpuComputePool::global(),
            x_flat,
            num_tokens,
            out_flat,
            None,
            None,
        );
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

#[inline]
pub(crate) fn rmsnorm_f32(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    rmsnorm_row_f32_simd(x, w, eps, out);
}

#[allow(dead_code)]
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
                let (s64, c64) = ((pos as f64) * freq).sin_cos();
                let c = c64 as f32;
                let s = s64 as f32;
                let idx0 = base + 2 * i;
                let idx1 = idx0 + 1;
                let x0 = vec[idx0];
                let x1 = vec[idx1];
                vec[idx0] = x0 * c - x1 * s;
                vec[idx1] = x0 * s + x1 * c;
            }
        } else {
            for (i, &freq) in inv_freq.iter().enumerate() {
                let (s64, c64) = ((pos as f64) * freq).sin_cos();
                let c = c64 as f32;
                let s = s64 as f32;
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

enum GqaQkvWeights {
    Fused {
        qkv: CpuMatrix,
        bias: Option<Vec<f32>>,
    },
    Separate {
        q: CpuMatrix,
        k: CpuMatrix,
        v: CpuMatrix,
        q_bias: Option<Vec<f32>>,
        k_bias: Option<Vec<f32>>,
        v_bias: Option<Vec<f32>>,
    },
}

impl GqaQkvWeights {
    fn from_parts(
        q: CpuMatrix,
        k: CpuMatrix,
        v: CpuMatrix,
        q_bias: Option<Vec<f32>>,
        k_bias: Option<Vec<f32>>,
        v_bias: Option<Vec<f32>>,
    ) -> Self {
        let can_fuse_bias = matches!(
            (&q_bias, &k_bias, &v_bias),
            (None, None, None) | (Some(_), Some(_), Some(_))
        );
        if can_fuse_bias && let Some(qkv) = CpuMatrix::try_concat_rows(&[&q, &k, &v]) {
            let bias = match (q_bias, k_bias, v_bias) {
                (Some(mut qb), Some(kb), Some(vb)) => {
                    qb.extend_from_slice(&kb);
                    qb.extend_from_slice(&vb);
                    Some(qb)
                }
                _ => None,
            };
            Self::Fused { qkv, bias }
        } else {
            Self::Separate {
                q,
                k,
                v,
                q_bias,
                k_bias,
                v_bias,
            }
        }
    }

    fn byte_len(&self) -> usize {
        let opt_b = |o: &Option<Vec<f32>>| o.as_ref().map_or(0, |v| v.len() * 4);
        match self {
            Self::Fused { qkv, bias } => qkv.byte_len() + opt_b(bias),
            Self::Separate {
                q,
                k,
                v,
                q_bias,
                k_bias,
                v_bias,
            } => {
                q.byte_len()
                    + k.byte_len()
                    + v.byte_len()
                    + opt_b(q_bias)
                    + opt_b(k_bias)
                    + opt_b(v_bias)
            }
        }
    }

    fn primary_format(&self) -> WeightFormat {
        match self {
            Self::Fused { qkv, .. } => qkv.format,
            Self::Separate { q, .. } => q.format,
        }
    }
}

enum GqaMlpUpWeights {
    Fused(CpuMatrix),
    Separate { gate: CpuMatrix, up: CpuMatrix },
}

impl GqaMlpUpWeights {
    fn from_parts(gate: CpuMatrix, up: CpuMatrix) -> Self {
        if let Some(gu) = CpuMatrix::try_concat_rows(&[&gate, &up]) {
            Self::Fused(gu)
        } else {
            Self::Separate { gate, up }
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::Fused(gu) => gu.byte_len(),
            Self::Separate { gate, up } => gate.byte_len() + up.byte_len(),
        }
    }
}

struct CpuGqaLayer {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    qkv: GqaQkvWeights,
    o_proj: CpuMatrix,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    mlp_up: GqaMlpUpWeights,
    down_proj: CpuMatrix,
}

impl CpuGqaLayer {
    fn byte_len(&self) -> usize {
        let vec_b = |v: &Vec<f32>| v.len() * 4;
        let opt_b = |o: &Option<Vec<f32>>| o.as_ref().map_or(0, vec_b);
        vec_b(&self.input_norm)
            + vec_b(&self.post_attn_norm)
            + self.qkv.byte_len()
            + self.o_proj.byte_len()
            + opt_b(&self.q_norm)
            + opt_b(&self.k_norm)
            + self.mlp_up.byte_len()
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

#[derive(Default)]
struct CpuDenseScratch {
    hidden: Vec<f32>,
    norm_x: Vec<f32>,
    proj_out: Vec<f32>,
    work_a: Vec<f32>,
    work_b: Vec<f32>,
    q_sep: Vec<f32>,
    k_sep: Vec<f32>,
    v_sep: Vec<f32>,
    cos_table: Vec<f32>,
    sin_table: Vec<f32>,
    positions: Vec<usize>,
    queries: Vec<VarlenQuerySpec>,
    gemm: CpuGemmScratch,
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
    pool: Arc<CpuComputePool>,
    embed_tokens: CpuMatrix,
    final_norm: Vec<f32>,
    lm_head: Option<CpuMatrix>,
    layers: Vec<CpuGqaLayer>,
    weights_bytes: usize,
    slots: Vec<CpuKvSlot>,
    scratch: CpuDenseScratch,
}

impl CpuDenseGqaBackend {
    pub fn load_gguf(path: impl AsRef<Path>, ctx_size: usize) -> Result<Self, ModelError> {
        Self::load_gguf_with_max_slots(path, ctx_size, CPU_MAX_BATCH_SLOTS)
    }

    pub fn load_gguf_with_max_slots(
        path: impl AsRef<Path>,
        ctx_size: usize,
        max_batch_slots: usize,
    ) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf_with_max_slots(&gguf, ctx_size, max_batch_slots)
    }

    pub fn from_gguf(gguf: &GgufFile, ctx_size: usize) -> Result<Self, ModelError> {
        Self::from_gguf_with_max_slots(gguf, ctx_size, CPU_MAX_BATCH_SLOTS)
    }

    pub fn from_gguf_with_max_slots(
        gguf: &GgufFile,
        ctx_size: usize,
        max_batch_slots: usize,
    ) -> Result<Self, ModelError> {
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
            let q_proj = CpuMatrix::from_gguf(gguf, &format!("{lp}.attn_q.weight"), qd, h)?;
            let k_proj = CpuMatrix::from_gguf(gguf, &format!("{lp}.attn_k.weight"), kvd, h)?;
            let v_proj = CpuMatrix::from_gguf(gguf, &format!("{lp}.attn_v.weight"), kvd, h)?;
            let gate_proj = CpuMatrix::from_gguf(gguf, &format!("{lp}.ffn_gate.weight"), inter, h)?;
            let up_proj = CpuMatrix::from_gguf(gguf, &format!("{lp}.ffn_up.weight"), inter, h)?;
            layers.push(CpuGqaLayer {
                input_norm: read_gguf_vec_f32(gguf, &format!("{lp}.attn_norm.weight"), h)?,
                post_attn_norm: read_gguf_vec_f32(gguf, &format!("{lp}.ffn_norm.weight"), h)?,
                qkv: GqaQkvWeights::from_parts(q_proj, k_proj, v_proj, q_bias, k_bias, v_bias),
                o_proj: CpuMatrix::from_gguf(gguf, &format!("{lp}.attn_output.weight"), h, qd)?,
                q_norm,
                k_norm,
                mlp_up: GqaMlpUpWeights::from_parts(gate_proj, up_proj),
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
            max_batch_slots,
        ))
    }

    pub fn load_safetensors(
        st: &SafetensorsModel,
        config: ModelConfig,
        ctx_size: usize,
    ) -> Result<Self, ModelError> {
        Self::load_safetensors_with_max_slots(st, config, ctx_size, CPU_MAX_BATCH_SLOTS)
    }

    pub fn load_safetensors_with_max_slots(
        st: &SafetensorsModel,
        mut config: ModelConfig,
        ctx_size: usize,
        max_batch_slots: usize,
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
            let q_proj =
                CpuMatrix::from_safetensors(st, &format!("{lp}.self_attn.q_proj.weight"), qd, h)?;
            let k_proj =
                CpuMatrix::from_safetensors(st, &format!("{lp}.self_attn.k_proj.weight"), kvd, h)?;
            let v_proj =
                CpuMatrix::from_safetensors(st, &format!("{lp}.self_attn.v_proj.weight"), kvd, h)?;
            let gate_proj =
                CpuMatrix::from_safetensors(st, &format!("{lp}.mlp.gate_proj.weight"), inter, h)?;
            let up_proj =
                CpuMatrix::from_safetensors(st, &format!("{lp}.mlp.up_proj.weight"), inter, h)?;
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
                qkv: GqaQkvWeights::from_parts(q_proj, k_proj, v_proj, q_bias, k_bias, v_bias),
                o_proj: CpuMatrix::from_safetensors(
                    st,
                    &format!("{lp}.self_attn.o_proj.weight"),
                    h,
                    qd,
                )?,
                q_norm,
                k_norm,
                mlp_up: GqaMlpUpWeights::from_parts(gate_proj, up_proj),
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
            .map_or(embed_tokens.format, |l| l.qkv.primary_format());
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
            max_batch_slots,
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
        max_batch_slots: usize,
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
        let pool = CpuComputePool::for_allowed_cpus();
        let slots_n = max_batch_slots.max(1);
        let topology = build_cpu_topology(&config, slots_n);
        let slots = (0..slots_n)
            .map(|_| CpuKvSlot::new(config.num_layers))
            .collect();
        Self {
            config,
            topology,
            weight_format,
            rope_interleaved,
            rope_inv_freq,
            pool,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            weights_bytes,
            slots,
            scratch: CpuDenseScratch::default(),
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
        self.pool.num_threads()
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
        let qkv_d = qd + 2 * kvd;
        let inter = self.config.intermediate_size;
        let hd = self.config.head_dim;
        let n_qh = self.config.num_q_heads;
        let n_kvh = self.config.num_kv_heads;
        let eps = self.config.rms_norm_eps as f32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let sliding = self.config.sliding_window;
        let rotary_half = self.rope_inv_freq.len();
        let pool = Arc::clone(&self.pool);

        precompute_rope_cos_sin_f32(
            &self.rope_inv_freq,
            new_len.saturating_sub(1),
            &mut self.scratch.cos_table,
            &mut self.scratch.sin_table,
        );

        let mut last_hidden = vec![0.0f32; h];
        let mut cur_past = past_len;
        let mut offset = 0usize;

        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(CPU_PREFILL_CHUNK_TOKENS);
            let chunk = &tokens[offset..offset + chunk_len];

            self.scratch.hidden.resize(chunk_len * h, 0.0);
            self.scratch.hidden[..chunk_len * h].fill(0.0);
            for (t, &tok) in chunk.iter().enumerate() {
                if (tok as usize) < self.config.vocab_size {
                    self.embed_tokens
                        .row_f32(tok as usize, &mut self.scratch.hidden[t * h..(t + 1) * h]);
                }
            }

            self.scratch.norm_x.resize(chunk_len * h, 0.0);
            self.scratch.proj_out.resize(chunk_len * h, 0.0);
            self.scratch
                .work_a
                .resize(chunk_len * qkv_d.max(2 * inter), 0.0);
            self.scratch.work_b.resize(chunk_len * qd.max(inter), 0.0);
            self.scratch.positions.clear();
            self.scratch.queries.clear();
            for t in 0..chunk_len {
                let pos = cur_past + t;
                let kv_len = pos + 1;
                let kv_start = sliding.map_or(0, |w| kv_len.saturating_sub(w));
                self.scratch.positions.push(pos);
                self.scratch.queries.push(VarlenQuerySpec {
                    q_row_idx: t,
                    prefix_end: 0,
                    seg_start: kv_start,
                    seg_end: kv_len,
                });
            }

            let num_layers = self.config.num_layers;
            if num_layers > 0 {
                cpu_rmsnorm_batch_f32(
                    &pool,
                    &self.scratch.hidden[..chunk_len * h],
                    &self.layers[0].input_norm,
                    h,
                    chunk_len,
                    eps,
                    &mut self.scratch.norm_x[..chunk_len * h],
                );
            }

            for l in 0..num_layers {
                let layer = &self.layers[l];
                let qn = layer.q_norm.as_deref();
                let kn = layer.k_norm.as_deref();

                match &layer.qkv {
                    GqaQkvWeights::Fused { qkv, bias } => {
                        let qkv_buf = &mut self.scratch.work_a[..chunk_len * qkv_d];
                        qkv.matmul_batch_pool(
                            &pool,
                            &self.scratch.norm_x[..chunk_len * h],
                            chunk_len,
                            qkv_buf,
                            bias.as_deref(),
                            Some(&mut self.scratch.gemm),
                        );
                        cpu_qknorm_rope_qkv_f32(
                            &pool,
                            qkv_buf,
                            qkv_d,
                            chunk_len,
                            n_qh,
                            n_kvh,
                            hd,
                            qn,
                            kn,
                            eps,
                            &self.scratch.positions,
                            &self.scratch.cos_table,
                            &self.scratch.sin_table,
                            rotary_half,
                            self.rope_interleaved,
                        );
                        let slot_ref = &mut self.slots[seq_slot];
                        slot_ref.k_layers[l].reserve(chunk_len * kvd);
                        slot_ref.v_layers[l].reserve(chunk_len * kvd);
                        for t in 0..chunk_len {
                            let row = &qkv_buf[t * qkv_d..(t + 1) * qkv_d];
                            slot_ref.k_layers[l].extend_from_slice(&row[qd..qd + kvd]);
                            slot_ref.v_layers[l].extend_from_slice(&row[qd + kvd..qkv_d]);
                        }
                        cpu_gqa_attention_queries_f32(
                            &pool,
                            qkv_buf,
                            0,
                            qkv_d,
                            &slot_ref.k_layers[l],
                            0,
                            kvd,
                            &slot_ref.v_layers[l],
                            0,
                            kvd,
                            &self.scratch.queries,
                            n_qh,
                            n_kvh,
                            hd,
                            scale,
                            &mut self.scratch.work_b[..chunk_len * qd],
                        );
                    }
                    GqaQkvWeights::Separate {
                        q,
                        k,
                        v,
                        q_bias,
                        k_bias,
                        v_bias,
                    } => {
                        self.scratch.q_sep.resize(chunk_len * qd, 0.0);
                        self.scratch.k_sep.resize(chunk_len * kvd, 0.0);
                        self.scratch.v_sep.resize(chunk_len * kvd, 0.0);
                        q.matmul_batch_pool(
                            &pool,
                            &self.scratch.norm_x[..chunk_len * h],
                            chunk_len,
                            &mut self.scratch.q_sep[..chunk_len * qd],
                            q_bias.as_deref(),
                            Some(&mut self.scratch.gemm),
                        );
                        k.matmul_batch_pool(
                            &pool,
                            &self.scratch.norm_x[..chunk_len * h],
                            chunk_len,
                            &mut self.scratch.k_sep[..chunk_len * kvd],
                            k_bias.as_deref(),
                            Some(&mut self.scratch.gemm),
                        );
                        v.matmul_batch_pool(
                            &pool,
                            &self.scratch.norm_x[..chunk_len * h],
                            chunk_len,
                            &mut self.scratch.v_sep[..chunk_len * kvd],
                            v_bias.as_deref(),
                            Some(&mut self.scratch.gemm),
                        );
                        cpu_qknorm_rope_heads_f32(
                            &pool,
                            &mut self.scratch.q_sep[..chunk_len * qd],
                            qd,
                            0,
                            chunk_len,
                            n_qh,
                            hd,
                            qn,
                            eps,
                            &self.scratch.positions,
                            &self.scratch.cos_table,
                            &self.scratch.sin_table,
                            rotary_half,
                            self.rope_interleaved,
                        );
                        cpu_qknorm_rope_heads_f32(
                            &pool,
                            &mut self.scratch.k_sep[..chunk_len * kvd],
                            kvd,
                            0,
                            chunk_len,
                            n_kvh,
                            hd,
                            kn,
                            eps,
                            &self.scratch.positions,
                            &self.scratch.cos_table,
                            &self.scratch.sin_table,
                            rotary_half,
                            self.rope_interleaved,
                        );
                        let slot_ref = &mut self.slots[seq_slot];
                        slot_ref.k_layers[l]
                            .extend_from_slice(&self.scratch.k_sep[..chunk_len * kvd]);
                        slot_ref.v_layers[l]
                            .extend_from_slice(&self.scratch.v_sep[..chunk_len * kvd]);
                        cpu_gqa_attention_queries_f32(
                            &pool,
                            &self.scratch.q_sep[..chunk_len * qd],
                            0,
                            qd,
                            &slot_ref.k_layers[l],
                            0,
                            kvd,
                            &slot_ref.v_layers[l],
                            0,
                            kvd,
                            &self.scratch.queries,
                            n_qh,
                            n_kvh,
                            hd,
                            scale,
                            &mut self.scratch.work_b[..chunk_len * qd],
                        );
                    }
                }

                layer.o_proj.matmul_batch_pool(
                    &pool,
                    &self.scratch.work_b[..chunk_len * qd],
                    chunk_len,
                    &mut self.scratch.proj_out[..chunk_len * h],
                    None,
                    Some(&mut self.scratch.gemm),
                );
                cpu_add_rmsnorm_batch_f32(
                    &pool,
                    &mut self.scratch.hidden[..chunk_len * h],
                    &self.scratch.proj_out[..chunk_len * h],
                    &layer.post_attn_norm,
                    h,
                    chunk_len,
                    eps,
                    &mut self.scratch.norm_x[..chunk_len * h],
                );

                match &layer.mlp_up {
                    GqaMlpUpWeights::Fused(gu) => {
                        let gu_buf = &mut self.scratch.work_a[..chunk_len * 2 * inter];
                        gu.matmul_batch_pool(
                            &pool,
                            &self.scratch.norm_x[..chunk_len * h],
                            chunk_len,
                            gu_buf,
                            None,
                            Some(&mut self.scratch.gemm),
                        );
                        cpu_swiglu_gate_up_f32(
                            &pool,
                            gu_buf,
                            inter,
                            chunk_len,
                            &mut self.scratch.work_b[..chunk_len * inter],
                        );
                    }
                    GqaMlpUpWeights::Separate { gate, up } => {
                        let (gate_buf, up_buf) = self.scratch.work_a[..chunk_len * 2 * inter]
                            .split_at_mut(chunk_len * inter);
                        gate.matmul_batch_pool(
                            &pool,
                            &self.scratch.norm_x[..chunk_len * h],
                            chunk_len,
                            gate_buf,
                            None,
                            Some(&mut self.scratch.gemm),
                        );
                        up.matmul_batch_pool(
                            &pool,
                            &self.scratch.norm_x[..chunk_len * h],
                            chunk_len,
                            up_buf,
                            None,
                            Some(&mut self.scratch.gemm),
                        );
                        cpu_swiglu_separate_f32(
                            &pool,
                            gate_buf,
                            up_buf,
                            &mut self.scratch.work_b[..chunk_len * inter],
                        );
                    }
                }

                layer.down_proj.matmul_batch_pool(
                    &pool,
                    &self.scratch.work_b[..chunk_len * inter],
                    chunk_len,
                    &mut self.scratch.proj_out[..chunk_len * h],
                    None,
                    Some(&mut self.scratch.gemm),
                );
                if l + 1 < num_layers {
                    cpu_add_rmsnorm_batch_f32(
                        &pool,
                        &mut self.scratch.hidden[..chunk_len * h],
                        &self.scratch.proj_out[..chunk_len * h],
                        &self.layers[l + 1].input_norm,
                        h,
                        chunk_len,
                        eps,
                        &mut self.scratch.norm_x[..chunk_len * h],
                    );
                } else {
                    cpu_add_inplace_f32(
                        &pool,
                        &mut self.scratch.hidden[..chunk_len * h],
                        &self.scratch.proj_out[..chunk_len * h],
                    );
                }
            }

            if offset + chunk_len == tokens.len() {
                last_hidden
                    .copy_from_slice(&self.scratch.hidden[(chunk_len - 1) * h..chunk_len * h]);
            }
            cur_past += chunk_len;
            offset += chunk_len;
        }

        self.slots[seq_slot].seq_len = new_len;

        let mut normed = vec![0.0f32; h];
        rmsnorm_f32(&last_hidden, &self.final_norm, eps, &mut normed);
        let mut logits = vec![0.0f32; self.config.vocab_size];
        let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        head.matmul_batch_pool(
            &pool,
            &normed,
            1,
            &mut logits,
            None,
            Some(&mut self.scratch.gemm),
        );
        Ok(logits)
    }

    fn run_distinct_decode_batch(
        &mut self,
        items: &[StepBatchItem<'_>],
        want_logits: bool,
    ) -> Result<Vec<ForwardStepOutput>, ModelError> {
        let b = items.len();
        let mut max_pos = 0usize;
        self.scratch.positions.clear();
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
            max_pos = max_pos.max(pos);
            self.scratch.positions.push(pos);
        }

        let h = self.config.hidden_size;
        let qd = self.config.q_dim();
        let kvd = self.config.kv_dim();
        let qkv_d = qd + 2 * kvd;
        let inter = self.config.intermediate_size;
        let hd = self.config.head_dim;
        let n_qh = self.config.num_q_heads;
        let n_kvh = self.config.num_kv_heads;
        let eps = self.config.rms_norm_eps as f32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let sliding = self.config.sliding_window;
        let rotary_half = self.rope_inv_freq.len();
        let pool = Arc::clone(&self.pool);

        precompute_rope_cos_sin_f32(
            &self.rope_inv_freq,
            max_pos,
            &mut self.scratch.cos_table,
            &mut self.scratch.sin_table,
        );

        self.scratch.hidden.resize(b * h, 0.0);
        self.scratch.hidden[..b * h].fill(0.0);
        for (bi, item) in items.iter().enumerate() {
            if (item.token as usize) < self.config.vocab_size {
                self.embed_tokens.row_f32(
                    item.token as usize,
                    &mut self.scratch.hidden[bi * h..(bi + 1) * h],
                );
            }
        }

        self.scratch.norm_x.resize(b * h, 0.0);
        self.scratch.proj_out.resize(b * h, 0.0);
        self.scratch.work_a.resize(b * qkv_d.max(2 * inter), 0.0);
        self.scratch.work_b.resize(b * qd.max(inter), 0.0);

        let num_layers = self.config.num_layers;
        if num_layers > 0 {
            cpu_rmsnorm_batch_f32(
                &pool,
                &self.scratch.hidden[..b * h],
                &self.layers[0].input_norm,
                h,
                b,
                eps,
                &mut self.scratch.norm_x[..b * h],
            );
        }

        for l in 0..num_layers {
            let layer = &self.layers[l];
            let qn = layer.q_norm.as_deref();
            let kn = layer.k_norm.as_deref();

            match &layer.qkv {
                GqaQkvWeights::Fused { qkv, bias } => {
                    let qkv_buf = &mut self.scratch.work_a[..b * qkv_d];
                    qkv.matmul_batch_pool(
                        &pool,
                        &self.scratch.norm_x[..b * h],
                        b,
                        qkv_buf,
                        bias.as_deref(),
                        Some(&mut self.scratch.gemm),
                    );
                    cpu_qknorm_rope_qkv_f32(
                        &pool,
                        qkv_buf,
                        qkv_d,
                        b,
                        n_qh,
                        n_kvh,
                        hd,
                        qn,
                        kn,
                        eps,
                        &self.scratch.positions,
                        &self.scratch.cos_table,
                        &self.scratch.sin_table,
                        rotary_half,
                        self.rope_interleaved,
                    );
                    for (bi, item) in items.iter().enumerate() {
                        let pos = self.scratch.positions[bi];
                        let row = &qkv_buf[bi * qkv_d..(bi + 1) * qkv_d];
                        let slot_ref = &mut self.slots[item.seq_slot];
                        slot_ref.k_layers[l].extend_from_slice(&row[qd..qd + kvd]);
                        slot_ref.v_layers[l].extend_from_slice(&row[qd + kvd..qkv_d]);
                        let kv_len = pos + 1;
                        let kv_start = sliding.map_or(0, |w| kv_len.saturating_sub(w));
                        let spec = [VarlenQuerySpec {
                            q_row_idx: bi,
                            prefix_end: 0,
                            seg_start: kv_start,
                            seg_end: kv_len,
                        }];
                        cpu_gqa_attention_queries_f32(
                            &pool,
                            qkv_buf,
                            0,
                            qkv_d,
                            &slot_ref.k_layers[l],
                            0,
                            kvd,
                            &slot_ref.v_layers[l],
                            0,
                            kvd,
                            &spec,
                            n_qh,
                            n_kvh,
                            hd,
                            scale,
                            &mut self.scratch.work_b[bi * qd..(bi + 1) * qd],
                        );
                    }
                }
                GqaQkvWeights::Separate {
                    q,
                    k,
                    v,
                    q_bias,
                    k_bias,
                    v_bias,
                } => {
                    self.scratch.q_sep.resize(b * qd, 0.0);
                    self.scratch.k_sep.resize(b * kvd, 0.0);
                    self.scratch.v_sep.resize(b * kvd, 0.0);
                    q.matmul_batch_pool(
                        &pool,
                        &self.scratch.norm_x[..b * h],
                        b,
                        &mut self.scratch.q_sep[..b * qd],
                        q_bias.as_deref(),
                        Some(&mut self.scratch.gemm),
                    );
                    k.matmul_batch_pool(
                        &pool,
                        &self.scratch.norm_x[..b * h],
                        b,
                        &mut self.scratch.k_sep[..b * kvd],
                        k_bias.as_deref(),
                        Some(&mut self.scratch.gemm),
                    );
                    v.matmul_batch_pool(
                        &pool,
                        &self.scratch.norm_x[..b * h],
                        b,
                        &mut self.scratch.v_sep[..b * kvd],
                        v_bias.as_deref(),
                        Some(&mut self.scratch.gemm),
                    );
                    cpu_qknorm_rope_heads_f32(
                        &pool,
                        &mut self.scratch.q_sep[..b * qd],
                        qd,
                        0,
                        b,
                        n_qh,
                        hd,
                        qn,
                        eps,
                        &self.scratch.positions,
                        &self.scratch.cos_table,
                        &self.scratch.sin_table,
                        rotary_half,
                        self.rope_interleaved,
                    );
                    cpu_qknorm_rope_heads_f32(
                        &pool,
                        &mut self.scratch.k_sep[..b * kvd],
                        kvd,
                        0,
                        b,
                        n_kvh,
                        hd,
                        kn,
                        eps,
                        &self.scratch.positions,
                        &self.scratch.cos_table,
                        &self.scratch.sin_table,
                        rotary_half,
                        self.rope_interleaved,
                    );
                    for (bi, item) in items.iter().enumerate() {
                        let pos = self.scratch.positions[bi];
                        let slot_ref = &mut self.slots[item.seq_slot];
                        slot_ref.k_layers[l]
                            .extend_from_slice(&self.scratch.k_sep[bi * kvd..(bi + 1) * kvd]);
                        slot_ref.v_layers[l]
                            .extend_from_slice(&self.scratch.v_sep[bi * kvd..(bi + 1) * kvd]);
                        let kv_len = pos + 1;
                        let kv_start = sliding.map_or(0, |w| kv_len.saturating_sub(w));
                        let spec = [VarlenQuerySpec {
                            q_row_idx: bi,
                            prefix_end: 0,
                            seg_start: kv_start,
                            seg_end: kv_len,
                        }];
                        cpu_gqa_attention_queries_f32(
                            &pool,
                            &self.scratch.q_sep[..b * qd],
                            0,
                            qd,
                            &slot_ref.k_layers[l],
                            0,
                            kvd,
                            &slot_ref.v_layers[l],
                            0,
                            kvd,
                            &spec,
                            n_qh,
                            n_kvh,
                            hd,
                            scale,
                            &mut self.scratch.work_b[bi * qd..(bi + 1) * qd],
                        );
                    }
                }
            }

            layer.o_proj.matmul_batch_pool(
                &pool,
                &self.scratch.work_b[..b * qd],
                b,
                &mut self.scratch.proj_out[..b * h],
                None,
                Some(&mut self.scratch.gemm),
            );
            cpu_add_rmsnorm_batch_f32(
                &pool,
                &mut self.scratch.hidden[..b * h],
                &self.scratch.proj_out[..b * h],
                &layer.post_attn_norm,
                h,
                b,
                eps,
                &mut self.scratch.norm_x[..b * h],
            );

            match &layer.mlp_up {
                GqaMlpUpWeights::Fused(gu) => {
                    let gu_buf = &mut self.scratch.work_a[..b * 2 * inter];
                    gu.matmul_batch_pool(
                        &pool,
                        &self.scratch.norm_x[..b * h],
                        b,
                        gu_buf,
                        None,
                        Some(&mut self.scratch.gemm),
                    );
                    cpu_swiglu_gate_up_f32(
                        &pool,
                        gu_buf,
                        inter,
                        b,
                        &mut self.scratch.work_b[..b * inter],
                    );
                }
                GqaMlpUpWeights::Separate { gate, up } => {
                    let (gate_buf, up_buf) =
                        self.scratch.work_a[..b * 2 * inter].split_at_mut(b * inter);
                    gate.matmul_batch_pool(
                        &pool,
                        &self.scratch.norm_x[..b * h],
                        b,
                        gate_buf,
                        None,
                        Some(&mut self.scratch.gemm),
                    );
                    up.matmul_batch_pool(
                        &pool,
                        &self.scratch.norm_x[..b * h],
                        b,
                        up_buf,
                        None,
                        Some(&mut self.scratch.gemm),
                    );
                    cpu_swiglu_separate_f32(
                        &pool,
                        gate_buf,
                        up_buf,
                        &mut self.scratch.work_b[..b * inter],
                    );
                }
            }

            layer.down_proj.matmul_batch_pool(
                &pool,
                &self.scratch.work_b[..b * inter],
                b,
                &mut self.scratch.proj_out[..b * h],
                None,
                Some(&mut self.scratch.gemm),
            );
            if l + 1 < num_layers {
                cpu_add_rmsnorm_batch_f32(
                    &pool,
                    &mut self.scratch.hidden[..b * h],
                    &self.scratch.proj_out[..b * h],
                    &self.layers[l + 1].input_norm,
                    h,
                    b,
                    eps,
                    &mut self.scratch.norm_x[..b * h],
                );
            } else {
                cpu_add_inplace_f32(
                    &pool,
                    &mut self.scratch.hidden[..b * h],
                    &self.scratch.proj_out[..b * h],
                );
            }
        }

        for (bi, item) in items.iter().enumerate() {
            self.slots[item.seq_slot].seq_len = self.scratch.positions[bi] + 1;
            rmsnorm_f32(
                &self.scratch.hidden[bi * h..(bi + 1) * h],
                &self.final_norm,
                eps,
                &mut self.scratch.norm_x[bi * h..(bi + 1) * h],
            );
        }

        let vocab = self.config.vocab_size;
        let mut logits_all = vec![0.0f32; b * vocab];
        let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        head.matmul_batch_pool(
            &pool,
            &self.scratch.norm_x[..b * h],
            b,
            &mut logits_all,
            None,
            Some(&mut self.scratch.gemm),
        );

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
