use crate::backend::{
    EncodedMediaSpan, ForwardStepOutput, ModelBackend, ModelTopology, ParkedRunningStateBlob,
    PosEncodingKind, PrefixParkable, VramShrinkable, WarmRamStandby, compute_argmax_and_pmax,
};
use crate::common::graph::ModelGraphCache;
use crate::common::moe::VramOwnerGuard;
use crate::common::prefix_park::{
    PagedKvLayerSpan, decode_parked_running_state, encode_parked_running_state,
    export_paged_kv_pages_staged, import_paged_kv_pages_staged, validate_restore_page_counts,
};
use crate::common::readback::PinnedReadbackBuf;
use crate::common::{COARSE_VRAM_SLAB_BYTES, SUPERBLOCK_BYTES, TENSOR_ALIGN, align_up};
use crate::cpu_backend::{
    dequantize_row_to_f32, detect_gguf_rope_interleaved, gguf_dense_model_config,
};
use crate::{CapturedLayerOutput, ForwardOutput, Model, ModelArch, ModelConfig, ModelError};
use caldera_cpu::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use caldera_cuda::sm89::{
    SM89_MAX_ATTN_SPLITS, Sm89AddRmsNormParams, Sm89FlashAttnFp8PrefillParams,
    Sm89FlashAttnSplitKParams, Sm89GateUpSwigluParams, Sm89NvFp4EmbedLookupParams,
    Sm89NvFp4GateUpSwigluParams, Sm89QkNormRopeKvAppendParams, choose_sm89_decode_splits,
};
use caldera_cuda::{
    AddBiasParams, AsyncStagingBuf, BrokeredVmmArena, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    CoarseVmmPool, CuDevicePtr, CuStream, CudaError, CudaRuntime, CudaRuntimeRef, DecodeGemvParams,
    EagerDebugTap, EmbedLookupParams, GemmExOp, GemmOp, GpuBuffer, KernelLibrary, KvAppendParams,
    NvrtcGemmBackend, PagedAttentionParams, PinnedHostMmap, RmsNormParams, RopeParams,
    Sm89DequantParams, Sm89EmbedLookupParams, Sm89FlashAttnParams, Sm89GemvParams, Sm89Kernels,
    Sm89NvFp4DequantParams, Sm89NvFp4GemvParams, Sm89RmsNormParams, SwigluParams, TapRequest,
    TwoSidedSuperblockArena, VramBroker, WarmGpuSlice, WarmRamBundle,
    default_vram_headroom_mib_for_total, recommended_sm89_vram_budget_bytes,
};
use caldera_formats::{Abl4File, BASALT_TYPE_NVFP4_GGML, GgufFile, SafetensorsModel, WeightFormat};
use caldera_hal::DType;
use caldera_kv::{
    KvPageHandle, KvSlotKind, KvSlotSchema, MAX_KV_PAGE_BYTES, MIN_KV_PAGE_BYTES, PagedKvAllocator,
    RunningStateSchema,
};
use std::path::Path;
use std::sync::Arc;

const DENSE_GQA_RUNNING_STATE_MAGIC: [u8; 4] = *b"DGRS";

fn rebase_ptr(ptr: CuDevicePtr, old_base: CuDevicePtr, new_base: CuDevicePtr) -> CuDevicePtr {
    if ptr == 0 {
        0
    } else {
        new_base + (ptr - old_base)
    }
}

fn elem_bytes(dtype: DType) -> Result<usize, ModelError> {
    match dtype {
        DType::F32 => Ok(4),
        DType::Bf16 => Ok(2),
        other => Err(ModelError::InvalidConfig(format!(
            "unsupported compute dtype {other:?}"
        ))),
    }
}

fn kv_elem_bytes_and_bits(dtype: DType) -> (usize, u8) {
    match dtype {
        DType::Fp8E4m3 => (1, 8),
        DType::F32 => (4, 32),
        _ => (2, 16),
    }
}

fn is_sm89_supported_primary_format(wf: WeightFormat) -> bool {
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
            | WeightFormat::MxFp4
            | WeightFormat::NvFp4
    )
}

fn can_keep_sm89_native_matrix(wf: WeightFormat, cols: usize, nvfp4_ggml: bool) -> bool {
    match wf {
        WeightFormat::Bf16 | WeightFormat::F16 => true,
        WeightFormat::Q8_0 | WeightFormat::MxFp4 => cols.is_multiple_of(32),
        WeightFormat::Q4K | WeightFormat::Q5K | WeightFormat::Q6K => cols.is_multiple_of(256),
        WeightFormat::NvFp4 => {
            if nvfp4_ggml {
                cols.is_multiple_of(64)
            } else {
                cols.is_multiple_of(16)
            }
        }
        _ => false,
    }
}

fn sm89_gguf_dense_model_config(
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
    if !is_sm89_supported_primary_format(primary_wf) {
        return Err(ModelError::InvalidConfig(format!(
            "DenseGqaModel::load_gguf unsupported primary format {primary_wf:?}"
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
        kv_dtype: DType::Bf16,
    };
    Ok((cfg, primary_wf, rotary_dim, rope_interleaved))
}

fn choose_dense_kv_page_geometry(
    config: &ModelConfig,
    kv_dtype: DType,
) -> Result<(usize, usize), ModelError> {
    let (kv_elem, _) = kv_elem_bytes_and_bits(kv_dtype);
    let row_bytes = config
        .num_kv_heads
        .max(1)
        .saturating_mul(config.head_dim.max(1))
        .saturating_mul(kv_elem)
        .max(1);
    let mut page_bytes = MIN_KV_PAGE_BYTES;
    while page_bytes < MAX_KV_PAGE_BYTES && (page_bytes / row_bytes) < 32 {
        page_bytes *= 2;
    }
    let page_tokens = page_bytes / row_bytes;
    if page_tokens == 0 {
        return Err(ModelError::InvalidConfig(format!(
            "KV row_bytes {row_bytes} exceeds MAX_KV_PAGE_BYTES {MAX_KV_PAGE_BYTES}"
        )));
    }
    Ok((page_bytes, page_tokens))
}

fn build_dense_topology(
    config: &ModelConfig,
    max_batch_slots: usize,
    page_tokens: usize,
) -> ModelTopology {
    let (_, bits) = kv_elem_bytes_and_bits(config.kv_dtype);
    let kv_slot = KvSlotSchema {
        name: "gqa_kv".to_string(),
        layer_indices: (0..config.num_layers).collect(),
        kind: KvSlotKind::SeparateKv {
            k_dtype: config.kv_dtype,
            v_dtype: config.kv_dtype,
            kv_heads: config.num_kv_heads.max(1),
            head_dim: config.head_dim.max(1),
            k_bits: bits,
            v_bits: bits,
        },
        page_tokens: page_tokens.max(1),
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

fn convert_bytes_for_compute(
    raw: &[u8],
    src_dtype: DType,
    dst_dtype: DType,
) -> Result<Vec<u8>, ModelError> {
    if src_dtype == dst_dtype {
        return Ok(raw.to_vec());
    }
    match (src_dtype, dst_dtype) {
        (DType::F16, DType::Bf16) => {
            if !raw.len().is_multiple_of(2) {
                return Err(ModelError::ShapeMismatch("misaligned f16 tensor".into()));
            }
            let mut out = Vec::with_capacity(raw.len());
            for &chunk in raw.as_chunks::<2>().0 {
                let h = u16::from_le_bytes(chunk);
                let b = f32_to_bf16(f16_to_f32(h));
                out.extend_from_slice(&b.to_le_bytes());
            }
            Ok(out)
        }
        (DType::F32, DType::Bf16) => {
            if !raw.len().is_multiple_of(4) {
                return Err(ModelError::ShapeMismatch("misaligned f32 tensor".into()));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &chunk in raw.as_chunks::<4>().0 {
                let f = f32::from_le_bytes(chunk);
                let b = f32_to_bf16(f);
                out.extend_from_slice(&b.to_le_bytes());
            }
            Ok(out)
        }
        (DType::Bf16, DType::F32) => {
            if !raw.len().is_multiple_of(2) {
                return Err(ModelError::ShapeMismatch("misaligned bf16 tensor".into()));
            }
            let mut out = Vec::with_capacity(raw.len() * 2);
            for &chunk in raw.as_chunks::<2>().0 {
                let b = u16::from_le_bytes(chunk);
                let f = bf16_to_f32(b);
                out.extend_from_slice(&f.to_le_bytes());
            }
            Ok(out)
        }
        (DType::F16, DType::F32) => {
            if !raw.len().is_multiple_of(2) {
                return Err(ModelError::ShapeMismatch("misaligned f16 tensor".into()));
            }
            let mut out = Vec::with_capacity(raw.len() * 2);
            for &chunk in raw.as_chunks::<2>().0 {
                let h = u16::from_le_bytes(chunk);
                let f = f16_to_f32(h);
                out.extend_from_slice(&f.to_le_bytes());
            }
            Ok(out)
        }
        (s, d) => Err(ModelError::InvalidConfig(format!(
            "unsupported tensor conversion {s:?} -> {d:?}"
        ))),
    }
}

fn convert_gguf_tensor_for_compute(
    raw: &[u8],
    format: WeightFormat,
    rows: usize,
    cols: usize,
    dst_dtype: DType,
) -> Result<Vec<u8>, ModelError> {
    if let Some(src_dt) = format.to_dtype()
        && matches!(src_dt, DType::F32 | DType::F16 | DType::Bf16)
    {
        return convert_bytes_for_compute(raw, src_dt, dst_dtype);
    }
    let row_bytes = format.checked_row_bytes(cols)?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::ShapeMismatch("GGUF tensor byte overflow".into()))?;
    if raw.len() != expected {
        return Err(ModelError::ShapeMismatch(format!(
            "GGUF tensor bytes {} != expected {expected}",
            raw.len()
        )));
    }
    let eb = elem_bytes(dst_dtype)?;
    let total_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| ModelError::ShapeMismatch("GGUF tensor element overflow".into()))?;
    let mut out = Vec::with_capacity(total_elems * eb);
    let mut row_f32 = vec![0.0f32; cols];
    for r in 0..rows {
        let src_row = &raw[r * row_bytes..(r + 1) * row_bytes];
        dequantize_row_to_f32(format, src_row, cols, &mut row_f32)?;
        match dst_dtype {
            DType::Bf16 => {
                for &v in &row_f32 {
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            }
            DType::F32 => {
                for &v in &row_f32 {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported destination compute dtype {other:?}"
                )));
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
struct DenseWeightMatrix {
    ptr: CuDevicePtr,
    format: WeightFormat,
    rows: usize,
    cols: usize,
    nvfp4_ggml_interleaved: bool,
}

impl DenseWeightMatrix {
    fn rebase(&mut self, old_base: CuDevicePtr, new_base: CuDevicePtr) {
        self.ptr = rebase_ptr(self.ptr, old_base, new_base);
    }
}

#[derive(Clone, Copy)]
struct DenseGqaLayerPtrs {
    input_norm: CuDevicePtr,
    post_attn_norm: CuDevicePtr,
    q_proj: DenseWeightMatrix,
    k_proj: DenseWeightMatrix,
    v_proj: DenseWeightMatrix,
    o_proj: DenseWeightMatrix,
    q_bias: Option<CuDevicePtr>,
    k_bias: Option<CuDevicePtr>,
    v_bias: Option<CuDevicePtr>,
    q_norm: Option<CuDevicePtr>,
    k_norm: Option<CuDevicePtr>,
    gate_proj: DenseWeightMatrix,
    up_proj: DenseWeightMatrix,
    down_proj: DenseWeightMatrix,
}

impl DenseGqaLayerPtrs {
    fn rebase(&mut self, old_base: CuDevicePtr, new_base: CuDevicePtr) {
        self.input_norm = rebase_ptr(self.input_norm, old_base, new_base);
        self.post_attn_norm = rebase_ptr(self.post_attn_norm, old_base, new_base);
        self.q_proj.rebase(old_base, new_base);
        self.k_proj.rebase(old_base, new_base);
        self.v_proj.rebase(old_base, new_base);
        self.o_proj.rebase(old_base, new_base);
        self.q_bias = self.q_bias.map(|p| rebase_ptr(p, old_base, new_base));
        self.k_bias = self.k_bias.map(|p| rebase_ptr(p, old_base, new_base));
        self.v_bias = self.v_bias.map(|p| rebase_ptr(p, old_base, new_base));
        self.q_norm = self.q_norm.map(|p| rebase_ptr(p, old_base, new_base));
        self.k_norm = self.k_norm.map(|p| rebase_ptr(p, old_base, new_base));
        self.gate_proj.rebase(old_base, new_base);
        self.up_proj.rebase(old_base, new_base);
        self.down_proj.rebase(old_base, new_base);
    }
}

#[derive(Clone, Copy, Default)]
struct Abl4LayerPtrs {
    attn_u: CuDevicePtr,
    attn_scales: CuDevicePtr,
    attn_rank: u32,
    mlp_u: CuDevicePtr,
    mlp_scales: CuDevicePtr,
    mlp_rank: u32,
}

impl Abl4LayerPtrs {
    fn rebase(&mut self, old_base: CuDevicePtr, new_base: CuDevicePtr) {
        self.attn_u = rebase_ptr(self.attn_u, old_base, new_base);
        self.attn_scales = rebase_ptr(self.attn_scales, old_base, new_base);
        self.mlp_u = rebase_ptr(self.mlp_u, old_base, new_base);
        self.mlp_scales = rebase_ptr(self.mlp_scales, old_base, new_base);
    }
}

pub struct DenseGqaScratch {
    slab_buf: GpuBuffer,
    max_tokens: usize,
    max_pages_per_layer: usize,
    hidden_a: CuDevicePtr,
    hidden_b: CuDevicePtr,
    norm_x: CuDevicePtr,
    q: CuDevicePtr,
    k: CuDevicePtr,
    v: CuDevicePtr,
    attn_out: CuDevicePtr,
    attn_proj: CuDevicePtr,
    gate: CuDevicePtr,
    up: CuDevicePtr,
    mlp_out: CuDevicePtr,
    token_ids: CuDevicePtr,
    block_tables: CuDevicePtr,
    logits_f32: CuDevicePtr,
    dequant_w: CuDevicePtr,
    act_f16: CuDevicePtr,
    splitk_ml: CuDevicePtr,
    splitk_o: CuDevicePtr,
    step_meta: CuDevicePtr,
    argmax_token: CuDevicePtr,
    argmax_pmax: CuDevicePtr,
}

impl DenseGqaScratch {
    pub fn alloc(
        rt: impl CudaRuntimeRef,
        config: &ModelConfig,
        compute_dtype: DType,
        max_tokens: usize,
        max_pages_per_layer: usize,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let eb = elem_bytes(compute_dtype)?;
        let m = max_tokens.max(1);
        let h = config.hidden_size;
        let qd = config.q_dim();
        let kvd = config.kv_dim();
        let inter = config.intermediate_size;
        let pages_cap = max_pages_per_layer.max(1);
        let n_qh = config.num_q_heads.max(1);
        let hd = config.head_dim.max(1);
        let splits = SM89_MAX_ATTN_SPLITS as usize;
        let max_dec_q = m.clamp(1, 8);

        let mut offset = 0usize;
        let mut reserve = |bytes: usize| -> usize {
            let off = align_up(offset, TENSOR_ALIGN);
            offset = off + bytes.max(TENSOR_ALIGN);
            off
        };

        let off_hidden_a = reserve(m * h * eb);
        let off_hidden_b = reserve(m * h * eb);
        let off_norm_x = reserve(m * h * eb);
        let off_q = reserve(m * qd * eb);
        let off_k = reserve(m * kvd * eb);
        let off_v = reserve(m * kvd * eb);
        let off_attn_out = reserve(m * qd * eb);
        let off_attn_proj = reserve(m * h * eb);
        let off_gate = reserve(m * inter * eb);
        let off_up = reserve(m * inter * eb);
        let off_mlp_out = reserve(m * h * eb);
        let off_token_ids = reserve(m * 4);
        let off_block_tables = reserve(config.num_layers.max(1) * pages_cap * 4);
        let off_logits = reserve(config.vocab_size.max(1) * 4);

        let max_layer_mat_elems = qd.max(kvd).max(inter).saturating_mul(h);
        let max_k = h.max(qd).max(inter);
        let dequant_bytes = if compute_dtype == DType::Bf16 {
            max_layer_mat_elems.saturating_mul(2)
        } else {
            TENSOR_ALIGN
        };
        let act_f16_bytes = if compute_dtype == DType::Bf16 {
            m.saturating_mul(max_k).saturating_mul(2)
        } else {
            TENSOR_ALIGN
        };
        let off_dequant_w = reserve(dequant_bytes);
        let off_act_f16 = reserve(act_f16_bytes);
        let off_splitk_ml = reserve(max_dec_q * n_qh * splits * 2 * 4);
        let off_splitk_o = reserve(max_dec_q * n_qh * splits * hd * 4);
        let off_step_meta = reserve(16);
        let off_argmax_tok = reserve(4);
        let off_argmax_pmax = reserve(4);

        let slab_buf = GpuBuffer::alloc(&rt, offset)?;
        let slab_ptr = slab_buf.dev_ptr();
        Ok(Self {
            slab_buf,
            max_tokens: m,
            max_pages_per_layer: pages_cap,
            hidden_a: slab_ptr + off_hidden_a as u64,
            hidden_b: slab_ptr + off_hidden_b as u64,
            norm_x: slab_ptr + off_norm_x as u64,
            q: slab_ptr + off_q as u64,
            k: slab_ptr + off_k as u64,
            v: slab_ptr + off_v as u64,
            attn_out: slab_ptr + off_attn_out as u64,
            attn_proj: slab_ptr + off_attn_proj as u64,
            gate: slab_ptr + off_gate as u64,
            up: slab_ptr + off_up as u64,
            mlp_out: slab_ptr + off_mlp_out as u64,
            token_ids: slab_ptr + off_token_ids as u64,
            block_tables: slab_ptr + off_block_tables as u64,
            logits_f32: slab_ptr + off_logits as u64,
            dequant_w: slab_ptr + off_dequant_w as u64,
            act_f16: slab_ptr + off_act_f16 as u64,
            splitk_ml: slab_ptr + off_splitk_ml as u64,
            splitk_o: slab_ptr + off_splitk_o as u64,
            step_meta: slab_ptr + off_step_meta as u64,
            argmax_token: slab_ptr + off_argmax_tok as u64,
            argmax_pmax: slab_ptr + off_argmax_pmax as u64,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.slab_buf.len()
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn max_pages_per_layer(&self) -> usize {
        self.max_pages_per_layer
    }

    pub fn release(&mut self) {
        let rt = Arc::clone(self.slab_buf.runtime());
        self.slab_buf = GpuBuffer::empty(rt);
    }

    pub fn free(&mut self, _rt: &CudaRuntime) {
        self.release();
    }
}

enum DenseKvVmm {
    Brokered(BrokeredVmmArena),
    Coarse(CoarseVmmPool),
}

impl DenseKvVmm {
    fn base_ptr(&self) -> CuDevicePtr {
        match self {
            Self::Brokered(a) => a.base_ptr(),
            Self::Coarse(p) => p.base_ptr(),
        }
    }

    fn slab_bytes(&self) -> usize {
        match self {
            Self::Brokered(a) => a.slab_bytes(),
            Self::Coarse(p) => p.slab_bytes(),
        }
    }

    fn mapped_bytes(&self) -> usize {
        match self {
            Self::Brokered(a) => a.mapped_bytes(),
            Self::Coarse(p) => p.mapped_bytes(),
        }
    }

    fn is_slab_mapped(&self, idx: usize) -> bool {
        match self {
            Self::Brokered(a) => a.is_slab_mapped(idx),
            Self::Coarse(p) => p.is_slab_mapped(idx),
        }
    }

    fn map_slab(&mut self, idx: usize) -> Result<CuDevicePtr, CudaError> {
        match self {
            Self::Brokered(a) => a.map_slab(idx),
            Self::Coarse(p) => p.map_slab(idx),
        }
    }

    fn slab_count(&self) -> usize {
        match self {
            Self::Brokered(a) => a.slab_count(),
            Self::Coarse(p) => p.slab_count(),
        }
    }

    fn unmap_slab(&mut self, idx: usize) -> Result<(), CudaError> {
        match self {
            Self::Brokered(a) => a.unmap_slab(idx),
            Self::Coarse(p) => p.unmap_and_release_slab(idx),
        }
    }

    fn unmap_all(&mut self) -> Result<usize, CudaError> {
        match self {
            Self::Brokered(a) => a.unmap_all(),
            Self::Coarse(p) => {
                let mut count = 0usize;
                for idx in (0..p.slab_count()).rev() {
                    if p.is_slab_mapped(idx) {
                        p.unmap_and_release_slab(idx)?;
                        count += 1;
                    }
                }
                Ok(count)
            }
        }
    }
}

struct DenseGqaSeqSlot {
    seq_len: usize,
    layer_pages: Vec<Vec<KvPageHandle>>,
    gpu_bt_pages: Vec<Vec<u32>>,
}

impl DenseGqaSeqSlot {
    fn new(num_layers: usize) -> Self {
        Self {
            seq_len: 0,
            layer_pages: (0..num_layers).map(|_| Vec::new()).collect(),
            gpu_bt_pages: (0..num_layers).map(|_| Vec::new()).collect(),
        }
    }

    fn clear_gpu_bt(&mut self) {
        for v in &mut self.gpu_bt_pages {
            v.clear();
        }
    }
}

struct DenseGqaBackendState {
    decode_graphs: ModelGraphCache<(usize, DType)>,
    decode_graph_launches: u64,
    slot_bt_buf: GpuBuffer,
    slot_bt_bytes: usize,
    step_staging: AsyncStagingBuf<u32>,
    park_staging: Option<PinnedHostMmap>,
    vmm: DenseKvVmm,
    vram_broker: Option<VramBroker>,
    _vram_owner: Option<VramOwnerGuard>,
    half_slabs: usize,
    k_cache_base: CuDevicePtr,
    v_cache_base: CuDevicePtr,
    kv_page_bytes: usize,
    kv_page_tokens: usize,
    kv_arena: TwoSidedSuperblockArena,
    kv_allocator: PagedKvAllocator,
    scratch: DenseGqaScratch,
    readback: PinnedReadbackBuf,
    seq_slots: Vec<DenseGqaSeqSlot>,
}

fn zero_mapped_slabs_with<E, FMem, FSync>(
    mapped_ptrs: &[CuDevicePtr],
    slab_bytes: usize,
    mut memset_fn: FMem,
    mut sync_fn: FSync,
) -> Result<(), E>
where
    FMem: FnMut(CuDevicePtr, usize) -> Result<(), E>,
    FSync: FnMut() -> Result<(), E>,
{
    for &ptr in mapped_ptrs {
        if let Err(e) = memset_fn(ptr, slab_bytes) {
            let _ = sync_fn();
            return Err(e);
        }
    }
    sync_fn()
}

impl DenseGqaBackendState {
    fn new(
        rt: &Arc<CudaRuntime>,
        broker: Option<&VramBroker>,
        config: &ModelConfig,
        compute_dtype: DType,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
    ) -> Result<Self, ModelError> {
        let (kv_page_bytes, kv_page_tokens) =
            choose_dense_kv_page_geometry(config, config.kv_dtype)?;
        let slab_bytes = if let Some(b) = broker {
            b.slab_bytes().max(SUPERBLOCK_BYTES)
        } else if kv_vram_budget_bytes.is_some_and(|b| b < 2 * COARSE_VRAM_SLAB_BYTES) {
            SUPERBLOCK_BYTES
        } else {
            COARSE_VRAM_SLAB_BYTES
        };
        let desired_pages = config
            .max_context_len
            .max(kv_page_tokens)
            .div_ceil(kv_page_tokens)
            .saturating_mul(config.num_layers.max(1));
        let desired_half_bytes = desired_pages.saturating_mul(kv_page_bytes);
        let desired_half_slabs = desired_half_bytes.div_ceil(slab_bytes).max(1);

        let is_compact_gpu = rt.info.vram_total <= (9usize << 30);
        let sm89_cap_slabs = if is_compact_gpu {
            (recommended_sm89_vram_budget_bytes(rt.info.vram_total) / (2 * slab_bytes)).max(1)
        } else {
            usize::MAX
        };
        let max_half_slabs = if let Some(budget) = kv_vram_budget_bytes {
            (budget / (2 * slab_bytes)).max(1)
        } else if let Some(b) = broker {
            let snap = b.snapshot();
            let avail_slabs = b
                .max_slabs()
                .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs);
            (avail_slabs / 2).max(1).min(sm89_cap_slabs)
        } else {
            let (free_vram, _) = rt.free_vram()?;
            let headroom = default_vram_headroom_mib_for_total(rt.info.vram_total) << 20;
            let usable = if is_compact_gpu {
                free_vram
                    .saturating_sub(headroom)
                    .min(recommended_sm89_vram_budget_bytes(rt.info.vram_total))
            } else {
                free_vram.saturating_sub(headroom)
            };
            (usable / (2 * slab_bytes)).max(1)
        };
        let half_slabs = desired_half_slabs.min(max_half_slabs).clamp(1, 8);
        let total_vmm_bytes = half_slabs * 2 * slab_bytes;

        let mut vram_broker = None;
        let mut vram_owner = None;
        let mut vmm = if let Some(b) = broker {
            let owner = b.register_owner(&config.model_id);
            let b_cloned = b.clone();
            vram_owner = Some(VramOwnerGuard::new(Arc::new(b_cloned.clone()), owner));
            vram_broker = Some(b_cloned);
            DenseKvVmm::Brokered(b.create_arena(owner, total_vmm_bytes)?)
        } else {
            DenseKvVmm::Coarse(CoarseVmmPool::new_vram(rt, total_vmm_bytes, slab_bytes)?)
        };
        let mut mapped_ptrs = Vec::with_capacity(vmm.slab_count());
        for idx in 0..vmm.slab_count() {
            mapped_ptrs.push(vmm.map_slab(idx)?);
        }
        let vmm_slab_bytes = vmm.slab_bytes();
        zero_mapped_slabs_with(
            &mapped_ptrs,
            vmm_slab_bytes,
            |ptr, bytes| rt.memset_async(ptr, 0, bytes, rt.compute_stream),
            || rt.blocking_sync_compute(),
        )?;

        let kv_half_bytes = half_slabs * slab_bytes;
        let k_cache_base = vmm.base_ptr();
        let v_cache_base = k_cache_base + kv_half_bytes as u64;
        let kv_arena = TwoSidedSuperblockArena::new(k_cache_base, kv_half_bytes, SUPERBLOCK_BYTES);
        let kv_allocator = PagedKvAllocator::for_arena(&kv_arena, kv_page_bytes)?;

        let max_pages_per_layer =
            ((kv_half_bytes / kv_page_bytes) / config.num_layers.max(1)).max(1);
        let max_chunk_tokens = if config.hidden_size >= 2048 { 128 } else { 256 };
        let scratch = DenseGqaScratch::alloc(
            rt,
            config,
            compute_dtype,
            max_chunk_tokens,
            max_pages_per_layer,
        )?;
        let readback = PinnedReadbackBuf::for_vocab(rt, 1, config.vocab_size)?;
        let slots_n = max_batch_slots.max(1);
        let num_layers_cap = config.num_layers.max(1);
        let slot_bt_bytes = align_up(slots_n * num_layers_cap * max_pages_per_layer * 4, 256);
        let slot_bt_buf = GpuBuffer::alloc_zeroed(rt, slot_bt_bytes, rt.compute_stream)?;
        let step_staging =
            AsyncStagingBuf::<u32>::new(rt, 16 + num_layers_cap * max_pages_per_layer)?;
        let seq_slots = (0..slots_n)
            .map(|_| DenseGqaSeqSlot::new(config.num_layers))
            .collect();

        Ok(Self {
            decode_graphs: ModelGraphCache::with_capacity(slots_n * 2),
            decode_graph_launches: 0,
            slot_bt_buf,
            slot_bt_bytes,
            step_staging,
            park_staging: None,
            vmm,
            vram_broker,
            _vram_owner: vram_owner,
            half_slabs,
            k_cache_base,
            v_cache_base,
            kv_page_bytes,
            kv_page_tokens,
            kv_arena,
            kv_allocator,
            scratch,
            readback,
            seq_slots,
        })
    }

    fn slot_bt_base(&self, seq_slot: usize, num_layers: usize) -> CuDevicePtr {
        let stride = num_layers.max(1) * self.scratch.max_pages_per_layer * 4;
        self.slot_bt_buf.dev_ptr() + (seq_slot * stride) as u64
    }

    fn invalidate_slot_graphs(&mut self, rt: &CudaRuntime, seq_slot: usize) {
        let k_bf16 = (seq_slot, DType::Bf16);
        let k_fp8 = (seq_slot, DType::Fp8E4m3);
        if self.decode_graphs.contains(&k_bf16) || self.decode_graphs.contains(&k_fp8) {
            let _ = rt.bind_current_thread();
            let _ = rt.blocking_sync_compute();
            let _ = self.decode_graphs.remove(&k_bf16);
            let _ = self.decode_graphs.remove(&k_fp8);
        }
        if let Some(slot) = self.seq_slots.get_mut(seq_slot) {
            slot.clear_gpu_bt();
        }
    }

    fn invalidate_all_graphs(&mut self, rt: &CudaRuntime) {
        if !self.decode_graphs.is_empty() {
            let _ = rt.bind_current_thread();
            let _ = rt.blocking_sync_compute();
            self.decode_graphs.invalidate_all();
        }
        for slot in &mut self.seq_slots {
            slot.clear_gpu_bt();
        }
    }

    fn ensure_slab_pair_for_next_kv_alloc(&mut self, rt: &CudaRuntime) -> Result<(), ModelError> {
        let slab_bytes = self.vmm.slab_bytes();
        let sbs_per_slab = (slab_bytes / SUPERBLOCK_BYTES).max(1);
        let target_sb = self.kv_arena.kv_lo.saturating_sub(1);
        let k_slab = (target_sb / sbs_per_slab).min(self.half_slabs.saturating_sub(1));
        let v_slab = self.half_slabs + k_slab;
        let k_ptr = if !self.vmm.is_slab_mapped(k_slab) {
            Some(self.vmm.map_slab(k_slab)?)
        } else {
            None
        };
        let v_ptr = if !self.vmm.is_slab_mapped(v_slab) {
            match self.vmm.map_slab(v_slab) {
                Ok(ptr) => Some(ptr),
                Err(e) => {
                    if k_ptr.is_some() {
                        let _ = self.vmm.unmap_slab(k_slab);
                    }
                    return Err(ModelError::Cuda(e));
                }
            }
        } else {
            None
        };
        if let Some(ptr) = k_ptr {
            rt.memset_async(ptr, 0, slab_bytes, rt.compute_stream)?;
        }
        if let Some(ptr) = v_ptr {
            rt.memset_async(ptr, 0, slab_bytes, rt.compute_stream)?;
        }
        Ok(())
    }

    fn alloc_kv_page(&mut self, rt: &CudaRuntime) -> Result<KvPageHandle, ModelError> {
        self.ensure_slab_pair_for_next_kv_alloc(rt)?;
        Ok(self.kv_allocator.alloc_page(&mut self.kv_arena)?)
    }

    fn copy_kv_page_dtod(
        &self,
        rt: &CudaRuntime,
        src: KvPageHandle,
        dst: KvPageHandle,
    ) -> Result<(), ModelError> {
        let src_k = self.kv_allocator.page_ptr(src)?;
        let dst_k = self.kv_allocator.page_ptr(dst)?;
        let src_off = src_k - self.k_cache_base;
        let dst_off = dst_k - self.k_cache_base;
        rt.copy_dtod_async(dst_k, src_k, self.kv_page_bytes, rt.compute_stream)?;
        rt.copy_dtod_async(
            self.v_cache_base + dst_off,
            self.v_cache_base + src_off,
            self.kv_page_bytes,
            rt.compute_stream,
        )?;
        Ok(())
    }

    fn reset_all_seq_slots(&mut self) -> Result<(), ModelError> {
        for slot in &mut self.seq_slots {
            for pages in &mut slot.layer_pages {
                for h in pages.drain(..) {
                    self.kv_allocator.free_page(h)?;
                }
            }
            slot.clear_gpu_bt();
            slot.seq_len = 0;
        }
        let _ = self
            .kv_allocator
            .reclaim_empty_superblocks(&mut self.kv_arena);
        Ok(())
    }

    fn handles_to_spans(
        &self,
        handles: &[KvPageHandle],
    ) -> Result<Vec<PagedKvLayerSpan>, ModelError> {
        let mut spans = Vec::with_capacity(handles.len());
        for &h in handles {
            let k_ptr = self.kv_allocator.page_ptr(h)?;
            let off = k_ptr - self.k_cache_base;
            let v_ptr = self.v_cache_base + off;
            spans.push(PagedKvLayerSpan::new(k_ptr, v_ptr, self.kv_page_bytes));
        }
        Ok(spans)
    }

    fn layer_page_spans(
        &self,
        seq_slot: usize,
        page_idx: usize,
    ) -> Result<Vec<PagedKvLayerSpan>, ModelError> {
        let slot = &self.seq_slots[seq_slot];
        let mut spans = Vec::with_capacity(slot.layer_pages.len());
        for pages in &slot.layer_pages {
            let h = *pages.get(page_idx).ok_or_else(|| {
                ModelError::InvalidConfig(format!("KV page index {page_idx} out of range"))
            })?;
            let k_ptr = self.kv_allocator.page_ptr(h)?;
            let off = k_ptr - self.k_cache_base;
            let v_ptr = self.v_cache_base + off;
            spans.push(PagedKvLayerSpan::new(k_ptr, v_ptr, self.kv_page_bytes));
        }
        Ok(spans)
    }
}

pub struct DenseGqaModel {
    backend: Option<DenseGqaBackendState>,
    abl4_buf: GpuBuffer,
    abl4_slab: CuDevicePtr,
    abl4_bytes: usize,
    weights_buf: GpuBuffer,
    weights_slab: CuDevicePtr,
    warm_weights_bundle: Arc<WarmRamBundle>,
    warm_abl4_bundle: Arc<WarmRamBundle>,
    is_demoted: bool,
    gemm: Option<Arc<NvrtcGemmBackend>>,
    sm89_kernels: Option<Arc<Sm89Kernels>>,
    kernels: Option<Arc<KernelLibrary>>,
    rt: Arc<CudaRuntime>,
    config: ModelConfig,
    topology: ModelTopology,
    compute_dtype: DType,
    rope_interleaved: bool,
    rotary_dim: usize,
    weights_bytes: u64,
    embed_tokens: DenseWeightMatrix,
    final_norm: CuDevicePtr,
    lm_head: DenseWeightMatrix,
    layers: Vec<DenseGqaLayerPtrs>,
    abl4_layers: Vec<Abl4LayerPtrs>,
    cuda_graphs_enabled: bool,
}

impl Drop for DenseGqaModel {
    fn drop(&mut self) {
        let _ = self.rt.bind_current_thread();
        let _ = self.rt.blocking_sync_compute();
        let _ = self.rt.blocking_sync_copy();
        if let Some(ref mut state) = self.backend {
            state.invalidate_all_graphs(&self.rt);
        }
        self.backend = None;
    }
}

struct PlannedTensor {
    name: String,
    expected_shape: Vec<usize>,
    offset: usize,
    dst_bytes: usize,
}

impl DenseGqaModel {
    pub fn load_safetensors(
        rt: impl CudaRuntimeRef,
        st: &SafetensorsModel,
        config: ModelConfig,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let force_bf16 = !rt.caps().mxfp_block_tc;
        Self::load_safetensors_inner(rt, st, config, force_bf16)
    }

    fn load_safetensors_inner(
        rt: Arc<CudaRuntime>,
        st: &SafetensorsModel,
        mut config: ModelConfig,
        force_bf16: bool,
    ) -> Result<Self, ModelError> {
        let compute_dtype = if force_bf16 {
            match config.weight_dtype {
                DType::F32 | DType::Bf16 | DType::F16 => {
                    if config.kv_dtype != DType::Fp8E4m3 {
                        config.kv_dtype = DType::Bf16;
                    }
                    DType::Bf16
                }
                other => {
                    return Err(ModelError::InvalidConfig(format!(
                        "DenseGqaModel requires F32/F16/BF16 weights, got {other:?}"
                    )));
                }
            }
        } else {
            match config.weight_dtype {
                DType::F32 => DType::F32,
                DType::Bf16 | DType::F16 => DType::Bf16,
                other => {
                    return Err(ModelError::InvalidConfig(format!(
                        "DenseGqaModel requires F32/F16/BF16 weights, got {other:?}"
                    )));
                }
            }
        };
        let eb = elem_bytes(compute_dtype)?;
        let mat_wf = WeightFormat::from_dtype(compute_dtype);
        let pfx = &config.tensor_prefix;
        let h = config.hidden_size;
        let qd = config.q_dim();
        let kvd = config.kv_dim();
        let inter = config.intermediate_size;

        let mut planned: Vec<PlannedTensor> = Vec::new();
        let mut cursor = 0usize;

        let mut plan = |name: String, shape: Vec<usize>| -> Result<usize, ModelError> {
            let tref = st
                .get(&name)
                .ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
            if tref.desc.shape != shape {
                return Err(ModelError::ShapeMismatch(format!(
                    "tensor {name} expected shape {:?}, got {:?}",
                    shape, tref.desc.shape
                )));
            }
            let elems: usize = shape.iter().product();
            let dst_bytes = elems * eb;
            let off = align_up(cursor, TENSOR_ALIGN);
            cursor = off + dst_bytes;
            planned.push(PlannedTensor {
                name,
                expected_shape: shape,
                offset: off,
                dst_bytes,
            });
            Ok(off)
        };

        let off_embed = plan(
            format!("{pfx}embed_tokens.weight"),
            vec![config.vocab_size, h],
        )?;
        let off_final_norm = plan(format!("{pfx}norm.weight"), vec![h])?;
        let off_lm_head = if config.tie_word_embeddings {
            off_embed
        } else {
            let lm_name = if st.get("lm_head.weight").is_some() {
                "lm_head.weight".to_string()
            } else {
                format!("{pfx}lm_head.weight")
            };
            plan(lm_name, vec![config.vocab_size, h])?
        };

        struct LayerOffsets {
            input_norm: usize,
            post_attn_norm: usize,
            q_proj: usize,
            k_proj: usize,
            v_proj: usize,
            o_proj: usize,
            q_bias: Option<usize>,
            k_bias: Option<usize>,
            v_bias: Option<usize>,
            q_norm: Option<usize>,
            k_norm: Option<usize>,
            gate_proj: usize,
            up_proj: usize,
            down_proj: usize,
        }

        let mut layer_offs = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let lp = format!("{pfx}layers.{l}");
            let input_norm = plan(format!("{lp}.input_layernorm.weight"), vec![h])?;
            let post_attn_norm = plan(format!("{lp}.post_attention_layernorm.weight"), vec![h])?;
            let q_proj = plan(format!("{lp}.self_attn.q_proj.weight"), vec![qd, h])?;
            let k_proj = plan(format!("{lp}.self_attn.k_proj.weight"), vec![kvd, h])?;
            let v_proj = plan(format!("{lp}.self_attn.v_proj.weight"), vec![kvd, h])?;
            let o_proj = plan(format!("{lp}.self_attn.o_proj.weight"), vec![h, qd])?;
            let (q_bias, k_bias, v_bias) = if config.attention_bias {
                (
                    Some(plan(format!("{lp}.self_attn.q_proj.bias"), vec![qd])?),
                    Some(plan(format!("{lp}.self_attn.k_proj.bias"), vec![kvd])?),
                    Some(plan(format!("{lp}.self_attn.v_proj.bias"), vec![kvd])?),
                )
            } else {
                (None, None, None)
            };
            let (q_norm, k_norm) = if config.qk_norm {
                (
                    Some(plan(
                        format!("{lp}.self_attn.q_norm.weight"),
                        vec![config.head_dim],
                    )?),
                    Some(plan(
                        format!("{lp}.self_attn.k_norm.weight"),
                        vec![config.head_dim],
                    )?),
                )
            } else {
                (None, None)
            };
            let gate_proj = plan(format!("{lp}.mlp.gate_proj.weight"), vec![inter, h])?;
            let up_proj = plan(format!("{lp}.mlp.up_proj.weight"), vec![inter, h])?;
            let down_proj = plan(format!("{lp}.mlp.down_proj.weight"), vec![h, inter])?;
            layer_offs.push(LayerOffsets {
                input_norm,
                post_attn_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let total_bytes = align_up(cursor, TENSOR_ALIGN);
        let weights_buf = GpuBuffer::alloc_zeroed(&rt, total_bytes, rt.copy_stream)?;
        rt.blocking_sync_copy()?;
        let weights_slab = weights_buf.dev_ptr();
        let max_tensor_bytes = planned
            .iter()
            .map(|p| p.dst_bytes)
            .max()
            .unwrap_or(4096)
            .clamp(4096, 64 << 20);
        let mut stage_pinned =
            PinnedHostMmap::alloc_and_register(&rt, max_tensor_bytes, max_tensor_bytes)?;

        for pt in &planned {
            let _ = &pt.expected_shape;
            let tref = st.get(&pt.name).expect("checked during plan");
            let raw = st.read_tensor_bytes(&pt.name)?;
            let ready = convert_bytes_for_compute(&raw, tref.desc.dtype, compute_dtype)?;
            if ready.len() != pt.dst_bytes {
                return Err(ModelError::ShapeMismatch(format!(
                    "converted byte len mismatch for {}",
                    pt.name
                )));
            }
            let mut copied = 0usize;
            while copied < ready.len() {
                let take = (ready.len() - copied).min(stage_pinned.len());
                stage_pinned.copy_from_slice_at(0, &ready[copied..copied + take])?;
                rt.copy_htod_pinned_async(
                    weights_slab + (pt.offset + copied) as u64,
                    &stage_pinned,
                    0,
                    take,
                    rt.copy_stream,
                )?;
                rt.blocking_sync_copy()?;
                copied += take;
            }
        }
        drop(stage_pinned);

        let ptr_of = |off: usize| weights_slab + off as u64;
        let mat_of = |off: usize, rows: usize, cols: usize| DenseWeightMatrix {
            ptr: ptr_of(off),
            format: mat_wf,
            rows,
            cols,
            nvfp4_ggml_interleaved: false,
        };
        let layers = layer_offs
            .into_iter()
            .map(|lo| DenseGqaLayerPtrs {
                input_norm: ptr_of(lo.input_norm),
                post_attn_norm: ptr_of(lo.post_attn_norm),
                q_proj: mat_of(lo.q_proj, qd, h),
                k_proj: mat_of(lo.k_proj, kvd, h),
                v_proj: mat_of(lo.v_proj, kvd, h),
                o_proj: mat_of(lo.o_proj, h, qd),
                q_bias: lo.q_bias.map(ptr_of),
                k_bias: lo.k_bias.map(ptr_of),
                v_bias: lo.v_bias.map(ptr_of),
                q_norm: lo.q_norm.map(ptr_of),
                k_norm: lo.k_norm.map(ptr_of),
                gate_proj: mat_of(lo.gate_proj, inter, h),
                up_proj: mat_of(lo.up_proj, inter, h),
                down_proj: mat_of(lo.down_proj, h, inter),
            })
            .collect();

        let (_, page_tokens) = choose_dense_kv_page_geometry(&config, config.kv_dtype)?;
        let topology = build_dense_topology(&config, 2, page_tokens);
        let num_layers = config.num_layers;
        let rotary_dim = config.head_dim;
        let abl4_buf = GpuBuffer::empty(&rt);
        let warm_weights_bundle = WarmRamBundle::new_immutable(&rt);
        let warm_abl4_bundle = WarmRamBundle::new_mutable(&rt);
        Ok(Self {
            backend: None,
            abl4_buf,
            abl4_slab: 0,
            abl4_bytes: 0,
            weights_buf,
            weights_slab,
            warm_weights_bundle,
            warm_abl4_bundle,
            is_demoted: false,
            gemm: None,
            sm89_kernels: None,
            kernels: None,
            rt,
            embed_tokens: mat_of(off_embed, config.vocab_size, h),
            final_norm: ptr_of(off_final_norm),
            lm_head: mat_of(off_lm_head, config.vocab_size, h),
            config,
            topology,
            compute_dtype,
            rope_interleaved: false,
            rotary_dim,
            weights_bytes: total_bytes as u64,
            layers,
            abl4_layers: vec![Abl4LayerPtrs::default(); num_layers],
            cuda_graphs_enabled: true,
        })
    }

    pub fn load_gguf_path(
        rt: impl CudaRuntimeRef,
        path: impl AsRef<Path>,
        ctx_size: usize,
    ) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(path)?;
        Self::load_gguf(rt, &gguf, ctx_size)
    }

    pub fn load_gguf(
        rt: impl CudaRuntimeRef,
        gguf: &GgufFile,
        ctx_size: usize,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let for_sm89 = !rt.caps().mxfp_block_tc;
        Self::load_gguf_inner(rt, gguf, ctx_size, for_sm89, None)
    }

    fn load_gguf_inner(
        rt: Arc<CudaRuntime>,
        gguf: &GgufFile,
        ctx_size: usize,
        for_sm89: bool,
        kv_dtype_override: Option<DType>,
    ) -> Result<Self, ModelError> {
        let (mut config, primary_wf, rotary_dim, rope_interleaved) = if for_sm89 {
            sm89_gguf_dense_model_config(gguf, ctx_size)?
        } else {
            gguf_dense_model_config(gguf, ctx_size)?
        };
        let compute_dtype = if for_sm89 {
            DType::Bf16
        } else {
            match primary_wf {
                WeightFormat::F32 => DType::F32,
                WeightFormat::F16
                | WeightFormat::Bf16
                | WeightFormat::Q8_0
                | WeightFormat::Q4K
                | WeightFormat::Q5K
                | WeightFormat::Q6K
                | WeightFormat::Iq4Nl => DType::Bf16,
                other => {
                    return Err(ModelError::InvalidConfig(format!(
                        "DenseGqaModel::load_gguf unsupported primary format {other:?}"
                    )));
                }
            }
        };
        if !for_sm89 {
            config.weight_dtype = compute_dtype;
        }
        config.kv_dtype = match kv_dtype_override {
            Some(dt) => dt,
            None => compute_dtype,
        };
        let eb = elem_bytes(compute_dtype)?;
        let h = config.hidden_size;
        let qd = config.q_dim();
        let kvd = config.kv_dim();
        let inter = config.intermediate_size;
        let hd = config.head_dim;

        #[derive(Clone, Copy)]
        struct PlannedMatSpec {
            offset: usize,
            format: WeightFormat,
            rows: usize,
            cols: usize,
            nvfp4_ggml_interleaved: bool,
        }

        struct PlannedGgufTensor {
            name: String,
            rows: usize,
            cols: usize,
            offset: usize,
            dst_bytes: usize,
            keep_native: bool,
        }

        struct GgufPlanner<'a> {
            gguf: &'a GgufFile,
            eb: usize,
            compute_wf: WeightFormat,
            for_sm89: bool,
            cursor: usize,
            planned: Vec<PlannedGgufTensor>,
        }

        impl<'a> GgufPlanner<'a> {
            fn plan_mat(
                &mut self,
                name: String,
                rows: usize,
                cols: usize,
            ) -> Result<PlannedMatSpec, ModelError> {
                let meta = self
                    .gguf
                    .tensor_meta(&name)
                    .ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
                if meta.shape != [cols, rows] {
                    return Err(ModelError::ShapeMismatch(format!(
                        "GGUF tensor {name} expected shape [{cols}, {rows}], got {:?}",
                        meta.shape
                    )));
                }
                let nvfp4_ggml = meta.ggml_type == BASALT_TYPE_NVFP4_GGML;
                let keep_native = self.for_sm89
                    && can_keep_sm89_native_matrix(meta.weight_format, cols, nvfp4_ggml);
                let (dst_bytes, stored_wf) = if keep_native {
                    (
                        meta.weight_format.checked_matrix_bytes(rows, cols)?,
                        meta.weight_format,
                    )
                } else {
                    (rows * cols * self.eb, self.compute_wf)
                };
                let off = align_up(self.cursor, TENSOR_ALIGN);
                self.cursor = off + dst_bytes;
                self.planned.push(PlannedGgufTensor {
                    name,
                    rows,
                    cols,
                    offset: off,
                    dst_bytes,
                    keep_native,
                });
                Ok(PlannedMatSpec {
                    offset: off,
                    format: stored_wf,
                    rows,
                    cols,
                    nvfp4_ggml_interleaved: keep_native && nvfp4_ggml,
                })
            }

            fn plan_vec(&mut self, name: String, len: usize) -> Result<usize, ModelError> {
                let meta = self
                    .gguf
                    .tensor_meta(&name)
                    .ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
                let elems: usize = meta.shape.iter().product();
                if elems != len {
                    return Err(ModelError::ShapeMismatch(format!(
                        "GGUF vector {name} expected {len} elems, got {:?}",
                        meta.shape
                    )));
                }
                let dst_bytes = len * self.eb;
                let off = align_up(self.cursor, TENSOR_ALIGN);
                self.cursor = off + dst_bytes;
                self.planned.push(PlannedGgufTensor {
                    name,
                    rows: 1,
                    cols: len,
                    offset: off,
                    dst_bytes,
                    keep_native: false,
                });
                Ok(off)
            }
        }

        let mut planner = GgufPlanner {
            gguf,
            eb,
            compute_wf: WeightFormat::from_dtype(compute_dtype),
            for_sm89,
            cursor: 0,
            planned: Vec::new(),
        };

        let spec_embed = planner.plan_mat("token_embd.weight".to_string(), config.vocab_size, h)?;
        let off_final_norm = planner.plan_vec("output_norm.weight".to_string(), h)?;
        let spec_lm_head = if config.tie_word_embeddings {
            spec_embed
        } else {
            planner.plan_mat("output.weight".to_string(), config.vocab_size, h)?
        };

        struct GgufLayerSpecs {
            input_norm: usize,
            post_attn_norm: usize,
            q_proj: PlannedMatSpec,
            k_proj: PlannedMatSpec,
            v_proj: PlannedMatSpec,
            o_proj: PlannedMatSpec,
            q_bias: Option<usize>,
            k_bias: Option<usize>,
            v_bias: Option<usize>,
            q_norm: Option<usize>,
            k_norm: Option<usize>,
            gate_proj: PlannedMatSpec,
            up_proj: PlannedMatSpec,
            down_proj: PlannedMatSpec,
        }

        let mut layer_specs = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let lp = format!("blk.{l}");
            let input_norm = planner.plan_vec(format!("{lp}.attn_norm.weight"), h)?;
            let post_attn_norm = planner.plan_vec(format!("{lp}.ffn_norm.weight"), h)?;
            let q_proj = planner.plan_mat(format!("{lp}.attn_q.weight"), qd, h)?;
            let k_proj = planner.plan_mat(format!("{lp}.attn_k.weight"), kvd, h)?;
            let v_proj = planner.plan_mat(format!("{lp}.attn_v.weight"), kvd, h)?;
            let o_proj = planner.plan_mat(format!("{lp}.attn_output.weight"), h, qd)?;
            let (q_bias, k_bias, v_bias) = if config.attention_bias {
                (
                    Some(planner.plan_vec(format!("{lp}.attn_q.bias"), qd)?),
                    Some(planner.plan_vec(format!("{lp}.attn_k.bias"), kvd)?),
                    Some(planner.plan_vec(format!("{lp}.attn_v.bias"), kvd)?),
                )
            } else {
                (None, None, None)
            };
            let (q_norm, k_norm) = if config.qk_norm {
                (
                    Some(planner.plan_vec(format!("{lp}.attn_q_norm.weight"), hd)?),
                    Some(planner.plan_vec(format!("{lp}.attn_k_norm.weight"), hd)?),
                )
            } else {
                (None, None)
            };
            let gate_proj = planner.plan_mat(format!("{lp}.ffn_gate.weight"), inter, h)?;
            let up_proj = planner.plan_mat(format!("{lp}.ffn_up.weight"), inter, h)?;
            let down_proj = planner.plan_mat(format!("{lp}.ffn_down.weight"), h, inter)?;
            layer_specs.push(GgufLayerSpecs {
                input_norm,
                post_attn_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let total_bytes = align_up(planner.cursor, TENSOR_ALIGN);
        let planned = planner.planned;
        let weights_buf = GpuBuffer::alloc_zeroed(&rt, total_bytes, rt.copy_stream)?;
        rt.blocking_sync_copy()?;
        let weights_slab = weights_buf.dev_ptr();
        let max_tensor_bytes = planned
            .iter()
            .map(|p| p.dst_bytes)
            .max()
            .unwrap_or(4096)
            .clamp(4096, 64 << 20);
        let mut stage_pinned =
            PinnedHostMmap::alloc_and_register(&rt, max_tensor_bytes, max_tensor_bytes)?;

        for pt in &planned {
            let meta = gguf.tensor_meta(&pt.name).expect("checked during plan");
            let raw = gguf.read_tensor_bytes(&pt.name)?;
            let converted_buf;
            let ready: &[u8] = if pt.keep_native {
                &raw
            } else {
                converted_buf = convert_gguf_tensor_for_compute(
                    &raw,
                    meta.weight_format,
                    pt.rows,
                    pt.cols,
                    compute_dtype,
                )?;
                &converted_buf
            };
            if ready.len() != pt.dst_bytes {
                return Err(ModelError::ShapeMismatch(format!(
                    "GGUF byte len mismatch for {}: got {}, expected {}",
                    pt.name,
                    ready.len(),
                    pt.dst_bytes
                )));
            }
            let mut copied = 0usize;
            while copied < ready.len() {
                let take = (ready.len() - copied).min(stage_pinned.len());
                stage_pinned.copy_from_slice_at(0, &ready[copied..copied + take])?;
                rt.copy_htod_pinned_async(
                    weights_slab + (pt.offset + copied) as u64,
                    &stage_pinned,
                    0,
                    take,
                    rt.copy_stream,
                )?;
                rt.blocking_sync_copy()?;
                copied += take;
            }
        }
        drop(stage_pinned);

        let ptr_of = |off: usize| weights_slab + off as u64;
        let mat_of = |s: PlannedMatSpec| DenseWeightMatrix {
            ptr: ptr_of(s.offset),
            format: s.format,
            rows: s.rows,
            cols: s.cols,
            nvfp4_ggml_interleaved: s.nvfp4_ggml_interleaved,
        };
        let layers = layer_specs
            .into_iter()
            .map(|lo| DenseGqaLayerPtrs {
                input_norm: ptr_of(lo.input_norm),
                post_attn_norm: ptr_of(lo.post_attn_norm),
                q_proj: mat_of(lo.q_proj),
                k_proj: mat_of(lo.k_proj),
                v_proj: mat_of(lo.v_proj),
                o_proj: mat_of(lo.o_proj),
                q_bias: lo.q_bias.map(ptr_of),
                k_bias: lo.k_bias.map(ptr_of),
                v_bias: lo.v_bias.map(ptr_of),
                q_norm: lo.q_norm.map(ptr_of),
                k_norm: lo.k_norm.map(ptr_of),
                gate_proj: mat_of(lo.gate_proj),
                up_proj: mat_of(lo.up_proj),
                down_proj: mat_of(lo.down_proj),
            })
            .collect();

        let (_, page_tokens) = choose_dense_kv_page_geometry(&config, config.kv_dtype)?;
        let topology = build_dense_topology(&config, 2, page_tokens);
        let num_layers = config.num_layers;
        let abl4_buf = GpuBuffer::empty(&rt);
        let warm_weights_bundle = WarmRamBundle::new_immutable(&rt);
        let warm_abl4_bundle = WarmRamBundle::new_mutable(&rt);
        Ok(Self {
            backend: None,
            abl4_buf,
            abl4_slab: 0,
            abl4_bytes: 0,
            weights_buf,
            weights_slab,
            warm_weights_bundle,
            warm_abl4_bundle,
            is_demoted: false,
            gemm: None,
            sm89_kernels: None,
            kernels: None,
            rt,
            embed_tokens: mat_of(spec_embed),
            final_norm: ptr_of(off_final_norm),
            lm_head: mat_of(spec_lm_head),
            config,
            topology,
            compute_dtype,
            rope_interleaved,
            rotary_dim,
            weights_bytes: total_bytes as u64,
            layers,
            abl4_layers: vec![Abl4LayerPtrs::default(); num_layers],
            cuda_graphs_enabled: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_backend_gguf(
        rt: impl CudaRuntimeRef,
        kernels: Arc<KernelLibrary>,
        gemm: Arc<NvrtcGemmBackend>,
        broker: Option<&VramBroker>,
        gguf: &GgufFile,
        ctx_size: usize,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let mut model = Self::load_gguf_inner(rt, gguf, ctx_size, false, None)?;
        model.attach_runtime_backends(
            kernels,
            gemm,
            broker,
            max_batch_slots,
            kv_vram_budget_bytes,
        )?;
        Ok(model)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_backend_sm89_gguf(
        rt: impl CudaRuntimeRef,
        sm89_kernels: Arc<Sm89Kernels>,
        gemm: Arc<NvrtcGemmBackend>,
        broker: Option<&VramBroker>,
        gguf: &GgufFile,
        ctx_size: usize,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
    ) -> Result<Self, ModelError> {
        Self::open_backend_sm89_gguf_with_kv_dtype(
            rt,
            sm89_kernels,
            gemm,
            broker,
            gguf,
            ctx_size,
            max_batch_slots,
            kv_vram_budget_bytes,
            DType::Bf16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_backend_sm89_gguf_with_kv_dtype(
        rt: impl CudaRuntimeRef,
        sm89_kernels: Arc<Sm89Kernels>,
        gemm: Arc<NvrtcGemmBackend>,
        broker: Option<&VramBroker>,
        gguf: &GgufFile,
        ctx_size: usize,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
        kv_dtype: DType,
    ) -> Result<Self, ModelError> {
        if !matches!(kv_dtype, DType::Bf16 | DType::Fp8E4m3) {
            return Err(ModelError::InvalidConfig(format!(
                "DenseGqa SM89 KV cache supports Bf16 or Fp8E4m3, got {kv_dtype:?}"
            )));
        }
        let rt = rt.into_runtime_arc();
        let mut model = Self::load_gguf_inner(rt, gguf, ctx_size, true, Some(kv_dtype))?;
        model.attach_sm89_runtime_backends(
            sm89_kernels,
            gemm,
            broker,
            max_batch_slots,
            kv_vram_budget_bytes,
        )?;
        Ok(model)
    }

    pub fn open_backend_gguf_sm89_ptx(
        rt: impl CudaRuntimeRef,
        broker: Option<&VramBroker>,
        gguf: &GgufFile,
        ctx_size: usize,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
    ) -> Result<Self, ModelError> {
        Self::open_backend_gguf_sm89_ptx_with_kv_dtype(
            rt,
            broker,
            gguf,
            ctx_size,
            max_batch_slots,
            kv_vram_budget_bytes,
            DType::Bf16,
        )
    }

    pub fn open_backend_gguf_sm89_ptx_with_kv_dtype(
        rt: impl CudaRuntimeRef,
        broker: Option<&VramBroker>,
        gguf: &GgufFile,
        ctx_size: usize,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
        kv_dtype: DType,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let sm89 = Sm89Kernels::load_ptx_compute89(&rt, None)?;
        let gemm = Arc::new(NvrtcGemmBackend::new_sm89_ptx(&rt, None)?);
        Self::open_backend_sm89_gguf_with_kv_dtype(
            rt,
            sm89,
            gemm,
            broker,
            gguf,
            ctx_size,
            max_batch_slots,
            kv_vram_budget_bytes,
            kv_dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_backend(
        rt: impl CudaRuntimeRef,
        kernels: Arc<KernelLibrary>,
        gemm: Arc<NvrtcGemmBackend>,
        broker: Option<&VramBroker>,
        st: &SafetensorsModel,
        config: ModelConfig,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
    ) -> Result<Self, ModelError> {
        let mut model = Self::load_safetensors(rt, st, config)?;
        model.attach_runtime_backends(
            kernels,
            gemm,
            broker,
            max_batch_slots,
            kv_vram_budget_bytes,
        )?;
        Ok(model)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_backend_sm89(
        rt: impl CudaRuntimeRef,
        sm89_kernels: Arc<Sm89Kernels>,
        gemm: Arc<NvrtcGemmBackend>,
        broker: Option<&VramBroker>,
        st: &SafetensorsModel,
        config: ModelConfig,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
    ) -> Result<Self, ModelError> {
        let rt = rt.into_runtime_arc();
        let mut model = Self::load_safetensors_inner(rt, st, config, true)?;
        model.attach_sm89_runtime_backends(
            sm89_kernels,
            gemm,
            broker,
            max_batch_slots,
            kv_vram_budget_bytes,
        )?;
        Ok(model)
    }

    pub fn attach_runtime_backends(
        &mut self,
        kernels: Arc<KernelLibrary>,
        gemm: Arc<NvrtcGemmBackend>,
        broker: Option<&VramBroker>,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
    ) -> Result<(), ModelError> {
        let state = DenseGqaBackendState::new(
            &self.rt,
            broker,
            &self.config,
            self.compute_dtype,
            max_batch_slots,
            kv_vram_budget_bytes,
        )?;
        self.topology =
            build_dense_topology(&self.config, max_batch_slots.max(1), state.kv_page_tokens);
        self.kernels = Some(kernels);
        self.sm89_kernels = None;
        self.gemm = Some(gemm);
        self.backend = Some(state);
        Ok(())
    }

    pub fn attach_sm89_runtime_backends(
        &mut self,
        sm89_kernels: Arc<Sm89Kernels>,
        gemm: Arc<NvrtcGemmBackend>,
        broker: Option<&VramBroker>,
        max_batch_slots: usize,
        kv_vram_budget_bytes: Option<usize>,
    ) -> Result<(), ModelError> {
        if self.compute_dtype != DType::Bf16 {
            return Err(ModelError::InvalidConfig(format!(
                "DenseGqa SM89 backend requires BF16 compute_dtype, got {:?}",
                self.compute_dtype
            )));
        }
        if !matches!(self.config.kv_dtype, DType::Bf16 | DType::Fp8E4m3) {
            self.config.kv_dtype = DType::Bf16;
        }
        let state = DenseGqaBackendState::new(
            &self.rt,
            broker,
            &self.config,
            DType::Bf16,
            max_batch_slots,
            kv_vram_budget_bytes,
        )?;
        self.topology =
            build_dense_topology(&self.config, max_batch_slots.max(1), state.kv_page_tokens);
        self.kernels = None;
        self.sm89_kernels = Some(sm89_kernels);
        self.gemm = Some(gemm);
        self.backend = Some(state);
        Ok(())
    }

    fn ensure_backend_ready(&mut self) -> Result<(), ModelError> {
        if !self.rt.caps().mxfp_block_tc {
            if self.sm89_kernels.is_none() {
                self.sm89_kernels = Some(Sm89Kernels::load(&self.rt, None)?);
            }
            if !matches!(self.config.kv_dtype, DType::Bf16 | DType::Fp8E4m3) {
                self.config.kv_dtype = DType::Bf16;
            }
        } else if self.sm89_kernels.is_none() && self.kernels.is_none() {
            self.kernels = Some(Arc::new(KernelLibrary::load(&self.rt, None)?));
        }
        if self.gemm.is_none() {
            self.gemm = Some(Arc::new(NvrtcGemmBackend::new(&self.rt, None)?));
        }
        if self.backend.is_none() {
            let max_slots = self.topology.max_batch_slots.max(1);
            let state = DenseGqaBackendState::new(
                &self.rt,
                None,
                &self.config,
                self.compute_dtype,
                max_slots,
                None,
            )?;
            self.topology = build_dense_topology(&self.config, max_slots, state.kv_page_tokens);
            self.backend = Some(state);
        }
        Ok(())
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.rt
    }

    pub fn kernels(&self) -> Option<&Arc<KernelLibrary>> {
        self.kernels.as_ref()
    }

    pub fn sm89_kernels(&self) -> Option<&Arc<Sm89Kernels>> {
        self.sm89_kernels.as_ref()
    }

    pub fn is_sm89_backend(&self) -> bool {
        self.sm89_kernels.is_some()
    }

    pub fn gemm(&self) -> Option<&Arc<NvrtcGemmBackend>> {
        self.gemm.as_ref()
    }

    pub fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    pub fn weights_bytes(&self) -> u64 {
        self.weights_bytes
    }

    pub fn warm_ram_bundle(&self) -> &Arc<WarmRamBundle> {
        &self.warm_weights_bundle
    }

    pub fn warm_abl4_bundle(&self) -> Arc<WarmRamBundle> {
        Arc::clone(&self.warm_abl4_bundle)
    }

    fn ensure_not_demoted(&self) -> Result<(), ModelError> {
        if self.is_demoted {
            return Err(ModelError::InvalidConfig(
                "DenseGqaModel is demoted to warm RAM; promote before use".into(),
            ));
        }
        Ok(())
    }

    fn sliding_window_u32(&self) -> u32 {
        self.config
            .sliding_window
            .map_or(0, |w| u32::try_from(w).unwrap_or(u32::MAX))
    }

    pub fn primary_layer_weight_format(&self) -> WeightFormat {
        self.layers
            .first()
            .map_or(self.embed_tokens.format, |l| l.q_proj.format)
    }

    pub fn set_cuda_graphs_enabled(&mut self, enabled: bool) {
        self.cuda_graphs_enabled = enabled;
        if let Some(ref mut state) = self.backend {
            if !enabled {
                state.invalidate_all_graphs(&self.rt);
            }
            state.decode_graphs.set_enabled(enabled);
        }
    }

    pub fn cuda_graphs_enabled(&self) -> bool {
        self.cuda_graphs_enabled
    }

    pub fn decode_graph_stats(&self) -> (u64, u64) {
        self.backend.as_ref().map_or((0, 0), |s| {
            (s.decode_graphs.misses(), s.decode_graph_launches)
        })
    }

    fn has_active_abl4(&self) -> bool {
        self.abl4_layers
            .iter()
            .any(|l| l.attn_rank > 0 || l.mlp_rank > 0)
    }

    pub fn clear_abl4_self(&mut self) {
        if let Some(ref mut state) = self.backend {
            state.invalidate_all_graphs(&self.rt);
        }
        self.abl4_buf = GpuBuffer::empty(&self.rt);
        self.abl4_slab = 0;
        self.abl4_bytes = 0;
        self.warm_abl4_bundle.clear_shadow();
        for l in &mut self.abl4_layers {
            *l = Abl4LayerPtrs::default();
        }
    }

    pub fn clear_abl4(&mut self, _rt: &CudaRuntime) {
        self.clear_abl4_self();
    }

    pub fn load_abl4(
        &mut self,
        _rt: &CudaRuntime,
        abl: &Abl4File,
        scale: f32,
    ) -> Result<(), ModelError> {
        self.ensure_not_demoted()?;
        if abl.header.hidden_size != self.config.hidden_size {
            return Err(ModelError::ShapeMismatch(format!(
                "abl4 hidden_size {} != model hidden_size {}",
                abl.header.hidden_size, self.config.hidden_size
            )));
        }
        if let Some(ref mut state) = self.backend {
            state.invalidate_all_graphs(&self.rt);
        }
        let h = self.config.hidden_size;
        let mut cursor = 0usize;
        struct EntryPlan {
            layer: usize,
            rank: u32,
            u_off: usize,
            attn_s_off: Option<usize>,
            mlp_s_off: Option<usize>,
            u_cols: Vec<f32>,
            attn_scales: Vec<f32>,
            mlp_scales: Vec<f32>,
        }
        let mut entries = Vec::new();
        for layer in &abl.layers {
            if layer.layer_index >= self.config.num_layers || layer.rank == 0 {
                continue;
            }
            let r = layer.rank;
            let kmax = layer.max_rank;
            if r > kmax {
                return Err(ModelError::InvalidConfig(format!(
                    "abl4 layer {} rank {} exceeds max_rank {}",
                    layer.layer_index, r, kmax
                )));
            }
            for j in 0..r {
                for q in 0..r {
                    if j != q
                        && (layer.attn_matrix[j * kmax + q] != 0.0
                            || layer.mlp_matrix[j * kmax + q] != 0.0)
                    {
                        return Err(ModelError::InvalidConfig(format!(
                            "abl4 layer {} has non-zero off-diagonal entry at ({j}, {q})",
                            layer.layer_index
                        )));
                    }
                }
            }
            let mut u_cols = vec![0.0f32; r * h];
            for k in 0..r {
                for i in 0..h {
                    u_cols[k * h + i] = layer.basis[i * kmax + k];
                }
            }
            let attn_scales: Vec<f32> = (0..r)
                .map(|k| layer.attn_matrix[k * kmax + k] * scale)
                .collect();
            let mlp_scales: Vec<f32> = (0..r)
                .map(|k| layer.mlp_matrix[k * kmax + k] * scale)
                .collect();
            let has_attn = attn_scales.iter().any(|&v| v != 0.0);
            let has_mlp = mlp_scales.iter().any(|&v| v != 0.0);
            if !has_attn && !has_mlp {
                continue;
            }
            let u_off = align_up(cursor, TENSOR_ALIGN);
            cursor = u_off + u_cols.len() * 4;
            let attn_s_off = if has_attn {
                let off = align_up(cursor, TENSOR_ALIGN);
                cursor = off + attn_scales.len() * 4;
                Some(off)
            } else {
                None
            };
            let mlp_s_off = if has_mlp {
                let off = align_up(cursor, TENSOR_ALIGN);
                cursor = off + mlp_scales.len() * 4;
                Some(off)
            } else {
                None
            };
            entries.push(EntryPlan {
                layer: layer.layer_index,
                rank: r as u32,
                u_off,
                attn_s_off,
                mlp_s_off,
                u_cols,
                attn_scales,
                mlp_scales,
            });
        }
        if entries.is_empty() {
            self.clear_abl4_self();
            return Ok(());
        }
        let total = align_up(cursor, TENSOR_ALIGN);
        let slab_buf = GpuBuffer::alloc_zeroed(&self.rt, total, self.rt.copy_stream)?;
        self.rt.blocking_sync_copy()?;
        let slab = slab_buf.dev_ptr();
        for e in &entries {
            slab_buf.copy_from_slice_sync(e.u_off, &e.u_cols)?;
            if let Some(off) = e.attn_s_off {
                slab_buf.copy_from_slice_sync(off, &e.attn_scales)?;
            }
            if let Some(off) = e.mlp_s_off {
                slab_buf.copy_from_slice_sync(off, &e.mlp_scales)?;
            }
        }
        self.clear_abl4_self();
        self.abl4_buf = slab_buf;
        self.abl4_slab = slab;
        self.abl4_bytes = total;
        for e in entries {
            let lp = &mut self.abl4_layers[e.layer];
            if let Some(off) = e.attn_s_off {
                lp.attn_u = slab + e.u_off as u64;
                lp.attn_scales = slab + off as u64;
                lp.attn_rank = e.rank;
            }
            if let Some(off) = e.mlp_s_off {
                lp.mlp_u = slab + e.u_off as u64;
                lp.mlp_scales = slab + off as u64;
                lp.mlp_rank = e.rank;
            }
        }
        Ok(())
    }

    pub fn free_weights(&mut self, _rt: &CudaRuntime) {
        if let Some(ref mut state) = self.backend {
            state.invalidate_all_graphs(&self.rt);
        }
        self.backend = None;
        self.clear_abl4_self();
        self.weights_buf = GpuBuffer::empty(&self.rt);
        self.weights_slab = 0;
        self.is_demoted = false;
        self.warm_weights_bundle.clear_shadow();
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_proj(
        &self,
        rt: &CudaRuntime,
        kernels: &KernelLibrary,
        gemm: &NvrtcGemmBackend,
        x: CuDevicePtr,
        w: DenseWeightMatrix,
        y: CuDevicePtr,
        m: usize,
        n: usize,
        k: usize,
        enable_pdl: bool,
    ) -> Result<(), ModelError> {
        if self.compute_dtype == DType::Bf16 && m <= 4 {
            kernels.decode_gemv(
                rt.compute_stream,
                DecodeGemvParams {
                    x,
                    w: w.ptr,
                    y,
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    weight_dtype: DType::Bf16,
                    out_dtype: DType::Bf16,
                    enable_pdl,
                },
            )?;
        } else {
            gemm.matmul_nt(
                rt.compute_stream,
                GemmOp {
                    m,
                    n,
                    k,
                    a: x,
                    b: w.ptr,
                    c: y,
                    dtype: self.compute_dtype,
                },
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_forward_chunks(
        &self,
        rt: &CudaRuntime,
        kernels: &KernelLibrary,
        gemm: &NvrtcGemmBackend,
        scratch: &DenseGqaScratch,
        tokens: &[u32],
        past_len: usize,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        layer_block_tables: &[Vec<u32>],
        kv_page_tokens: usize,
        kv_dtype: DType,
        tap: &mut EagerDebugTap,
    ) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "forward_tokens requires at least 1 token".to_string(),
            ));
        }
        if layer_block_tables.len() != self.config.num_layers {
            return Err(ModelError::InvalidConfig(format!(
                "layer_block_tables len {} != num_layers {}",
                layer_block_tables.len(),
                self.config.num_layers
            )));
        }

        let needed_pages = (past_len + tokens.len()).div_ceil(kv_page_tokens);
        if needed_pages > scratch.max_pages_per_layer {
            return Err(ModelError::InvalidConfig(format!(
                "needed_pages {needed_pages} exceeds scratch capacity {}",
                scratch.max_pages_per_layer
            )));
        }

        let mut flat_bt = vec![0u32; self.config.num_layers * scratch.max_pages_per_layer];
        for (l, bt) in layer_block_tables.iter().enumerate() {
            if bt.len() < needed_pages {
                return Err(ModelError::InvalidConfig(format!(
                    "layer {l} block_table len {} < needed_pages {needed_pages}",
                    bt.len()
                )));
            }
            let dst_off = l * scratch.max_pages_per_layer;
            flat_bt[dst_off..dst_off + needed_pages].copy_from_slice(&bt[..needed_pages]);
        }
        rt.copy_htod_slice_async(scratch.block_tables, &flat_bt, rt.compute_stream)?;

        let eb = elem_bytes(self.compute_dtype)?;
        let h = self.config.hidden_size;
        let qd = self.config.q_dim();
        let kvd = self.config.kv_dim();
        let inter = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps as f32;
        let rope_theta = self.config.rope_theta as f32;
        let attn_scale = 1.0f32 / (self.config.head_dim as f32).sqrt();
        let enable_pdl = rt.caps().pdl;

        if tap.is_enabled() {
            tap.clear();
        }

        let mut cur_past = past_len;
        let total_tokens = tokens.len();
        let mut offset = 0usize;
        while offset < total_tokens {
            let chunk_len = (total_tokens - offset).min(scratch.max_tokens);
            let is_last_chunk = offset + chunk_len == total_tokens;
            let chunk = &tokens[offset..offset + chunk_len];
            rt.copy_htod_slice_async(scratch.token_ids, chunk, rt.compute_stream)?;

            kernels.embed_lookup(
                rt.compute_stream,
                EmbedLookupParams {
                    table: self.embed_tokens.ptr,
                    token_ids: scratch.token_ids,
                    out: scratch.hidden_a,
                    num_tokens: chunk_len as u32,
                    hidden_size: h as u32,
                    vocab_size: self.config.vocab_size as u32,
                    table_dtype: self.compute_dtype,
                    out_dtype: self.compute_dtype,
                },
            )?;

            kernels.rmsnorm(
                rt.compute_stream,
                RmsNormParams {
                    x: scratch.hidden_a,
                    weight: self.layers[0].input_norm,
                    out: scratch.norm_x,
                    residual_in: 0,
                    residual_out: 0,
                    abl_u: 0,
                    abl_scales: 0,
                    rows: chunk_len as u32,
                    hidden_size: h as u32,
                    abl_rank: 0,
                    eps,
                    dtype: self.compute_dtype,
                    enable_pdl,
                },
            )?;

            for l in 0..self.config.num_layers {
                let lp = &self.layers[l];
                let abl = &self.abl4_layers[l];
                let bt_ptr = scratch.block_tables + (l * scratch.max_pages_per_layer * 4) as u64;

                self.linear_proj(
                    rt,
                    kernels,
                    gemm,
                    scratch.norm_x,
                    lp.q_proj,
                    scratch.q,
                    chunk_len,
                    qd,
                    h,
                    enable_pdl,
                )?;
                self.linear_proj(
                    rt,
                    kernels,
                    gemm,
                    scratch.norm_x,
                    lp.k_proj,
                    scratch.k,
                    chunk_len,
                    kvd,
                    h,
                    enable_pdl,
                )?;
                self.linear_proj(
                    rt,
                    kernels,
                    gemm,
                    scratch.norm_x,
                    lp.v_proj,
                    scratch.v,
                    chunk_len,
                    kvd,
                    h,
                    enable_pdl,
                )?;

                if let Some(qb) = lp.q_bias {
                    kernels.add_bias(
                        rt.compute_stream,
                        AddBiasParams {
                            x: scratch.q,
                            bias: qb,
                            rows: chunk_len as u32,
                            cols: qd as u32,
                            dtype: self.compute_dtype,
                            enable_pdl,
                        },
                    )?;
                }
                if let Some(kb) = lp.k_bias {
                    kernels.add_bias(
                        rt.compute_stream,
                        AddBiasParams {
                            x: scratch.k,
                            bias: kb,
                            rows: chunk_len as u32,
                            cols: kvd as u32,
                            dtype: self.compute_dtype,
                            enable_pdl,
                        },
                    )?;
                }
                if let Some(vb) = lp.v_bias {
                    kernels.add_bias(
                        rt.compute_stream,
                        AddBiasParams {
                            x: scratch.v,
                            bias: vb,
                            rows: chunk_len as u32,
                            cols: kvd as u32,
                            dtype: self.compute_dtype,
                            enable_pdl,
                        },
                    )?;
                }

                if let (Some(qn), Some(kn)) = (lp.q_norm, lp.k_norm) {
                    kernels.rmsnorm(
                        rt.compute_stream,
                        RmsNormParams {
                            x: scratch.q,
                            weight: qn,
                            out: scratch.q,
                            residual_in: 0,
                            residual_out: 0,
                            abl_u: 0,
                            abl_scales: 0,
                            rows: (chunk_len * self.config.num_q_heads) as u32,
                            hidden_size: self.config.head_dim as u32,
                            abl_rank: 0,
                            eps,
                            dtype: self.compute_dtype,
                            enable_pdl,
                        },
                    )?;
                    kernels.rmsnorm(
                        rt.compute_stream,
                        RmsNormParams {
                            x: scratch.k,
                            weight: kn,
                            out: scratch.k,
                            residual_in: 0,
                            residual_out: 0,
                            abl_u: 0,
                            abl_scales: 0,
                            rows: (chunk_len * self.config.num_kv_heads) as u32,
                            hidden_size: self.config.head_dim as u32,
                            abl_rank: 0,
                            eps,
                            dtype: self.compute_dtype,
                            enable_pdl,
                        },
                    )?;
                }

                kernels.rope_inplace(
                    rt.compute_stream,
                    RopeParams {
                        q: scratch.q,
                        k: scratch.k,
                        positions: 0,
                        num_tokens: chunk_len as u32,
                        num_q_heads: self.config.num_q_heads as u32,
                        num_kv_heads: self.config.num_kv_heads as u32,
                        head_dim: self.config.head_dim as u32,
                        rotary_dim: self.rotary_dim as u32,
                        pos_offset: cur_past as i32,
                        rope_theta,
                        interleaved: self.rope_interleaved,
                        dtype: self.compute_dtype,
                        enable_pdl,
                    },
                )?;

                kernels.kv_cache_append(
                    rt.compute_stream,
                    KvAppendParams {
                        k_in: scratch.k,
                        v_in: scratch.v,
                        k_cache,
                        v_cache,
                        block_table: bt_ptr,
                        num_tokens: chunk_len as u32,
                        num_kv_heads: self.config.num_kv_heads as u32,
                        head_dim: self.config.head_dim as u32,
                        page_size: kv_page_tokens as u32,
                        start_pos: cur_past as u32,
                        in_dtype: self.compute_dtype,
                        cache_dtype: kv_dtype,
                        k_scale: 1.0,
                        v_scale: 1.0,
                    },
                )?;

                kernels.paged_gqa_attention(
                    rt.compute_stream,
                    PagedAttentionParams {
                        q: scratch.q,
                        k_cache,
                        v_cache,
                        block_table: bt_ptr,
                        out: scratch.attn_out,
                        q_len: chunk_len as u32,
                        past_len: cur_past as u32,
                        total_kv_len: (cur_past + chunk_len) as u32,
                        num_q_heads: self.config.num_q_heads as u32,
                        num_kv_heads: self.config.num_kv_heads as u32,
                        head_dim: self.config.head_dim as u32,
                        page_size: kv_page_tokens as u32,
                        scale: attn_scale,
                        k_scale: 1.0,
                        v_scale: 1.0,
                        causal: true,
                        sliding_window: self.sliding_window_u32(),
                        qo_dtype: self.compute_dtype,
                        kv_dtype,
                        enable_pdl,
                    },
                )?;

                self.linear_proj(
                    rt,
                    kernels,
                    gemm,
                    scratch.attn_out,
                    lp.o_proj,
                    scratch.attn_proj,
                    chunk_len,
                    h,
                    qd,
                    enable_pdl,
                )?;

                kernels.rmsnorm(
                    rt.compute_stream,
                    RmsNormParams {
                        x: scratch.attn_proj,
                        weight: lp.post_attn_norm,
                        out: scratch.norm_x,
                        residual_in: scratch.hidden_a,
                        residual_out: scratch.hidden_b,
                        abl_u: abl.attn_u,
                        abl_scales: abl.attn_scales,
                        rows: chunk_len as u32,
                        hidden_size: h as u32,
                        abl_rank: abl.attn_rank,
                        eps,
                        dtype: self.compute_dtype,
                        enable_pdl,
                    },
                )?;

                self.linear_proj(
                    rt,
                    kernels,
                    gemm,
                    scratch.norm_x,
                    lp.gate_proj,
                    scratch.gate,
                    chunk_len,
                    inter,
                    h,
                    enable_pdl,
                )?;
                self.linear_proj(
                    rt,
                    kernels,
                    gemm,
                    scratch.norm_x,
                    lp.up_proj,
                    scratch.up,
                    chunk_len,
                    inter,
                    h,
                    enable_pdl,
                )?;

                kernels.swiglu(
                    rt.compute_stream,
                    SwigluParams {
                        gate: scratch.gate,
                        up: scratch.up,
                        out: scratch.gate,
                        n: (chunk_len * inter) as u32,
                        dtype: self.compute_dtype,
                        enable_pdl,
                    },
                )?;

                self.linear_proj(
                    rt,
                    kernels,
                    gemm,
                    scratch.gate,
                    lp.down_proj,
                    scratch.mlp_out,
                    chunk_len,
                    h,
                    inter,
                    enable_pdl,
                )?;

                let next_norm_w = if l + 1 < self.config.num_layers {
                    self.layers[l + 1].input_norm
                } else {
                    self.final_norm
                };
                kernels.rmsnorm(
                    rt.compute_stream,
                    RmsNormParams {
                        x: scratch.mlp_out,
                        weight: next_norm_w,
                        out: scratch.norm_x,
                        residual_in: scratch.hidden_b,
                        residual_out: scratch.hidden_a,
                        abl_u: abl.mlp_u,
                        abl_scales: abl.mlp_scales,
                        rows: chunk_len as u32,
                        hidden_size: h as u32,
                        abl_rank: abl.mlp_rank,
                        eps,
                        dtype: self.compute_dtype,
                        enable_pdl,
                    },
                )?;

                if is_last_chunk {
                    let last_row_ptr = scratch.hidden_a + ((chunk_len - 1) * h * eb) as u64;
                    tap.tap_if_enabled(
                        rt,
                        rt.compute_stream,
                        TapRequest {
                            layer: l,
                            label: "hidden",
                            dtype: self.compute_dtype,
                            shape: &[h],
                            ptr: last_row_ptr,
                            byte_len: h * eb,
                        },
                    )?;
                }
            }

            if is_last_chunk {
                let last_norm_ptr = scratch.norm_x + ((chunk_len - 1) * h * eb) as u64;
                if self.compute_dtype == DType::Bf16 {
                    kernels.decode_gemv(
                        rt.compute_stream,
                        DecodeGemvParams {
                            x: last_norm_ptr,
                            w: self.lm_head.ptr,
                            y: scratch.logits_f32,
                            m: 1,
                            n: self.config.vocab_size as u32,
                            k: h as u32,
                            weight_dtype: DType::Bf16,
                            out_dtype: DType::F32,
                            enable_pdl,
                        },
                    )?;
                } else {
                    gemm.matmul_nt(
                        rt.compute_stream,
                        GemmOp {
                            m: 1,
                            n: self.config.vocab_size,
                            k: h,
                            a: last_norm_ptr,
                            b: self.lm_head.ptr,
                            c: scratch.logits_f32,
                            dtype: DType::F32,
                        },
                    )?;
                }
            }

            cur_past += chunk_len;
            offset += chunk_len;
        }
        Ok(())
    }

    fn launch_embed_sm89(
        &self,
        sm89: &Sm89Kernels,
        stream: CuStream,
        token_ids: CuDevicePtr,
        out: CuDevicePtr,
        num_tokens: usize,
    ) -> Result<(), ModelError> {
        let p = Sm89EmbedLookupParams {
            table: self.embed_tokens.ptr,
            token_ids,
            out,
            num_tokens: num_tokens as u32,
            hidden_size: self.config.hidden_size as u32,
            vocab_size: self.config.vocab_size as u32,
        };
        match self.embed_tokens.format {
            WeightFormat::Bf16 => sm89.launch_embed_lookup_bf16(stream, p)?,
            WeightFormat::F16 => sm89.launch_embed_lookup_f16(stream, p)?,
            WeightFormat::Q8_0 => sm89.launch_embed_lookup_q8_0(stream, p)?,
            WeightFormat::Q4K => sm89.launch_embed_lookup_q4_k(stream, p)?,
            WeightFormat::Q5K => sm89.launch_embed_lookup_q5_k(stream, p)?,
            WeightFormat::Q6K => sm89.launch_embed_lookup_q6_k(stream, p)?,
            WeightFormat::MxFp4 => sm89.launch_embed_lookup_mxfp4(stream, p)?,
            WeightFormat::NvFp4 => sm89.launch_embed_lookup_nvfp4(
                stream,
                Sm89NvFp4EmbedLookupParams {
                    table: self.embed_tokens.ptr,
                    token_ids,
                    out,
                    num_tokens: num_tokens as u32,
                    hidden_size: self.config.hidden_size as u32,
                    vocab_size: self.config.vocab_size as u32,
                    ggml_interleaved: self.embed_tokens.nvfp4_ggml_interleaved,
                    w_scale: 1.0,
                },
            )?,
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported SM89 embed_tokens format {other:?}"
                )));
            }
        }
        Ok(())
    }

    fn launch_gemv_sm89(
        sm89: &Sm89Kernels,
        stream: CuStream,
        x: CuDevicePtr,
        w: DenseWeightMatrix,
        y: CuDevicePtr,
        m: usize,
        y_dtype: DType,
    ) -> Result<(), ModelError> {
        let p = Sm89GemvParams {
            x,
            w: w.ptr,
            y,
            m: m as u32,
            n: w.rows as u32,
            k: w.cols as u32,
            x_dtype: DType::Bf16,
            y_dtype,
        };
        match w.format {
            WeightFormat::Bf16 => sm89.launch_gemv_bf16(stream, p)?,
            WeightFormat::F16 => sm89.launch_gemv_f16(stream, p)?,
            WeightFormat::Q8_0 => sm89.launch_gemv_q8_0(stream, p)?,
            WeightFormat::Q4K => sm89.launch_gemv_q4_k(stream, p)?,
            WeightFormat::Q5K => sm89.launch_gemv_q5_k(stream, p)?,
            WeightFormat::Q6K => sm89.launch_gemv_q6_k(stream, p)?,
            WeightFormat::MxFp4 => sm89.launch_gemv_mxfp4(stream, p)?,
            WeightFormat::NvFp4 => sm89.launch_gemv_nvfp4(
                stream,
                Sm89NvFp4GemvParams {
                    x,
                    w: w.ptr,
                    y,
                    m: m as u32,
                    n: w.rows as u32,
                    k: w.cols as u32,
                    x_dtype: DType::Bf16,
                    y_dtype,
                    ggml_interleaved: w.nvfp4_ggml_interleaved,
                    w_scale: 1.0,
                },
            )?,
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported SM89 GEMV weight format {other:?}"
                )));
            }
        }
        Ok(())
    }

    fn launch_gate_up_swiglu_sm89(
        sm89: &Sm89Kernels,
        stream: CuStream,
        x: CuDevicePtr,
        gate: DenseWeightMatrix,
        up: DenseWeightMatrix,
        out: CuDevicePtr,
    ) -> Result<(), ModelError> {
        let p = Sm89GateUpSwigluParams {
            x,
            w_gate: gate.ptr,
            w_up: up.ptr,
            out,
            n: gate.rows as u32,
            k: gate.cols as u32,
            x_dtype: DType::Bf16,
        };
        match gate.format {
            WeightFormat::Bf16 => sm89.launch_gemv_gate_up_swiglu_bf16(stream, p)?,
            WeightFormat::F16 => sm89.launch_gemv_gate_up_swiglu_f16(stream, p)?,
            WeightFormat::Q8_0 => sm89.launch_gemv_gate_up_swiglu_q8_0(stream, p)?,
            WeightFormat::Q4K => sm89.launch_gemv_gate_up_swiglu_q4_k(stream, p)?,
            WeightFormat::Q5K => sm89.launch_gemv_gate_up_swiglu_q5_k(stream, p)?,
            WeightFormat::Q6K => sm89.launch_gemv_gate_up_swiglu_q6_k(stream, p)?,
            WeightFormat::MxFp4 => sm89.launch_gemv_gate_up_swiglu_mxfp4(stream, p)?,
            WeightFormat::NvFp4 => sm89.launch_gemv_gate_up_swiglu_nvfp4(
                stream,
                Sm89NvFp4GateUpSwigluParams {
                    x,
                    w_gate: gate.ptr,
                    w_up: up.ptr,
                    out,
                    n: gate.rows as u32,
                    k: gate.cols as u32,
                    x_dtype: DType::Bf16,
                    ggml_interleaved: gate.nvfp4_ggml_interleaved,
                    w_scale: 1.0,
                },
            )?,
            other => {
                return Err(ModelError::InvalidConfig(format!(
                    "unsupported SM89 GateUpSwiGLU weight format {other:?}"
                )));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_proj_sm89(
        &self,
        sm89: &Sm89Kernels,
        gemm: &NvrtcGemmBackend,
        scratch: &DenseGqaScratch,
        stream: CuStream,
        x: CuDevicePtr,
        w: DenseWeightMatrix,
        y: CuDevicePtr,
        m: usize,
    ) -> Result<(), ModelError> {
        if m <= 8 {
            return Self::launch_gemv_sm89(sm89, stream, x, w, y, m, DType::Bf16);
        }
        match w.format {
            WeightFormat::Bf16 => {
                gemm.matmul_nt(
                    stream,
                    GemmOp {
                        m,
                        n: w.rows,
                        k: w.cols,
                        a: x,
                        b: w.ptr,
                        c: y,
                        dtype: DType::Bf16,
                    },
                )?;
            }
            WeightFormat::F16 => {
                sm89.launch_cvt_bf16_to_f16(stream, x, scratch.act_f16, (m * w.cols) as u32)?;
                gemm.matmul_ex(
                    stream,
                    GemmExOp {
                        m,
                        n: w.rows,
                        k: w.cols,
                        a: scratch.act_f16,
                        b: w.ptr,
                        c: 0,
                        d: y,
                        a_dtype: DType::F16,
                        b_dtype: DType::F16,
                        c_dtype: DType::Bf16,
                        d_dtype: DType::Bf16,
                        trans_a: false,
                        trans_b: true,
                        alpha: 1.0,
                        beta: 0.0,
                        a_scale: None,
                        b_scale: None,
                        d_scale: None,
                    },
                )?;
            }
            wf => {
                let deq_p = Sm89DequantParams {
                    w: w.ptr,
                    dst: scratch.dequant_w,
                    row_start: 0,
                    num_rows: w.rows as u32,
                    k: w.cols as u32,
                    dst_f16: false,
                };
                match wf {
                    WeightFormat::Q8_0 => sm89.launch_dequant_q8_0(stream, deq_p)?,
                    WeightFormat::Q4K => sm89.launch_dequant_q4_k(stream, deq_p)?,
                    WeightFormat::Q5K => sm89.launch_dequant_q5_k(stream, deq_p)?,
                    WeightFormat::Q6K => sm89.launch_dequant_q6_k(stream, deq_p)?,
                    WeightFormat::MxFp4 => sm89.launch_dequant_mxfp4(stream, deq_p)?,
                    WeightFormat::NvFp4 => sm89.launch_dequant_nvfp4(
                        stream,
                        Sm89NvFp4DequantParams {
                            w: w.ptr,
                            dst: scratch.dequant_w,
                            row_start: 0,
                            num_rows: w.rows as u32,
                            k: w.cols as u32,
                            dst_f16: false,
                            ggml_interleaved: w.nvfp4_ggml_interleaved,
                            w_scale: 1.0,
                        },
                    )?,
                    other => {
                        return Err(ModelError::InvalidConfig(format!(
                            "unsupported SM89 prefill dequant weight format {other:?}"
                        )));
                    }
                }
                gemm.matmul_nt(
                    stream,
                    GemmOp {
                        m,
                        n: w.rows,
                        k: w.cols,
                        a: x,
                        b: scratch.dequant_w,
                        c: y,
                        dtype: DType::Bf16,
                    },
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_sm89_chunk_ops(
        &self,
        sm89: &Sm89Kernels,
        gemm: &NvrtcGemmBackend,
        scratch: &DenseGqaScratch,
        stream: CuStream,
        token_ids_ptr: CuDevicePtr,
        bt_base_ptr: CuDevicePtr,
        step_meta_ptr: Option<CuDevicePtr>,
        chunk_len: usize,
        cur_past: usize,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        kv_page_tokens: usize,
        kv_dtype: DType,
        is_last_chunk: bool,
        for_graph: bool,
        rt_for_tap: Option<&CudaRuntime>,
        mut tap: Option<&mut EagerDebugTap>,
    ) -> Result<(), ModelError> {
        let eb = 2usize;
        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps as f32;
        let rope_theta = self.config.rope_theta as f32;
        let attn_scale = 1.0f32 / (self.config.head_dim as f32).sqrt();
        let is_fp8_kv = kv_dtype == DType::Fp8E4m3;

        self.launch_embed_sm89(sm89, stream, token_ids_ptr, scratch.hidden_a, chunk_len)?;

        sm89.launch_rmsnorm_f32_bf16(
            stream,
            Sm89RmsNormParams {
                x: scratch.hidden_a,
                weight: self.layers[0].input_norm,
                out: scratch.norm_x,
                rows: chunk_len as u32,
                hidden_size: h as u32,
                x_is_bf16: true,
                w_is_bf16: true,
                eps,
            },
        )?;

        for l in 0..self.config.num_layers {
            let lp = &self.layers[l];
            let abl = &self.abl4_layers[l];
            if abl.attn_rank > 0 || abl.mlp_rank > 0 {
                return Err(ModelError::InvalidConfig(
                    "ABL4 projection is not supported on SM89 DenseGqa path".to_string(),
                ));
            }
            let bt_ptr = bt_base_ptr + (l * scratch.max_pages_per_layer * 4) as u64;

            self.linear_proj_sm89(
                sm89,
                gemm,
                scratch,
                stream,
                scratch.norm_x,
                lp.q_proj,
                scratch.q,
                chunk_len,
            )?;
            self.linear_proj_sm89(
                sm89,
                gemm,
                scratch,
                stream,
                scratch.norm_x,
                lp.k_proj,
                scratch.k,
                chunk_len,
            )?;
            self.linear_proj_sm89(
                sm89,
                gemm,
                scratch,
                stream,
                scratch.norm_x,
                lp.v_proj,
                scratch.v,
                chunk_len,
            )?;

            let qkv_prep = Sm89QkNormRopeKvAppendParams {
                q_io: scratch.q,
                k_in: scratch.k,
                v_in: scratch.v,
                q_bias: lp.q_bias,
                k_bias: lp.k_bias,
                v_bias: lp.v_bias,
                q_norm: lp.q_norm,
                k_norm: lp.k_norm,
                k_cache,
                v_cache,
                block_table: Some(bt_ptr),
                step_meta: step_meta_ptr,
                num_tokens: chunk_len as u32,
                num_q_heads: self.config.num_q_heads as u32,
                num_kv_heads: self.config.num_kv_heads as u32,
                head_dim: self.config.head_dim as u32,
                rotary_dim: self.rotary_dim as u32,
                page_size: kv_page_tokens as u32,
                start_pos: cur_past as u32,
                norm_w_is_bf16: true,
                interleaved: self.rope_interleaved,
                eps,
                rope_theta,
                k_scale: 1.0,
                v_scale: 1.0,
            };
            if is_fp8_kv {
                sm89.launch_qk_norm_rope_kv_append_fp8(stream, qkv_prep)?;
            } else {
                sm89.launch_qk_norm_rope_kv_append_bf16(stream, qkv_prep)?;
            }

            let total_kv = (cur_past + chunk_len) as u32;
            let sliding_window = self.sliding_window_u32();
            if chunk_len <= 8 {
                let eff_kv = if !for_graph && sliding_window > 0 {
                    total_kv.min(sliding_window)
                } else {
                    total_kv
                };
                let splits =
                    choose_sm89_decode_splits(self.config.num_q_heads as u32, eff_kv, for_graph);
                let dec_p = Sm89FlashAttnSplitKParams {
                    q: scratch.q,
                    k_cache,
                    v_cache,
                    block_table: Some(bt_ptr),
                    step_meta: step_meta_ptr,
                    partial_ml: (splits > 1).then_some(scratch.splitk_ml),
                    partial_o: (splits > 1).then_some(scratch.splitk_o),
                    out: scratch.attn_out,
                    q_len: chunk_len as u32,
                    past_len: cur_past as u32,
                    total_kv_len: total_kv,
                    num_q_heads: self.config.num_q_heads as u32,
                    num_kv_heads: self.config.num_kv_heads as u32,
                    head_dim: self.config.head_dim as u32,
                    page_size: kv_page_tokens as u32,
                    num_splits: splits,
                    scale: attn_scale,
                    k_scale: 1.0,
                    v_scale: 1.0,
                    causal: true,
                };
                if is_fp8_kv {
                    sm89.launch_flash_attn_decode_splitk_fp8_window(stream, dec_p, sliding_window)?;
                } else {
                    sm89.launch_flash_attn_decode_splitk_bf16_window(
                        stream,
                        dec_p,
                        sliding_window,
                    )?;
                }
            } else if is_fp8_kv {
                sm89.launch_flash_attn_prefill_fp8_window(
                    stream,
                    Sm89FlashAttnFp8PrefillParams {
                        q: scratch.q,
                        k_cache,
                        v_cache,
                        block_table: Some(bt_ptr),
                        out: scratch.attn_out,
                        q_len: chunk_len as u32,
                        past_len: cur_past as u32,
                        total_kv_len: total_kv,
                        num_q_heads: self.config.num_q_heads as u32,
                        num_kv_heads: self.config.num_kv_heads as u32,
                        head_dim: self.config.head_dim as u32,
                        page_size: kv_page_tokens as u32,
                        scale: attn_scale,
                        k_scale: 1.0,
                        v_scale: 1.0,
                        causal: true,
                    },
                    sliding_window,
                )?;
            } else {
                sm89.launch_flash_attn_prefill_bf16_window(
                    stream,
                    Sm89FlashAttnParams {
                        q: scratch.q,
                        k_cache,
                        v_cache,
                        block_table: Some(bt_ptr),
                        out: scratch.attn_out,
                        q_len: chunk_len as u32,
                        past_len: cur_past as u32,
                        total_kv_len: total_kv,
                        num_q_heads: self.config.num_q_heads as u32,
                        num_kv_heads: self.config.num_kv_heads as u32,
                        head_dim: self.config.head_dim as u32,
                        page_size: kv_page_tokens as u32,
                        scale: attn_scale,
                        causal: true,
                    },
                    sliding_window,
                )?;
            }

            self.linear_proj_sm89(
                sm89,
                gemm,
                scratch,
                stream,
                scratch.attn_out,
                lp.o_proj,
                scratch.attn_proj,
                chunk_len,
            )?;

            sm89.launch_add_rmsnorm_bf16(
                stream,
                Sm89AddRmsNormParams {
                    residual_out: scratch.hidden_b,
                    residual_in: scratch.hidden_a,
                    delta: scratch.attn_proj,
                    weight: lp.post_attn_norm,
                    norm_out: scratch.norm_x,
                    rows: chunk_len as u32,
                    hidden_size: h as u32,
                    w_is_bf16: true,
                    eps,
                },
            )?;

            if chunk_len == 1
                && lp.gate_proj.format == lp.up_proj.format
                && lp.gate_proj.nvfp4_ggml_interleaved == lp.up_proj.nvfp4_ggml_interleaved
            {
                Self::launch_gate_up_swiglu_sm89(
                    sm89,
                    stream,
                    scratch.norm_x,
                    lp.gate_proj,
                    lp.up_proj,
                    scratch.gate,
                )?;
            } else {
                self.linear_proj_sm89(
                    sm89,
                    gemm,
                    scratch,
                    stream,
                    scratch.norm_x,
                    lp.gate_proj,
                    scratch.gate,
                    chunk_len,
                )?;
                self.linear_proj_sm89(
                    sm89,
                    gemm,
                    scratch,
                    stream,
                    scratch.norm_x,
                    lp.up_proj,
                    scratch.up,
                    chunk_len,
                )?;
                sm89.launch_swiglu_bf16(
                    stream,
                    scratch.gate,
                    scratch.up,
                    scratch.gate,
                    (chunk_len * inter) as u32,
                )?;
            }

            self.linear_proj_sm89(
                sm89,
                gemm,
                scratch,
                stream,
                scratch.gate,
                lp.down_proj,
                scratch.mlp_out,
                chunk_len,
            )?;

            let next_norm_w = if l + 1 < self.config.num_layers {
                self.layers[l + 1].input_norm
            } else {
                self.final_norm
            };
            sm89.launch_add_rmsnorm_bf16(
                stream,
                Sm89AddRmsNormParams {
                    residual_out: scratch.hidden_a,
                    residual_in: scratch.hidden_b,
                    delta: scratch.mlp_out,
                    weight: next_norm_w,
                    norm_out: scratch.norm_x,
                    rows: chunk_len as u32,
                    hidden_size: h as u32,
                    w_is_bf16: true,
                    eps,
                },
            )?;

            if is_last_chunk && let (Some(rt), Some(tap_ref)) = (rt_for_tap, tap.as_deref_mut()) {
                let last_row_ptr = scratch.hidden_a + ((chunk_len - 1) * h * eb) as u64;
                tap_ref.tap_if_enabled(
                    rt,
                    stream,
                    TapRequest {
                        layer: l,
                        label: "hidden",
                        dtype: DType::Bf16,
                        shape: &[h],
                        ptr: last_row_ptr,
                        byte_len: h * eb,
                    },
                )?;
            }
        }

        if is_last_chunk {
            let last_norm_ptr = scratch.norm_x + ((chunk_len - 1) * h * eb) as u64;
            Self::launch_gemv_sm89(
                sm89,
                stream,
                last_norm_ptr,
                self.lm_head,
                scratch.logits_f32,
                1,
                DType::F32,
            )?;
            if for_graph {
                sm89.launch_argmax_pmax_f32(
                    stream,
                    scratch.logits_f32,
                    scratch.argmax_token,
                    scratch.argmax_pmax,
                    self.config.vocab_size as u32,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_forward_chunks_sm89(
        &self,
        rt: &CudaRuntime,
        sm89: &Sm89Kernels,
        gemm: &NvrtcGemmBackend,
        scratch: &DenseGqaScratch,
        tokens: &[u32],
        past_len: usize,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        layer_block_tables: &[Vec<u32>],
        kv_page_tokens: usize,
        kv_dtype: DType,
        tap: &mut EagerDebugTap,
    ) -> Result<(), ModelError> {
        if self.compute_dtype != DType::Bf16 || !matches!(kv_dtype, DType::Bf16 | DType::Fp8E4m3) {
            return Err(ModelError::InvalidConfig(format!(
                "DenseGqa SM89 path requires BF16 compute and BF16/FP8 KV dtypes, got {:?}/{kv_dtype:?}",
                self.compute_dtype
            )));
        }
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "forward_tokens requires at least 1 token".to_string(),
            ));
        }
        if layer_block_tables.len() != self.config.num_layers {
            return Err(ModelError::InvalidConfig(format!(
                "layer_block_tables len {} != num_layers {}",
                layer_block_tables.len(),
                self.config.num_layers
            )));
        }
        let needed_pages = (past_len + tokens.len()).div_ceil(kv_page_tokens);
        if needed_pages > scratch.max_pages_per_layer {
            return Err(ModelError::InvalidConfig(format!(
                "needed_pages {needed_pages} exceeds scratch capacity {}",
                scratch.max_pages_per_layer
            )));
        }

        let mut flat_bt = vec![0u32; self.config.num_layers * scratch.max_pages_per_layer];
        for (l, bt) in layer_block_tables.iter().enumerate() {
            if bt.len() < needed_pages {
                return Err(ModelError::InvalidConfig(format!(
                    "layer {l} block_table len {} < needed_pages {needed_pages}",
                    bt.len()
                )));
            }
            let dst_off = l * scratch.max_pages_per_layer;
            flat_bt[dst_off..dst_off + needed_pages].copy_from_slice(&bt[..needed_pages]);
        }
        rt.copy_htod_slice_async(scratch.block_tables, &flat_bt, rt.compute_stream)?;

        if tap.is_enabled() {
            tap.clear();
        }

        let mut cur_past = past_len;
        let total_tokens = tokens.len();
        let mut offset = 0usize;
        while offset < total_tokens {
            let chunk_len = (total_tokens - offset).min(scratch.max_tokens);
            let is_last_chunk = offset + chunk_len == total_tokens;
            let chunk = &tokens[offset..offset + chunk_len];
            rt.copy_htod_slice_async(scratch.token_ids, chunk, rt.compute_stream)?;

            self.enqueue_sm89_chunk_ops(
                sm89,
                gemm,
                scratch,
                rt.compute_stream,
                scratch.token_ids,
                scratch.block_tables,
                None,
                chunk_len,
                cur_past,
                k_cache,
                v_cache,
                kv_page_tokens,
                kv_dtype,
                is_last_chunk,
                false,
                Some(rt),
                Some(tap),
            )?;

            cur_past += chunk_len;
            offset += chunk_len;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_sm89(
        &self,
        rt: &CudaRuntime,
        sm89: &Sm89Kernels,
        gemm: &NvrtcGemmBackend,
        scratch: &DenseGqaScratch,
        tokens: &[u32],
        past_len: usize,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        layer_block_tables: &[Vec<u32>],
        kv_page_tokens: usize,
        kv_dtype: DType,
        tap: &mut EagerDebugTap,
    ) -> Result<ForwardOutput, ModelError> {
        self.ensure_not_demoted()?;
        self.enqueue_forward_chunks_sm89(
            rt,
            sm89,
            gemm,
            scratch,
            tokens,
            past_len,
            k_cache,
            v_cache,
            layer_block_tables,
            kv_page_tokens,
            kv_dtype,
            tap,
        )?;

        let mut logits = vec![0.0f32; self.config.vocab_size];
        rt.copy_dtoh_sync(&mut logits, scratch.logits_f32)?;

        let mut layers_out = Vec::new();
        if tap.is_enabled() {
            for rec in tap.records() {
                if rec.label == "hidden" {
                    layers_out.push(CapturedLayerOutput {
                        layer_idx: rec.layer as u32,
                        hidden_state: rec.as_f32_vec()?,
                        router_logits: None,
                        topk_ids: None,
                    });
                }
            }
        }

        Ok(ForwardOutput {
            logits,
            layers: layers_out,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens(
        &self,
        rt: &CudaRuntime,
        kernels: &KernelLibrary,
        gemm: &NvrtcGemmBackend,
        scratch: &DenseGqaScratch,
        tokens: &[u32],
        past_len: usize,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        layer_block_tables: &[Vec<u32>],
        kv_page_tokens: usize,
        kv_dtype: DType,
        tap: &mut EagerDebugTap,
    ) -> Result<ForwardOutput, ModelError> {
        self.ensure_not_demoted()?;
        self.enqueue_forward_chunks(
            rt,
            kernels,
            gemm,
            scratch,
            tokens,
            past_len,
            k_cache,
            v_cache,
            layer_block_tables,
            kv_page_tokens,
            kv_dtype,
            tap,
        )?;

        let mut logits = vec![0.0f32; self.config.vocab_size];
        rt.copy_dtoh_sync(&mut logits, scratch.logits_f32)?;

        let mut layers_out = Vec::new();
        if tap.is_enabled() {
            for rec in tap.records() {
                if rec.label == "hidden" {
                    layers_out.push(CapturedLayerOutput {
                        layer_idx: rec.layer as u32,
                        hidden_state: rec.as_f32_vec()?,
                        router_logits: None,
                        topk_ids: None,
                    });
                }
            }
        }

        Ok(ForwardOutput {
            logits,
            layers: layers_out,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_decode_one_sm89_graph(
        &mut self,
        rt: &Arc<CudaRuntime>,
        sm89: &Arc<Sm89Kernels>,
        gemm: &Arc<NvrtcGemmBackend>,
        seq_slot: usize,
        token: u32,
        past_len: usize,
        k_cache: CuDevicePtr,
        v_cache: CuDevicePtr,
        kv_page_tokens: usize,
        kv_dtype: DType,
        block_tables: &[Vec<u32>],
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        let num_layers = self.config.num_layers;
        let vocab_size = self.config.vocab_size;
        let needed_pages = (past_len + 1).div_ceil(kv_page_tokens);

        let (bt_base, step_meta_ptr, logits_dev_ptr, argmax_tok_ptr, argmax_pmax_ptr) = {
            let state = self.backend.as_mut().expect("ensured above");
            let pages_cap = state.scratch.max_pages_per_layer;
            if needed_pages > pages_cap {
                return Err(ModelError::InvalidConfig(format!(
                    "needed_pages {needed_pages} exceeds scratch capacity {pages_cap}"
                )));
            }
            let bt_base = state.slot_bt_base(seq_slot, num_layers);
            let step_meta_ptr = state.scratch.step_meta;

            let single_page_append = needed_pages >= 1
                && state.seq_slots[seq_slot]
                    .gpu_bt_pages
                    .iter()
                    .enumerate()
                    .all(|(l, prev)| {
                        prev.len() + 1 == needed_pages
                            && prev.as_slice() == &block_tables[l][..needed_pages - 1]
                    });
            let already_synced = state.seq_slots[seq_slot]
                .gpu_bt_pages
                .iter()
                .enumerate()
                .all(|(l, prev)| {
                    prev.len() == needed_pages
                        && prev.as_slice() == &block_tables[l][..needed_pages]
                });

            {
                let staging = state.step_staging.write_mut()?;
                staging[0] = token;
                staging[1] = past_len as u32;
                staging[2] = (past_len + 1) as u32;
                staging[3] = needed_pages as u32;
                if !already_synced {
                    if single_page_append {
                        for (l, bt) in block_tables.iter().enumerate() {
                            staging[4 + l] = bt[needed_pages - 1];
                        }
                    } else {
                        for (l, bt) in block_tables.iter().enumerate() {
                            let dst = 4 + l * needed_pages;
                            staging[dst..dst + needed_pages].copy_from_slice(&bt[..needed_pages]);
                        }
                    }
                }
            }

            state
                .step_staging
                .copy_htod_range_async(step_meta_ptr, 0, 4, rt.compute_stream)?;
            if !already_synced {
                if single_page_append {
                    let page_idx = needed_pages - 1;
                    for l in 0..num_layers {
                        let dst_ptr = bt_base + ((l * pages_cap + page_idx) * 4) as u64;
                        state.step_staging.copy_htod_range_async(
                            dst_ptr,
                            4 + l,
                            1,
                            rt.compute_stream,
                        )?;
                    }
                } else {
                    for l in 0..num_layers {
                        let dst_ptr = bt_base + (l * pages_cap * 4) as u64;
                        state.step_staging.copy_htod_range_async(
                            dst_ptr,
                            4 + l * needed_pages,
                            needed_pages,
                            rt.compute_stream,
                        )?;
                    }
                }
                for (l, bt) in block_tables.iter().enumerate() {
                    let slot_bt = &mut state.seq_slots[seq_slot].gpu_bt_pages[l];
                    slot_bt.clear();
                    slot_bt.extend_from_slice(&bt[..needed_pages]);
                }
            }
            (
                bt_base,
                step_meta_ptr,
                state.scratch.logits_f32,
                state.scratch.argmax_token,
                state.scratch.argmax_pmax,
            )
        };

        let key = (seq_slot, kv_dtype);
        let need_capture = {
            let state = self.backend.as_ref().expect("ensured above");
            !state.decode_graphs.contains(&key)
        };
        if need_capture {
            let captured = {
                let state = self.backend.as_ref().expect("ensured above");
                caldera_cuda::CapturedGraph::capture(
                    rt,
                    rt.compute_stream,
                    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    |cap_stream| {
                        self.enqueue_sm89_chunk_ops(
                            sm89,
                            gemm,
                            &state.scratch,
                            cap_stream,
                            step_meta_ptr,
                            bt_base,
                            Some(step_meta_ptr),
                            1,
                            0,
                            k_cache,
                            v_cache,
                            kv_page_tokens,
                            kv_dtype,
                            true,
                            true,
                            None,
                            None,
                        )
                        .map_err(|e| match e {
                            ModelError::Cuda(ce) => ce,
                            other => CudaError::InvalidArg(other.to_string()),
                        })
                    },
                )?
            };
            let state = self.backend.as_mut().expect("ensured above");
            let _ = state.decode_graphs.get_or_capture(key, || {
                let mut seg = caldera_cuda::SegmentedCudaGraph::new();
                seg.push_segment(captured);
                Ok(seg)
            })?;
        }

        let state = self.backend.as_mut().expect("ensured above");
        let graph = state
            .decode_graphs
            .get(&key)
            .expect("decode graph present after capture");
        graph.launch_all(rt.compute_stream)?;
        state.decode_graph_launches = state.decode_graph_launches.saturating_add(1);

        let (argmax_token, p_max, logits_f32) = if want_logits {
            state.readback.read_argmax_and_pmax_from_logits(
                logits_dev_ptr,
                vocab_size,
                &[],
                true,
                rt.compute_stream,
            )?
        } else {
            state
                .readback
                .enqueue_tokens_dtoh(argmax_tok_ptr, 1, rt.compute_stream)?;
            state
                .readback
                .enqueue_scalars_dtoh(argmax_pmax_ptr, 1, rt.compute_stream)?;
            let tok = state.readback.read_tokens(1)?[0];
            let p = state.readback.read_scalars(1)?[0];
            (tok, p, None)
        };
        state.seq_slots[seq_slot].seq_len = past_len + 1;

        Ok(ForwardStepOutput {
            logits_f32,
            argmax_token,
            p_max,
            expert_hits: 0,
            expert_misses: 0,
        })
    }

    fn step_tokens_internal(
        &mut self,
        seq_slot: usize,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        self.ensure_not_demoted()?;
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "step_tokens_internal requires non-empty tokens".into(),
            ));
        }
        self.rt.bind_current_thread()?;
        self.ensure_backend_ready()?;

        let num_layers = self.config.num_layers;
        let kv_dtype = self.config.kv_dtype;
        let vocab_size = self.config.vocab_size;
        let rt = Arc::clone(&self.rt);
        let sm89 = self.sm89_kernels.as_ref().map(Arc::clone);
        let kernels = self.kernels.as_ref().map(Arc::clone);
        let gemm = Arc::clone(self.gemm.as_ref().expect("ensured above"));

        let (past_len, k_cache, v_cache, kv_page_tokens, block_tables, logits_dev_ptr) = {
            let state = self.backend.as_mut().expect("ensured above");
            if seq_slot >= state.seq_slots.len() {
                return Err(ModelError::InvalidConfig(format!(
                    "seq_slot {seq_slot} out of bounds {}",
                    state.seq_slots.len()
                )));
            }
            let past_len = state.seq_slots[seq_slot].seq_len;
            let new_len = past_len.checked_add(tokens.len()).ok_or_else(|| {
                ModelError::InvalidConfig("sequence token length overflow".into())
            })?;
            if new_len > self.config.max_context_len {
                return Err(ModelError::InvalidConfig(format!(
                    "sequence length {new_len} exceeds max_context_len {}",
                    self.config.max_context_len
                )));
            }
            let page_tokens = state.kv_page_tokens;
            let needed_pages = new_len.div_ceil(page_tokens);

            if past_len > 0 && !past_len.is_multiple_of(page_tokens) {
                let tail_page_idx = past_len / page_tokens;
                for l in 0..num_layers {
                    let cur_h = state.seq_slots[seq_slot].layer_pages[l][tail_page_idx];
                    if state.kv_allocator.page_refcount(cur_h) > 1 {
                        let fresh = state.alloc_kv_page(&rt)?;
                        state.copy_kv_page_dtod(&rt, cur_h, fresh)?;
                        state.kv_allocator.free_page(cur_h)?;
                        state.seq_slots[seq_slot].layer_pages[l][tail_page_idx] = fresh;
                        state.seq_slots[seq_slot].gpu_bt_pages[l].truncate(tail_page_idx);
                    }
                }
            }

            for l in 0..num_layers {
                while state.seq_slots[seq_slot].layer_pages[l].len() < needed_pages {
                    let h = state.alloc_kv_page(&rt)?;
                    state.seq_slots[seq_slot].layer_pages[l].push(h);
                }
            }

            let mut tables = Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                tables.push(
                    state
                        .kv_allocator
                        .block_table_from_handles(&state.seq_slots[seq_slot].layer_pages[l])?,
                );
            }
            (
                past_len,
                state.k_cache_base,
                state.v_cache_base,
                page_tokens,
                tables,
                state.scratch.logits_f32,
            )
        };

        if let Some(ref sm89_k) = sm89
            && tokens.len() == 1
            && self.cuda_graphs_enabled
            && !self.has_active_abl4()
        {
            return self.step_decode_one_sm89_graph(
                &rt,
                sm89_k,
                &gemm,
                seq_slot,
                tokens[0],
                past_len,
                k_cache,
                v_cache,
                kv_page_tokens,
                kv_dtype,
                &block_tables,
                want_logits,
            );
        }

        let mut tap = EagerDebugTap::disabled();
        {
            let state = self.backend.as_ref().expect("ensured above");
            if let Some(ref sm89_k) = sm89 {
                self.enqueue_forward_chunks_sm89(
                    &rt,
                    sm89_k,
                    &gemm,
                    &state.scratch,
                    tokens,
                    past_len,
                    k_cache,
                    v_cache,
                    &block_tables,
                    kv_page_tokens,
                    kv_dtype,
                    &mut tap,
                )?;
            } else {
                let kl = kernels.as_ref().expect("ensured above");
                self.enqueue_forward_chunks(
                    &rt,
                    kl,
                    &gemm,
                    &state.scratch,
                    tokens,
                    past_len,
                    k_cache,
                    v_cache,
                    &block_tables,
                    kv_page_tokens,
                    kv_dtype,
                    &mut tap,
                )?;
            }
        }

        let state = self.backend.as_mut().expect("ensured above");
        let (argmax_token, p_max, logits_f32) = state.readback.read_argmax_and_pmax_from_logits(
            logits_dev_ptr,
            vocab_size,
            &[],
            want_logits,
            rt.compute_stream,
        )?;
        state.seq_slots[seq_slot].seq_len = past_len + tokens.len();

        let _ = compute_argmax_and_pmax;
        Ok(ForwardStepOutput {
            logits_f32,
            argmax_token,
            p_max,
            expert_hits: 0,
            expert_misses: 0,
        })
    }
}

impl Model for DenseGqaModel {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn estimated_cold_weights_bytes(&self) -> u64 {
        0
    }

    fn estimated_kv_bytes_per_token(&self) -> usize {
        let (kv_elem, _) = kv_elem_bytes_and_bits(self.config.kv_dtype);
        self.config.num_layers * 2 * self.config.kv_dim() * kv_elem
    }
}

impl VramShrinkable for DenseGqaModel {
    fn shrink_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if self.is_demoted || target_bytes == 0 {
            return Ok(0);
        }
        let Some(ref mut state) = self.backend else {
            return Ok(0);
        };
        self.rt.bind_current_thread()?;
        state.invalidate_all_graphs(&self.rt);
        self.rt.blocking_sync_compute()?;
        let _ = state
            .kv_allocator
            .reclaim_empty_superblocks(&mut state.kv_arena);
        let slab_bytes = state.vmm.slab_bytes();
        let sbs_per_slab = (slab_bytes / SUPERBLOCK_BYTES).max(1);
        let mut released = 0usize;
        for k_slab in 0..state.half_slabs.saturating_sub(1) {
            if released >= target_bytes {
                break;
            }
            let slab_hi_sb = (k_slab + 1) * sbs_per_slab;
            if slab_hi_sb <= state.kv_arena.kv_lo {
                let v_slab = state.half_slabs + k_slab;
                if state.vmm.is_slab_mapped(k_slab) {
                    state.vmm.unmap_slab(k_slab)?;
                    released += slab_bytes;
                }
                if state.vmm.is_slab_mapped(v_slab) {
                    state.vmm.unmap_slab(v_slab)?;
                    released += slab_bytes;
                }
            }
        }
        Ok(released)
    }

    fn regrow_vram_bytes(&mut self, target_bytes: usize) -> Result<usize, ModelError> {
        if self.is_demoted || target_bytes == 0 {
            return Ok(0);
        }
        let Some(ref mut state) = self.backend else {
            return Ok(0);
        };
        let slab_bytes = state.vmm.slab_bytes();
        let pair_bytes = 2 * slab_bytes;
        if target_bytes < pair_bytes {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;
        let mut added = 0usize;
        for k_slab in (0..state.half_slabs).rev() {
            if added.saturating_add(pair_bytes) > target_bytes {
                break;
            }
            let v_slab = state.half_slabs + k_slab;
            let k_was_mapped = state.vmm.is_slab_mapped(k_slab);
            let v_was_mapped = state.vmm.is_slab_mapped(v_slab);
            if k_was_mapped && v_was_mapped {
                continue;
            }
            let k_ptr = if !k_was_mapped {
                match state.vmm.map_slab(k_slab) {
                    Ok(ptr) => Some(ptr),
                    Err(CudaError::OutOfArena) => break,
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            } else {
                None
            };
            let v_ptr = if !v_was_mapped {
                match state.vmm.map_slab(v_slab) {
                    Ok(ptr) => Some(ptr),
                    Err(CudaError::OutOfArena) => {
                        if k_ptr.is_some() {
                            let _ = state.vmm.unmap_slab(k_slab);
                        }
                        break;
                    }
                    Err(e) => {
                        if k_ptr.is_some() {
                            let _ = state.vmm.unmap_slab(k_slab);
                        }
                        return Err(ModelError::Cuda(e));
                    }
                }
            } else {
                None
            };
            if let Some(ptr) = k_ptr {
                self.rt
                    .memset_async(ptr, 0, slab_bytes, self.rt.compute_stream)?;
                added += slab_bytes;
            }
            if let Some(ptr) = v_ptr {
                self.rt
                    .memset_async(ptr, 0, slab_bytes, self.rt.compute_stream)?;
                added += slab_bytes;
            }
        }
        Ok(added)
    }

    fn vram_min_resident_bytes(&self) -> usize {
        if self.is_demoted {
            return 0;
        }
        let base = self.weights_buf.len() + self.abl4_buf.len();
        if let Some(ref state) = self.backend {
            base + state.scratch.byte_len() + state.slot_bt_buf.len() + 2 * state.vmm.slab_bytes()
        } else {
            base
        }
    }

    fn vram_elastic_bytes(&self) -> usize {
        if self.is_demoted {
            return 0;
        }
        let Some(ref state) = self.backend else {
            return 0;
        };
        let slab_bytes = state.vmm.slab_bytes();
        let sbs_per_slab = (slab_bytes / SUPERBLOCK_BYTES).max(1);
        let mut elastic = 0usize;
        for k_slab in 0..state.half_slabs.saturating_sub(1) {
            if (k_slab + 1) * sbs_per_slab <= state.kv_arena.kv_lo {
                if state.vmm.is_slab_mapped(k_slab) {
                    elastic += slab_bytes;
                }
                if state.vmm.is_slab_mapped(state.half_slabs + k_slab) {
                    elastic += slab_bytes;
                }
            }
        }
        elastic
    }

    fn has_unmapped_elastic_vram(&self) -> bool {
        if self.is_demoted {
            return false;
        }
        let Some(ref state) = self.backend else {
            return false;
        };
        let min_needed_slabs = (0..state.half_slabs)
            .filter_map(|k_slab| {
                let v_slab = state.half_slabs + k_slab;
                let need = usize::from(!state.vmm.is_slab_mapped(k_slab))
                    + usize::from(!state.vmm.is_slab_mapped(v_slab));
                (need > 0).then_some(need)
            })
            .min();
        let Some(need_slabs) = min_needed_slabs else {
            return false;
        };
        if let Some(ref broker) = state.vram_broker {
            let snap = broker.snapshot();
            let avail = broker
                .max_slabs()
                .saturating_sub(snap.total_leased_slabs() + snap.transient_slabs);
            avail >= need_slabs
        } else {
            true
        }
    }
}

impl PrefixParkable for DenseGqaModel {
    fn park_schema_hash(&self) -> [u8; 32] {
        self.topology.v3_schema_hash()
    }

    fn park_page_tokens(&self) -> usize {
        self.backend.as_ref().map_or_else(
            || self.topology.kv_slots.first().map_or(32, |s| s.page_tokens),
            |s| s.kv_page_tokens,
        )
    }

    fn export_kv_page(&mut self, seq_slot: usize, page_idx: usize) -> Result<Vec<u8>, ModelError> {
        self.ensure_not_demoted()?;
        let state = self.backend.as_mut().ok_or_else(|| {
            ModelError::InvalidConfig(format!(
                "export_kv_page({seq_slot}, {page_idx}) called with no active backend"
            ))
        })?;
        if seq_slot >= state.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {}",
                state.seq_slots.len()
            )));
        }
        let seq_len = state.seq_slots[seq_slot].seq_len;
        let token_start = page_idx
            .checked_mul(state.kv_page_tokens)
            .ok_or_else(|| ModelError::InvalidConfig("export_kv_page index overflow".into()))?;
        if token_start >= seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "export_kv_page page {page_idx} starts at {token_start} >= seq_len {seq_len}"
            )));
        }
        let spans = state.layer_page_spans(seq_slot, page_idx)?;
        let mut pages = export_paged_kv_pages_staged(&self.rt, &mut state.park_staging, &[&spans])?;
        Ok(pages.pop().unwrap_or_default())
    }

    fn export_running_state(
        &mut self,
        seq_slot: usize,
    ) -> Result<ParkedRunningStateBlob, ModelError> {
        self.ensure_not_demoted()?;
        let max_slots = self
            .backend
            .as_ref()
            .map_or(self.topology.max_batch_slots, |s| s.seq_slots.len());
        if seq_slot >= max_slots {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {max_slots}"
            )));
        }
        let token_count = self.seq_len(seq_slot);
        Ok(encode_parked_running_state(
            DENSE_GQA_RUNNING_STATE_MAGIC,
            &self.topology,
            token_count,
            &[],
        ))
    }

    fn restore_kv_pages_and_state(
        &mut self,
        seq_slot: usize,
        keep_pages: usize,
        pages: &[&[u8]],
        state: &ParkedRunningStateBlob,
    ) -> Result<usize, ModelError> {
        self.ensure_not_demoted()?;
        let sections =
            decode_parked_running_state(state, DENSE_GQA_RUNNING_STATE_MAGIC, &self.topology)?;
        if !sections.is_empty() {
            return Err(ModelError::InvalidConfig(format!(
                "DenseGqaModel expected 0 running state sections, got {}",
                sections.len()
            )));
        }
        self.ensure_backend_ready()?;
        let rt = Arc::clone(&self.rt);
        let num_layers = self.config.num_layers;
        let topology = &self.topology;
        let backend = self.backend.as_mut().expect("ensured above");
        if seq_slot >= backend.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {}",
                backend.seq_slots.len()
            )));
        }
        let live_seq_len = backend.seq_slots[seq_slot].seq_len;
        let kv_page_tokens = backend.kv_page_tokens;
        validate_restore_page_counts(
            topology,
            keep_pages,
            pages.len(),
            state.token_count,
            live_seq_len,
            kv_page_tokens,
        )?;
        for (l, layer_pages) in backend.seq_slots[seq_slot]
            .layer_pages
            .iter()
            .enumerate()
            .take(num_layers)
        {
            if keep_pages > layer_pages.len() {
                return Err(ModelError::InvalidConfig(format!(
                    "restore keep_pages {keep_pages} exceeds allocated layer {l} pages {}",
                    layer_pages.len()
                )));
            }
        }
        let expected_page_bytes = num_layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(backend.kv_page_bytes))
            .ok_or_else(|| ModelError::InvalidConfig("restore page size overflow".into()))?;
        for (i, p) in pages.iter().enumerate() {
            if p.len() != expected_page_bytes {
                return Err(ModelError::ShapeMismatch(format!(
                    "restore_kv_pages_and_state page[{i}] len {} != expected {expected_page_bytes}",
                    p.len()
                )));
            }
        }

        backend.invalidate_slot_graphs(&rt, seq_slot);
        for l in 0..num_layers {
            let lp = &mut backend.seq_slots[seq_slot].layer_pages[l];
            for h in lp.drain(keep_pages..) {
                backend.kv_allocator.free_page(h)?;
            }
            backend.seq_slots[seq_slot].gpu_bt_pages[l].truncate(keep_pages);
        }
        backend.seq_slots[seq_slot].seq_len =
            keep_pages.saturating_mul(kv_page_tokens).min(live_seq_len);
        let _ = backend
            .kv_allocator
            .reclaim_empty_superblocks(&mut backend.kv_arena);

        if pages.is_empty() {
            backend.seq_slots[seq_slot].seq_len = state.token_count;
            return Ok(state.token_count);
        }

        let mut allocated: Vec<Vec<KvPageHandle>> = Vec::with_capacity(pages.len());
        let alloc_res: Result<(), ModelError> = (|| {
            for _ in 0..pages.len() {
                let mut layer_handles = Vec::with_capacity(num_layers);
                for _ in 0..num_layers {
                    layer_handles.push(backend.alloc_kv_page(&rt)?);
                }
                allocated.push(layer_handles);
            }
            Ok(())
        })();
        if let Err(e) = alloc_res {
            for page_handles in allocated {
                for h in page_handles {
                    let _ = backend.kv_allocator.free_page(h);
                }
            }
            let _ = backend
                .kv_allocator
                .reclaim_empty_superblocks(&mut backend.kv_arena);
            return Err(e);
        }

        let import_res: Result<(), ModelError> = (|| {
            let mut span_pages: Vec<Vec<PagedKvLayerSpan>> = Vec::with_capacity(allocated.len());
            for layer_handles in &allocated {
                span_pages.push(backend.handles_to_spans(layer_handles)?);
            }
            let reqs: Vec<(&[u8], &[PagedKvLayerSpan])> = pages
                .iter()
                .zip(span_pages.iter())
                .map(|(&blob, spans)| (blob, spans.as_slice()))
                .collect();
            import_paged_kv_pages_staged(&rt, &mut backend.park_staging, &reqs)
        })();
        if let Err(e) = import_res {
            for page_handles in allocated {
                for h in page_handles {
                    let _ = backend.kv_allocator.free_page(h);
                }
            }
            let _ = backend
                .kv_allocator
                .reclaim_empty_superblocks(&mut backend.kv_arena);
            return Err(e);
        }

        for page_handles in allocated {
            for (l, h) in page_handles.into_iter().enumerate() {
                backend.seq_slots[seq_slot].layer_pages[l].push(h);
            }
        }
        backend.seq_slots[seq_slot].seq_len = state.token_count;
        Ok(state.token_count)
    }
}

impl WarmRamStandby for DenseGqaModel {
    fn is_demoted(&self) -> bool {
        self.is_demoted
    }

    fn warm_ram_demote_extra_bytes(&self) -> usize {
        if self.is_demoted {
            return 0;
        }
        self.weights_buf
            .len()
            .saturating_sub(self.warm_weights_bundle.shadow_bytes())
            .saturating_add(
                self.abl4_buf
                    .len()
                    .saturating_sub(self.warm_abl4_bundle.shadow_bytes()),
            )
    }

    fn demote_to_warm_ram(&mut self) -> Result<usize, ModelError> {
        if self.is_demoted {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;
        self.rt.blocking_sync_compute()?;
        self.rt.blocking_sync_copy()?;

        if self.weights_bytes > 0 {
            let w_slices = [WarmGpuSlice::new(
                self.weights_buf.dev_ptr(),
                self.weights_buf.len(),
            )];
            self.warm_weights_bundle
                .demote_gpu_slices_to_warm_ram(&w_slices, self.rt.copy_stream)?;
        }
        if self.abl4_bytes > 0 {
            let a_slices = [WarmGpuSlice::new(
                self.abl4_buf.dev_ptr(),
                self.abl4_buf.len(),
            )];
            self.warm_abl4_bundle
                .demote_gpu_slices_to_warm_ram(&a_slices, self.rt.copy_stream)?;
        }

        let freed = self.vram_used_bytes();
        if let Some(ref mut state) = self.backend {
            state.invalidate_all_graphs(&self.rt);
            state.reset_all_seq_slots()?;
            state.vmm.unmap_all()?;
            state.scratch.release();
            state.slot_bt_buf = GpuBuffer::empty(&self.rt);
            state.park_staging = None;
        }
        self.weights_buf = GpuBuffer::empty(&self.rt);
        self.abl4_buf = GpuBuffer::empty(&self.rt);
        self.is_demoted = true;
        Ok(freed)
    }

    fn promote_from_warm_ram(&mut self) -> Result<usize, ModelError> {
        if !self.is_demoted {
            return Ok(0);
        }
        self.rt.bind_current_thread()?;

        if self.weights_bytes > 0 && !self.warm_weights_bundle.is_populated() {
            return Err(ModelError::InvalidConfig(
                "DenseGqaModel warm RAM weight shadow was evicted; reload required".into(),
            ));
        }
        if self.abl4_bytes > 0 && !self.warm_abl4_bundle.is_populated() {
            return Err(ModelError::InvalidConfig(
                "DenseGqaModel warm RAM ABL4 shadow was evicted; reload required".into(),
            ));
        }

        let promote_res: Result<usize, ModelError> = (|| {
            let rebuilt_backend = if let Some(ref mut state) = self.backend {
                let slab_bytes = state.vmm.slab_bytes();
                let mut mapped_ptrs = Vec::with_capacity(state.vmm.slab_count());
                for idx in 0..state.vmm.slab_count() {
                    mapped_ptrs.push(state.vmm.map_slab(idx)?);
                }
                for ptr in mapped_ptrs {
                    self.rt
                        .memset_async(ptr, 0, slab_bytes, self.rt.compute_stream)?;
                }
                let new_scratch = DenseGqaScratch::alloc(
                    &self.rt,
                    &self.config,
                    self.compute_dtype,
                    state.scratch.max_tokens,
                    state.scratch.max_pages_per_layer,
                )?;
                let new_slot_bt_buf =
                    GpuBuffer::alloc_zeroed(&self.rt, state.slot_bt_bytes, self.rt.compute_stream)?;
                let kv_half_bytes = (state.v_cache_base - state.k_cache_base) as usize;
                let new_kv_arena = TwoSidedSuperblockArena::new(
                    state.k_cache_base,
                    kv_half_bytes,
                    SUPERBLOCK_BYTES,
                );
                let new_kv_allocator =
                    PagedKvAllocator::for_arena(&new_kv_arena, state.kv_page_bytes)?;
                Some((new_scratch, new_slot_bt_buf, new_kv_arena, new_kv_allocator))
            } else {
                None
            };

            let new_weights_buf = if self.weights_bytes > 0 {
                let buf = GpuBuffer::alloc_zeroed(
                    &self.rt,
                    self.weights_bytes as usize,
                    self.rt.copy_stream,
                )?;
                let w_slices = [WarmGpuSlice::new(buf.dev_ptr(), buf.len())];
                self.warm_weights_bundle
                    .promote_warm_ram_to_gpu(&w_slices, self.rt.copy_stream)?;
                buf
            } else {
                GpuBuffer::empty(&self.rt)
            };

            let new_abl4_buf = if self.abl4_bytes > 0 {
                let buf = GpuBuffer::alloc_zeroed(&self.rt, self.abl4_bytes, self.rt.copy_stream)?;
                let a_slices = [WarmGpuSlice::new(buf.dev_ptr(), buf.len())];
                self.warm_abl4_bundle
                    .promote_warm_ram_to_gpu(&a_slices, self.rt.copy_stream)?;
                buf
            } else {
                GpuBuffer::empty(&self.rt)
            };

            self.rt.blocking_sync_compute()?;
            self.rt.blocking_sync_copy()?;

            if self.weights_bytes > 0 {
                let old_base = self.weights_slab;
                let new_base = new_weights_buf.dev_ptr();
                self.embed_tokens.rebase(old_base, new_base);
                self.final_norm = rebase_ptr(self.final_norm, old_base, new_base);
                self.lm_head.rebase(old_base, new_base);
                for layer in &mut self.layers {
                    layer.rebase(old_base, new_base);
                }
                self.weights_slab = new_base;
            }
            self.weights_buf = new_weights_buf;

            if self.abl4_bytes > 0 {
                let old_abl = self.abl4_slab;
                let new_abl = new_abl4_buf.dev_ptr();
                for layer in &mut self.abl4_layers {
                    layer.rebase(old_abl, new_abl);
                }
                self.abl4_slab = new_abl;
            }
            self.abl4_buf = new_abl4_buf;

            if let (
                Some(state),
                Some((new_scratch, new_slot_bt_buf, new_kv_arena, new_kv_allocator)),
            ) = (self.backend.as_mut(), rebuilt_backend)
            {
                let slots_n = state.seq_slots.len();
                state.scratch = new_scratch;
                state.slot_bt_buf = new_slot_bt_buf;
                state.kv_arena = new_kv_arena;
                state.kv_allocator = new_kv_allocator;
                state.seq_slots = (0..slots_n)
                    .map(|_| DenseGqaSeqSlot::new(self.config.num_layers))
                    .collect();
                state.decode_graphs.invalidate_all();
            }

            self.is_demoted = false;
            Ok(self.vram_used_bytes())
        })();

        if let Err(e) = promote_res {
            let _ = self.rt.blocking_sync_compute();
            let _ = self.rt.blocking_sync_copy();
            if let Some(ref mut state) = self.backend {
                let _ = state.vmm.unmap_all();
            }
            self.is_demoted = true;
            return Err(e);
        }
        promote_res
    }
}

impl ModelBackend for DenseGqaModel {
    fn topology(&self) -> &ModelTopology {
        &self.topology
    }

    fn seq_len(&self, seq_slot: usize) -> usize {
        self.backend
            .as_ref()
            .and_then(|s| s.seq_slots.get(seq_slot))
            .map_or(0, |slot| slot.seq_len)
    }

    fn reset_seq(&mut self, seq_slot: usize) -> Result<(), ModelError> {
        let Some(ref mut state) = self.backend else {
            return Ok(());
        };
        let num_slots = state.seq_slots.len();
        if seq_slot >= num_slots {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {num_slots}"
            )));
        }
        state.invalidate_slot_graphs(&self.rt, seq_slot);
        let slot = &mut state.seq_slots[seq_slot];
        for pages in &mut slot.layer_pages {
            for h in pages.drain(..) {
                state.kv_allocator.free_page(h)?;
            }
        }
        slot.seq_len = 0;
        let _ = state
            .kv_allocator
            .reclaim_empty_superblocks(&mut state.kv_arena);
        Ok(())
    }

    fn rewind_seq(&mut self, seq_slot: usize, target_len: usize) -> Result<bool, ModelError> {
        let Some(ref mut state) = self.backend else {
            return Ok(target_len == 0);
        };
        if seq_slot >= state.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "seq_slot {seq_slot} out of bounds {}",
                state.seq_slots.len()
            )));
        }
        let cur_len = state.seq_slots[seq_slot].seq_len;
        if target_len > cur_len {
            return Ok(false);
        }
        if target_len == cur_len {
            return Ok(true);
        }
        state.invalidate_slot_graphs(&self.rt, seq_slot);
        let keep_pages = target_len.div_ceil(state.kv_page_tokens);
        for pages in &mut state.seq_slots[seq_slot].layer_pages {
            while pages.len() > keep_pages {
                if let Some(h) = pages.pop() {
                    state.kv_allocator.free_page(h)?;
                }
            }
        }
        state.seq_slots[seq_slot].seq_len = target_len;
        let _ = state
            .kv_allocator
            .reclaim_empty_superblocks(&mut state.kv_arena);
        Ok(true)
    }

    fn clone_seq_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<bool, ModelError> {
        self.ensure_not_demoted()?;
        self.ensure_backend_ready()?;
        if src_slot == dst_slot {
            return self.rewind_seq(src_slot, prefix_len);
        }
        let rt = Arc::clone(&self.rt);
        rt.bind_current_thread()?;
        let state = self.backend.as_mut().expect("ensured above");
        if src_slot >= state.seq_slots.len() || dst_slot >= state.seq_slots.len() {
            return Err(ModelError::InvalidConfig(format!(
                "clone_seq_prefix slot ({src_slot}, {dst_slot}) out of bounds {}",
                state.seq_slots.len()
            )));
        }
        if prefix_len > state.seq_slots[src_slot].seq_len {
            return Ok(false);
        }

        state.invalidate_slot_graphs(&rt, dst_slot);
        for pages in &mut state.seq_slots[dst_slot].layer_pages {
            for h in pages.drain(..) {
                state.kv_allocator.free_page(h)?;
            }
        }
        state.seq_slots[dst_slot].seq_len = 0;
        let _ = state
            .kv_allocator
            .reclaim_empty_superblocks(&mut state.kv_arena);

        if prefix_len == 0 {
            return Ok(true);
        }

        let page_tokens = state.kv_page_tokens;
        let full_pages = prefix_len / page_tokens;
        let has_partial = !prefix_len.is_multiple_of(page_tokens);
        let num_layers = self.config.num_layers;

        let mut partial_pages = Vec::with_capacity(if has_partial { num_layers } else { 0 });
        if has_partial {
            let mut queued_any = false;
            for l in 0..num_layers {
                let src_h = state.seq_slots[src_slot].layer_pages[l][full_pages];
                let dst_h = match state.alloc_kv_page(&rt) {
                    Ok(h) => h,
                    Err(e) => {
                        if queued_any {
                            let _ = rt.blocking_sync_compute();
                            let _ = rt.blocking_sync_copy();
                        }
                        for ph in partial_pages {
                            let _ = state.kv_allocator.free_page(ph);
                        }
                        let _ = state
                            .kv_allocator
                            .reclaim_empty_superblocks(&mut state.kv_arena);
                        return Err(e);
                    }
                };
                if let Err(e) = state.copy_kv_page_dtod(&rt, src_h, dst_h) {
                    let _ = rt.blocking_sync_compute();
                    let _ = rt.blocking_sync_copy();
                    let _ = state.kv_allocator.free_page(dst_h);
                    for ph in partial_pages {
                        let _ = state.kv_allocator.free_page(ph);
                    }
                    let _ = state
                        .kv_allocator
                        .reclaim_empty_superblocks(&mut state.kv_arena);
                    return Err(e);
                }
                queued_any = true;
                partial_pages.push(dst_h);
            }
        }

        let mut retained = Vec::with_capacity(num_layers * full_pages);
        for l in 0..num_layers {
            for p_idx in 0..full_pages {
                let h = state.seq_slots[src_slot].layer_pages[l][p_idx];
                if let Err(e) = state.kv_allocator.retain_page(h) {
                    if !partial_pages.is_empty() {
                        let _ = rt.blocking_sync_compute();
                        let _ = rt.blocking_sync_copy();
                    }
                    for rh in retained {
                        let _ = state.kv_allocator.free_page(rh);
                    }
                    for ph in partial_pages {
                        let _ = state.kv_allocator.free_page(ph);
                    }
                    let _ = state
                        .kv_allocator
                        .reclaim_empty_superblocks(&mut state.kv_arena);
                    return Err(ModelError::Kv(e));
                }
                retained.push(h);
            }
        }

        for (l, dst_layer) in state.seq_slots[dst_slot].layer_pages.iter_mut().enumerate() {
            dst_layer.extend_from_slice(&retained[l * full_pages..(l + 1) * full_pages]);
            if has_partial {
                dst_layer.push(partial_pages[l]);
            }
        }
        state.seq_slots[dst_slot].seq_len = prefix_len;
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
                "DenseGqaModel does not support multimodal vision spans".into(),
            ));
        }
        self.step_tokens_internal(seq_slot, tokens, true)
    }

    fn decode_one(
        &mut self,
        seq_slot: usize,
        token: u32,
        want_logits: bool,
    ) -> Result<ForwardStepOutput, ModelError> {
        self.step_tokens_internal(seq_slot, std::slice::from_ref(&token), want_logits)
    }

    fn bind_current_thread(&self) -> Result<(), ModelError> {
        self.rt.bind_current_thread()?;
        Ok(())
    }

    fn sync_streams(&self) -> Result<(), ModelError> {
        self.rt.blocking_sync_compute()?;
        self.rt.blocking_sync_copy()?;
        Ok(())
    }

    fn vram_used_bytes(&self) -> usize {
        if self.is_demoted {
            return 0;
        }
        let base = self.weights_buf.len() + self.abl4_buf.len();
        if let Some(ref state) = self.backend {
            base + state.scratch.byte_len() + state.slot_bt_buf.len() + state.vmm.mapped_bytes()
        } else {
            base
        }
    }

    fn host_ram_used_bytes(&self) -> usize {
        let warm = self.warm_weights_bundle.shadow_bytes() + self.warm_abl4_bundle.shadow_bytes();
        let backend_host = self.backend.as_ref().map_or(0, |state| {
            state.readback.host_bytes()
                + state.step_staging.byte_len()
                + state.park_staging.as_ref().map_or(0, PinnedHostMmap::len)
        });
        warm + backend_host
    }

    fn as_prefix_parkable(&mut self) -> Option<&mut dyn PrefixParkable> {
        Some(self)
    }

    fn as_vram_shrinkable(&mut self) -> Option<&mut dyn VramShrinkable> {
        Some(self)
    }

    fn as_warm_ram_standby(&mut self) -> Option<&mut dyn WarmRamStandby> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caldera_cuda::VramBrokerConfig;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static UNIT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct UnitTempDir {
        path: PathBuf,
    }

    impl UnitTempDir {
        fn new(tag: &str) -> Self {
            let seq = UNIT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "caldera_dense_gqa_unit_{tag}_{}_{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for UnitTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn unit_lcg(seed: &mut u64, scale: f32) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*seed >> 32) as u32 as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn write_gguf_s(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_gguf_skv(out: &mut Vec<u8>, k: &str, v: &str) {
        write_gguf_s(out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_s(out, v);
    }

    fn write_gguf_ukv(out: &mut Vec<u8>, k: &str, v: u32) {
        write_gguf_s(out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn write_gguf_fkv(out: &mut Vec<u8>, k: &str, v: f32) {
        write_gguf_s(out, k);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn build_tiny_dense_gguf(path: &Path, num_layers: usize, ctx_len: usize, seed0: u64) {
        struct TSpec {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            data: Vec<u8>,
        }
        let mut seed = seed0;
        let mk_bf16 = |s: &mut u64, name: String, rows: usize, cols: usize, sc: f32| -> TSpec {
            let mut data = Vec::with_capacity(rows * cols * 2);
            for _ in 0..(rows * cols) {
                data.extend_from_slice(&f32_to_bf16(unit_lcg(s, sc)).to_le_bytes());
            }
            TSpec {
                name,
                dims: vec![cols as u64, rows as u64],
                ggml_type: 30,
                data,
            }
        };
        let mk_norm = |s: &mut u64, name: String, len: usize| -> TSpec {
            let mut data = Vec::with_capacity(len * 4);
            for _ in 0..len {
                let v = 1.0 + unit_lcg(s, 0.1);
                data.extend_from_slice(&v.to_le_bytes());
            }
            TSpec {
                name,
                dims: vec![len as u64],
                ggml_type: 0,
                data,
            }
        };

        let v = 64usize;
        let h = 64usize;
        let inter = 128usize;
        let nq = 2usize;
        let nkv = 1usize;
        let hd = 32usize;
        let qd = nq * hd;
        let kvd = nkv * hd;

        let mut tensors = vec![
            mk_bf16(&mut seed, "token_embd.weight".into(), v, h, 0.2),
            mk_norm(&mut seed, "output_norm.weight".into(), h),
            mk_bf16(&mut seed, "output.weight".into(), v, h, 0.12),
        ];
        for l in 0..num_layers {
            let p = format!("blk.{l}");
            tensors.push(mk_norm(&mut seed, format!("{p}.attn_norm.weight"), h));
            tensors.push(mk_norm(&mut seed, format!("{p}.ffn_norm.weight"), h));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{p}.attn_q.weight"),
                qd,
                h,
                0.15,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{p}.attn_k.weight"),
                kvd,
                h,
                0.15,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{p}.attn_v.weight"),
                kvd,
                h,
                0.15,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{p}.attn_output.weight"),
                h,
                qd,
                0.12,
            ));
            tensors.push(mk_norm(&mut seed, format!("{p}.attn_q_norm.weight"), hd));
            tensors.push(mk_norm(&mut seed, format!("{p}.attn_k_norm.weight"), hd));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{p}.ffn_gate.weight"),
                inter,
                h,
                0.12,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{p}.ffn_up.weight"),
                inter,
                h,
                0.12,
            ));
            tensors.push(mk_bf16(
                &mut seed,
                format!("{p}.ffn_down.weight"),
                h,
                inter,
                0.12,
            ));
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&12u64.to_le_bytes());
        write_gguf_skv(&mut out, "general.architecture", "qwen3");
        write_gguf_skv(&mut out, "general.name", "unit-dense-gqa");
        write_gguf_ukv(&mut out, "qwen3.vocab_size", v as u32);
        write_gguf_ukv(&mut out, "qwen3.embedding_length", h as u32);
        write_gguf_ukv(&mut out, "qwen3.feed_forward_length", inter as u32);
        write_gguf_ukv(&mut out, "qwen3.block_count", num_layers as u32);
        write_gguf_ukv(&mut out, "qwen3.attention.head_count", nq as u32);
        write_gguf_ukv(&mut out, "qwen3.attention.head_count_kv", nkv as u32);
        write_gguf_ukv(&mut out, "qwen3.attention.key_length", hd as u32);
        write_gguf_ukv(&mut out, "qwen3.context_length", ctx_len as u32);
        write_gguf_fkv(&mut out, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        write_gguf_fkv(&mut out, "qwen3.rope.freq_base", 10000.0);

        let mut offsets = Vec::with_capacity(tensors.len());
        let mut rel = 0usize;
        for t in &tensors {
            rel = align_up(rel, 32);
            offsets.push(rel as u64);
            rel += t.data.len();
        }
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            write_gguf_s(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        let data_base = align_up(out.len(), 32);
        out.resize(data_base, 0);
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            let target = data_base + (off as usize);
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&t.data);
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn dense_gqa_clone_seq_prefix_partial_oom_transactional_rollback() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let tmp = UnitTempDir::new("clone_oom");
        let gguf_path = tmp.path.join("tiny4l.gguf");
        build_tiny_dense_gguf(&gguf_path, 4, 2048, 0x4242_0001);
        let gguf = GgufFile::open(&gguf_path).unwrap();

        let mut ref_model = DenseGqaModel::open_backend_gguf_sm89_ptx(
            &rt,
            None,
            &gguf,
            2048,
            2,
            Some(2 * SUPERBLOCK_BYTES),
        )
        .unwrap();
        let page_tokens = ref_model.park_page_tokens();
        let src_len = page_tokens + 5;
        let clone_len = page_tokens + 3;
        let prompt: Vec<u32> = (0..src_len).map(|i| ((i * 7 + 3) % 64) as u32).collect();
        let _ = ref_model.prefill_chunk(0, &prompt, &[]).unwrap();
        let ref_dec = ref_model.decode_one(0, 19, true).unwrap();

        let mut model = DenseGqaModel::open_backend_gguf_sm89_ptx(
            &rt,
            None,
            &gguf,
            2048,
            2,
            Some(2 * SUPERBLOCK_BYTES),
        )
        .unwrap();
        let _ = model.prefill_chunk(0, &prompt, &[]).unwrap();
        let pages_before = model
            .backend
            .as_ref()
            .unwrap()
            .kv_allocator
            .allocated_pages();
        assert_eq!(pages_before, 8);

        let mut blockers = Vec::new();
        {
            let st = model.backend.as_mut().unwrap();
            let cap = st.kv_allocator.capacity_pages();
            assert!(cap > pages_before + 2);
            let drain_n = cap - pages_before - 2;
            for _ in 0..drain_n {
                blockers.push(st.alloc_kv_page(&rt).unwrap());
            }
        }
        let allocated_with_blockers = model
            .backend
            .as_ref()
            .unwrap()
            .kv_allocator
            .allocated_pages();

        let err = model.clone_seq_prefix(0, 1, clone_len);
        assert!(err.is_err());
        assert_eq!(model.seq_len(1), 0);
        {
            let st = model.backend.as_ref().unwrap();
            for l in 0..4 {
                assert!(st.seq_slots[1].layer_pages[l].is_empty());
                assert_eq!(st.seq_slots[0].layer_pages[l].len(), 2);
                for &h in &st.seq_slots[0].layer_pages[l] {
                    assert_eq!(st.kv_allocator.page_refcount(h), 1);
                }
            }
            assert_eq!(st.kv_allocator.allocated_pages(), allocated_with_blockers);
        }

        {
            let st = model.backend.as_mut().unwrap();
            for h in blockers {
                st.kv_allocator.free_page(h).unwrap();
            }
            let _ = st.kv_allocator.reclaim_empty_superblocks(&mut st.kv_arena);
            assert_eq!(st.kv_allocator.allocated_pages(), pages_before);
        }

        let dst_prompt: Vec<u32> = (0..(page_tokens + 4))
            .map(|i| ((i * 11 + 9) % 64) as u32)
            .collect();
        let _ = model.prefill_chunk(1, &dst_prompt, &[]).unwrap();
        assert_eq!(model.seq_len(1), dst_prompt.len());

        let got_dec = model.decode_one(0, 19, true).unwrap();
        assert_eq!(got_dec.argmax_token, ref_dec.argmax_token);
        assert_eq!(got_dec.logits_f32, ref_dec.logits_f32);
    }

    #[test]
    fn dense_gqa_pair_slab_regrow_cap_atomic_v_oom_owner_guard_and_warm_abl4() {
        let Ok(rt) = CudaRuntime::new(0) else {
            return;
        };
        let tmp = UnitTempDir::new("pair_regrow");
        let gguf_path = tmp.path.join("tiny8l.gguf");
        build_tiny_dense_gguf(&gguf_path, 8, 131_072, 0x4242_0002);
        let gguf = GgufFile::open(&gguf_path).unwrap();

        let slab = SUPERBLOCK_BYTES;
        let tight_broker = VramBroker::new(
            &rt,
            VramBrokerConfig {
                budget_bytes: Some(slab),
                headroom_bytes: 0,
                slab_bytes: slab,
                enforce_live_headroom: false,
            },
        )
        .unwrap();
        let oom_open = DenseGqaModel::open_backend_gguf_sm89_ptx(
            &rt,
            Some(&tight_broker),
            &gguf,
            131_072,
            2,
            Some(2 * slab),
        );
        assert!(oom_open.is_err());
        assert!(tight_broker.snapshot().leased_by_owner.is_empty());
        assert!(tight_broker.is_idle());

        let broker = VramBroker::new(
            &rt,
            VramBrokerConfig {
                budget_bytes: Some(6 * slab),
                headroom_bytes: 0,
                slab_bytes: slab,
                enforce_live_headroom: false,
            },
        )
        .unwrap();
        let mut model = DenseGqaModel::open_backend_gguf_sm89_ptx(
            &rt,
            Some(&broker),
            &gguf,
            131_072,
            2,
            Some(6 * slab),
        )
        .unwrap();

        assert!(Arc::ptr_eq(
            &model.warm_abl4_bundle(),
            &model.warm_abl4_bundle
        ));
        assert_eq!(broker.snapshot().total_leased_slabs(), 6);
        assert!(!model.has_unmapped_elastic_vram());

        let shrunk = model.shrink_vram_bytes(4 * slab).unwrap();
        assert_eq!(shrunk, 4 * slab);
        assert_eq!(broker.snapshot().total_leased_slabs(), 2);
        assert!(model.has_unmapped_elastic_vram());

        assert_eq!(model.regrow_vram_bytes(slab).unwrap(), 0);
        assert_eq!(broker.snapshot().total_leased_slabs(), 2);

        let added_one_pair = model.regrow_vram_bytes(2 * slab).unwrap();
        assert_eq!(added_one_pair, 2 * slab);
        assert_eq!(broker.snapshot().total_leased_slabs(), 4);
        assert!(model.has_unmapped_elastic_vram());

        let transient = broker.borrow_transient(1).unwrap();
        assert_eq!(broker.snapshot().transient_slabs, 1);
        assert!(!model.has_unmapped_elastic_vram());
        let added_under_v_oom = model.regrow_vram_bytes(2 * slab).unwrap();
        assert_eq!(added_under_v_oom, 0);
        {
            let st = model.backend.as_ref().unwrap();
            for k_slab in 0..st.half_slabs {
                assert_eq!(
                    st.vmm.is_slab_mapped(k_slab),
                    st.vmm.is_slab_mapped(st.half_slabs + k_slab)
                );
            }
        }
        drop(transient);

        assert!(model.has_unmapped_elastic_vram());
        let added_last_pair = model.regrow_vram_bytes(2 * slab).unwrap();
        assert_eq!(added_last_pair, 2 * slab);
        assert_eq!(broker.snapshot().total_leased_slabs(), 6);
        assert!(!model.has_unmapped_elastic_vram());

        let _ = model.demote_to_warm_ram().unwrap();
        assert!(model.is_demoted());
        assert!(!model.has_unmapped_elastic_vram());
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);

        let blocker = broker.borrow_transient(5).unwrap();
        let prom_err = model.promote_from_warm_ram();
        assert!(prom_err.is_err());
        assert!(model.is_demoted());
        assert_eq!(broker.snapshot().total_leased_slabs(), 0);
        drop(blocker);

        let promoted = model.promote_from_warm_ram().unwrap();
        assert!(promoted > 0);
        assert!(!model.is_demoted());
        assert_eq!(broker.snapshot().total_leased_slabs(), 6);

        drop(model);
        assert!(broker.snapshot().leased_by_owner.is_empty());
        assert!(broker.is_idle());
    }

    #[test]
    fn dense_gqa_zero_mapped_slabs_syncs_on_mid_loop_error() {
        let ptrs = [0x1000u64, 0x2000u64, 0x3000u64];
        let mut calls = Vec::new();
        let mut syncs = 0usize;
        let err = zero_mapped_slabs_with(
            &ptrs,
            4096,
            |ptr, _| {
                calls.push(ptr);
                if ptr == 0x2000 {
                    Err("injected memset error")
                } else {
                    Ok(())
                }
            },
            || {
                syncs += 1;
                Ok(())
            },
        );
        assert_eq!(err, Err("injected memset error"));
        assert_eq!(calls, vec![0x1000, 0x2000]);
        assert_eq!(syncs, 1);

        let mut ok_calls = Vec::new();
        let mut ok_syncs = 0usize;
        let ok = zero_mapped_slabs_with::<&str, _, _>(
            &ptrs,
            4096,
            |ptr, _| {
                ok_calls.push(ptr);
                Ok(())
            },
            || {
                ok_syncs += 1;
                Ok(())
            },
        );
        assert_eq!(ok, Ok(()));
        assert_eq!(ok_calls, vec![0x1000, 0x2000, 0x3000]);
        assert_eq!(ok_syncs, 1);
    }
}
